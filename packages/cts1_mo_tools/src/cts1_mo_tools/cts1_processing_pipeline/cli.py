"""CTS-SAT-1 processing pipeline: top-level CLI.

Dispatches to the pipeline's steps as subcommands, with a handful of args
shared by every step (currently just `--data-dir`/`--debug`) parsed ahead of
the subcommand. `--data-dir` is the one directory every step reads/writes
its DuckDB database and parquet files in -- see each step's own
`DEFAULT_DATA_DIR`/`OUTPUT_FILENAME` for the fixed filename it looks for.

Usage (uv):
    uv run cts1_processing_pipeline step_0
    uv run cts1_processing_pipeline step_0 --start "3 days" --refetch-all
    uv run cts1_processing_pipeline step_1
    uv run cts1_processing_pipeline --data-dir output step_1 --norad-id 69015
    uv run cts1_processing_pipeline step_1 --limit 5 --debug
    uv run cts1_processing_pipeline step_2
    uv run cts1_processing_pipeline step_3
    uv run cts1_processing_pipeline step_4
    uv run cts1_processing_pipeline step_5
    uv run cts1_processing_pipeline step_6
    uv run cts1_processing_pipeline step_7
    uv run cts1_processing_pipeline step_8
    uv run cts1_processing_pipeline step_9
    uv run cts1_processing_pipeline step_10
    uv run cts1_processing_pipeline step_11
    uv run cts1_processing_pipeline step_12
    uv run cts1_processing_pipeline source_step_1
    uv run cts1_processing_pipeline source_step_2
    uv run cts1_processing_pipeline source_step_3
    uv run cts1_processing_pipeline parquet_steps
    uv run cts1_processing_pipeline daemon
    uv run cts1_processing_pipeline daemon --start "3 days" --interval 5
    uv run cts1_processing_pipeline daemon --idle-backfill
"""

from __future__ import annotations

# tyro resolves dataclass field annotations at runtime (via get_type_hints),
# so imports used only in annotations below still need to be real imports.
# ruff: noqa: TC003

__all__ = ["Args", "main"]

import os
import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, assert_never

import tyro
from dotenv import load_dotenv
from loguru import logger
from tyro.conf import OmitSubcommandPrefixes

from cts1_mo_tools.satkit_data import ensure_iers_tables

from . import daemon, daemon_signals, idle_backfill
from .source_step_1_fetch_tle_history import pipeline as source_step_1_fetch_tle_history
from .source_step_2_fetch_satnogs_schedule import (
    pipeline as source_step_2_fetch_satnogs_schedule,
)
from .source_step_3_archive_geomag_forecasts import (
    pipeline as source_step_3_archive_geomag_forecasts,
)
from .step_0_list_observations import pipeline as step_0_list_observations
from .step_1_download_and_demodulate import pipeline as step_1_download_and_demodulate
from .step_2_deduplicate_packets import pipeline as step_2_deduplicate_packets
from .step_3_decode_packets import pipeline as step_3_decode_packets
from .step_4_reassemble_tcmd_responses import (
    pipeline as step_4_reassemble_tcmd_responses,
)
from .step_5_collect_satellite_telemetry import (
    pipeline as step_5_collect_satellite_telemetry,
)
from .step_6_detect_satellite_events import pipeline as step_6_detect_satellite_events
from .step_7_list_satellite_files import pipeline as step_7_list_satellite_files
from .step_8_reassemble_downlinked_files import (
    pipeline as step_8_reassemble_downlinked_files,
)
from .step_9_extract_mpi_frames import pipeline as step_9_extract_mpi_frames
from .step_10_clean_mpi_frames import pipeline as step_10_clean_mpi_frames
from .step_11_summarize_mpi_collections import (
    pipeline as step_11_summarize_mpi_collections,
)
from .step_12_detect_tx_outages import pipeline as step_12_detect_tx_outages

DEFAULT_DATA_DIR = step_0_list_observations.DEFAULT_DATA_DIR


@dataclass(frozen=True, slots=True)
class Step0Args:
    """Step 0: list SatNOGS observations into raw_observations, in 12h
    windows, skipping windows already listed for good."""

    norad_id: Annotated[str, tyro.conf.Positional] = "69015"
    """NORAD catalog ID of the satellite (default: 69015, CTS-SAT-1)."""

    start: str | None = None
    """List observations starting after this point: a duration like
    '3 days' (relative to now) or an ISO 8601 date/datetime, rounded down to
    the start of its 12h window. Omit for full history (since
    2026-08-01)."""

    refetch_all: bool = False
    """By default, a window already listed after it settled (see the
    observation_listing_windows table) is skipped. Set this to re-list
    every window since --start regardless."""


@dataclass(frozen=True, slots=True)
class Step1Args:
    """Step 1: download audio and decode packets for the observations step
    0 listed."""

    norad_id: Annotated[str, tyro.conf.Positional] = "69015"
    """NORAD catalog ID of the satellite (default: 69015, CTS-SAT-1)."""

    start: str | None = None
    """Only decode observations starting after this point: a duration like
    '3 days' (relative to now) or an ISO 8601 date/datetime. Omit for every
    observation step 0 has listed."""

    limit: int | None = None
    """Cap the number of observations decoded this run (for testing)."""

    workers: int = step_1_download_and_demodulate.DEFAULT_DECODER_WORKERS
    """Concurrency for the decoders (askew_demod_from_file, sso_rx_replay,
    gr_satellites --kiss_out, satnogs_client_live_data). Defaults to one per
    core."""

    temp_dir: Path | None = None
    """Directory to create per-observation temp dirs (audio
    downloads/WAV conversions) under. Defaults to the platform temp
    directory (see Python's `tempfile`)."""

    force_rerun_decoders: bool = False
    """By default, an observation/decoder pair already recorded in the
    decoder_runs table is skipped. Set this to rerun every decoder on every
    candidate observation regardless of that history."""

    tools: tuple[str, ...] | None = None
    """Which decoders to run, from {askew_demod_from_file, sso_rx_replay,
    gr_satellites_kiss, satnogs_client_live_data}. Omit to run
    all of them."""


@dataclass(frozen=True, slots=True)
class Step2Args:
    """Step 2: dedupe raw_packets into distinct_packets_over_time."""


@dataclass(frozen=True, slots=True)
class Step3Args:
    """Step 3: decode distinct_packets_over_time into everything_decoded."""


@dataclass(frozen=True, slots=True)
class Step4Args:
    """Step 4: reassemble multi-packet telecommand responses from
    everything_decoded into reassembled_tcmd_responses."""


@dataclass(frozen=True, slots=True)
class Step5Args:
    """Step 5: collect the beacons and GNSS samples in everything_decoded and
    the filesystem stats in reassembled_tcmd_responses into
    satellite_telemetry, each onboard sample once however many times it was
    received."""


@dataclass(frozen=True, slots=True)
class Step6Args:
    """Step 6: detect satellite events (reboots, uplinks) from beacon
    counters into satellite_events_from_beacons."""


@dataclass(frozen=True, slots=True)
class Step7Args:
    """Step 7: list every file known to be on the satellite, from the
    directory listings, downlink headers, file maps and MPI analyses in
    reassembled_tcmd_responses, into satellite_files."""


@dataclass(frozen=True, slots=True)
class Step8Args:
    """Step 8: tie every bulk downlink chunk to its file (by the downlink
    headers and the beacons' path hash) into bulk_chunk_attributions, and
    reassemble each file into file_downlink_time_periods and
    downlinked_files."""


@dataclass(frozen=True, slots=True)
class Step9Args:
    """Step 9: extract MPI telemetry frames, with interpolated collection
    times, from bulk file downlinks in everything_decoded (each file's
    chunks as bulk_chunk_attributions ties them) into mpi_frames."""


@dataclass(frozen=True, slots=True)
class Step10Args:
    """Step 10: clean mpi_frames' pixels as simple_sat_ops' MPI viewer does
    (each cleaning step's result a column, plus one for its night reference
    cleaning, one for that against a fixed calibration, and one of raw counts
    with the re-zeroing undone (levels restored)) into
    mpi_frames_cleaned."""


@dataclass(frozen=True, slots=True)
class Step11Args:
    """Step 11: collect every analyze_mpi_data response from
    reassembled_tcmd_responses into mpi_analyses, and summarize mpi_frames
    per MPI collection (merged with those analyses, placed in orbit from
    tle_history, and summarized from satellite_telemetry's beacons) into
    mpi_collections."""


@dataclass(frozen=True, slots=True)
class Step12Args:
    """Step 12: find the times the satellite stopped transmitting, from
    reliable stations missing passes in raw_observations/raw_packets (with
    the first beacon after each recovery from everything_decoded), into
    tx_outages."""


@dataclass(frozen=True, slots=True)
class SourceStep1Args:
    """Source step 1: fetch the satellite's TLE history (Space-Track's, via
    Hugging Face) into tle_history -- at most every 6 hours."""

    norad_id: Annotated[str, tyro.conf.Positional] = "69015"
    """NORAD catalog ID of the satellite (default: 69015, CTS-SAT-1)."""


@dataclass(frozen=True, slots=True)
class SourceStep2Args:
    """Source step 2: fetch the SatNOGS observations scheduled over the next 3
    days into satnogs_schedule -- at most every 30 minutes."""

    norad_id: Annotated[str, tyro.conf.Positional] = "69015"
    """NORAD catalog ID of the satellite (default: 69015, CTS-SAT-1)."""


@dataclass(frozen=True, slots=True)
class SourceStep3Args:
    """Source step 3: refetch GFZ's observed Kp history into kp_history (at
    most every 3h), and append GFZ's latest Kp, Hp30 and Hp60 forecast runs
    to geomag_forecasts, skipping any already archived."""


@dataclass(frozen=True, slots=True)
class ParquetStepsArgs:
    """Run every parquet-in-parquet-out step (2-12) once, in order --
    e.g. to regenerate their outputs after changing one of them. Unlike the
    daemon, this doesn't list, download or fetch anything (steps 0 and 1,
    and the source steps): step 11 uses whatever tle_history is already in
    --data-dir."""


@dataclass(frozen=True, slots=True)
class DaemonArgs:
    """Daemon: run every step continuously -- an initial backfill of
    `--start`, then a full rerun every `--interval` minutes."""

    norad_id: Annotated[str, tyro.conf.Positional] = "69015"
    """NORAD catalog ID of the satellite (default: 69015, CTS-SAT-1)."""

    start: str = "24 hours"
    """How far back the initial backfill reaches: a duration like '3 days'
    (relative to now) or an ISO 8601 date/datetime -- same syntax as step
    0/1's own --start. Resolved once at startup; every later run covers
    the same span."""

    interval: float = 15.0
    """Minutes between runs. Each run re-lists only the tail of the SatNOGS
    listing windows that haven't settled yet (about the last hour of
    observations), then decodes whatever's new and reruns every later
    step."""

    limit: int | None = None
    """Cap the number of observations decoded per step-1 run (for testing)."""

    workers: int = step_1_download_and_demodulate.DEFAULT_DECODER_WORKERS
    """Concurrency for the decoders, same as step 1."""

    temp_dir: Path | None = None
    """Directory to create per-observation temp dirs under, same as step 1."""

    force_rerun_decoders: bool = False
    """Same as step 1's --force-rerun-decoders, applied to every requery."""

    tools: tuple[str, ...] | None = None
    """Same as step 1's --tools, applied to every requery."""

    idle_backfill: bool = False
    """While waiting between runs, list and decode (steps 0 and 1) the
    history before --start, back to a few days before the satellite's
    launch date per SatNOGS DB, one 12h window at a time. Also enabled by
    setting CTS1_IDLE_BACKFILL=1 in the environment."""


# Add further steps as additional
# `Annotated[StepNArgs, tyro.conf.subcommand(name="step_n", prefix_name=False)]`
# members below.
Command = (
    Annotated[Step0Args, tyro.conf.subcommand(name="step_0", prefix_name=False)]
    | Annotated[Step1Args, tyro.conf.subcommand(name="step_1", prefix_name=False)]
    | Annotated[Step2Args, tyro.conf.subcommand(name="step_2", prefix_name=False)]
    | Annotated[Step3Args, tyro.conf.subcommand(name="step_3", prefix_name=False)]
    | Annotated[Step4Args, tyro.conf.subcommand(name="step_4", prefix_name=False)]
    | Annotated[Step5Args, tyro.conf.subcommand(name="step_5", prefix_name=False)]
    | Annotated[Step6Args, tyro.conf.subcommand(name="step_6", prefix_name=False)]
    | Annotated[Step7Args, tyro.conf.subcommand(name="step_7", prefix_name=False)]
    | Annotated[Step8Args, tyro.conf.subcommand(name="step_8", prefix_name=False)]
    | Annotated[Step9Args, tyro.conf.subcommand(name="step_9", prefix_name=False)]
    | Annotated[Step10Args, tyro.conf.subcommand(name="step_10", prefix_name=False)]
    | Annotated[Step11Args, tyro.conf.subcommand(name="step_11", prefix_name=False)]
    | Annotated[Step12Args, tyro.conf.subcommand(name="step_12", prefix_name=False)]
    | Annotated[
        SourceStep1Args, tyro.conf.subcommand(name="source_step_1", prefix_name=False)
    ]
    | Annotated[
        SourceStep2Args, tyro.conf.subcommand(name="source_step_2", prefix_name=False)
    ]
    | Annotated[
        SourceStep3Args, tyro.conf.subcommand(name="source_step_3", prefix_name=False)
    ]
    | Annotated[
        ParquetStepsArgs,
        tyro.conf.subcommand(name="parquet_steps", prefix_name=False),
    ]
    | Annotated[DaemonArgs, tyro.conf.subcommand(name="daemon", prefix_name=False)]
)


# The steps that take nothing but `--data-dir` (the parquet-in-parquet-out
# ones), by their args type, with their step ID -- in the order
# `parquet_steps` runs them (the daemon's: each after the steps it reads).
_DATA_DIR_ONLY_STEPS: dict[
    type[
        Step2Args
        | Step3Args
        | Step4Args
        | Step5Args
        | Step6Args
        | Step7Args
        | Step8Args
        | Step9Args
        | Step10Args
        | Step11Args
        | Step12Args
    ],
    tuple[str, Callable[..., None]],
] = {
    Step2Args: ("step_2", step_2_deduplicate_packets.run),
    Step3Args: ("step_3", step_3_decode_packets.run),
    Step4Args: ("step_4", step_4_reassemble_tcmd_responses.run),
    Step5Args: ("step_5", step_5_collect_satellite_telemetry.run),
    Step6Args: ("step_6", step_6_detect_satellite_events.run),
    Step7Args: ("step_7", step_7_list_satellite_files.run),
    Step8Args: ("step_8", step_8_reassemble_downlinked_files.run),
    Step9Args: ("step_9", step_9_extract_mpi_frames.run),
    Step10Args: ("step_10", step_10_clean_mpi_frames.run),
    Step11Args: ("step_11", step_11_summarize_mpi_collections.run),
    Step12Args: ("step_12", step_12_detect_tx_outages.run),
}


def _run_parquet_steps(data_dir: Path) -> None:
    """Run every step in `_DATA_DIR_ONLY_STEPS`, in order."""
    for step, run in _DATA_DIR_ONLY_STEPS.values():
        label = daemon_signals.step_label(step)
        logger.info(f"Starting {label}: {daemon.STEP_NAMES[step]}.")
        run(data_dir=data_dir)
    logger.info("Finished the parquet-in-parquet-out steps.")


@dataclass(frozen=True, slots=True, kw_only=True)
class Args:
    """CTS-SAT-1 processing pipeline."""

    data_dir: Path = DEFAULT_DATA_DIR
    """Directory every step reads/writes its files in: steps 0/1's DuckDB
    database (and the parquet files they checkpoint from that), and every
    later step's parquet-in-parquet-out file -- each step finds its own
    file(s) by a fixed filename inside this one directory."""

    debug: bool = False
    """Enable debug logging."""

    command: Annotated[Command, OmitSubcommandPrefixes]
    """Which pipeline step to run."""


def main() -> None:
    """Entry point: parse CLI and dispatch to the selected step."""
    load_dotenv()  # picks up SATNOGS_NETWORK_API_KEY for higher API rate limits
    args = tyro.cli(Args)

    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG" if args.debug else "INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    )

    # A loud banner per process start, so a restart after a crash (e.g. the
    # daemon container coming back up) stands out when scrolling the logs.
    # The log format only carries the time of day, so the date goes here.
    logger.info("=" * 72)
    logger.info(
        f"STARTING NEW PROCESS: cts1_processing_pipeline (pid {os.getpid()}) "
        f"at {datetime.now(UTC).isoformat(timespec='seconds')}"
    )
    logger.info(f"  argv: {shlex.join(sys.argv[1:]) or '(none)'}")
    logger.info("=" * 72)
    ensure_iers_tables()

    try:
        if isinstance(args.command, Step0Args):
            step_0_list_observations.run(
                norad_id=args.command.norad_id,
                data_dir=args.data_dir,
                start=args.command.start,
                refetch_all=args.command.refetch_all,
            )
        elif isinstance(args.command, Step1Args):
            step_1_download_and_demodulate.run(
                norad_id=args.command.norad_id,
                data_dir=args.data_dir,
                start=args.command.start,
                limit=args.command.limit,
                workers=args.command.workers,
                temp_dir=args.command.temp_dir,
                force_rerun=args.command.force_rerun_decoders,
                tools=args.command.tools,
            )
        elif isinstance(
            args.command,
            (
                Step2Args,
                Step3Args,
                Step4Args,
                Step5Args,
                Step6Args,
                Step7Args,
                Step8Args,
                Step9Args,
                Step10Args,
                Step11Args,
                Step12Args,
            ),
        ):
            _, run = _DATA_DIR_ONLY_STEPS[type(args.command)]
            run(data_dir=args.data_dir)
        elif isinstance(args.command, SourceStep1Args):
            source_step_1_fetch_tle_history.run(
                norad_id=args.command.norad_id, data_dir=args.data_dir
            )
        elif isinstance(args.command, SourceStep2Args):
            source_step_2_fetch_satnogs_schedule.run(
                norad_id=args.command.norad_id, data_dir=args.data_dir
            )
        elif isinstance(args.command, SourceStep3Args):
            source_step_3_archive_geomag_forecasts.run(data_dir=args.data_dir)
        elif isinstance(args.command, ParquetStepsArgs):
            _run_parquet_steps(args.data_dir)
        elif isinstance(args.command, DaemonArgs):  # pyright: ignore[reportUnnecessaryIsInstance]
            daemon.run(
                norad_id=args.command.norad_id,
                data_dir=args.data_dir,
                start=args.command.start,
                interval=args.command.interval,
                limit=args.command.limit,
                workers=args.command.workers,
                temp_dir=args.command.temp_dir,
                force_rerun=args.command.force_rerun_decoders,
                tools=args.command.tools,
                idle_backfill=(
                    args.command.idle_backfill or idle_backfill.enabled_by_env()
                ),
            )
        else:
            assert_never(args.command)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user; exiting.")
        sys.exit(130)  # 128 + SIGINT, the conventional shell exit code


if __name__ == "__main__":
    main()
