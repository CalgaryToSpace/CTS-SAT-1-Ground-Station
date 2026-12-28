"""Daemon: run every pipeline step continuously.

Runs every step once as a backfill of `start` (a duration like "24
hours" or an ISO 8601 date/datetime -- same syntax as step 0/1's own
`--start`), then again every `interval` minutes.

`start` is resolved to an absolute time once, when the daemon starts, and
every run reuses it: step 0 only re-lists the tail of the SatNOGS listing
windows since then that aren't settled yet (about the last hour of
observations -- see `step_0_list_observations.pipeline`), and step 1 only decodes the
observations since then not already recorded in `decoder_runs` (see
`force_rerun` in `step_1_download_and_demodulate.pipeline.run`). So each
periodic run only does new work, without the daemon having to pick a
trailing window to requery: an observation that was still uploading
during one run is picked up by the next, because its window is
re-listed until it settles.

Regular runs decode with step 1's `FAST_DECODERS` only, and wake early
for a burst of SatNOGS observations ending (see `next_pass_wake`), so new
packets reach the dashboard soon after a pass. The other decoders catch up
while the daemon is idle (see `idle_backfill.CatchUp`).

While sleeping between requeries, the daemon polls `data_dir` for a pipeline-trigger
request dropped there by the web UI's "Trigger Pipeline" button, and starts its
next run immediately when it finds one. It also publishes what it's
currently doing to a status file in the same directory, which is what backs
the web UI's "daemon is running..." indicator. Both files -- and the reason
they're files rather than anything cleverer -- are described in
`daemon_signals`.

With idle backfill enabled (`idle_backfill`, or the `CTS1_IDLE_BACKFILL`
environment variable), the daemon spends that sleep running steps 0 and 1
over the history before `start` instead, back to a few days before the
satellite's SatNOGS DB launch date, one 12h chunk at a time -- see
`idle_backfill`.

The first run after the daemon starts reprocesses steps 2 and 3 in full;
every run after that only reprocesses what changed since (see
`partitions`), including history idle backfill has landed meanwhile.

Invoked via the top-level CLI's `daemon` subcommand -- see
`cts1_mo_tools.cts1_processing_pipeline.cli`.
"""

from __future__ import annotations

__all__ = [
    "STEP_NAMES",
    "next_pass_wake",
    "run",
    "run_all_steps",
    "sleep_until_next_run",
]

import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import polars as pl
from loguru import logger

from cts1_mo_tools import satnogs_data
from cts1_mo_tools.plural import plural

from . import daemon_signals
from .common import parse_start_filter
from .daemon_signals import DaemonState, StatusReporter
from .idle_backfill import LAUNCH_MARGIN, CatchUp, IdleBackfill
from .source_step_1_fetch_tle_history import pipeline as source_step_1_pipeline
from .source_step_2_fetch_satnogs_schedule import pipeline as source_step_2_pipeline
from .source_step_3_archive_geomag_forecasts import pipeline as source_step_3_pipeline
from .step_0_list_observations import pipeline as step_0_pipeline
from .step_1_download_and_demodulate import pipeline as step_1_pipeline
from .step_2_deduplicate_packets import pipeline as step_2_pipeline
from .step_3_decode_packets import pipeline as step_3_pipeline
from .step_4_detect_satellite_events import pipeline as step_4_pipeline
from .step_5_reassemble_tcmd_responses import pipeline as step_5_pipeline
from .step_6_list_satellite_files import pipeline as step_6_pipeline
from .step_7_reassemble_downlinked_files import pipeline as step_7_pipeline
from .step_8_extract_mpi_frames import pipeline as step_8_pipeline
from .step_9_clean_mpi_frames import pipeline as step_9_pipeline
from .step_10_summarize_mpi_collections import pipeline as step_10_pipeline
from .step_11_detect_tx_outages import pipeline as step_11_pipeline
from .step_12_collect_satellite_telemetry import pipeline as step_12_pipeline

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

# What each step is announced as, by its ID (see `daemon_signals.step_label`),
# both in the log ("Starting Step 2 (6/15): deduplicate packets.") and in the
# web UI's status indicator. One table so the two can't drift apart, and so
# the step count in those messages stays right as steps are added. In the
# order the daemon runs them.
STEP_NAMES = {
    "source_step_1": "fetch TLE history",
    "source_step_2": "fetch SatNOGS schedule",
    "source_step_3": "archive geomagnetic forecasts",
    "step_0": "list observations",
    "step_1": "download and demodulate",
    "step_2": "deduplicate packets",
    "step_3": "decode packets",
    "step_4": "detect satellite events",
    "step_5": "reassemble telecommand responses",
    "step_6": "list satellite files",
    "step_7": "reassemble downlinked files",
    "step_8": "extract MPI frames",
    "step_9": "clean MPI frames",
    "step_10": "summarize MPI collections",
    "step_11": "detect TX outages",
    "step_12": "collect satellite telemetry",
}

# How often the sleep between requeries wakes up to check for a trigger
# request from the web UI. Matched to the status heartbeat so one poll loop
# serves both directions -- see `daemon_signals`.
TRIGGER_POLL_INTERVAL_SEC = daemon_signals.HEARTBEAT_INTERVAL_SEC

# Waking for observations ending (`next_pass_wake`): how long after one
# ends its upload is expected; ends closer together than BURST_GAP are one
# burst (several stations on one pass), waited out for at most BURST_MAX.
PASS_UPLOAD_GRACE = timedelta(minutes=2)
PASS_BURST_GAP = timedelta(minutes=3)
PASS_BURST_MAX = timedelta(minutes=10)


def next_pass_wake(ends: Sequence[datetime], after: datetime) -> datetime | None:
    """When to run next for the observations ending at `ends` (sorted): a
    `PASS_UPLOAD_GRACE` after the burst of ends following the first one
    whose upload wasn't expected yet at `after` (when the last run began).
    None if there's none.
    """
    pending = [end for end in ends if end + PASS_UPLOAD_GRACE > after]
    if not pending:
        return None
    last = pending[0]
    for end in pending[1:]:
        if end - last > PASS_BURST_GAP or end - pending[0] > PASS_BURST_MAX:
            break
        last = end
    return last + PASS_UPLOAD_GRACE


def _scheduled_observation_ends(data_dir: Path) -> list[datetime]:
    """Sorted ends of the observations in source step 2's schedule, if any."""
    path = data_dir / source_step_2_pipeline.OUTPUT_FILENAME
    try:
        return pl.read_parquet(path, columns=["end"])["end"].sort().to_list()
    except Exception:  # noqa: BLE001 -- no schedule (yet): no early wakes.
        return []


def run_all_steps(  # noqa: PLR0913
    *,
    norad_id: str,
    data_dir: Path,
    start: str | None,
    limit: int | None,
    workers: int,
    temp_dir: Path | None,
    force_rerun: bool,
    tools: tuple[str, ...] | None,
    reporter: StatusReporter,
    run_label: str,
    incremental: bool = False,
) -> None:
    """Run every step once, publishing which step is in flight as it goes.

    `incremental` makes steps 2 and 3 only reprocess what changed since
    their last run (see `partitions`), rather than everything.

    `start` bounds both step 0's listing and step 1's decoding -- see the
    module docstring.

    `run_label` names this run in the status detail (and so in the web UI's
    indicator) -- e.g. the backfill vs. a scheduled requery vs. one a
    person asked for from the web UI.
    """

    # The step in flight and when it started, so `announce` can record how
    # long the previous one took. A step that raises is never recorded.
    current: list[tuple[str, float]] = []

    def finish_current_step() -> None:
        if current:
            step, started = current.pop()
            daemon_signals.record_step_runtime(
                data_dir, step, timedelta(seconds=time.monotonic() - started)
            )

    def announce(step: str) -> None:
        """Log and publish that step `step` (its ID) is starting."""
        finish_current_step()
        current.append((step, time.monotonic()))
        name = STEP_NAMES[step]
        label = daemon_signals.step_label(step)
        position = f"{list(STEP_NAMES).index(step) + 1}/{len(STEP_NAMES)}"
        logger.info(f"Starting {label} ({position}): {name} -- {run_label}.")
        reporter.set(
            DaemonState.PROCESSING, detail=f"{run_label}: {label.lower()} ({name})"
        )

    # The source steps first: they fetch outside data (each only as often as
    # it changes) that steps and the web UI read, and depend on nothing --
    # source step 1's TLE history is what step 10 places collections by.
    announce("source_step_1")
    source_step_1_pipeline.run(norad_id=norad_id, data_dir=data_dir)
    # Source step 2 (the SatNOGS schedule, for planning downlinks and for
    # `next_pass_wake`).
    announce("source_step_2")
    source_step_2_pipeline.run(norad_id=norad_id, data_dir=data_dir)
    # Source step 3 (GFZ's Kp/Hpo forecasts, for the Space Weather page, and
    # the Kp history step 7 joins onto files).
    announce("source_step_3")
    source_step_3_pipeline.run(data_dir=data_dir)
    announce("step_0")
    step_0_pipeline.run(norad_id=norad_id, data_dir=data_dir, start=start)
    announce("step_1")
    step_1_pipeline.run(
        norad_id=norad_id,
        data_dir=data_dir,
        start=start,
        limit=limit,
        workers=workers,
        temp_dir=temp_dir,
        force_rerun=force_rerun,
        tools=tools,
        on_progress=lambda done, total: reporter.set_progress(
            done, total, "observations"
        ),
    )
    announce("step_2")
    step_2_pipeline.run(data_dir=data_dir, incremental=incremental)
    announce("step_3")
    step_3_pipeline.run(data_dir=data_dir, incremental=incremental)
    announce("step_4")
    step_4_pipeline.run(data_dir=data_dir)
    # Steps 4 and 5 both only read step 3's output, step 6 step 5's, step 7
    # steps 3 and 6's, step 8 steps 3 and 7's, step 9 step 8's, step 10
    # steps 3, 5 and 8's and source step 1's, step 11 steps 1 and 3's, and
    # step 12 steps 3 and 5's: each runs after what it reads, one at a time
    # to keep the daemon single-threaded.
    announce("step_5")
    step_5_pipeline.run(data_dir=data_dir)
    announce("step_6")
    step_6_pipeline.run(data_dir=data_dir)
    announce("step_7")
    step_7_pipeline.run(data_dir=data_dir)
    announce("step_8")
    step_8_pipeline.run(data_dir=data_dir)
    announce("step_9")
    step_9_pipeline.run(data_dir=data_dir)
    announce("step_10")
    step_10_pipeline.run(data_dir=data_dir)
    announce("step_11")
    step_11_pipeline.run(data_dir=data_dir)
    announce("step_12")
    step_12_pipeline.run(data_dir=data_dir)
    finish_current_step()

    logger.info(f"Finished all {len(STEP_NAMES)} steps -- {run_label}.")


def sleep_until_next_run(
    *,
    data_dir: Path,
    interval: float,
    reporter: StatusReporter,
    idle_work: Callable[[StatusReporter], bool] | None = None,
    wake_at: datetime | None = None,
) -> bool:
    """Sleep `interval` minutes, waking early for a web UI trigger request,
    or at `wake_at` if that's sooner.

    Returns True if a trigger request cut the sleep short, False if the
    full interval elapsed. Consumes (deletes) the request before returning,
    so a request arriving *during* the run that follows is a fresh one that
    gets honoured on the next pass rather than being swallowed here.

    `idle_work`, if given, is called repeatedly in place of sleeping, each
    call doing one chunk of work and returning False once there's none
    left (after which this sleeps as usual). The trigger request and the
    deadline are checked between chunks, so a chunk in flight delays them
    -- keep chunks short.
    """
    interval_sec = timedelta(minutes=interval).total_seconds()
    if wake_at is not None:
        interval_sec = min(interval_sec, (wake_at - datetime.now(UTC)).total_seconds())
    deadline = time.monotonic() + interval_sec
    has_idle_work = idle_work is not None

    while True:
        request = daemon_signals.read_trigger_request(data_dir)
        if request is not None:
            daemon_signals.clear_trigger_request(data_dir)
            note = f" ({request.note})" if request.note else ""
            logger.info(f"Daemon: pipeline run triggered from the web UI{note}")
            return True

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False

        if has_idle_work:
            assert idle_work is not None
            has_idle_work = idle_work(reporter)
            if has_idle_work:
                continue

        next_run_at = datetime.now(UTC) + timedelta(seconds=remaining)
        reporter.set(
            DaemonState.SLEEPING,
            detail=f"next requery in {remaining / 60:.1f} minute(s)",
            next_run_at=next_run_at,
        )
        time.sleep(min(TRIGGER_POLL_INTERVAL_SEC, remaining))


def run(  # noqa: PLR0913
    *,
    norad_id: str = "69015",
    data_dir: Path = step_1_pipeline.DEFAULT_DATA_DIR,
    start: str = "24 hours",
    interval: float = 15.0,
    limit: int | None = None,
    workers: int = step_1_pipeline.DEFAULT_DECODER_WORKERS,
    temp_dir: Path | None = None,
    force_rerun: bool = False,
    tools: tuple[str, ...] | None = None,
    idle_backfill: bool = False,
) -> None:
    """Run every step forever: one backfill of `start`, then a rerun every
    `interval` minutes covering the same span (plus whatever's new).

    Args:
        norad_id: NORAD catalog ID of the target satellite.
        data_dir: Directory steps 0/1 read/write their DuckDB database in;
            every later step finds/writes its own parquet file(s) in the
            same directory.
        start: How far back the initial backfill reaches: a duration like
            "3 days" (relative to now) or an ISO 8601 date/datetime -- see
            `common.parse_start_filter`. Resolved once, at startup, and
            reused by every run after.
        interval: Minutes between runs.
        limit: Cap the number of observations decoded per step-1 run (for
            testing).
        workers: Concurrency for step 1's decoders.
        temp_dir: Directory for step 1's per-observation temp dirs. None
            uses the platform default.
        force_rerun: Passed through to every step-1 run -- see
            `step_1_download_and_demodulate.pipeline.run`.
        tools: Which step-1 decoders to run, from step 1's DECODERS. None
            (the default) runs all of them. Regular runs only run the
            `FAST_DECODERS` among them, leaving the rest to idle catch-up
            (see `step_1_pipeline.split_fast_tools`); idle backfill runs
            them all.
        idle_backfill: While waiting between runs, backfill steps 0 and 1
            for the history before `start` -- see `idle_backfill`.

    Publishes its state to `data_dir` throughout (see `daemon_signals`) and,
    while sleeping, honours a trigger request left there by the web UI.

    Runs until interrupted (Ctrl+C / SIGINT) -- `KeyboardInterrupt` is left
    to propagate to the caller (the top-level CLI catches it and exits
    cleanly), after the status file has been marked stopped.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    # Pinned down now, so "24 hours" means the 24 hours before startup on
    # every run, rather than a window that slides forward and stops
    # covering observations listed/decoded on earlier runs.
    start_at = parse_start_filter(start).isoformat()
    fast_tools, catch_up_tools = step_1_pipeline.split_fast_tools(tools)

    def run_once(run_label: str, *, incremental: bool) -> None:
        run_all_steps(
            norad_id=norad_id,
            data_dir=data_dir,
            start=start_at,
            limit=limit,
            workers=workers,
            temp_dir=temp_dir,
            force_rerun=force_rerun,
            tools=fast_tools,
            reporter=reporter,
            run_label=run_label,
            incremental=incremental,
        )

    backfiller = (
        IdleBackfill(
            norad_id=norad_id,
            data_dir=data_dir,
            until=datetime.fromisoformat(start_at),
            since=satnogs_data.fetch_launch_date(norad_id) - LAUNCH_MARGIN,
            workers=workers,
            temp_dir=temp_dir,
            tools=tools,
        )
        if idle_backfill
        else None
    )

    with StatusReporter(data_dir) as reporter:
        # A request sitting here from before the daemon started is about
        # data this backfill is going to cover anyway -- drop it rather
        # than letting it trigger an immediate redundant requery.
        daemon_signals.clear_trigger_request(data_dir)

        logger.info(f"Daemon: initial backfill, start={start!r} ({start_at})")
        last_run_at = datetime.now(UTC)
        # Always in full: a new deploy may have changed how any step
        # processes its data, so nothing already written is trusted.
        run_once("backfill", incremental=False)

        while True:
            wake_at = next_pass_wake(_scheduled_observation_ends(data_dir), last_run_at)
            logger.info(
                f"Daemon: sleeping up to {plural(interval, 'minute')} until next run"
                + (f" (observations end by {wake_at.isoformat()})" if wake_at else "")
            )
            catch_up = CatchUp(
                norad_id=norad_id,
                data_dir=data_dir,
                start=start_at,
                workers=workers,
                temp_dir=temp_dir,
                tools=catch_up_tools,
            )

            def idle_work(
                reporter: StatusReporter, catch_up: CatchUp = catch_up
            ) -> bool:
                return catch_up.run_next_chunk(reporter) or (
                    backfiller is not None and backfiller.run_next_chunk(reporter)
                )

            was_triggered = sleep_until_next_run(
                data_dir=data_dir,
                interval=interval,
                reporter=reporter,
                idle_work=idle_work,
                wake_at=wake_at,
            )
            last_run_at = datetime.now(UTC)

            logger.info(f"Daemon: requerying since {start_at}")
            run_once(
                "requery (requested)" if was_triggered else "requery",
                incremental=True,
            )
