"""Bootstrap local web UI development by downloading the deployed server's
pipeline output instead of running the whole pipeline locally.

Fetches every table in `export_tables.TABLE_SPECS` from the server's
`/raw-export/{table_key}.parquet` route (see `export_raw`) into `--data-dir`, under
the same fixed filenames the pipeline itself writes -- so afterwards
`cts1_serve_dashboard` finds them exactly as if they'd been produced here.

Usage (uv):
    uv run cts1_bootstrap_dashboard
    uv run cts1_bootstrap_dashboard --data-dir output --only everything_decoded
"""

from __future__ import annotations

# tyro resolves dataclass field annotations at runtime (via get_type_hints),
# so imports used only in annotations below still need to be real imports.
# ruff: noqa: TC003

__all__ = ["main"]

import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import requests
import tyro
from loguru import logger
from tqdm import tqdm

from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate import (
    pipeline as step_1_pipeline,
)

from .export_raw import raw_export_url
from .export_tables import TABLE_SPECS, TableSpec

DEFAULT_BASE_URL = "https://frontiersat.mooo.com"

# Generous: the larger tables (raw_packets, everything_decoded) run to
# hundreds of MB, but this only bounds the wait between chunks, not the
# whole download.
_TIMEOUT_SECONDS = 60
_CHUNK_SIZE_BYTES = 1 << 20


@dataclass(frozen=True, slots=True)
class Args:
    """Download the web UI's parquet files from a deployed server."""

    data_dir: Path = step_1_pipeline.DEFAULT_DATA_DIR
    """Directory to save the files in -- the same one `cts1_serve_dashboard
    --data-dir` reads from."""

    base_url: str = DEFAULT_BASE_URL
    """Deployed web UI to download from."""

    only: tuple[str, ...] = ()
    """Table key(s) to download (default: all of them)."""


def _download_table(spec: TableSpec, base_url: str, data_dir: Path) -> int | None:
    """Stream one table's parquet file into `data_dir`, returning the bytes
    downloaded, or None on failure.

    Downloaded to a temp file and renamed into place only once complete, so
    an interrupted download never leaves a truncated parquet file behind for
    the web UI to choke on.
    """
    url = base_url.rstrip("/") + raw_export_url(spec.key)
    dest = data_dir / spec.filename
    tmp_path = dest.with_suffix(".tmp")
    logger.info(f"Downloading {url} -> {dest}")
    start = time.monotonic()
    try:
        # identity: gzip gains nothing on parquet and drops Content-Length,
        # which the progress bar needs for its percentage and ETA.
        with requests.get(
            url,
            stream=True,
            timeout=_TIMEOUT_SECONDS,
            headers={"Accept-Encoding": "identity"},
        ) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length", 0)) or None
            with (
                tmp_path.open("wb") as f,
                tqdm(
                    desc=spec.key,
                    total=total,
                    unit="B",
                    unit_scale=True,
                ) as bar,
            ):
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE_BYTES):
                    f.write(chunk)
                    bar.update(len(chunk))
    except requests.RequestException as e:
        logger.error(f"Failed to download {spec.key}: {e}")
        return None
    elapsed = time.monotonic() - start
    if dest.is_dir():
        # A month-partitioned output from a local pipeline run (see
        # `partitions`) -- replaced by the server's single-file export.
        shutil.rmtree(dest)
    tmp_path.replace(dest)
    size = dest.stat().st_size
    logger.success(
        f"Saved {spec.key} ({size / 1e6:,.1f} MB, avg {_format_speed(size, elapsed)})"
    )
    return size


def _format_speed(num_bytes: int, seconds: float) -> str:
    return f"{num_bytes / 1e6 / max(seconds, 1e-9):,.2f} MB/s"


def main() -> None:
    args = tyro.cli(Args)

    specs_by_key = {spec.key: spec for spec in TABLE_SPECS}
    unknown = [key for key in args.only if key not in specs_by_key]
    if unknown:
        logger.error(
            f"Unknown table key(s): {', '.join(unknown)}. "
            f"Choose from: {', '.join(specs_by_key)}."
        )
        sys.exit(2)
    specs = (
        [specs_by_key[key] for key in args.only]
        if args.only
        # raw_packets last: it's the biggest and the web UI barely uses it.
        else sorted(TABLE_SPECS, key=lambda spec: spec.key == "raw_packets")
    )

    args.data_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    failed: list[str] = []
    total_bytes = 0
    for spec in specs:
        size = _download_table(spec, args.base_url, args.data_dir)
        if size is None:
            failed.append(spec.key)
        else:
            total_bytes += size
    elapsed = time.monotonic() - start
    logger.info(
        f"Downloaded {total_bytes / 1e6:,.1f} MB in {elapsed:,.1f} s "
        f"(avg {_format_speed(total_bytes, elapsed)})"
    )
    if failed:
        logger.error(f"Failed to download: {', '.join(failed)}")
        sys.exit(1)
    logger.info("Done -- run `uv run cts1_serve_dashboard` next.")


if __name__ == "__main__":
    main()
