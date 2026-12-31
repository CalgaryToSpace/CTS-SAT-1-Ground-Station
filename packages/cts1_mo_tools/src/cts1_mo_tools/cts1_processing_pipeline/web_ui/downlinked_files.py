"""Loading `downlinked_files` -- every file on the satellite, and
what's been reassembled of it from bulk downlinks -- and `satellite_file_mentions`,
for the web UI's Satellite Files and Image Gallery pages; and serving a
reassembled file's bytes and preview image over HTTP.

The bytes are served by plain FastAPI routes (`register_downlinked_file_routes`)
reading straight from `downlinked_files.parquet`, rather than pushed over the
page's websocket: a browser then lazy-loads the gallery's images by URL,
downloads a file under its own name, and nothing has to be cached in memory
in between (compare `preview_image_route`, whose images exist only in
memory).

Data layer only: no NiceGUI here -- see `downlinked_files_page`.
"""

from __future__ import annotations

__all__ = [
    "FILE_DOWNLOAD_PATH",
    "FILE_PREVIEW_PATH",
    "GALLERY_LIGHTING",
    "GALLERY_SORTS",
    "DownlinkedFile",
    "capture_metadata_sections",
    "capture_position",
    "download_filename",
    "enhance_night_image",
    "file_download_url",
    "file_preview_url",
    "filter_gallery_images",
    "gallery_lighting",
    "join_downlink_ranges",
    "load_downlinked_file",
    "load_downlinked_files",
    "load_file_downlink_time_periods",
    "load_file_mentions",
    "load_gallery_images",
    "register_downlinked_file_routes",
    "sort_gallery_images",
    "status_text",
    "sun_elevations_deg",
]

import io
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote, urlencode

import numpy as np
import orjson
import polars as pl
from fastapi import FastAPI, HTTPException, Response
from loguru import logger
from PIL import Image, ImageFile, ImageFilter

from cts1_mo_tools.cts1_decode_satnogs_packets import (
    ADCS_CONTROL_MODE_MAP,
    ADCS_ESTIM_MODE_MAP,
    e_numbered,
)
from cts1_mo_tools.cts1_processing_pipeline import orbit
from cts1_mo_tools.cts1_processing_pipeline.file_reassembly import (
    DEFAULT_CONFLICT_POLICY,
    ByteSegment,
    ByteStatus,
    ReassemblyResult,
)
from cts1_mo_tools.cts1_processing_pipeline.source_step_1_fetch_tle_history import (
    pipeline as source_step_1_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_7_list_satellite_files import (
    pipeline as step_7_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_8_reassemble_downlinked_files import (
    pipeline as step_8_pipeline,
)

from .mpi_collections import time_sync_sources_text

if TYPE_CHECKING:
    from pathlib import Path

FILE_DOWNLOAD_PATH = "/satellite-files/download"
FILE_PREVIEW_PATH = "/satellite-files/preview"

# The (big) columns the tables never need.
_BULKY_COLUMNS = ("data", "preview_image", "segments")

PARTIAL_FILENAME_SUFFIX = "_partial"

GALLERY_SORTS = {
    "Last downlinked": ("last_downlinked_at", "file_path"),
    "File timestamp": ("file_timestamp", "_name_key", "file_path"),
    "Kp": ("kp", "file_timestamp", "file_path"),
    "File name": ("_name_key", "file_path"),
    "File path": ("_path_key", "file_path"),
}

# Where the Sun is under the satellite at capture: above the horizon (day) or
# not (night). An image with no capture time (or TLE) is in neither: it's
# "Unknown".
GALLERY_LIGHTING = {
    "All": pl.lit(value=True),
    "Day": pl.col("sun_elevation_deg") >= 0,
    "Night": pl.col("sun_elevation_deg") < 0,
    "Unknown": pl.col("sun_elevation_deg").is_null(),
}


def _files_path(data_dir: Path) -> Path:
    return data_dir / step_8_pipeline.DOWNLINKED_FILES_OUTPUT_FILENAME


def load_downlinked_files(data_dir: Path) -> pl.DataFrame:
    """Every file -- reassembled, or known of but never downlinked --
    newest downlink first, without its bytes; empty if there's no
    `downlinked_files.parquet` yet.
    """
    path = _files_path(data_dir)
    if not path.exists():
        return pl.DataFrame()
    files = pl.scan_parquet(path).drop(_BULKY_COLUMNS).collect()
    # Until the pipeline next runs after a deploy.
    if "file_timestamp" not in files.columns:
        files = files.with_columns(
            file_timestamp=pl.lit(None, pl.Datetime("us", "UTC"))
        )
    if "kp" not in files.columns:
        files = files.with_columns(kp=pl.lit(None, pl.Float64))
    if "completed_at" not in files.columns:
        files = files.with_columns(completed_at=pl.lit(None, pl.Datetime("us", "UTC")))
    return files


def _is_fully_captured(media_type: str, image: bytes | None) -> bool:
    """Whether a JPEG has its end-of-image marker after its scan starts: one
    the camera cut short has none (nor has one still missing its end). Other
    images are taken as whole."""
    if media_type != "image/jpeg":
        return True
    if image is None:
        return False
    scan = image.find(b"\xff\xda")
    return scan >= 0 and image.find(b"\xff\xd9", scan) >= 0


def capture_position(data_dir: Path, time: datetime) -> dict[str, Any] | None:
    """`orbit.ephemeris`' row for `time` (sub-satellite point, and the TLE
    it was propagated from), plus `sun_elevation_deg` (as
    `sun_elevations_deg`) and `moon_elevation_deg` there; None with
    no TLE history or none before it."""
    path = data_dir / source_step_1_pipeline.OUTPUT_FILENAME
    if not path.exists():
        return None
    row = orbit.ephemeris(pl.read_parquet(path), [time]).row(0, named=True)
    if row["tle_epoch"] is None:
        return None
    row["sun_elevation_deg"] = float(
        orbit.ground_sun_elevation_deg(
            [time], row["latitude_deg"], row["longitude_deg"]
        )[0]
    )
    row["moon_elevation_deg"] = orbit.ground_moon_elevation_deg(
        time, row["latitude_deg"], row["longitude_deg"]
    )
    return row


def gallery_lighting(sun_elevation_deg: float | None) -> str:
    """Which `GALLERY_LIGHTING` filter (other than "All") an image with this
    `sun_elevation_deg` falls in: "Day", "Night" or "Unknown"."""
    one = pl.DataFrame(
        {"sun_elevation_deg": [sun_elevation_deg]},
        schema={"sun_elevation_deg": pl.Float64},
    )
    return next(
        name
        for name, keep in GALLERY_LIGHTING.items()
        if name != "All" and one.select(keep.fill_null(value=False)).item()
    )


def sun_elevations_deg(data_dir: Path, times: list[datetime | None]) -> pl.Series:
    """The Sun's elevation at the sub-satellite point at each of `times`;
    null where there's no time, or no TLE from before it."""
    path = data_dir / source_step_1_pipeline.OUTPUT_FILENAME
    dated = [t for t in times if t is not None]
    if not dated or not path.exists():
        return pl.Series([None] * len(times), dtype=pl.Float64)
    eph = orbit.ephemeris(pl.read_parquet(path), dated)
    elevations = iter(
        orbit.ground_sun_elevation_deg(
            dated,
            eph["latitude_deg"].to_numpy(),  # null -> NaN -> null below
            eph["longitude_deg"].to_numpy(),
        ).tolist()
    )
    return pl.Series(
        [next(elevations) if t is not None else None for t in times],
        dtype=pl.Float64,
    ).fill_nan(None)


def load_gallery_images(data_dir: Path) -> pl.DataFrame:
    """`load_downlinked_files`' rows that have a preview image, with
    `is_fully_captured` (see `_is_fully_captured`) and `sun_elevation_deg`
    (see `sun_elevations_deg`, at `file_timestamp`)."""
    files = load_downlinked_files(data_dir)
    if files.is_empty():
        return files
    images = files.filter(pl.col("preview_media_type").is_not_null())
    captured = (
        pl.scan_parquet(_files_path(data_dir))
        .filter(pl.col("preview_media_type").is_not_null())
        .select(
            "file_key",
            "preview_media_type",
            pl.coalesce("preview_image", "data").alias("image"),
        )
        .collect()
    )
    fully_captured = pl.DataFrame(
        {
            "file_key": captured["file_key"],
            "is_fully_captured": [
                _is_fully_captured(media_type, image)
                for _, media_type, image in captured.iter_rows()
            ],
        },
        schema={"file_key": pl.String, "is_fully_captured": pl.Boolean},
    )
    return images.join(fully_captured, on="file_key", how="left").with_columns(
        sun_elevation_deg=sun_elevations_deg(
            data_dir, images["file_timestamp"].to_list()
        )
    )


def filter_gallery_images(
    images: pl.DataFrame,
    lighting: str,
    *,
    complete_only: bool,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pl.DataFrame:
    """`load_gallery_images`' rows in one of the `GALLERY_LIGHTING`s; with
    `complete_only`, only those fully downlinked (see `_is_partial`) and
    fully captured; and with `start` and/or `end`, only those captured
    between them (inclusive), which leaves out the undated."""
    keep = GALLERY_LIGHTING[lighting].fill_null(value=False)
    if start is not None:
        keep &= (pl.col("file_timestamp") >= start).fill_null(value=False)
    if end is not None:
        keep &= (pl.col("file_timestamp") <= end).fill_null(value=False)
    if complete_only:
        keep &= (
            pl.col("is_complete").fill_null(value=False)
            & pl.col("sha256_verified").fill_null(value=True)
            & pl.col("is_fully_captured")
        )
    return images.filter(keep)


def sort_gallery_images(
    images: pl.DataFrame, order: str, *, descending: bool
) -> pl.DataFrame:
    """`load_gallery_images`' rows in one of the `GALLERY_SORTS`. Undated
    images go last in either direction.
    """
    path_key = pl.col("file_path").str.to_lowercase()
    return (
        images.with_columns(
            _path_key=path_key, _name_key=path_key.str.split("/").list.last()
        )
        .sort(GALLERY_SORTS[order], descending=descending, nulls_last=True)
        .drop("_path_key", "_name_key")
    )


def load_file_mentions(data_dir: Path, file_path: str) -> pl.DataFrame:
    """Every response that named `file_path`, newest first."""
    path = data_dir / step_7_pipeline.MENTIONS_OUTPUT_FILENAME
    if not path.exists():
        return pl.DataFrame()
    return (
        pl.scan_parquet(path)
        .filter(pl.col("file_path") == file_path)
        .sort("seen_at", descending=True)
        .collect()
    )


def load_file_downlink_time_periods(data_dir: Path, file_key: str) -> pl.DataFrame:
    """Every downlink of the file `file_key`, newest first."""
    path = data_dir / step_8_pipeline.DOWNLINK_TIME_PERIODS_OUTPUT_FILENAME
    if not path.exists():
        return pl.DataFrame()
    return (
        pl.scan_parquet(path)
        .filter(pl.col("file_key") == file_key)
        .sort("started_at", descending=True)
        .collect()
    )


@dataclass(frozen=True, slots=True)
class DownlinkedFile:
    """One reassembled file, bytes and all."""

    row: dict[str, Any]  # every column but `data`/`preview_image`
    data: bytes
    result: ReassemblyResult  # for `file_reassembler_page.coverage_map`


def load_downlinked_file(data_dir: Path, file_key: str) -> DownlinkedFile | None:
    """The reassembled file `file_key`, or None if there's no such file (or
    it was never downlinked)."""
    path = _files_path(data_dir)
    if not path.exists():
        return None
    rows = (
        pl.scan_parquet(path)
        .filter((pl.col("file_key") == file_key) & pl.col("data").is_not_null())
        .drop("preview_image")
        .collect()
    )
    if rows.is_empty():
        return None
    row = rows.row(0, named=True)
    data: bytes = row.pop("data")
    return DownlinkedFile(
        row=row,
        data=data,
        result=ReassemblyResult(
            total_chunks=row["chunk_count"],
            unique_offsets=0,
            offsets=(),
            segments=step_8_pipeline.decode_segments(row["segments"]),
            data=data,
            span_bytes=len(data),
            policy=DEFAULT_CONFLICT_POLICY,
        ),
    )


@dataclass(frozen=True, slots=True)
class DownlinkRange:
    """A run of the file that's either still needed (missing or conflicting
    bytes) or already received. `start` inclusive, `end` exclusive;
    `already_received` is how many good bytes a needed range re-requests."""

    start: int
    end: int
    needed: bool
    already_received: int = 0


def join_downlink_ranges(
    segments: tuple[ByteSegment, ...], join_below_bytes: int
) -> list[DownlinkRange]:
    """`segments` as alternating needed/received ranges, with every received
    range shorter than `join_below_bytes` between two needed ones folded into
    them -- so one larger re-downlink request covers them all."""
    runs: list[DownlinkRange] = []
    for seg in segments:
        needed = seg.status is not ByteStatus.GOOD
        if runs and runs[-1].needed == needed:
            runs[-1] = DownlinkRange(runs[-1].start, seg.end, needed)
        else:
            runs.append(DownlinkRange(seg.start, seg.end, needed))
    joined: list[DownlinkRange] = []
    for i, run in enumerate(runs):
        # Runs alternate, so an interior received run sits between two needed.
        fold = (
            not run.needed
            and 0 < i < len(runs) - 1
            and run.end - run.start < join_below_bytes
        )
        if fold or (joined and run.needed and joined[-1].needed):
            prev = joined[-1]
            joined[-1] = DownlinkRange(
                prev.start,
                run.end,
                needed=True,
                already_received=prev.already_received
                + (run.end - run.start if fold else 0),
            )
        else:
            joined.append(run)
    return joined


# `camera_capture_v2`'s lighting mode argument.
_LIGHTING_MODES = {"d": "daylight", "m": "medium", "n": "night", "s": "solar sail"}


def _mode(names: dict[int, str], value: object) -> str:
    return e_numbered(names, value) if isinstance(value, int) else str(value)


def _numbers(values: object, unit: str) -> str:
    items = cast("list[object]", values) if isinstance(values, list) else [values]
    return ", ".join(str(v) for v in items) + f" {unit}"


def _css_text(css: dict[str, Any]) -> str:
    return ", ".join(
        f"{face.replace('_', '-')} "
        + (
            "/".join(map(str, cast("list[object]", value)))
            if isinstance(value, list)
            else str(value)
        )
        for face, value in css.items()
    )


def _adcs_rows(adcs: dict[str, Any]) -> list[tuple[str, str]]:
    # v2 always has "ok"; v3 only has it (as false) when the ADCS didn't answer.
    if adcs.get("ok") is False:
        return [("ADCS", f"no response (error {adcs.get('err')})")]
    rows = [
        ("Control mode", _mode(ADCS_CONTROL_MODE_MAP, adcs.get("ctrl_mode"))),
        ("Estimation mode", _mode(ADCS_ESTIM_MODE_MAP, adcs.get("est_mode"))),
        (
            "Attitude (roll, pitch, yaw)",
            f"error {adcs['att_err']}"
            if "att_err" in adcs
            else _numbers(adcs.get("rpy_deg"), "deg"),
        ),
    ]
    # Only queried in a target-tracking control mode.
    if isinstance(target := adcs.get("target"), dict):
        target = cast("dict[str, Any]", target)
        rows.append(
            (
                "Target (lat, lon, alt)",
                f"error {target['err']}"
                if "err" in target
                else f"{target.get('lat_deg')}, {target.get('lon_deg')} deg, "
                f"{target.get('alt_m')} m",
            )
        )
    # v3 only: the raw Coarse Sun Sensors (0-255), by face.
    if "css_err" in adcs:
        rows.append(("Sun sensors (raw)", f"error {adcs['css_err']}"))
    elif isinstance(css := adcs.get("css"), dict):
        rows.append(("Sun sensors (raw)", _css_text(cast("dict[str, Any]", css))))
    return rows


def capture_metadata_sections(metadata_json: str) -> dict[str, list[tuple[str, str]]]:
    """A camera image's `file_metadata` as (label, value) rows by section,
    with its codes named. Fields this doesn't know are left to the raw JSON.
    """
    meta = cast("dict[str, Any]", orjson.loads(metadata_json))
    lighting = meta.get("lighting")
    epoch_ms = meta.get("epoch_ms")
    sync_src = meta.get("sync_src")
    since_sync = meta.get("sec_since_sync")
    adcs = meta.get("adcs")
    return {
        "Capture": [
            ("Blob", str(meta.get("blob"))),
            ("Lighting", f"{lighting} - {_LIGHTING_MODES.get(str(lighting), '?')}"),
            (
                "Captured (UTC)",
                f"{datetime.fromtimestamp(epoch_ms / 1000, UTC):%Y-%m-%d %H:%M:%S.%f}"[
                    :-3
                ]
                if isinstance(epoch_ms, int)
                else str(epoch_ms),
            ),
            (
                "Time sync",
                time_sync_sources_text(orjson.dumps([sync_src]).decode())
                + (
                    f", {since_sync:,} s before"
                    if isinstance(since_sync, int)
                    else ", never synced"
                ),
            ),
        ],
        "ADCS": _adcs_rows(cast("dict[str, Any]", adcs))
        if isinstance(adcs, dict)
        else [],
    }


def _is_partial(row: dict[str, Any]) -> bool:
    return not (row.get("is_complete") and row.get("sha256_verified") is not False)


def download_filename(row: dict[str, Any], suffix: str | None = None) -> str:
    """The name a reassembled file downloads as: its own name -- with
    `_partial` on the stem unless it's complete (and
    not contradicted by the satellite's SHA-256), as on the File
    Reassembler page. `suffix` replaces the extension (a converted image).
    """
    path = PurePosixPath(PurePosixPath(row["file_path"]).name)
    if suffix is not None:
        path = path.with_suffix(suffix)
    stem = path.stem + (PARTIAL_FILENAME_SUFFIX if _is_partial(row) else "")
    return f"{stem}{path.suffix}"


def status_text(row: dict[str, Any]) -> str:  # noqa: PLR0911
    """A file's downlink state in a word or two."""
    if not row.get("downlink_count"):
        return "Not downlinked"
    if row.get("sha256_verified") is True:
        return "Verified"
    if row.get("sha256_verified") is False:
        return "SHA-256 mismatch"
    if row.get("is_complete"):
        # Unverified: say whether there was a hash at all, not a mismatch.
        ranges = orjson.loads(row.get("expected_range_checksums") or "[]")
        if row.get("expected_sha256s") in (None, "[]") and not any(
            kind == "sha256" for _, _, kind, _ in ranges
        ):
            return "Complete, SHA-256 missing"
        return "Complete, partly verified"
    if row.get("conflict_bytes"):
        return "Conflicting"
    return "Partial"


def _query(file_key: str) -> str:
    return urlencode({"key": file_key})


def file_download_url(file_key: str) -> str:
    return f"{FILE_DOWNLOAD_PATH}?{_query(file_key)}"


def file_preview_url(file_key: str, *, enhance: bool = False) -> str:
    """See `enhance_night_image` for `enhance`."""
    return f"{FILE_PREVIEW_PATH}?{_query(file_key)}" + ("&enhance=1" if enhance else "")


# Decode what arrived of a partly downlinked (or cut short) JPEG, as a browser
# does, rather than raising.
ImageFile.LOAD_TRUNCATED_IMAGES = True


def enhance_night_image(image: bytes) -> bytes:
    """`image` with its contrast stretched hard, as a JPEG -- to see aurora
    and city lights in a night photo that's all but black.

    Only brightness is stretched (10th to 99.9th percentile, then a gentle
    gamma): stretching colour as much brings out the JPEG's blocky chroma
    noise, so colour is blurred and boosted less. Brightness is lightly
    blurred for the same reason.
    """
    with Image.open(io.BytesIO(image)) as opened:
        y, cb, cr = opened.convert("YCbCr").split()
    luma = np.asarray(y.filter(ImageFilter.GaussianBlur(1)), dtype=np.float32)
    lo, hi = np.percentile(luma, [10, 99.9])
    gain = 255 / max(hi - lo, 1)
    stretched = np.clip((luma - lo) * gain / 255, 0, 1) ** 0.8 * 255

    def chroma(channel: Image.Image) -> np.ndarray:
        c = np.asarray(channel.filter(ImageFilter.GaussianBlur(6)), dtype=np.float32)
        return np.clip((c - 128) * min(gain, 8) * 0.5 + 128, 0, 255)

    out = io.BytesIO()
    Image.merge(
        "YCbCr",
        [
            Image.fromarray(channel.astype(np.uint8))
            for channel in (stretched, chroma(cb), chroma(cr))
        ],
    ).convert("RGB").save(out, "JPEG", quality=90)
    return out.getvalue()


def _content_disposition(kind: str, filename: str) -> str:
    # RFC 5987's `filename*` keeps a non-ASCII name from breaking the header.
    return f"{kind}; filename*=UTF-8''{quote(filename, safe='')}"


def register_downlinked_file_routes(app: FastAPI, data_dir: Path) -> None:
    """Register `GET {FILE_DOWNLOAD_PATH}?key=...` (a reassembled file's
    bytes, as an attachment) and `GET {FILE_PREVIEW_PATH}?key=...` (its
    preview image, inline) on `app`.
    """

    def _load(key: str, columns: list[str]) -> dict[str, Any]:
        path = _files_path(data_dir)
        if not path.exists():
            raise HTTPException(status_code=404, detail="Run step_8 first.")
        rows = (
            pl.scan_parquet(path)
            .filter((pl.col("file_key") == key) & pl.col("data").is_not_null())
            .select("file_key", "file_path", "is_complete", "sha256_verified", *columns)
            .collect()
        )
        if rows.is_empty():
            raise HTTPException(status_code=404, detail=f"No downlinked file {key!r}.")
        return rows.row(0, named=True)

    def download(key: str) -> Response:
        row = _load(key, ["data"])
        return Response(
            row["data"],
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": _content_disposition(
                    "attachment", download_filename(row)
                )
            },
        )

    def preview(key: str, enhance: bool = False) -> Response:  # noqa: FBT001, FBT002 -- a query parameter
        row = _load(key, ["data", "preview_image", "preview_media_type"])
        media_type = row["preview_media_type"]
        if media_type is None:
            raise HTTPException(status_code=404, detail="Not an image.")
        converted = row["preview_image"] is not None
        image = row["preview_image"] if converted else row["data"]
        if enhance:
            try:
                image = enhance_night_image(image)
                media_type, converted = "image/jpeg", True
            except Exception as e:  # noqa: BLE001 -- too damaged to decode: as-is
                logger.debug(f"Can't enhance {key!r}: {type(e).__name__}: {e}")
        suffix = {"image/jpeg": ".jpg", "image/bmp": ".bmp"}.get(media_type)
        return Response(
            image,
            media_type=media_type,
            headers={
                "Content-Disposition": _content_disposition(
                    "inline",
                    download_filename(row, suffix if converted else None),
                ),
                # Regenerated (if at all) only by the next pipeline run.
                "Cache-Control": "private, max-age=300",
            },
        )

    # `add_api_route` rather than `@app.get(...)` -- see
    # `export_raw.register_raw_export_route`.
    app.add_api_route(FILE_DOWNLOAD_PATH, download, methods=["GET"])
    app.add_api_route(FILE_PREVIEW_PATH, preview, methods=["GET"])
