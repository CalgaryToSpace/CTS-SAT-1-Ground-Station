"""Wrapper around the `askew_demod_from_file` CLI tool.

`askew_demod_from_file` decodes AX100 ASM+Golay (CSP) beacon frames straight
out of a SatNOGS `.ogg` recording, emitting one JSON object per decoded frame
to stdout. Its `time_in_file_ms` is trustworthy, same as sso_rx_replay's.
"""

from __future__ import annotations

__all__ = ["parse_askew_line", "run_askew_demod_from_file"]

from typing import TYPE_CHECKING, Any

import orjson
from loguru import logger

from cts1_mo_tools.plural import plural

from . import _subprocess_registry

if TYPE_CHECKING:
    from pathlib import Path

DECODER_NAME = "askew_demod_from_file"


def parse_askew_line(line: str) -> dict[str, Any] | None:
    line = line.strip()
    if not line:
        return None
    try:
        obj: dict[str, Any] = orjson.loads(line)
    except orjson.JSONDecodeError:
        logger.warning(f"askew_demod_from_file: could not parse line: {line!r}")
        return None

    assert isinstance(obj, dict)

    return {
        "time_in_file_ms": obj["time_in_file_ms"],
        "data_hex": obj["data_hex"],
        "data_length_bytes": obj["data_length_bytes"],
        "rs_corrected_error_count": obj["rs_corrected_error_count"],
        "rs_correctable": obj["rs_correctable"],
        "rssi_db": obj["rssi_db"],
        "quality_tier": obj["tier"],
        # Skip including - We calculate it in here anyway - "crc_pass": obj["crc_pass"],
    }


def run_askew_demod_from_file(audio_path: Path) -> list[dict[str, Any]]:
    """Run `askew_demod_from_file --output-filter=believable` on an audio file.

    Args:
        audio_path: Path to a local .ogg/.wav recording.

    Returns:
        One dict per decoded frame.

    Raises:
        ToolExitError: If the tool exits non-zero, which it does on a
            bad/unreadable file (a readable one with no frames exits 0).
    """
    proc = _subprocess_registry.run_tracked(
        ["askew_demod_from_file", "--output-filter=believable", str(audio_path)],
        check=False,
        text=True,
    )
    if proc.returncode != 0:
        logger.warning(
            f"askew_demod_from_file exited {proc.returncode} on {audio_path}: "
            f"{proc.stderr}"
        )
        raise _subprocess_registry.ToolExitError(
            tool="askew_demod_from_file", returncode=proc.returncode
        )

    rows = [row for line in proc.stdout.splitlines() if (row := parse_askew_line(line))]
    logger.debug(
        f"askew_demod_from_file: {plural(len(rows), 'frame')} for {audio_path}"
    )
    return rows
