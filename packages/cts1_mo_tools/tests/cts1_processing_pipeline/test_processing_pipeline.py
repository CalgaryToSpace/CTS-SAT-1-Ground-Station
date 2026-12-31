import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
import requests
from cts1_mo_tools.cts1_processing_pipeline import landing_db
from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate import (
    _subprocess_registry,
    db,
    decode_satnogs_client_live_data,
)
from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate import (
    pipeline as step_1_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate.decode_askew_demod import (  # noqa: E501
    parse_askew_line,
)
from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate.decode_gr_satellites_kiss import (  # noqa: E501
    parse_kiss_file,
)
from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate.decode_satnogs_client_live_data import (  # noqa: E501
    parse_demod_filename_time,
)
from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate.decode_sso_rx_replay import (  # noqa: E501
    parse_forensics_line,
)

FEND, FESC, TFEND, TFESC = 0xC0, 0xDB, 0xDC, 0xDD


def _kiss_escape(payload: bytes) -> bytes:
    out = bytearray()
    for b in payload:
        if b == FEND:
            out += bytes([FESC, TFEND])
        elif b == FESC:
            out += bytes([FESC, TFESC])
        else:
            out.append(b)
    return bytes(out)


def _kiss_frame(control: int, payload: bytes) -> bytes:
    return bytes([FEND]) + _kiss_escape(bytes([control]) + payload) + bytes([FEND])


# ---------------------------------------------------------------------------
# sso_rx_replay --forensics-report line parsing
# ---------------------------------------------------------------------------


def test_parse_forensics_line_frame() -> None:
    line = (
        '{"filename":"sample.ogg","time_in_file_ms":45802.229,'
        '"rssi":-2.1,"rs":-2,"data_base64":"wiKKABCR"}'
    )
    row = parse_forensics_line(line)
    assert row == {
        "time_in_file_ms": 45802.229,
        "rssi_db": -2.1,
        "rs_corrected_error_count": None,
        "rs_correctable": False,
        "data_hex": "c2228a001091",
        "data_length_bytes": 6,
        "quality_tier": "believable",
    }


def test_parse_forensics_line_frame_rs_corrected_crc_fail() -> None:
    # RS corrected the codeword, but the CSP CRC-32C trailer doesn't verify:
    # the frame is plausible, not trustworthy, so it isn't "verified".
    line = (
        '{"filename":"sample.ogg","time_in_file_ms":45802.229,'
        '"rssi":-2.1,"rs":3,"data_base64":"wiKKABCR"}'
    )
    row = parse_forensics_line(line)
    assert row == {
        "time_in_file_ms": 45802.229,
        "rssi_db": -2.1,
        "rs_corrected_error_count": 3,
        "rs_correctable": True,
        "data_hex": "c2228a001091",
        "data_length_bytes": 6,
        "quality_tier": "rs_correctable_crc_fail",
    }


def test_parse_forensics_line_frame_rs_corrected_crc_pass() -> None:
    # Same frame, with a valid CRC-32C trailer over the payload.
    line = (
        '{"filename":"sample.ogg","time_in_file_ms":45802.229,'
        '"rssi":-2.1,"rs":3,"data_base64":"wiKKABCRsaVdtg=="}'
    )
    row = parse_forensics_line(line)
    assert row == {
        "time_in_file_ms": 45802.229,
        "rssi_db": -2.1,
        "rs_corrected_error_count": 3,
        "rs_correctable": True,
        "data_hex": "c2228a001091b1a55db6",
        "data_length_bytes": 10,
        "quality_tier": "verified",
    }


def test_parse_forensics_line_frame_rs_uncorrectable_crc_pass() -> None:
    # A passing CRC over a known-damaged codeword doesn't promote the frame:
    # RS-uncorrectable stays "believable".
    line = (
        '{"filename":"sample.ogg","time_in_file_ms":45802.229,'
        '"rssi":-2.1,"rs":-2,"data_base64":"wiKKABCRsaVdtg=="}'
    )
    row = parse_forensics_line(line)
    assert row is not None
    assert row["quality_tier"] == "believable"


def test_parse_forensics_line_no_decode() -> None:
    # SSO quirk: reports just the filename when the file decoded cleanly but
    # had no frames. Nothing to land in raw_packets, so it's skipped.
    assert parse_forensics_line('{"filename":"sample.ogg"}') is None


def test_parse_forensics_line_error() -> None:
    # An {"filename", "error"} line means the file couldn't be read/decoded
    # at all -- a normal per-file outcome (corrupt/truncated download,
    # unsupported encoding, ...), not a frame to land in raw_packets.
    assert (
        parse_forensics_line(
            '{"filename":"bad.ogg","error":"could not decode audio file via libsndfile"}'  # noqa: E501
        )
        is None
    )


def test_parse_forensics_line_blank_and_malformed() -> None:
    assert parse_forensics_line("") is None
    assert parse_forensics_line("   ") is None
    assert parse_forensics_line("not json") is None


# ---------------------------------------------------------------------------
# askew_demod_from_file JSONL parsing
# ---------------------------------------------------------------------------


def test_parse_askew_line_frame() -> None:
    line = (
        '{"data_length_bytes":138,"time_in_file_ms":279888.092,'
        '"rs_corrected_error_count":0,"rs_correctable":true,"crc_pass":true,'
        '"rssi_db":-3.4,"data_hex":"c2a28a00","tier":"verified"}'
    )
    row = parse_askew_line(line)
    assert row == {
        "time_in_file_ms": 279888.092,
        "data_hex": "c2a28a00",
        "data_length_bytes": 138,
        "rs_corrected_error_count": 0,
        "rs_correctable": True,
        "rssi_db": -3.4,
        "quality_tier": "verified",
    }


def test_parse_askew_line_blank_and_malformed() -> None:
    assert parse_askew_line("") is None
    assert parse_askew_line("   ") is None
    assert parse_askew_line("not json") is None


# ---------------------------------------------------------------------------
# gr_satellites --kiss_out binary parsing
# ---------------------------------------------------------------------------


def test_parse_kiss_file_timestamp_then_data() -> None:
    launch_ms = 1_700_000_000_000
    ts_ms = launch_ms + 12_345
    data = _kiss_frame(0x09, ts_ms.to_bytes(8, "big")) + _kiss_frame(
        0x00, b"\xaa\xbb\xcc"
    )

    rows = parse_kiss_file(data, launch_time_ms=launch_ms)

    assert rows == [
        {
            "data_length_bytes": 3,
            "data_hex": "aabbcc",
            "time_in_file_ms": 12_345,
            "quality_tier": "verified",
        }
    ]


def test_parse_kiss_file_unescapes_control_bytes() -> None:
    # Payload deliberately contains FEND (0xc0) and FESC (0xdb), which must
    # come back through KISS-escaped and be correctly restored.
    launch_ms = 1_700_000_000_000
    payload = bytes([0xC0, 0xDB, 0x01])
    data = _kiss_frame(0x00, payload)

    rows = parse_kiss_file(data, launch_time_ms=launch_ms)

    assert len(rows) == 1
    assert rows[0]["data_hex"] == payload.hex()
    assert rows[0]["time_in_file_ms"] is None  # no timestamp frame preceded it


def test_parse_kiss_file_multiple_pdus_each_use_own_timestamp() -> None:
    launch_ms = 1_700_000_000_000
    data = (
        _kiss_frame(0x09, (launch_ms + 100).to_bytes(8, "big"))
        + _kiss_frame(0x00, b"\x01")
        + _kiss_frame(0x09, (launch_ms + 200).to_bytes(8, "big"))
        + _kiss_frame(0x00, b"\x02")
    )

    rows = parse_kiss_file(data, launch_time_ms=launch_ms)

    assert [r["time_in_file_ms"] for r in rows] == [100, 200]
    assert [r["data_hex"] for r in rows] == ["01", "02"]


def test_parse_kiss_file_empty() -> None:
    assert parse_kiss_file(b"", launch_time_ms=0) == []


# ---------------------------------------------------------------------------
# satnogs_client_live_data filename timestamp parsing
# ---------------------------------------------------------------------------

_DEMOD_URL_BASE = (
    "https://s3.eu-central-1.wasabisys.com/satnogs-network/data_obs/"
    "2026/8/12/19/14759295/data_14759295_2026-08-12T19-36-50"
)


def test_parse_demod_filename_time_no_suffix() -> None:
    dt = parse_demod_filename_time(_DEMOD_URL_BASE)
    assert dt is not None
    assert dt.isoformat() == "2026-08-12T19:36:50+00:00"


def test_parse_demod_filename_time_with_seq_suffix() -> None:
    dt = parse_demod_filename_time(_DEMOD_URL_BASE + "_1")
    assert dt is not None
    assert dt.isoformat() == "2026-08-12T19:36:50.100000+00:00"


def test_parse_demod_filename_time_with_g_suffix() -> None:
    dt = parse_demod_filename_time(_DEMOD_URL_BASE + "_g1")
    assert dt is not None
    assert dt.isoformat() == "2026-08-12T19:36:50.150000+00:00"


def test_parse_demod_filename_time_unrecognized_filename() -> None:
    assert parse_demod_filename_time("https://example.com/not-a-demod-file") is None


def test_run_satnogs_client_live_data_discards_pngs_and_untimestamped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mislabelled waterfall PNGs and unparseable filenames never get downloaded."""
    requested: list[str] = []

    def fake_download_one(url: str) -> bytes:
        requested.append(url)
        return b"\x01\x02"

    monkeypatch.setattr(
        decode_satnogs_client_live_data, "_download_one", fake_download_one
    )

    rows, error = decode_satnogs_client_live_data.run_satnogs_client_live_data(
        [
            {"payload_demod": _DEMOD_URL_BASE},
            {"payload_demod": _DEMOD_URL_BASE + ".png"},
            {"payload_demod": "https://example.com/not-a-demod-file"},
        ],
        observation_id=14759295,
        max_workers=2,
    )

    assert requested == [_DEMOD_URL_BASE]
    assert error is None
    assert len(rows) == 1
    assert rows[0]["satnogs_demod_url"] == _DEMOD_URL_BASE
    assert rows[0]["received_at"].isoformat() == "2026-08-12T19:36:50+00:00"
    assert rows[0]["data_hex"] == "0102"


def _run_one_demod_packet(
    monkeypatch: pytest.MonkeyPatch, data: bytes
) -> dict[str, object]:
    def fake_download_one(_url: str) -> bytes:
        return data

    monkeypatch.setattr(
        decode_satnogs_client_live_data, "_download_one", fake_download_one
    )
    rows, error = decode_satnogs_client_live_data.run_satnogs_client_live_data(
        [{"payload_demod": _DEMOD_URL_BASE}],
        observation_id=14759295,
        max_workers=1,
    )
    assert error is None
    assert len(rows) == 1
    return rows[0]


def test_run_satnogs_client_live_data_reports_failed_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 503 on one packet drops just that packet and is summarised."""

    def fake_download_one(url: str) -> bytes:
        if url.endswith("_1"):
            msg = "503 Server Error: Service Unavailable"
            raise requests.HTTPError(msg)
        return b"\x01"

    monkeypatch.setattr(
        decode_satnogs_client_live_data, "_download_one", fake_download_one
    )
    rows, error = decode_satnogs_client_live_data.run_satnogs_client_live_data(
        [{"payload_demod": _DEMOD_URL_BASE}, {"payload_demod": _DEMOD_URL_BASE + "_1"}],
        observation_id=14759295,
        max_workers=1,
    )

    assert [row["satnogs_demod_url"] for row in rows] == [_DEMOD_URL_BASE]
    assert error == (
        "1/2 packet download(s) failed, first: HTTPError: "
        "503 Server Error: Service Unavailable"
    )


def test_run_satnogs_client_live_data_tier_good_when_crc_verifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packet = bytes.fromhex("c2228a001091b1a55db6")  # payload + valid CRC-32C
    assert _run_one_demod_packet(monkeypatch, packet)["quality_tier"] == "verified"


def test_run_satnogs_client_live_data_tier_assumes_crc_absent_otherwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The same packet as reported by a station that strips the CRC trailer.
    # Nothing distinguishes that from a wrong trailer, and measurement says
    # stripped is overwhelmingly the real case, so it isn't tiered as a fail.
    packet = bytes.fromhex("c2228a001091")
    assert (
        _run_one_demod_packet(monkeypatch, packet)["quality_tier"]
        == "crc_absent_assumed_good"
    )


def test_format_counts_orders_quality_tiers_best_first() -> None:
    df = pl.DataFrame(
        {"quality_tier": ["believable", "verified", "verified", "sketchy", None]}
    )
    assert (
        db.format_counts(df, "quality_tier", order=db.QUALITY_TIER_ORDER)
        == "verified=2, believable=1, <none>=1, sketchy=1"
    )


def test_format_counts_returns_none_for_missing_column() -> None:
    df = pl.DataFrame({"decoder": ["askew_demod_from_file"]})
    assert db.format_counts(df, "quality_tier") is None


# ---------------------------------------------------------------------------
# decoder_runs.error
# ---------------------------------------------------------------------------


def _decoder_run_errors(con: duckdb.DuckDBPyConnection) -> dict[str, str | None]:
    rows = con.execute(
        "SELECT decoder, error FROM decoder_runs ORDER BY decoder"
    ).fetchall()
    return {str(decoder): error for decoder, error in rows}


def test_record_decoder_runs_stores_shortened_errors(tmp_path: Path) -> None:
    long_error = "audio download: HTTPError: 503 Server Error:\n" + "x" * 200
    with landing_db.connect(tmp_path / "test.duckdb") as con:
        db.record_decoder_runs(
            con,
            1,
            {"askew_demod_from_file": "v1", "sso_rx_replay": "v2"},
            runtime_ms=5,
            errors={"askew_demod_from_file": long_error},
        )
        errors = _decoder_run_errors(con)

    assert errors["sso_rx_replay"] is None
    stored = errors["askew_demod_from_file"]
    assert stored is not None
    assert len(stored) == db.ERROR_MAX_LENGTH
    assert stored.startswith("audio download: HTTPError: 503 Server Error: xxx")
    assert stored.endswith("...")


def test_record_decoder_runs_rerun_clears_error(tmp_path: Path) -> None:
    with landing_db.connect(tmp_path / "test.duckdb") as con:
        db.record_decoder_runs(
            con,
            1,
            {"sso_rx_replay": "v1"},
            runtime_ms=5,
            errors={"sso_rx_replay": "boom"},
        )
        db.record_decoder_runs(con, 1, {"sso_rx_replay": "v1"}, runtime_ms=5)
        assert _decoder_run_errors(con) == {"sso_rx_replay": None}


def test_already_decoded_pairs_retries_failed_audio_downloads(tmp_path: Path) -> None:
    with landing_db.connect(tmp_path / "test.duckdb") as con:
        for obs_id, error in [
            (1, None),
            (2, "audio download: HTTPError: 503 Server Error: Backend unavailable"),
            (3, "audio download: ConnectionError: HTTPSConnectionPool(...)"),
            (4, "audio download: HTTPError: 404 Client Error: Not Found for url"),
            (5, "decode: CalledProcessError: boom"),
        ]:
            db.record_decoder_runs(
                con,
                obs_id,
                {"askew_demod_from_file": "v1"},
                runtime_ms=5,
                errors={"askew_demod_from_file": error} if error else None,
            )
        # 2 and 3 are left out, to be retried; a 404 or a decode error isn't.
        assert db.already_decoded_pairs(con) == {
            (1, "askew_demod_from_file"),
            (4, "askew_demod_from_file"),
            (5, "askew_demod_from_file"),
        }


def test_record_decoder_runs_adds_error_column_to_old_table(tmp_path: Path) -> None:
    with landing_db.connect(tmp_path / "test.duckdb") as con:
        con.execute(
            "CREATE TABLE decoder_runs (observation_id BIGINT NOT NULL, "
            "decoder VARCHAR NOT NULL, run_at TIMESTAMPTZ NOT NULL, "
            "version VARCHAR NOT NULL, runtime_ms INTEGER NOT NULL, "
            "PRIMARY KEY (observation_id, decoder))"
        )
        db.record_decoder_runs(
            con,
            1,
            {"sso_rx_replay": "v1"},
            runtime_ms=5,
            errors={"sso_rx_replay": "boom"},
        )
        assert _decoder_run_errors(con) == {"sso_rx_replay": "boom"}


def test_record_decoder_runs_stores_each_decoders_runtime(tmp_path: Path) -> None:
    with landing_db.connect(tmp_path / "test.duckdb") as con:
        # A table from before the column was added.
        con.execute(
            "CREATE TABLE decoder_runs (observation_id BIGINT NOT NULL, "
            "decoder VARCHAR NOT NULL, run_at TIMESTAMPTZ NOT NULL, "
            "version VARCHAR NOT NULL, runtime_ms INTEGER NOT NULL, "
            "error VARCHAR, PRIMARY KEY (observation_id, decoder))"
        )
        versions = {"askew_demod_from_file": "v1", "sso_rx_replay": "v2"}

        def record(runtimes_ms: dict[str, int]) -> list[tuple[object, ...]]:
            db.record_decoder_runs(
                con, 1, versions, runtime_ms=50, decoder_runtimes_ms=runtimes_ms
            )
            return con.execute(
                "SELECT decoder, runtime_ms, decoder_runtime_ms "
                "FROM decoder_runs ORDER BY decoder"
            ).fetchall()

        assert record({"askew_demod_from_file": 20}) == [
            ("askew_demod_from_file", 50, 20),
            ("sso_rx_replay", 50, None),
        ]
        # A rerun replaces them.
        assert record({"sso_rx_replay": 30}) == [
            ("askew_demod_from_file", 50, None),
            ("sso_rx_replay", 50, 30),
        ]


def test_process_fast_times_each_decoder_by_itself(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    now = 0.0

    def fake(name: str, seconds: float, result: object) -> None:
        def run(*_args: object, **_kwargs: object) -> object:
            nonlocal now
            now += seconds
            return result

        monkeypatch.setattr(step_1_pipeline, name, run)

    monkeypatch.setattr(time, "monotonic", lambda: now)
    fake("download_audio", 100, tmp_path / "a.ogg")
    fake("run_askew_demod_from_file", 1, [])
    fake("run_sso_rx_replay", 2, [])
    fake("convert_ogg_to_wav", 3, tmp_path / "a.wav")
    fake("run_gr_satellites_kiss", 4, [])
    no_rows: list[dict[str, Any]] = []
    fake("run_satnogs_client_live_data", 5, (no_rows, None))
    obs: dict[str, Any] = {
        "id": 1,
        "payload": "https://example.com/a.ogg",
        "demoddata": [{}],
    }

    _, errors, runtimes_ms, total_ms = step_1_pipeline._process_fast_timed(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        obs, tmp_path, frozenset(step_1_pipeline.DECODERS)
    )

    assert errors == {}
    assert runtimes_ms == {
        "askew_demod_from_file": 1000,
        "sso_rx_replay": 2000,
        "gr_satellites_kiss": 7000,  # With the WAV conversion only it needs.
        "satnogs_client_live_data": 5000,
    }
    assert total_ms == 115_000


def test_process_audio_download_failure_errors_every_audio_decoder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_download_audio(_url: str, _dest_dir: Path) -> Path:
        msg = "503 Server Error: Service Unavailable"
        raise requests.HTTPError(msg)

    monkeypatch.setattr(step_1_pipeline, "download_audio", fake_download_audio)
    obs = {
        "id": 1,
        "payload": "https://example.com/a.ogg",
        "start": datetime(2026, 9, 1, tzinfo=UTC),
        "end": datetime(2026, 9, 1, tzinfo=UTC),
    }
    tools = frozenset(
        {"askew_demod_from_file", "gr_satellites_kiss", "satnogs_client_live_data"}
    )

    rows, errors, runtimes_ms = step_1_pipeline._process_audio(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        obs, tmp_path, tools
    )

    assert rows == []
    assert runtimes_ms == {}
    expected = "audio download: HTTPError: 503 Server Error: Service Unavailable"
    assert errors == {"askew_demod_from_file": expected, "gr_satellites_kiss": expected}


def test_process_audio_records_tool_exit_codes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Each tool exiting non-zero (e.g. on an empty WAV) is recorded per decoder."""

    def fake_download_audio(_url: str, dest_dir: Path) -> Path:
        ogg_path = dest_dir / "a.ogg"
        ogg_path.write_bytes(b"")
        return ogg_path

    def fake_run_tracked(
        cmd: Sequence[str], *, check: bool = False, text: bool = False
    ) -> subprocess.CompletedProcess[str]:
        del check, text
        return subprocess.CompletedProcess(
            cmd, 1, "", "RuntimeError: WAV file does not contain any samples."
        )

    monkeypatch.setattr(step_1_pipeline, "download_audio", fake_download_audio)

    def fake_convert_ogg_to_wav(ogg_path: Path) -> Path:
        return ogg_path

    monkeypatch.setattr(step_1_pipeline, "convert_ogg_to_wav", fake_convert_ogg_to_wav)
    monkeypatch.setattr(_subprocess_registry, "run_tracked", fake_run_tracked)
    obs = {
        "id": 1,
        "payload": "https://example.com/a.ogg",
        "start": datetime(2026, 9, 1, tzinfo=UTC),
        "end": datetime(2026, 9, 1, tzinfo=UTC),
    }

    rows, errors, runtimes_ms = step_1_pipeline._process_audio(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        obs, tmp_path, frozenset(step_1_pipeline.DECODERS)
    )

    assert rows == []
    assert runtimes_ms == {}
    assert errors == {
        "askew_demod_from_file": "askew_demod_from_file exited with code 1",
        "sso_rx_replay": "sso_rx_replay exited with code 1",
        "gr_satellites_kiss": "gr_satellites exited with code 1",
    }
