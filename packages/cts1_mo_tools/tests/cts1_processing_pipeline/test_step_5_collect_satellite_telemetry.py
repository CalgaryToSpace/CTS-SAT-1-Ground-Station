from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets.schema import (
    DECODED_SCHEMA,
)
from cts1_mo_tools.cts1_processing_pipeline.step_5_collect_satellite_telemetry.pipeline import (  # noqa: E501
    compute_satellite_telemetry,
)

T0 = datetime(2026, 12, 1, tzinfo=UTC)
T0_MS = int(T0.timestamp() * 1000)
_PACKET_SCHEMA = {
    "packet_id": pl.String,
    "csp_crc_valid": pl.Boolean,
    "received_at": pl.Datetime("us", "UTC"),
    "transmitted_at_sat_clock": pl.Datetime("us", "UTC"),
    **DECODED_SCHEMA,
}
_RESPONSE_SCHEMA = {
    "first_received_at": pl.Datetime("us", "UTC"),
    "last_received_at": pl.Datetime("us", "UTC"),
    "part_count": pl.Int64,
    "is_complete": pl.Boolean,
    "packet_ids": pl.String,
    "tcmd_response_text": pl.String,
}


def _packet(packet_id: str, minutes: float, **fields: Any) -> dict[str, Any]:
    return {
        "packet_id": packet_id,
        "csp_crc_valid": True,
        "received_at": T0 + timedelta(minutes=minutes),
        **fields,
    }


def _gnss(
    packet_id: str, minutes: float, *, seq: int, ring: int, log: str, **fields: Any
) -> dict[str, Any]:
    header = "c2a28a0030" + seq.to_bytes(2, "little").hex()
    return _packet(
        packet_id,
        minutes,
        packet_type="GNSS_BESTXYZB_SAMPLE",
        # The trailing CRC covers the counter, so differs too.
        data_hex=f"{header}{ring.to_bytes(2, 'little').hex()}{log}{seq:08x}",
        **fields,
    )


def _compute(
    packets: list[dict[str, Any]], responses: list[dict[str, Any]] | None = None
) -> pl.DataFrame:
    return compute_satellite_telemetry(
        pl.LazyFrame(packets, schema=_PACKET_SCHEMA),
        pl.LazyFrame(responses or [], schema=_RESPONSE_SCHEMA),
    )


def test_replayed_beacon_is_one_row_from_its_live_copy() -> None:
    beacon = {
        "packet_type": "BEACON_EXTENDED_V5PLUS",
        "unix_epoch_time_ms": T0_MS,
        "bulk_downlink_file_path_sha256_prefix": "abc123",
    }
    result = _compute(
        [
            _packet("stored", 1, is_stored_beacon=True, **beacon),
            _packet("live", 2, is_stored_beacon=False, **beacon),
            _packet("corrupt", 3, **beacon) | {"csp_crc_valid": False},
        ]
    )
    row = result.row(0, named=True)
    assert result.height == 1
    assert (row["source"], row["packet_id"]) == ("beacon", "live")
    assert row["sampled_at"] == T0
    assert row["bulk_downlink_file_path_sha256_prefix"] == "abc123"
    assert row["receive_count"] == 2
    assert row["first_received_at"] == T0 + timedelta(minutes=1)
    assert row["last_received_at"] == T0 + timedelta(minutes=2)


def test_earliest_received_copy_is_kept_among_equals() -> None:
    beacon = {"packet_type": "BEACON_BASIC", "unix_epoch_time_ms": T0_MS}
    result = _compute([_packet("later", 5, **beacon), _packet("earlier", 1, **beacon)])
    assert result["packet_id"].to_list() == ["earlier"]


def test_beacon_with_an_unset_clock_has_no_time() -> None:
    result = _compute(
        [_packet("a", 0, packet_type="BEACON_BASIC", unix_epoch_time_ms=0)]
    )
    assert result["sampled_at"].to_list() == [None]


def test_gnss_sample_is_one_row_whatever_its_downlink_and_ring_position() -> None:
    time = "2026-12-01T00:00:05.500+00:00"
    result = _compute(
        [
            _gnss("a", 1, seq=1, ring=2, log="aa44", gnss_solution_utc_time=time),
            _gnss("b", 2, seq=7, ring=3, log="aa44", gnss_solution_utc_time=time),
            _gnss("no-time", 3, seq=8, ring=4, log="aa55"),
        ]
    )
    # The sample with no known time is kept, last.
    assert result["packet_id"].to_list() == ["a", "no-time"]
    assert result["receive_count"].to_list() == [2, 1]
    assert result["sampled_at"].to_list() == [T0 + timedelta(seconds=5.5), None]


def test_filesystem_stats() -> None:
    text = '{"fs_used_size_bytes":2228224,"fs_total_size_bytes":134217728,"used_percent":1.66}'  # noqa: E501
    response = {
        "first_received_at": T0,
        "last_received_at": T0,
        "part_count": 2,
        "is_complete": True,
        "packet_ids": '["p1","p2"]',
        "tcmd_response_text": text,
    }
    sent_at = T0 - timedelta(seconds=3)
    result = _compute(
        [
            _packet(
                "p1", 0, packet_type="TCMD_RESPONSE", transmitted_at_sat_clock=sent_at
            )
        ],
        [
            response,
            # Its packet has no satellite-clock time: falls back to received.
            response | {"packet_ids": '["p3","p4"]'},
            response | {"is_complete": False},
            response | {"tcmd_response_text": "{}"},
        ],
    )
    assert result["source"].to_list() == ["filesystem_stats"] * 2
    assert result["sampled_at"].to_list() == [T0, sent_at]
    assert result["fs_used_percent"].to_list() == [1.66, 1.66]
    assert result["fs_used_size_bytes"].to_list() == [2228224, 2228224]
    assert result["receive_count"].to_list() == [1, 1]


def test_no_packets_keeps_the_columns() -> None:
    result = _compute([])
    assert result.is_empty()
    assert {"sampled_at", "gnss_latitude_deg", "fs_used_percent"} <= set(result.columns)
