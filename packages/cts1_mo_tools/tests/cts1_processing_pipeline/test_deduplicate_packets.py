import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from cts1_mo_tools.cts1_decode_satnogs_packets import crc32c, verify_csp_packet_crc32c
from cts1_mo_tools.cts1_processing_pipeline import partitions
from cts1_mo_tools.cts1_processing_pipeline.step_2_deduplicate_packets import (
    pipeline as step_2_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_2_deduplicate_packets.pipeline import (
    compute_distinct_packets,
)
from polars.testing import assert_frame_equal

_DEFAULT_PACKET = {
    "observation_id": 1,
    "decoder": "sso_rx_replay",
    "data_hex": "c2a28a00aa",
    "data_length_bytes": 1,
    "csp_crc_valid": True,
    "rssi_db": -1.0,
    "rs_corrected_error_count": 0,
    "rs_correctable": True,
    "time_in_file_ms": 1000.0,
}


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


def _packet(*, received_at: str, **overrides: Any) -> dict[str, Any]:
    return {**_DEFAULT_PACKET, "received_at": _dt(received_at), **overrides}


def _packets_df(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None)


def _observations_df(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None)


# A default observation window wide enough to cover the default packet times
# used across most tests below.
_OBS_1 = {
    "id": 1,
    "start": _dt("2026-08-12T19:30:00"),
    "end": _dt("2026-08-12T19:40:00"),
}


def test_sso_rs_uncorrectable_is_dropped() -> None:
    observations = _observations_df([_OBS_1])
    packets = _packets_df(
        [
            _packet(
                received_at="2026-08-12T19:35:00",
                rs_corrected_error_count=-1,
                rs_correctable=False,
            )
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert result.is_empty()


def test_sso_rs_corrected_is_kept() -> None:
    observations = _observations_df([_OBS_1])
    packets = _packets_df(
        [_packet(received_at="2026-08-12T19:35:00", rs_corrected_error_count=0)]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    assert result["rs_corrected_error_count"][0] == 0


def test_sso_dedupes_within_one_minute_across_observations() -> None:
    """Two ground stations catching the same overpass, both sso_rx_replay,
    within BASELINE_DEDUPE_TOLERANCE of each other, merge into one row --
    received_at is their median, not either one's own reading (see
    `_aggregate_clusters` for why: propagation delay is milliseconds, so the
    "first" copy mostly just reflects clock skew direction).
    """
    observations = _observations_df(
        [
            _OBS_1,
            {
                "id": 2,
                "start": _dt("2026-08-12T19:30:30"),
                "end": _dt("2026-08-12T19:40:30"),
            },
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=1,
                received_at="2026-08-12T19:35:00",
                data_hex="c2a28a00aa",
            ),
            _packet(
                observation_id=2,
                received_at="2026-08-12T19:35:20",
                data_hex="c2a28a00aa",
            ),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["received_at"] == _dt("2026-08-12T19:35:10")  # median of :00/:20
    assert row["received_at_source"] == "sso_rx_replay"
    assert row["packet_count"] == 2
    assert json.loads(row["observation_ids"]) == [1, 2]
    assert json.loads(row["decoders"]) == ["sso_rx_replay"]


def test_askew_outranks_sso_as_baseline_within_same_cluster() -> None:
    """When both askew_demod_from_file and sso_rx_replay decode the same
    content within BASELINE_DEDUPE_TOLERANCE, askew's own received_at/decoder
    wins as the cluster's authoritative source, even though it arrives later.
    """
    observations = _observations_df([_OBS_1])
    packets = _packets_df(
        [
            _packet(
                observation_id=1,
                received_at="2026-08-12T19:35:10",  # later than askew's
                data_hex="c2a28a00aa",
            ),
            _packet(
                observation_id=1,
                decoder="askew_demod_from_file",
                received_at="2026-08-12T19:35:00",  # earlier -- still wins
                data_hex="c2a28a00aa",
            ),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["received_at"] == _dt("2026-08-12T19:35:00")
    assert row["received_at_source"] == "askew_demod_from_file"
    assert row["packet_count"] == 2
    assert json.loads(row["decoders"]) == ["askew_demod_from_file", "sso_rx_replay"]


def test_received_at_median_is_within_askew_only_not_mixed_with_sso() -> None:
    """When both askew_demod_from_file and sso_rx_replay decode the same
    content, with several ground stations for each, received_at is the
    median of *only* the askew readings -- sso's own (lower-trust) readings
    don't pull the median even though they're in the same cluster.
    """
    observations = _observations_df([_OBS_1])
    packets = _packets_df(
        [
            _packet(
                decoder="sso_rx_replay",
                received_at="2026-08-12T19:34:50",
                data_hex="c2a28a00aa",
            ),
            _packet(
                decoder="sso_rx_replay",
                received_at="2026-08-12T19:36:00",
                data_hex="c2a28a00aa",
            ),
            _packet(
                decoder="askew_demod_from_file",
                received_at="2026-08-12T19:35:00",
                data_hex="c2a28a00aa",
            ),
            _packet(
                decoder="askew_demod_from_file",
                received_at="2026-08-12T19:35:02",
                data_hex="c2a28a00aa",
            ),
            _packet(
                decoder="askew_demod_from_file",
                received_at="2026-08-12T19:35:10",
                data_hex="c2a28a00aa",
            ),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["received_at"] == _dt("2026-08-12T19:35:02")  # median of askew only
    assert row["received_at_source"] == "askew_demod_from_file"
    assert row["packet_count"] == 5


def test_rssi_db_prefers_max_among_askew_decodes() -> None:
    """When several askew_demod_from_file decodes of the same content land
    in one cluster (e.g. multiple ground stations), rssi_db is the max of
    those -- not the earliest, and not a weaker sso_rx_replay reading.
    """
    observations = _observations_df(
        [
            _OBS_1,
            {
                "id": 2,
                "start": _dt("2026-08-12T19:30:30"),
                "end": _dt("2026-08-12T19:40:30"),
            },
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=1,
                decoder="sso_rx_replay",
                received_at="2026-08-12T19:35:00",
                data_hex="c2a28a00aa",
                rssi_db=-1.0,  # strongest overall, but not askew -- ignored
            ),
            _packet(
                observation_id=1,
                decoder="askew_demod_from_file",
                received_at="2026-08-12T19:35:01",  # earlier askew reading
                data_hex="c2a28a00aa",
                rssi_db=-8.0,
            ),
            _packet(
                observation_id=2,
                decoder="askew_demod_from_file",
                received_at="2026-08-12T19:35:20",  # later, but stronger
                data_hex="c2a28a00aa",
                rssi_db=-4.0,
            ),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["rssi_db"] == -4.0


def test_sso_does_not_dedupe_beyond_one_minute() -> None:
    """Two identical-content sso_rx_replay decodes 45 minutes apart are two
    distinct receptions, not a single duplicate detection.
    """
    observations = _observations_df(
        [
            _OBS_1,
            {
                "id": 3,
                "start": _dt("2026-08-12T20:15:00"),
                "end": _dt("2026-08-12T20:25:00"),
            },
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=1,
                received_at="2026-08-12T19:35:00",
                data_hex="c2a28a00aa",
            ),
            _packet(
                observation_id=3,
                received_at="2026-08-12T20:20:00",
                data_hex="c2a28a00aa",
            ),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 2
    assert set(result["received_at"].to_list()) == {
        _dt("2026-08-12T19:35:00"),
        _dt("2026-08-12T20:20:00"),
    }
    assert (result["packet_count"] == 1).all()


def test_other_decoder_matches_baseline_via_observation_window_overlap() -> None:
    """A low-trust decoder's packet, way outside the 15-minute tolerance but
    from an observation whose window overlaps the baseline's, still merges.
    """
    observations = _observations_df(
        [
            _OBS_1,
            {
                "id": 4,
                "start": _dt("2026-08-12T19:31:00"),
                "end": _dt("2026-08-12T19:41:00"),
            },
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=1,
                received_at="2026-08-12T19:37:00",
                data_hex="c2a28a00cc",
            ),
            _packet(
                observation_id=4,
                decoder="gr_satellites_pdu",
                received_at="2026-08-12T23:59:00",  # way outside 15 min
                data_hex="c2a28a00cc",
                csp_crc_valid=None,
                rssi_db=None,
                rs_corrected_error_count=None,
                rs_correctable=True,
                time_in_file_ms=None,
            ),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["packet_count"] == 2
    assert json.loads(row["decoders"]) == ["gr_satellites_pdu", "sso_rx_replay"]
    assert row["received_at"] == _dt("2026-08-12T19:37:00")  # baseline's own time


def test_other_decoder_matches_baseline_via_fifteen_minute_tolerance() -> None:
    """A low-trust decoder's packet from a non-overlapping observation still
    merges if it's within OTHER_DECODER_TOLERANCE of the baseline.
    """
    observations = _observations_df(
        [
            _OBS_1,
            {
                "id": 5,
                "start": _dt("2026-08-12T05:00:00"),
                "end": _dt("2026-08-12T05:10:00"),
            },
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=1,
                received_at="2026-08-12T19:35:00",
                data_hex="c2a28a00dd",
            ),
            _packet(
                observation_id=5,
                decoder="gr_satellites_kiss",
                received_at="2026-08-12T19:40:00",  # 5 min after baseline
                data_hex="c2a28a00dd",
                csp_crc_valid=None,
                rssi_db=None,
                rs_corrected_error_count=None,
                rs_correctable=True,
            ),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["packet_count"] == 2
    assert json.loads(row["decoders"]) == ["gr_satellites_kiss", "sso_rx_replay"]


def test_other_decoder_not_matched_becomes_its_own_leftover_row() -> None:
    """Content with no sso_rx_replay baseline anywhere is still kept, but as
    its own row with an 'estimated' (low-trust) received_at.
    """
    observations = _observations_df(
        [
            {
                "id": 6,
                "start": _dt("2026-08-12T23:50:00"),
                "end": _dt("2026-08-13T00:00:00"),
            }
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=6,
                decoder="satnogs_client_live_data",
                received_at="2026-08-12T23:59:00",
                data_hex="c2a28a00ee",
                csp_crc_valid=True,  # already has a valid CRC -- no completion needed
                rssi_db=None,
                rs_corrected_error_count=None,
                rs_correctable=True,
                time_in_file_ms=None,
            )
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["received_at_source"] == "estimated"
    assert row["received_at"] == _dt("2026-08-12T23:59:00")
    assert json.loads(row["decoders"]) == ["satnogs_client_live_data"]
    assert row["rssi_db"] is None
    assert row["rs_corrected_error_count"] is None


def test_leftover_content_clusters_by_fifteen_minute_gaps() -> None:
    """Two low-trust-only decodes of the same content close together cluster
    into one row; a third, far away, stays separate.
    """
    observations = _observations_df(
        [
            {
                "id": 7,
                "start": _dt("2026-08-12T10:00:00"),
                "end": _dt("2026-08-12T10:10:00"),
            },
            {
                "id": 8,
                "start": _dt("2026-08-12T10:05:00"),
                "end": _dt("2026-08-12T10:15:00"),
            },
            {
                "id": 9,
                "start": _dt("2026-08-13T10:00:00"),
                "end": _dt("2026-08-13T10:10:00"),
            },
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=7,
                decoder="satnogs_client_live_data",
                received_at="2026-08-12T10:05:00",
                data_hex="c2a28a00ff",
                csp_crc_valid=True,
                rssi_db=None,
                rs_corrected_error_count=None,
                rs_correctable=True,
                time_in_file_ms=None,
            ),
            _packet(
                observation_id=8,
                decoder="satnogs_client_live_data",
                received_at="2026-08-12T10:12:00",  # 7 min later, within 15 min
                data_hex="c2a28a00ff",
                csp_crc_valid=True,
                rssi_db=None,
                rs_corrected_error_count=None,
                rs_correctable=True,
                time_in_file_ms=None,
            ),
            _packet(
                observation_id=9,
                decoder="satnogs_client_live_data",
                received_at="2026-08-13T10:05:00",  # a day later
                data_hex="c2a28a00ff",
                csp_crc_valid=True,
                rssi_db=None,
                rs_corrected_error_count=None,
                rs_correctable=True,
                time_in_file_ms=None,
            ),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 2
    counts = sorted(result["packet_count"].to_list())
    assert counts == [1, 2]


def test_demod_packet_missing_crc_merges_with_sso_baseline() -> None:
    """satnogs_client_live_data sometimes reports a packet with its trailing CSP
    CRC-32C already stripped; step 2 should complete it and match it to an
    sso_rx_replay baseline of the same underlying payload.
    """
    payload = bytes.fromhex("c2a28a0010")
    full_hex = (payload + crc32c(payload).to_bytes(4, "big")).hex()
    payload_hex = payload.hex()

    observations = _observations_df(
        [
            _OBS_1,
            {
                "id": 2,
                "start": _dt("2026-08-12T19:30:30"),
                "end": _dt("2026-08-12T19:40:30"),
            },
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=1,
                received_at="2026-08-12T19:35:00",
                data_hex=full_hex,
                data_length_bytes=len(payload) + 4,
            ),
            _packet(
                observation_id=2,
                decoder="satnogs_client_live_data",
                received_at="2026-08-12T19:35:05",
                data_hex=payload_hex,  # missing its trailing CRC
                data_length_bytes=len(payload),
                csp_crc_valid=False,  # step 1 already flagged this invalid
                rssi_db=None,
                rs_corrected_error_count=None,
                rs_correctable=True,
                time_in_file_ms=None,
            ),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["data_hex"] == full_hex
    assert row["csp_crc_valid"] is True
    assert row["packet_count"] == 2
    assert json.loads(row["decoders"]) == ["satnogs_client_live_data", "sso_rx_replay"]

    sources = json.loads(row["sources"])
    sources_by_decoder = {s["decoder"]: s for s in sources}
    assert sources_by_decoder["sso_rx_replay"]["csp_crc_source"] == "decoded"
    assert (
        sources_by_decoder["satnogs_client_live_data"]["csp_crc_source"] == "computed"
    )


def test_demod_only_packet_gets_a_completed_self_consistent_crc() -> None:
    """A demod-only packet (no sso baseline at all) still gets its CRC
    completed, purely so the result is internally consistent -- not because
    it was independently verified by the satellite.
    """
    payload = bytes.fromhex("c2a28a00aabbccddeeff")
    observations = _observations_df(
        [
            {
                "id": 5,
                "start": _dt("2026-08-12T19:30:00"),
                "end": _dt("2026-08-12T19:40:00"),
            }
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=5,
                decoder="satnogs_client_live_data",
                received_at="2026-08-12T19:35:05",
                data_hex=payload.hex(),
                data_length_bytes=len(payload),
                csp_crc_valid=False,
                rssi_db=None,
                rs_corrected_error_count=None,
                rs_correctable=True,
                time_in_file_ms=None,
            )
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["csp_crc_valid"] is True
    assert row["csp_crc_source"] == "computed"

    is_valid, _computed, _received = verify_csp_packet_crc32c(
        bytes.fromhex(row["data_hex"])
    )
    assert is_valid is True
    assert row["data_length_bytes"] == len(payload) + 4


def test_demod_packet_with_already_valid_crc_is_left_alone() -> None:
    """A satnogs_client_live_data row that already carries a valid CRC shouldn't
    have a second one appended on top.
    """
    payload = bytes.fromhex("c2a28a0011223344")
    full_hex = (payload + crc32c(payload).to_bytes(4, "big")).hex()

    observations = _observations_df(
        [
            {
                "id": 6,
                "start": _dt("2026-08-12T19:30:00"),
                "end": _dt("2026-08-12T19:40:00"),
            }
        ]
    )
    packets = _packets_df(
        [
            _packet(
                observation_id=6,
                decoder="satnogs_client_live_data",
                received_at="2026-08-12T19:35:05",
                data_hex=full_hex,
                data_length_bytes=len(payload) + 4,
                csp_crc_valid=True,
                rssi_db=None,
                rs_corrected_error_count=None,
                rs_correctable=True,
                time_in_file_ms=None,
            )
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    row = result.row(0, named=True)
    assert row["data_hex"] == full_hex
    assert row["data_length_bytes"] == len(payload) + 4

    sources = json.loads(row["sources"])
    assert sources[0]["csp_crc_source"] == "decoded"


def test_packet_with_wrong_csp_header_is_dropped() -> None:
    observations = _observations_df([_OBS_1])
    packets = _packets_df(
        [_packet(received_at="2026-08-12T19:35:00", data_hex="deadbeef00")]
    )

    result = compute_distinct_packets(packets, observations)

    assert result.is_empty()


@pytest.mark.parametrize(
    "data_hex",
    [
        "c2a28a00a",  # odd length, despite a valid CTS-SAT-1 header
        "c2a28a00zz",  # non-hex characters
        "deadbeefz",  # invalid even without the CTS-SAT-1 header
    ],
)
def test_invalid_hex_fails_loudly(data_hex: str) -> None:
    """A data_hex that doesn't parse back to bytes means step 1 or its
    export is broken -- not radio noise -- so it must not be silently dropped.
    """
    observations = _observations_df([_OBS_1])
    packets = _packets_df(
        [
            _packet(received_at="2026-08-12T19:35:00"),
            _packet(received_at="2026-08-12T19:36:00", data_hex=data_hex),
        ]
    )

    with pytest.raises(pl.exceptions.ComputeError, match="invalid `hex`"):
        compute_distinct_packets(packets, observations)


def test_hex_case_is_normalized_and_merged() -> None:
    """Upper- and lowercase spellings of the same bytes are the same packet."""
    observations = _observations_df([_OBS_1])
    packets = _packets_df(
        [
            _packet(received_at="2026-08-12T19:35:00", data_hex="c2a28a00aa"),
            _packet(received_at="2026-08-12T19:35:10", data_hex="C2A28A00AA"),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert len(result) == 1
    assert result["data_hex"][0] == "c2a28a00aa"
    assert result["packet_count"][0] == 2


def test_empty_data_hex_rows_are_dropped() -> None:
    observations = _observations_df([_OBS_1])
    packets = _packets_df(
        [
            _packet(received_at="2026-08-12T19:35:00", data_hex=""),
        ]
    )

    result = compute_distinct_packets(packets, observations)

    assert result.is_empty()


def test_output_schema_and_json_columns() -> None:
    observations = _observations_df([_OBS_1])
    packets = _packets_df([_packet(received_at="2026-08-12T19:35:00")])

    result = compute_distinct_packets(packets, observations)

    assert result.columns == [
        "packet_id",
        "data_hex",
        "data_length_bytes",
        "csp_crc_valid",
        "csp_crc_source",
        "received_at",
        "received_at_source",
        "transmitted_at_sat_clock",
        "rssi_db",
        "rs_corrected_error_count",
        "rs_correctable",
        "packet_count",
        "decoders",
        "observation_ids",
        "sources",
    ]

    row = result.row(0, named=True)
    assert isinstance(json.loads(row["decoders"]), list)
    assert isinstance(json.loads(row["observation_ids"]), list)
    assert isinstance(json.loads(row["sources"]), list)
    assert row["packet_id"] is not None


def test_output_does_not_depend_on_input_row_order() -> None:
    """Same content, same time, several stations/decoders: every pick among
    them (`.first()`, the order of `sources`) is down to tie-breaking."""
    observations = _observations_df([{**_OBS_1, "id": oid} for oid in (1, 2, 3)])
    packets = _packets_df(
        [
            _packet(
                received_at="2026-08-12T19:35:00",
                observation_id=oid,
                decoder=decoder,
                rssi_db=rssi,
                rs_corrected_error_count=errors,
            )
            for oid, decoder, rssi, errors in [
                (1, "sso_rx_replay", -3.0, 2),
                (2, "sso_rx_replay", -1.0, 0),
                (3, "sso_rx_replay", -2.0, 1),
                (1, "gr_satellites_pdu", -5.0, 0),
                (2, "satnogs_client_live_data", -4.0, 0),
            ]
        ]
    )

    expected = compute_distinct_packets(packets, observations)
    for seed in range(5):
        shuffled = packets.sample(fraction=1.0, shuffle=True, seed=seed)
        assert compute_distinct_packets(shuffled, observations).equals(expected)


def test_incremental_run_matches_a_full_one(tmp_path: Path) -> None:
    """New decodes landing in one partition -- including a decode of content
    first received in the partition before, just across the partition boundary --
    give the same output incrementally as a full run over everything."""
    observations = _observations_df(
        [
            {
                "id": 1,
                "start": _dt("2026-08-31T23:55:00"),
                "end": _dt("2026-09-01T00:05:00"),
            },
            {
                "id": 2,
                "start": _dt("2026-08-31T23:56:00"),
                "end": _dt("2026-09-01T00:06:00"),
            },
            {
                "id": 3,
                "start": _dt("2026-08-15T00:00:00"),
                "end": _dt("2026-08-15T00:10:00"),
            },
        ]
    )
    before = _packets_df(
        [
            _packet(received_at="2026-08-31T23:59:30", data_hex="c2a28a00aa"),
            _packet(
                received_at="2026-08-15T00:05:00",
                data_hex="c2a28a00bb",
                observation_id=3,
            ),
        ]
    )
    new = _packets_df(
        [
            _packet(
                received_at="2026-09-01T00:00:10",
                data_hex="c2a28a00aa",
                observation_id=2,
            ),
            _packet(
                received_at="2026-09-01T00:03:00",
                data_hex="c2a28a00cc",
                observation_id=2,
            ),
        ]
    )

    def setup(data_dir: Path, packets: pl.DataFrame) -> None:
        data_dir.mkdir()
        observations.write_parquet(data_dir / "raw_observations.parquet")
        partitions.write_frame(
            packets.sort("received_at"), data_dir / "raw_packets.parquet"
        )

    incremental_dir = tmp_path / "incremental"
    setup(incremental_dir, before)
    step_2_pipeline.run(data_dir=incremental_dir, incremental=True)  # First: full.
    partitions.write_frame(
        new.sort("received_at"),
        incremental_dir / "raw_packets.parquet",
        partitions={"2026-09"},
    )
    step_2_pipeline.run(data_dir=incremental_dir, incremental=True)

    full_dir = tmp_path / "full"
    setup(full_dir, pl.concat([before, new]))
    step_2_pipeline.run(data_dir=full_dir)

    def output(data_dir: Path) -> pl.DataFrame:
        return pl.read_parquet(data_dir / step_2_pipeline.OUTPUT_FILENAME)

    assert output(incremental_dir).height == 3
    assert_frame_equal(output(incremental_dir), output(full_dir))
