from cts1_mo_tools.cts1_processing_pipeline.file_reassembly import (
    ByteSegment,
    ByteStatus,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui.downlinked_files import (
    DownlinkRange,
    join_downlink_ranges,
)

G, M, C = ByteStatus.GOOD, ByteStatus.MISSING, ByteStatus.CONFLICTING
SEGMENTS = (
    ByteSegment(0, 100, G),
    ByteSegment(100, 110, M),
    ByteSegment(110, 115, C),  # conflicting counts as needed
    ByteSegment(115, 120, G),  # short: folds in
    ByteSegment(120, 130, M),
    ByteSegment(130, 200, G),  # long: stays
    ByteSegment(200, 210, M),
)


def test_join_downlink_ranges_folds_short_received_runs() -> None:
    assert join_downlink_ranges(SEGMENTS, join_below_bytes=10) == [
        DownlinkRange(0, 100, needed=False),
        DownlinkRange(100, 130, needed=True, already_received=5),
        DownlinkRange(130, 200, needed=False),
        DownlinkRange(200, 210, needed=True),
    ]


def test_join_downlink_ranges_never_folds_edges() -> None:
    joined = join_downlink_ranges(SEGMENTS, join_below_bytes=1000)
    assert joined == [
        DownlinkRange(0, 100, needed=False),
        DownlinkRange(100, 210, needed=True, already_received=75),
    ]


def test_join_downlink_ranges_zero_keeps_every_run() -> None:
    assert len(join_downlink_ranges(SEGMENTS, join_below_bytes=0)) == 6
