from __future__ import annotations

import asyncio
import io
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import polars as pl
import pytest
from cts1_mo_tools.cts1_processing_pipeline.source_step_1_fetch_tle_history import (
    pipeline as source_step_1_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui import (
    downlinked_files,
    downlinked_files_page,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui.downlinked_files_page import (
    back_target,
    build_image_gallery_page,
    kp_color,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from nicegui import ui
from nicegui.testing import (
    user_simulation,  # pyright: ignore[reportUnknownVariableType]
)
from PIL import Image

from .test_orbit import GNSS_FIX_AT, TLE_HISTORY

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("order", "descending", "expected"),
    [
        ("Last downlinked", True, "bcdaef"),
        ("Last downlinked", False, "feadcb"),
        ("File name", True, "ebdfca"),
        ("File name", False, "acfdbe"),
        ("File path", True, "edcafb"),
        ("File path", False, "bfacde"),
        # Undated go last in both directions, sorted by name.
        ("File timestamp", True, "cbedfa"),
        ("File timestamp", False, "bcafde"),
    ],
)
def test_gallery_sorts(
    tmp_path: Path, order: str, *, descending: bool, expected: str
) -> None:
    files = [
        ("a", "m/1.jpg", 3, None),
        ("b", "A/8.jpg", 6, 10),
        ("c", "m/2.jpg", 5, 11),
        ("d", "n/4.jpg", 4, None),
        ("e", "z/9.jpg", 2, None),
        ("f", "b/3.bmp", 1, None),
        ("not_an_image", "log.txt", 7, 12),
    ]
    pl.DataFrame(
        {
            "file_key": [key for key, *_ in files],
            "file_path": [path for _, path, *_ in files],
            "last_downlinked_at": [
                datetime(2026, 11, day, tzinfo=UTC) for _, _, day, _ in files
            ],
            "file_timestamp": [
                datetime(2026, 11, 22, hour, tzinfo=UTC) if hour else None
                for *_, hour in files
            ],
            "preview_media_type": ["image/jpeg"] * 6 + [None],
            "preview_image": pl.Series([None] * 7, dtype=pl.Binary),
            "data": [b""] * 7,
            "segments": ["[]"] * 7,
        }
    ).write_parquet(tmp_path / "downlinked_files.parquet")

    images = downlinked_files.load_gallery_images(tmp_path)
    ordered = downlinked_files.sort_gallery_images(images, order, descending=descending)

    assert "".join(ordered["file_key"]) == expected


def test_gallery_sorts_by_kp_undated_last() -> None:
    images = pl.DataFrame(
        {
            "file_path": ["a.jpg", "b.jpg", "c.jpg"],
            "file_timestamp": [datetime(2026, 11, d, tzinfo=UTC) for d in (1, 2, 3)],
            "kp": [2.0, None, 6.333],
        }
    )
    for descending, expected in ((True, "cab"), (False, "acb")):
        ordered = downlinked_files.sort_gallery_images(
            images, "Kp", descending=descending
        )
        assert "".join(p[0] for p in ordered["file_path"]) == expected


def test_gallery_reads_files_written_before_file_timestamp(tmp_path: Path) -> None:
    pl.DataFrame(
        {
            "file_key": ["a"],
            "file_path": ["a.jpg"],
            "preview_media_type": ["image/jpeg"],
            "preview_image": pl.Series([None], dtype=pl.Binary),
            "data": [b""],
            "segments": ["[]"],
        }
    ).write_parquet(tmp_path / "downlinked_files.parquet")

    images = downlinked_files.load_gallery_images(tmp_path)
    ordered = downlinked_files.sort_gallery_images(
        images, "File timestamp", descending=True
    )

    assert ordered["file_timestamp"].to_list() == [None]
    assert ordered["kp"].to_list() == [None]


def test_capture_metadata_sections() -> None:
    sections = downlinked_files.capture_metadata_sections(
        '{"blob":"camera_capture_v2","lighting":"d","epoch_ms":1795330803433,'
        '"sync_src":"G","sec_since_sync":1240,"adcs":{"ok":true,"ctrl_mode":7,'
        '"est_mode":6,"rpy_deg":[6.88,-34.28,-2.19],"target":{"lon_deg":57.310001,'
        '"lat_deg":-20.480000,"alt_m":0.0}},"new_field":1}'
    )

    assert sections == {
        "Capture": [
            ("Blob", "camera_capture_v2"),
            ("Lighting", "d - daylight"),
            ("Captured (UTC)", "2026-11-22 07:00:03.433"),
            ("Time sync", "GNSS_UART (G), 1,240 s before"),
        ],
        "ADCS": [
            ("Control mode", "7 - Rwheel target tracking control"),
            ("Estimation mode", "6 - MEMS gyro EKF"),
            ("Attitude (roll, pitch, yaw)", "6.88, -34.28, -2.19 deg"),
            ("Target (lat, lon, alt)", "-20.48, 57.310001 deg, 0.0 m"),
        ],
    }


def test_capture_metadata_sections_v3() -> None:
    # A real v3 header (2026-12-20_174806Z.jpg): "ok" is gone, "css" is new.
    sections = downlinked_files.capture_metadata_sections(
        '{"blob":"camera_capture_v3","lighting":"d","epoch_ms":1797788886494,'
        '"sync_src":"G","sec_since_sync":429,"pre_capture_ms":157,"adcs":'
        '{"ctrl_mode":5,"est_mode":6,"rpy_deg":[-0.08,-29.74,0.03],"css":'
        '{"zenith":4,"nadir":100,"normal":19,"anti_normal":4,"mpi":[4,4],'
        '"antenna":[91,94]}},"cam_telemetry":{"sentences":730,"fw":"7.0"}}'
    )

    adcs = dict(sections["ADCS"])
    assert adcs["Attitude (roll, pitch, yaw)"] == "-0.08, -29.74, 0.03 deg"
    assert adcs["Sun sensors (raw)"] == (
        "zenith 4, nadir 100, normal 19, anti-normal 4, mpi 4/4, antenna 91/94"
    )
    assert "ADCS" not in adcs  # not "no response"


@pytest.mark.parametrize(
    ("adcs", "expected"),
    [
        ('{"ok":false,"err":4}', [("ADCS", "no response (error 4)")]),
        (
            '{"ctrl_mode":5,"est_mode":6,"rpy_deg":[1,2,3],"css_err":7}',
            [
                ("Control mode", "5 - XYZ-Wheel control"),
                ("Estimation mode", "6 - MEMS gyro EKF"),
                ("Attitude (roll, pitch, yaw)", "1, 2, 3 deg"),
                ("Sun sensors (raw)", "error 7"),
            ],
        ),
        (
            '{"ok":true,"ctrl_mode":15,"est_mode":99,"att_err":3,"target":{"err":5}}',
            [
                ("Control mode", "15 - Target-tracking yaw-only wheel control mode"),
                ("Estimation mode", "99 - UNKNOWN(99)"),
                ("Attitude (roll, pitch, yaw)", "error 3"),
                ("Target (lat, lon, alt)", "error 5"),
            ],
        ),
    ],
)
def test_capture_metadata_adcs_errors(adcs: str, expected: object) -> None:
    sections = downlinked_files.capture_metadata_sections(
        f'{{"lighting":"q","sync_src":"N","sec_since_sync":null,"adcs":{adcs}}}'
    )

    assert sections["ADCS"] == expected
    assert ("Lighting", "q - ?") in sections["Capture"]
    assert ("Time sync", "NONE (N), never synced") in sections["Capture"]


def test_gallery_filters(tmp_path: Path) -> None:
    whole_jpg = b"\xff\xd8\xff\xda" + b"scan" + b"\xff\xd9" + b"\x00" * 4
    files = [
        # key, jpeg bytes, is_complete, sha256_verified
        ("whole", whole_jpg, True, True),
        ("cut_by_camera", b"\xff\xd8\xff\xda" + b"scan" + b"\x00" * 4, True, None),
        ("no_scan", b"\xff\xd8\xff\xd9", True, None),
        ("partial_downlink", whole_jpg, False, None),
        ("bad_sha", whole_jpg, True, False),
    ]
    pl.DataFrame(
        {
            "file_key": [key for key, *_ in files],
            "file_path": [f"{key}.jpg" for key, *_ in files],
            "file_timestamp": [None] * len(files),
            "is_complete": [complete for *_, complete, _ in files],
            "sha256_verified": pl.Series(
                [verified for *_, verified in files], dtype=pl.Boolean
            ),
            "preview_media_type": ["image/jpeg"] * len(files),
            "preview_image": pl.Series([None] * len(files), dtype=pl.Binary),
            "data": [data for _, data, *_ in files],
            "segments": ["[]"] * len(files),
        }
    ).write_parquet(tmp_path / "downlinked_files.parquet")

    images = downlinked_files.load_gallery_images(tmp_path).with_columns(
        sun_elevation_deg=pl.Series([10.0, -10.0, 0.0, None, -1.0])
    )

    def keys(lighting: str, *, complete_only: bool) -> list[str]:
        return downlinked_files.filter_gallery_images(
            images, lighting, complete_only=complete_only
        )["file_key"].to_list()

    assert keys("All", complete_only=True) == ["whole"]
    assert keys("All", complete_only=False) == [key for key, *_ in files]
    # Undated (no Sun elevation) is in neither.
    assert keys("Day", complete_only=False) == ["whole", "no_scan"]
    assert keys("Night", complete_only=False) == ["cut_by_camera", "bad_sha"]
    assert keys("Unknown", complete_only=False) == ["partial_downlink"]


def test_preview_enhance(tmp_path: Path) -> None:
    # A dark night photo: a faint stripe on near-black.
    dark = Image.new("RGB", (64, 64), (10, 12, 10))
    dark.paste((30, 40, 30), (20, 0, 40, 64))
    jpg = io.BytesIO()
    dark.save(jpg, "JPEG")
    pl.DataFrame(
        {
            "file_key": ["a", "b"],
            "file_path": ["a.jpg", "b.jpg"],
            "is_complete": [True, True],
            "sha256_verified": pl.Series([None, None], dtype=pl.Boolean),
            "preview_media_type": ["image/jpeg"] * 2,
            "preview_image": pl.Series([None, None], dtype=pl.Binary),
            "data": [jpg.getvalue(), b"\xff\xd8 not decodable"],
        }
    ).write_parquet(tmp_path / "downlinked_files.parquet")
    app = FastAPI()
    downlinked_files.register_downlinked_file_routes(app, tmp_path)
    client = TestClient(app)

    as_is = client.get(downlinked_files.file_preview_url("a"))
    enhanced = client.get(downlinked_files.file_preview_url("a", enhance=True))

    assert as_is.content == jpg.getvalue()
    stripe = Image.open(io.BytesIO(enhanced.content)).convert("L").getpixel((30, 32))
    assert isinstance(stripe, int)
    assert stripe > 200  # stretched from ~35 to near white
    # Too damaged to enhance: served as-is.
    broken = client.get(downlinked_files.file_preview_url("b", enhance=True))
    assert broken.content == b"\xff\xd8 not decodable"


def test_gallery_time_range() -> None:
    images = pl.DataFrame(
        {
            "file_key": ["early", "middle", "late", "undated"],
            "file_timestamp": [
                datetime(2026, 12, 1, tzinfo=UTC),
                datetime(2026, 12, 5, tzinfo=UTC),
                datetime(2026, 12, 9, tzinfo=UTC),
                None,
            ],
        }
    )

    def keys(**period: datetime | None) -> list[str]:
        return downlinked_files.filter_gallery_images(
            images, "All", complete_only=False, **period
        )["file_key"].to_list()

    assert keys() == ["early", "middle", "late", "undated"]
    # Inclusive at both ends; a bound leaves out the undated.
    start, end = datetime(2026, 12, 5, tzinfo=UTC), datetime(2026, 12, 9, tzinfo=UTC)
    assert keys(start=start) == ["middle", "late"]
    assert keys(end=start) == ["early", "middle"]
    assert keys(start=start, end=end) == ["middle", "late"]


def test_kp_color_scale() -> None:
    colors = [kp_color(kp) for kp in (0, 0.333, 4.333, 4.667, 5, 9, 9.333, 12)]
    assert colors[:2] == ["green-9", "green-9"]
    assert colors[2] == "amber-9"  # 4+: active
    assert colors[3] == colors[4] == "orange-9"  # 5- is storm level (G1)
    assert colors[5:] == ["purple-10"] * 3  # Hp-scale overshoot clamps


def test_capture_position(tmp_path: Path) -> None:
    assert downlinked_files.capture_position(tmp_path, GNSS_FIX_AT) is None  # no TLEs
    TLE_HISTORY.write_parquet(tmp_path / source_step_1_pipeline.OUTPUT_FILENAME)

    position = downlinked_files.capture_position(tmp_path, GNSS_FIX_AT)
    assert position is not None
    # Within ~1 km of where the satellite's own GNSS said it was.
    assert abs(position["latitude_deg"] - 9.422838) < 0.02
    assert abs(position["longitude_deg"] - 133.620262) < 0.02
    # The same elevation the gallery's Day/night filter goes by.
    (gallery_elevation,) = downlinked_files.sun_elevations_deg(tmp_path, [GNSS_FIX_AT])
    assert position["sun_elevation_deg"] == pytest.approx(gallery_elevation)
    assert downlinked_files.gallery_lighting(position["sun_elevation_deg"]) == "Day"
    # Before the first TLE: nothing to propagate from.
    assert (
        downlinked_files.capture_position(tmp_path, datetime(2026, 1, 1, tzinfo=UTC))
        is None
    )


@pytest.mark.parametrize(
    ("elevation", "expected"),
    [(12.5, "Day"), (0.0, "Day"), (-0.1, "Night"), (None, "Unknown")],
)
def test_gallery_lighting(elevation: float | None, expected: str) -> None:
    assert downlinked_files.gallery_lighting(elevation) == expected


@pytest.mark.parametrize(
    ("referer", "expected"),
    [
        ("http://127.0.0.1:8089/image-gallery", "/image-gallery"),
        ("https://gs.example/image-gallery?x=1", "/image-gallery"),
        ("http://127.0.0.1:8089/satellite-files", "/satellite-files"),
        ("http://127.0.0.1:8089/image-map", "/satellite-files"),
        (None, "/satellite-files"),  # opened directly, or no Referer sent
    ],
)
def test_back_target(referer: str | None, expected: str) -> None:
    assert back_target(referer)[0] == expected


def test_gallery_image_opens_in_dialog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = pl.DataFrame(
        {
            "file_key": ["a b"],
            "file_path": ["a.jpg"],
            "file_timestamp": [datetime(2026, 11, 22, tzinfo=UTC)],
            "last_downlinked_at": [datetime(2026, 11, 22, tzinfo=UTC)],
            "received_fraction": [1.0],
        }
    )

    def load(_data_dir: Path) -> pl.DataFrame:
        return images

    monkeypatch.setattr(downlinked_files, "load_gallery_images", load)

    async def check() -> None:
        async with user_simulation(lambda: build_image_gallery_page(tmp_path)) as user:
            await user.open("/")
            await user.should_see("a.jpg")
            await user.should_not_see("File details")
            user.find(ui.link).trigger("click")
            await user.should_see("File details")
            (button,) = user.find("File details").elements
            assert button.props["href"] == downlinked_files_page.file_page_url("a b")

            # The dialog's own switch changes its image, not the gallery's.
            tile, image = sorted(user.find(ui.image).elements, key=lambda i: i.id)
            switch = max(user.find(ui.switch).elements, key=lambda s: s.id)
            for enhance in (True, False):
                switch.set_value(enhance)
                assert image.source == downlinked_files.file_preview_url(
                    "a b", enhance=enhance
                )
                assert tile.source == downlinked_files.file_preview_url("a b")

    asyncio.run(check())


def test_gallery_load_more_keeps_drawn_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = pl.DataFrame(
        {
            "file_key": [f"{i:03}" for i in range(120)],
            "file_path": [f"{i:03}.jpg" for i in range(120)],
            "file_timestamp": [datetime(2026, 11, 22, tzinfo=UTC)] * 120,
            "last_downlinked_at": [
                datetime(2026, 11, 22, tzinfo=UTC) - timedelta(minutes=i)
                for i in range(120)
            ],
            "received_fraction": [1.0] * 120,
        }
    )

    def load(_data_dir: Path) -> pl.DataFrame:
        return images

    monkeypatch.setattr(downlinked_files, "load_gallery_images", load)
    monkeypatch.setattr(downlinked_files_page, "GALLERY_AUTO_LOAD_INTERVAL_SEC", 0.01)

    async def check() -> None:
        async with user_simulation(lambda: build_image_gallery_page(tmp_path)) as user:
            await user.open("/")
            await user.should_see("Showing 50 of 120")

            def tiles() -> list[ui.image]:
                return sorted(user.find(ui.image).elements, key=lambda tile: tile.id)

            first = tiles()
            assert len(first) == 50
            user.find("Load 50 more").click()
            await user.should_see("Showing 100 of 120")
            second = tiles()
            assert len(second) == 100
            assert second[:50] == first

            # Scrolled to the bottom: only coming into view loads more.
            await user.should_see(marker="gallery-scroll-trigger")
            user.find(marker="gallery-scroll-trigger").trigger("visibility", args=False)
            await user.should_see("Showing 100 of 120")
            user.find(marker="gallery-scroll-trigger").trigger("visibility", args=True)
            await user.should_see("Showing 120 of 120")
            await user.should_not_see(marker="gallery-scroll-trigger")
            assert tiles()[:100] == second
            assert [tile.source for tile in tiles()] == [
                downlinked_files.file_preview_url(key, enhance=False)
                for key in images["file_key"]
            ]

    asyncio.run(check())
