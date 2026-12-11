"""Projecting camera images onto a map, for the web UI's Image Map page: where
each pixel of a picam image looked, from the satellite's position (SGP4 from
step 7's TLE history at the image's `file_timestamp`) and its attitude (the
ADCS roll/pitch/yaw in the image's `file_metadata`).

The camera model -- focal length, and the picture's right edge along the
direction of travel and its top edge to the left of the track, unmirrored --
is the one fitted to the real pictures in the Sat-1-Photos project
(docs/picam-calibration.md), and agrees with the 60 deg diagonal field of view
on the CTS-SAT-1 wiki. With zero roll, pitch and yaw the camera looks straight
down.

The ADCS angles are about the orbit frame (x along the track, y to its right,
z down): positive pitch looks forward and positive roll to the left of the
track. Their order and signs were fitted to the target-tracking images, whose
metadata says what the camera was aimed at (median miss 2.3 deg, worst 6 deg,
over 20 images); yaw's sign isn't constrained by that fit (and is under 4 deg
in every image so far). The picture is also turned `CAMERA_ROTATION_DEG` about
the boresight, measured from landmarks (see that constant).

A night image is projected onto the aurora's emission layer
(`EMISSION_HEIGHT_KM["aurora"]`), unless asked to put it on the ground (where
city lights are); a day image always onto the ground.

Each overlay is served by a plain FastAPI route (`register_image_map_routes`)
as a PNG resampled onto the map's own grid, so Leaflet can stretch it across
its bounds as-is: even in longitude and Web Mercator y for the "mercator" map,
or even in polar stereographic metres for the "arctic" (EPSG:3413) and
"antarctic" (EPSG:3031) maps, whose bounds are in those metres too (see
`polar_crs.js`). The polar projection is Snyder's ellipsoidal one, checked
against the worked example in EPSG Guidance Note 7-2.

Data layer only: no NiceGUI here -- see `image_map_page`.
"""

from __future__ import annotations

__all__ = [
    "CAMERA_ROTATION_DEG",
    "FOCAL_PX",
    "IMAGE_MAP_OVERLAY_PATH",
    "POLAR_CRS_JS_PATH",
    "POLAR_HALF_EXTENT_M",
    "PROJECTIONS",
    "Camera",
    "camera_at",
    "footprint_bounds",
    "image_map_overlay_url",
    "load_map_images",
    "polar_lat_lon_deg",
    "polar_xy_m",
    "register_image_map_routes",
    "reproject",
]

import io
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlencode

import numpy as np
import orjson
import polars as pl
import satkit as sk
from fastapi import FastAPI, HTTPException, Response
from loguru import logger
from PIL import Image

from cts1_mo_tools import adcs_pointing as pointing
from cts1_mo_tools.cts1_processing_pipeline import orbit
from cts1_mo_tools.cts1_processing_pipeline.step_7_fetch_tle_history import (
    pipeline as step_7_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_11_reassemble_downlinked_files import (
    pipeline as step_11_pipeline,
)

from . import downlinked_files

if TYPE_CHECKING:
    from datetime import datetime

IMAGE_MAP_OVERLAY_PATH = "/image-map/overlay"
POLAR_CRS_JS_PATH = "/image-map/polar_crs.js"

# Polar stereographic (variant B), as NASA GIBS tiles it: (latitude of true
# scale, central meridian) of EPSG:3413 and EPSG:3031.
_POLAR = {"arctic": (70.0, -45.0), "antarctic": (-71.0, 0.0)}
PROJECTIONS = ("mercator", *_POLAR)
# Half the side of GIBS' square polar tile grid, centred on the pole.
POLAR_HALF_EXTENT_M = 4_194_304.0
_POLAR_CRS_JS = Path(__file__).with_name("polar_crs.js").read_text()

FOCAL_PX = 680.0
# The picture's turn about the boresight, from right toward down, beyond what
# the ADCS's yaw says: fitted to landmarks (Mauritius and Reunion in four
# 2026-11-22 frames: 11-13 deg; Calgary and Red Deer, 2026-12-07: 8 deg), as
# the one rotation that best removes their spread within each frame (22 km to
# 7 km). Cause unknown: most likely an ADCS yaw estimate bias (yaw is its
# least observable axis), maybe partly yaw's unfitted sign; a camera mounted
# 10 deg off is unlikely. shortcut: 9 landmarks in 5 frames, all |yaw| < 4 deg,
# and a yaw bias needn't stay constant; refit with frames of large yaw.
CAMERA_ROTATION_DEG = -10.0
"""Fitted in Sat-1-Photos' docs/picam-calibration.md (60.9 deg diagonal)."""
WIDTH_PX, HEIGHT_PX = 640, 480

AURORA_HEIGHT_M = pointing.EMISSION_HEIGHT_KM["aurora"] * 1000

# The longest side of an overlay: about the camera's own resolution.
OVERLAY_MAX_PX = 1024
# Web Mercator's limit, and how far an off-nadir frame's footprint is cut off
# (its pixels past the horizon never meet the layer, and those just under it
# stretch for thousands of km).
_MAX_LAT_DEG = 85.0
_MAX_RANGE_M = 2_500_000.0

_WGS84_B_M = pointing.WGS84_A_M * np.sqrt(1 - pointing.WGS84_E2)


@dataclass(frozen=True, slots=True)
class Camera:
    """The camera at one moment, Earth-fixed (ITRF): its position in metres,
    and unit vectors along the picture's right, its down, and the boresight.
    """

    position: np.ndarray
    right: np.ndarray
    down: np.ndarray
    bore: np.ndarray


def _rot(axis: int, angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    i, j = (k for k in range(3) if k != axis)
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


def camera_at(
    tle_history: pl.DataFrame, time: datetime, rpy_deg: tuple[float, float, float]
) -> Camera | None:
    """The camera at `time`, from the TLE published right before it (as
    `orbit.ephemeris` picks), with the ADCS's (roll, pitch, yaw) -- see the
    module docstring. None before the first TLE.
    """
    before = tle_history.filter(pl.col("epoch") <= time).sort("epoch")
    if before.is_empty():
        return None
    t = sk.time.from_datetime(time)
    pos_teme, vel_teme = sk.sgp4(orbit.satkit_tle(before.row(-1, named=True)), t)  # pyright: ignore[reportUnknownMemberType]
    q = sk.frametransform.qteme2itrf(t)
    # The orbit frame from the inertial velocity, as the ADCS's is.
    r = np.asarray(q * np.asarray(pos_teme))
    v = np.asarray(q * np.asarray(vel_teme))
    z = -r / np.linalg.norm(r)
    y = -np.cross(r, v)
    y /= np.linalg.norm(y)
    orbit_axes = np.stack([np.cross(y, z), y, z], axis=1)
    roll, pitch, yaw = np.radians(rpy_deg)
    body = (
        orbit_axes
        @ _rot(1, -pitch)
        @ _rot(0, roll)
        @ _rot(2, yaw)
        @ _rot(2, np.radians(CAMERA_ROTATION_DEG))
    )
    return Camera(position=r, right=body[:, 0], down=body[:, 1], bore=body[:, 2])


def _ray_to_layer(
    camera: Camera, u: np.ndarray, v: np.ndarray, height_m: float
) -> np.ndarray:
    """Where the rays through pixels (u, v) first meet the layer `height_m`
    up, Earth-fixed (NaN where they miss it or go past `_MAX_RANGE_M`).
    """
    dirs = (
        camera.bore[None, :]
        + ((u - (WIDTH_PX - 1) / 2) / FOCAL_PX)[:, None] * camera.right[None, :]
        + ((v - (HEIGHT_PX - 1) / 2) / FOCAL_PX)[:, None] * camera.down[None, :]
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    # The layer as an ellipsoid of (a + h, b + h), scaled to a unit sphere.
    radii = np.array([pointing.WGS84_A_M, pointing.WGS84_A_M, _WGS84_B_M]) + height_m
    o, d = camera.position / radii, dirs / radii
    a = np.sum(d * d, axis=1)
    b = 2 * d @ o
    c = o @ o - 1
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore"):
        dist = (-b - np.sqrt(disc)) / (2 * a)
    dist[(disc < 0) | (dist <= 0) | (dist > _MAX_RANGE_M)] = np.nan
    return camera.position + dist[:, None] * dirs


def _lat_lon_deg(ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Geodetic latitude and longitude of Earth-fixed points (Bowring's
    one-step formula: well under 0.01 deg off at these heights)."""
    x, y, z = ecef[:, 0], ecef[:, 1], ecef[:, 2]
    p = np.hypot(x, y)
    a, b, e2 = pointing.WGS84_A_M, _WGS84_B_M, pointing.WGS84_E2
    theta = np.arctan2(z * a, p * b)
    ep2 = e2 / (1 - e2)
    lat = np.arctan2(z + ep2 * b * np.sin(theta) ** 3, p - e2 * a * np.cos(theta) ** 3)
    return np.degrees(lat), np.degrees(np.arctan2(y, x))


def _mercator_y(lat_deg: np.ndarray) -> np.ndarray:
    return np.log(np.tan(np.pi / 4 + np.radians(lat_deg) / 2))


_E = np.sqrt(pointing.WGS84_E2)


def _t(phi: np.ndarray) -> np.ndarray:
    s = _E * np.sin(phi)
    return np.tan(np.pi / 4 - phi / 2) / ((1 - s) / (1 + s)) ** (_E / 2)


def _polar_setup(projection: str) -> tuple[int, float, float, float]:
    """(+1 north / -1 south, true-scale latitude and central meridian in
    radians, as if north, and rho's scale a * m_c / t_c)."""
    lat_ts, lon0 = _POLAR[projection]
    k = 1 if lat_ts > 0 else -1
    phic = np.radians(k * lat_ts)
    m_c = np.cos(phic) / np.sqrt(1 - pointing.WGS84_E2 * np.sin(phic) ** 2)
    return k, phic, np.radians(k * lon0), pointing.WGS84_A_M * m_c / _t(np.array(phic))


def polar_xy_m(
    lat_deg: np.ndarray, lon_deg: np.ndarray, projection: str
) -> tuple[np.ndarray, np.ndarray]:
    """Polar stereographic (easting, northing) in metres of geodetic points."""
    k, _, lam0, scale = _polar_setup(projection)
    rho = scale * _t(np.radians(k * np.asarray(lat_deg)))
    lam = np.radians(k * np.asarray(lon_deg)) - lam0
    return k * rho * np.sin(lam), -k * rho * np.cos(lam)


def polar_lat_lon_deg(
    x_m: np.ndarray, y_m: np.ndarray, projection: str
) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of `polar_xy_m` (Snyder's series: micrometres off)."""
    k, _, lam0, scale = _polar_setup(projection)
    x, y = k * np.asarray(x_m), k * np.asarray(y_m)
    chi = np.pi / 2 - 2 * np.arctan(np.hypot(x, y) / scale)
    e2 = pointing.WGS84_E2
    e4, e6, e8 = e2**2, e2**3, e2**4
    phi = (
        chi
        + (e2 / 2 + 5 * e4 / 24 + e6 / 12 + 13 * e8 / 360) * np.sin(2 * chi)
        + (7 * e4 / 48 + 29 * e6 / 240 + 811 * e8 / 11520) * np.sin(4 * chi)
        + (7 * e6 / 120 + 81 * e8 / 1120) * np.sin(6 * chi)
        + (4279 * e8 / 161280) * np.sin(8 * chi)
    )
    lam = lam0 + np.arctan2(x, -y)
    return k * np.degrees(phi), (k * np.degrees(lam) + 180) % 360 - 180


def footprint_bounds(
    camera: Camera, height_m: float, projection: str = "mercator"
) -> tuple[float, float, float, float] | None:
    """(south, west, north, east) of what the camera saw of the layer, on
    the `projection`'s map; None if none of it is in view (or, on a polar
    map, if any of it is in the other hemisphere or none of it on the map).

    Mercator's are in degrees, longitudes kept continuous across the
    antimeridian (so east can be past 180); a polar map's are northings and
    eastings in metres, cut to its square.
    """
    edge = np.arange(0, WIDTH_PX, 8.0)
    side = np.arange(0, HEIGHT_PX, 8.0)
    u = np.concatenate(
        [edge, edge, np.zeros_like(side), np.full_like(side, WIDTH_PX - 1)]
    )
    v = np.concatenate(
        [np.zeros_like(edge), np.full_like(edge, HEIGHT_PX - 1), side, side]
    )
    # The edges, and a coarse grid for a frame whose edges are past the horizon.
    gu, gv = np.meshgrid(
        np.linspace(0, WIDTH_PX - 1, 17), np.linspace(0, HEIGHT_PX - 1, 13)
    )
    points = _ray_to_layer(
        camera,
        np.concatenate([u, gu.ravel()]),
        np.concatenate([v, gv.ravel()]),
        height_m,
    )
    points = points[~np.isnan(points[:, 0])]
    if len(points) == 0:
        return None
    lat, lon = _lat_lon_deg(points)
    if projection in _POLAR:
        north = _POLAR[projection][0] > 0
        if np.any(lat <= 0) if north else np.any(lat >= 0):
            return None
        x, y = polar_xy_m(lat, lon, projection)
        edge = POLAR_HALF_EXTENT_M
        south, west = max(float(y.min()), -edge), max(float(x.min()), -edge)
        north_m, east = min(float(y.max()), edge), min(float(x.max()), edge)
        return (south, west, north_m, east) if south < north_m and west < east else None
    # Unwrapped around the middle of the frame.
    centre = _lat_lon_deg(points.mean(axis=0, keepdims=True))[1][0]
    lon = centre + (lon - centre + 180) % 360 - 180
    return (
        float(max(lat.min(), -_MAX_LAT_DEG)),
        float(lon.min()),
        float(min(lat.max(), _MAX_LAT_DEG)),
        float(lon.max()),
    )


def _map_grid(
    bounds: tuple[float, float, float, float], projection: str
) -> tuple[np.ndarray, np.ndarray]:
    """(latitudes, longitudes) of an overlay's pixels: even on the
    `projection`'s map across `bounds`, north row first."""
    south, west, north, east = bounds
    polar = projection in _POLAR
    if polar:
        y_south, y_north, span_x = south, north, east - west
    else:
        y_south, y_north = (float(y) for y in _mercator_y(np.array([south, north])))
        span_x = float(np.radians(east - west))
    span_y = y_north - y_south
    scale = OVERLAY_MAX_PX / max(span_x, span_y)
    width, height = max(int(span_x * scale), 1), max(int(span_y * scale), 1)
    x_grid, y_grid = np.meshgrid(
        np.linspace(west, east, width), np.linspace(y_north, y_south, height)
    )
    if polar:
        return polar_lat_lon_deg(x_grid, y_grid, projection)
    return np.degrees(2 * np.arctan(np.exp(y_grid)) - np.pi / 2), x_grid


def reproject(
    image: bytes,
    camera: Camera,
    height_m: float,
    bounds: tuple[float, float, float, float],
    projection: str = "mercator",
) -> bytes:
    """`image` resampled onto `bounds` (see `footprint_bounds`) of the
    `projection`'s map, as a PNG transparent where the camera didn't see.
    """
    lat_grid, lon_grid = _map_grid(bounds, projection)
    height, width = lat_grid.shape
    target = pointing.geodetic_to_ecef_m(lat_grid, lon_grid, height_m)
    d = target - camera.position
    along_bore = d @ camera.bore
    # Seen if in front of the camera, and on the layer's near side.
    seen = (along_bore > 0) & (
        np.sum(d * pointing.up_vector(lat_grid, lon_grid), axis=-1) < 0
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        u = FOCAL_PX * (d @ camera.right) / along_bore + (WIDTH_PX - 1) / 2
        v = FOCAL_PX * (d @ camera.down) / along_bore + (HEIGHT_PX - 1) / 2
    ui, vi = np.rint(np.nan_to_num(u, nan=-1)), np.rint(np.nan_to_num(v, nan=-1))
    seen &= (ui >= 0) & (ui < WIDTH_PX) & (vi >= 0) & (vi < HEIGHT_PX)
    with Image.open(io.BytesIO(image)) as opened:
        source = np.asarray(opened.convert("RGB").resize((WIDTH_PX, HEIGHT_PX)))
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    # shortcut: nearest-neighbour, about 1:1 with the camera's pixels at
    # OVERLAY_MAX_PX; bilinear if zoomed-in views look blocky.
    rgba[seen, :3] = source[vi[seen].astype(int), ui[seen].astype(int)]
    rgba[seen, 3] = 255
    out = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(out, "PNG", optimize=True)
    return out.getvalue()


def _rpy_deg(metadata_json: str | None) -> tuple[float, float, float] | None:
    """The ADCS's (roll, pitch, yaw) from an image's metadata, if it has them."""
    if metadata_json is None:
        return None
    adcs = cast("dict[str, Any]", orjson.loads(metadata_json)).get("adcs")
    if not isinstance(adcs, dict):
        return None
    rpy = cast("dict[str, Any]", adcs).get("rpy_deg")
    if not (isinstance(rpy, list) and len(cast("list[Any]", rpy)) == 3):  # noqa: PLR2004
        return None
    roll, pitch, yaw = (float(a) for a in cast("list[Any]", rpy))
    return roll, pitch, yaw


def _load_tle_history(data_dir: Path) -> pl.DataFrame:
    path = data_dir / step_7_pipeline.OUTPUT_FILENAME
    return pl.read_parquet(path) if path.exists() else pl.DataFrame()


def _geometry(
    tle_history: pl.DataFrame,
    time: datetime | None,
    metadata_json: str | None,
    sun_elevation_deg: float | None,
    *,
    night_on_ground: bool = False,
) -> tuple[Camera, float, bool] | None:
    """(camera, layer height, whether the attitude was assumed straight down)
    for an image, or None without a time or a TLE before it."""
    if time is None or tle_history.is_empty():
        return None
    rpy = _rpy_deg(metadata_json)
    camera = camera_at(tle_history, time, rpy or (0.0, 0.0, 0.0))
    if camera is None:
        return None
    night = sun_elevation_deg is not None and sun_elevation_deg < 0
    on_aurora = night and not night_on_ground
    return camera, AURORA_HEIGHT_M if on_aurora else 0.0, rpy is None


def load_map_images(
    data_dir: Path,
    images: pl.DataFrame,
    projection: str = "mercator",
    *,
    night_on_ground: bool = False,
) -> list[dict[str, Any]]:
    """Of `images` (`downlinked_files.load_gallery_images`' rows), those that
    can be placed on the `projection`'s map: each row with `bounds`,
    `height_m` and `assumed_nadir`. With `night_on_ground`, night images go
    on the ground rather than the aurora's layer."""
    tle_history = _load_tle_history(data_dir)
    placed: list[dict[str, Any]] = []
    for row in images.to_dicts():
        geometry = _geometry(
            tle_history,
            row["file_timestamp"],
            row.get("file_metadata"),
            row.get("sun_elevation_deg"),
            night_on_ground=night_on_ground,
        )
        if geometry is None:
            continue
        camera, height_m, assumed_nadir = geometry
        bounds = footprint_bounds(camera, height_m, projection)
        if bounds is not None:
            placed.append(
                row
                | {
                    "bounds": bounds,
                    "height_m": height_m,
                    "assumed_nadir": assumed_nadir,
                }
            )
    return placed


def image_map_overlay_url(
    file_key: str,
    *,
    enhance: bool = False,
    projection: str = "mercator",
    night_on_ground: bool = False,
) -> str:
    query = (
        {"key": file_key, "projection": projection}
        | ({"enhance": "1"} if enhance else {})
        | ({"ground": "1"} if night_on_ground else {})
    )
    return f"{IMAGE_MAP_OVERLAY_PATH}?{urlencode(query)}"


def register_image_map_routes(app: FastAPI, data_dir: Path) -> None:
    """Register `GET {IMAGE_MAP_OVERLAY_PATH}?key=...&projection=...
    [&enhance=1][&ground=1]`: an image reprojected onto one of the
    `PROJECTIONS`' maps (see `reproject`), optionally after
    `downlinked_files.enhance_night_image`, and with `ground` a night image
    on the ground rather than the aurora's layer;
    and `GET {POLAR_CRS_JS_PATH}`, the polar maps' Leaflet CRS.
    """

    def overlay(
        key: str,
        enhance: bool = False,  # noqa: FBT001, FBT002 -- a query parameter
        projection: str = "mercator",
        ground: bool = False,  # noqa: FBT001, FBT002 -- a query parameter
    ) -> Response:
        if projection not in PROJECTIONS:
            raise HTTPException(
                status_code=422, detail=f"No projection {projection!r}."
            )
        path = data_dir / step_11_pipeline.DOWNLINKED_FILES_OUTPUT_FILENAME
        if not path.exists():
            raise HTTPException(status_code=404, detail="Run step_11 first.")
        rows = (
            pl.scan_parquet(path)
            .filter(
                (pl.col("file_key") == key) & pl.col("preview_media_type").is_not_null()
            )
            .select(
                "file_timestamp",
                "file_metadata",
                pl.coalesce("preview_image", "data").alias("image"),
            )
            .collect()
        )
        if rows.is_empty():
            raise HTTPException(status_code=404, detail=f"No image {key!r}.")
        row = rows.row(0, named=True)
        time = row["file_timestamp"]
        # As the gallery decides day and night.
        sun_elevation = downlinked_files.sun_elevations_deg(data_dir, [time])[0]
        geometry = _geometry(
            _load_tle_history(data_dir),
            time,
            row["file_metadata"],
            sun_elevation,
            night_on_ground=ground,
        )
        bounds = geometry and footprint_bounds(geometry[0], geometry[1], projection)
        if geometry is None or bounds is None:
            raise HTTPException(status_code=404, detail="Can't place this image.")
        image = row["image"]
        try:
            if enhance:
                image = downlinked_files.enhance_night_image(image)
            png = reproject(image, geometry[0], geometry[1], bounds, projection)
        except Exception as e:
            logger.debug(f"Can't reproject {key!r}: {type(e).__name__}: {e}")
            raise HTTPException(
                status_code=422, detail="Image can't be decoded."
            ) from e
        return Response(
            png,
            media_type="image/png",
            # Regenerated (if at all) only by the next pipeline run.
            headers={"Cache-Control": "private, max-age=300"},
        )

    # `add_api_route` rather than `@app.get(...)` -- see
    # `export_raw.register_raw_export_route`.
    app.add_api_route(IMAGE_MAP_OVERLAY_PATH, overlay, methods=["GET"])
    app.add_api_route(
        POLAR_CRS_JS_PATH,
        lambda: Response(
            _POLAR_CRS_JS,
            media_type="text/javascript",
            headers={"Cache-Control": "public, max-age=3600"},
        ),
        methods=["GET"],
    )
