"""Projecting camera images onto a map, for the web UI's Image Map page: where
each pixel of a picam image looked, from the satellite's position (SGP4 from
source step 1's TLE history at the image's `file_timestamp`) and its attitude (the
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
over 20 images). That fit doesn't constrain yaw's sign (yaw is under 4 deg in
every image so far), but simple_sat_ops' check against the ADCS's own logs does,
and agrees with the order and signs here: 0.13 deg median off the logged
quaternions, over 551 records (its src/orbit/attitude.h). The picture is also
turned `CAMERA_ROTATION_DEG` about the boresight, and its roll offset by
`ROLL_OFFSET_DEG`, both measured from landmarks (see those constants).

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
    "DIPOLE_POLE_LAT_LON_DEG",
    "FOCAL_PX",
    "GEOGRAPHIC_POLE_LAT_LON_DEG",
    "IMAGE_MAP_OVERLAY_PATH",
    "POLAR_CRS_JS_PATH",
    "POLAR_HALF_EXTENT_M",
    "PROJECTIONS",
    "ROLL_OFFSET_DEG",
    "Camera",
    "CaptureLook",
    "camera_at",
    "capture_look",
    "footprint_bounds",
    "grid_lines",
    "image_map_overlay_url",
    "lat_lon_about_pole_deg",
    "lines_in_view",
    "load_map_images",
    "polar_lat_lon_deg",
    "polar_xy_m",
    "register_image_map_routes",
    "reproject",
]

import io
from dataclasses import dataclass
from datetime import timedelta
from itertools import pairwise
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
from cts1_mo_tools.cts1_decode_satnogs_packets import ecef_to_geodetic
from cts1_mo_tools.cts1_processing_pipeline import orbit
from cts1_mo_tools.cts1_processing_pipeline.source_step_1_fetch_tle_history import (
    pipeline as source_step_1_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_7_reassemble_downlinked_files import (
    pipeline as step_7_pipeline,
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
"""Fitted in Sat-1-Photos' docs/picam-calibration.md (60.9 deg diagonal)."""
# The picture's turn about the boresight, from right toward down, beyond what
# the ADCS's yaw says: fitted to landmarks (Mauritius and Reunion in four
# 2026-11-22 frames: 11-13 deg; Calgary and Red Deer, 2026-12-07: 8 deg;
# coastlines at yaw ~0 in 2026-12-11 and -23 frames: 4.5-7.5 deg). Cause
# unknown; not yaw's sign (flipping it triples the misfit). It grows with
# |yaw| (or roll -- the frames so far can't tell which), about -5.6 deg + 2.2
# x yaw; this constant suits the yawed frames and over-turns yaw ~0 ones by
# ~4 deg. shortcut: 9 frames, all |yaw| < 4 deg; refit with clear frames of
# large yaw.
CAMERA_ROTATION_DEG = -10.0
# Added to the ADCS's roll: the camera looks this much further left of the
# track than the roll says. From the 2026-12-23 moonlit coastline frames at
# nadir in mode 5 (34.6 km left at 505 km: 3.9 deg); the tracking frames' 20-30
# km agree. Roll bias in the ADCS estimate or camera tilt -- a constant either
# way. shortcut: 11 frames; refit as more come.
ROLL_OFFSET_DEG = 3.9
WIDTH_PX, HEIGHT_PX = 640, 480

AURORA_HEIGHT_M = pointing.EMISSION_HEIGHT_KM["aurora"] * 1000

# The longest side of an overlay: about the camera's own resolution.
OVERLAY_MAX_PX = 1024
# Web Mercator's limit, and how far an off-nadir frame's footprint is cut off
# (its pixels past the horizon never meet the layer, and those just under it
# stretch for thousands of km).
_MAX_LAT_DEG = 85.0
_MAX_RANGE_M = 2_500_000.0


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
    roll += np.radians(ROLL_OFFSET_DEG)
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
    points = pointing.ray_to_ellipsoid_m(camera.position, dirs, height_m)
    far = np.linalg.norm(points - camera.position, axis=1) > _MAX_RANGE_M
    points[far] = np.nan
    return points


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


# The geomagnetic (centred dipole) north pole, from IGRF-14's 2025 g10, g11,
# h11 (-29350.0, -1410.3, 4545.5 nT). shortcut: a dipole is a few degrees off
# AACGM over Canada, and the pole drifts ~0.05 deg/yr; use aacgmv2 if
# auroral-boundary work needs better.
DIPOLE_POLE_LAT_LON_DEG = (80.79, -72.76)
GEOGRAPHIC_POLE_LAT_LON_DEG = (90.0, 0.0)
# Grid lines (about either pole): the finest of these steps that keeps them
# `_MIN_LINE_SPACING_PX` apart on screen, up to `_LINES_EACH_SIDE` of them each
# side of the view's centre (so zooming in doesn't draw the whole globe at
# 1 deg), and only up to `_MAX_LINE_LATITUDE_DEG` from the equator.
_LAT_STEPS_DEG = (1, 2, 5, 10)
_LON_STEPS_DEG = (1, 2, 5, 10, 15, 30)
_MIN_LINE_SPACING_PX = 100
_LINES_EACH_SIDE = 25
_MAX_LINE_LATITUDE_DEG = 80
# A polar map's lines: its hemisphere's, from this far from the equator.
_POLAR_MIN_LINE_LATITUDE_DEG = 10
_M_PER_DEG = 111_195.0
# Metres a pixel at zoom 0: Web Mercator's at the equator (256 px tiles), and
# the polar maps' (as in polar_crs.js).
_MERCATOR_ZOOM0_M_PER_PX = 156_543.03
_POLAR_ZOOM0_M_PER_PX = 8192.0


def _pole_axes(pole_lat_lon_deg: tuple[float, float]) -> np.ndarray:
    """Rows: unit vectors (Earth-fixed) of the frame with z at the pole and
    y along geographic z cross it, so longitude 0 is on the meridian through
    both poles, on the geographic south pole's side: the geomagnetic (MAG)
    frame's convention. The geographic pole's frame is the Earth-fixed one."""
    pole_lat, pole_lon = np.radians(pole_lat_lon_deg)
    z = np.array(
        [
            np.cos(pole_lat) * np.cos(pole_lon),
            np.cos(pole_lat) * np.sin(pole_lon),
            np.sin(pole_lat),
        ]
    )
    y = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(y) < 1e-9:  # noqa: PLR2004
        return np.eye(3)
    y /= np.linalg.norm(y)
    return np.array([np.cross(y, z), y, z])


def lat_lon_about_pole_deg(
    lat_deg: float, lon_deg: float, pole_lat_lon_deg: tuple[float, float]
) -> tuple[float, float]:
    """A point's latitude and longitude about a pole (taking its own latitude
    as geocentric): its dipole magnetic ones about `DIPOLE_POLE_LAT_LON_DEG`."""
    lat, lon = np.radians([lat_deg, lon_deg])
    point = np.array(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )
    x, y, z = _pole_axes(pole_lat_lon_deg)
    return (
        float(np.degrees(np.arcsin(np.clip(point @ z, -1, 1)))),
        float(np.degrees(np.arctan2(point @ y, point @ x))),
    )


def _step(steps_deg: tuple[int, ...], m_per_deg: float, m_per_px: float) -> int:
    return next(
        (s for s in steps_deg if s * m_per_deg >= _MIN_LINE_SPACING_PX * m_per_px),
        steps_deg[-1],
    )


def _around(middle_deg: float, step: int) -> range:
    middle = round(middle_deg / step) * step
    return range(
        middle - _LINES_EACH_SIDE * step, middle + _LINES_EACH_SIDE * step + 1, step
    )


def lines_in_view(
    projection: str,
    center: tuple[float, float],
    zoom: float,
    pole_lat_lon_deg: tuple[float, float],
) -> set[tuple[str, int]]:
    """The grid lines about the pole to draw on a map at this Leaflet centre
    (polar: [northing, easting]) and zoom, as ("lat" or "lon", degrees; a
    longitude in -179..180): closer together the further it's zoomed in."""
    if projection in _POLAR:
        lat, lon = polar_lat_lon_deg(
            np.array(center[1]), np.array(center[0]), projection
        )
        lat, lon = float(lat), float(lon)
        m_per_px = _POLAR_ZOOM0_M_PER_PX / 2**zoom
    else:
        lat, lon = center
        m_per_px = _MERCATOR_ZOOM0_M_PER_PX * np.cos(np.radians(lat)) / 2**zoom
    lat_about, lon_about = lat_lon_about_pole_deg(lat, lon, pole_lat_lon_deg)
    k = np.sign(_POLAR[projection][0]) if projection in _POLAR else 0
    lats = {
        m
        for m in _around(lat_about, _step(_LAT_STEPS_DEG, _M_PER_DEG, m_per_px))
        if abs(m) <= _MAX_LINE_LATITUDE_DEG
        and (not k or k * m >= _POLAR_MIN_LINE_LATITUDE_DEG)
    }
    # Meridians close in toward the pole: spaced for the view's latitude.
    lon_m_per_deg = _M_PER_DEG * np.cos(
        np.radians(min(abs(lat_about), _MAX_LINE_LATITUDE_DEG))
    )
    lons = {
        (m + 179) % 360 - 179
        for m in _around(lon_about, _step(_LON_STEPS_DEG, lon_m_per_deg, m_per_px))
    }
    return {("lat", m) for m in lats} | {("lon", m) for m in lons}


def grid_lines(
    projection: str,
    lines: list[tuple[str, int]],
    pole_lat_lon_deg: tuple[float, float],
) -> list[tuple[tuple[str, int], list[list[list[float]]]]]:
    """Each of `lines` (as from `lines_in_view`) as Leaflet latlng segments:
    [lat, lon] on "mercator" (split at the antimeridian), [northing, easting]
    on a polar map (give it its hemisphere's latitudes only)."""
    x, y, z = _pole_axes(pole_lat_lon_deg)
    around = np.radians(np.arange(0, 361, 2))
    k = np.sign(_POLAR[projection][0]) if projection in _POLAR else 0
    meridian = np.radians(
        k * np.arange(_POLAR_MIN_LINE_LATITUDE_DEG, _MAX_LINE_LATITUDE_DEG + 1)
        if k
        else np.arange(-_MAX_LINE_LATITUDE_DEG, _MAX_LINE_LATITUDE_DEG + 1)
    )
    out: list[tuple[tuple[str, int], list[list[list[float]]]]] = []
    for axis, value in lines:
        if axis == "lat":
            phi, lam = np.full_like(around, np.radians(value)), around
        else:
            phi, lam = meridian, np.full_like(meridian, np.radians(value))
        p = (
            np.cos(phi)[:, None] * (np.cos(lam)[:, None] * x + np.sin(lam)[:, None] * y)
            + np.sin(phi)[:, None] * z
        )
        # Geocentric taken as geodetic: under 0.2 deg off, well within the dipole's.
        lat = np.degrees(np.arcsin(np.clip(p[:, 2], -1, 1)))
        lon = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
        if k:
            east, north = polar_xy_m(lat, lon, projection)
            out.append(((axis, value), [np.column_stack([north, east]).tolist()]))
            continue
        breaks = np.flatnonzero(np.abs(np.diff(lon)) > 180) + 1  # noqa: PLR2004
        segments = np.split(np.column_stack([lat, lon]), breaks)
        out.append(((axis, value), [s.tolist() for s in segments if len(s) > 1]))
    return out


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
    lat, lon = pointing.ecef_to_lat_lon_deg(points)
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
    centre = pointing.ecef_to_lat_lon_deg(points.mean(axis=0, keepdims=True))[1][0]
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


def _adcs(metadata_json: str | None) -> dict[str, Any]:
    """The ADCS's state in an image's metadata ({} if it has none)."""
    if metadata_json is None:
        return {}
    adcs = cast("dict[str, Any]", orjson.loads(metadata_json)).get("adcs")
    return cast("dict[str, Any]", adcs) if isinstance(adcs, dict) else {}


def _rpy_deg(metadata_json: str | None) -> tuple[float, float, float] | None:
    """The ADCS's (roll, pitch, yaw) from an image's metadata, if it has them."""
    rpy = _adcs(metadata_json).get("rpy_deg")
    if not (isinstance(rpy, list) and len(cast("list[Any]", rpy)) == 3):  # noqa: PLR2004
        return None
    roll, pitch, yaw = (float(a) for a in cast("list[Any]", rpy))
    return roll, pitch, yaw


def _load_tle_history(data_dir: Path) -> pl.DataFrame:
    path = data_dir / source_step_1_pipeline.OUTPUT_FILENAME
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


# ADCS control modes that point the camera at the tracking target.
_TARGET_TRACKING_MODES = (7, 15)

# Geodetic latitude and longitude (deg), and height above the ellipsoid (m).
Point = tuple[float, float, float]


def _target(metadata_json: str | None) -> Point | None:
    """The point the ADCS was tracking, if it was in a target-tracking mode."""
    adcs = _adcs(metadata_json)
    target = adcs.get("target")
    if adcs.get("ctrl_mode") not in _TARGET_TRACKING_MODES or not isinstance(
        target, dict
    ):
        return None
    target = cast("dict[str, Any]", target)
    if "err" in target:
        return None
    return pointing.tracked_point(target["lon_deg"], target["lat_deg"], target["alt_m"])


@dataclass(frozen=True, slots=True)
class CaptureLook:
    """Where the satellite was for an image, and where it looked."""

    satellite: Point
    has_attitude: bool
    # Where the picture's centre meets the ground, by the ADCS's attitude; None
    # without one, or if it's past the horizon.
    centre: Point | None
    # And by night, where it meets the aurora's layer.
    aurora_centre: Point | None
    target: Point | None
    # How far (deg) ahead of straight down the camera looked along the track, and
    # to its left; None without an attitude.
    ahead_left_deg: tuple[float, float] | None
    # The picture's edges on the ground, the top one first, each a list of
    # points; the parts past the horizon (or `_MAX_RANGE_M`) are left out.
    edges: list[list[Point]]
    # The ground track up to `time`, and on from it.
    track_before: list[Point]
    track_after: list[Point]


def _edges(camera: Camera) -> list[list[Point]]:
    """See `CaptureLook.edges`."""
    right, bottom = WIDTH_PX - 1, HEIGHT_PX - 1
    corners = [(0, 0), (right, 0), (right, bottom), (0, bottom), (0, 0)]
    edges: list[list[Point]] = []
    for (u0, v0), (u1, v1) in pairwise(corners):
        points = _ray_to_layer(
            camera, np.linspace(u0, u1, 33), np.linspace(v0, v1, 33), 0.0
        )
        seen = points[~np.isnan(points[:, 0])]
        lat, lon = pointing.ecef_to_lat_lon_deg(seen)
        edges.append([(float(a), float(b), 0.0) for a, b in zip(lat, lon, strict=True)])
    return edges


_TRACK_STEPS_S = range(0, 301, 15)


def _track(tle_history: pl.DataFrame, time: datetime, direction: int) -> list[Point]:
    """The ground track from `time`, for 5 min on (`direction` 1) or back (-1)."""
    times = [time + timedelta(seconds=direction * s) for s in _TRACK_STEPS_S]
    track = orbit.ephemeris(tle_history, times).drop_nulls("tle_epoch")
    return [
        (lat, lon, 0.0)
        for lat, lon in track.select("latitude_deg", "longitude_deg").iter_rows()
    ]


def capture_look(
    data_dir: Path,
    time: datetime | None,
    metadata_json: str | None,
    sun_elevation_deg: float | None,
) -> CaptureLook | None:
    """None without a time or a TLE before it."""
    tle_history = _load_tle_history(data_dir)
    geometry = _geometry(tle_history, time, metadata_json, sun_elevation_deg)
    if time is None or geometry is None:
        return None
    camera, height_m, assumed_nadir = geometry
    rpy = _rpy_deg(metadata_json)

    def centre_at(layer_m: float) -> Point | None:
        x, y, z = pointing.ray_to_ellipsoid_m(camera.position, camera.bore, layer_m)
        if assumed_nadir or np.isnan(x):
            return None
        return ecef_to_geodetic(float(x), float(y), float(z))

    sat_x, sat_y, sat_z = camera.position
    return CaptureLook(
        satellite=ecef_to_geodetic(float(sat_x), float(sat_y), float(sat_z)),
        has_attitude=not assumed_nadir,
        centre=centre_at(0.0),
        aurora_centre=centre_at(height_m) if height_m else None,
        target=_target(metadata_json),
        ahead_left_deg=None if rpy is None else (rpy[1], rpy[0] + ROLL_OFFSET_DEG),
        edges=[] if assumed_nadir else _edges(camera),
        track_before=_track(tle_history, time, -1),
        track_after=_track(tle_history, time, 1),
    )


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
        path = data_dir / step_7_pipeline.DOWNLINKED_FILES_OUTPUT_FILENAME
        if not path.exists():
            raise HTTPException(status_code=404, detail="Run step_7 first.")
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
