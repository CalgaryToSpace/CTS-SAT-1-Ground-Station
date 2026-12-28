"""ADCS pointing math: tracking-controller targets and look angles (WGS84).

`CTS1+adcs_set_tracking_controller_target_reference(lon,lat,alt)` takes the
target's *geocentric* latitude (not the geodetic latitude maps and GPS use)
and its altitude above the *equatorial radius* (not above the ellipsoid);
`tracking_target` converts a map point to those, and `tracked_point` back.
"""

from __future__ import annotations

__all__ = [
    "EMISSION_HEIGHT_KM",
    "SUN_TRACKING_MODE_COMMAND",
    "TRACKING_MODE_COMMAND",
    "WGS84_A_M",
    "WGS84_B_M",
    "ecef_to_lat_lon_deg",
    "elevation_deg",
    "geodetic_to_ecef_m",
    "horizon_off_nadir_deg",
    "off_nadir_deg",
    "ray_to_ellipsoid_m",
    "tracked_point",
    "tracking_reference_command",
    "tracking_target",
    "up_vector",
]

import math
from typing import Final

import numpy as np

from cts1_mo_tools.cts1_decode_satnogs_packets import ecef_to_geodetic

WGS84_A_M: Final = 6_378_137.0
"""Equatorial radius (m)."""
WGS84_F: Final = 1 / 298.257223563
WGS84_E2: Final = WGS84_F * (2 - WGS84_F)
"""First eccentricity squared."""
WGS84_B_M: Final = WGS84_A_M * math.sqrt(1 - WGS84_E2)
"""Polar radius (m)."""

TRACKING_MODE_COMMAND: Final = "CTS1+adcs_attitude_control_mode(7,0)"
"""Point the camera at the tracking-controller target."""
SUN_TRACKING_MODE_COMMAND: Final = "CTS1+adcs_attitude_control_mode(6,0)"

EMISSION_HEIGHT_KM: Final = {"aurora": 110.0, "steve": 200.0}
"""Height of the layer to aim at: green aurora / picket fence, and the middle
of a STEVE ribbon."""


def geodetic_to_ecef_m(
    lat_deg: float | np.ndarray, lon_deg: float | np.ndarray, h_m: float | np.ndarray
) -> np.ndarray:
    """Earth-fixed (x, y, z) in metres (along the last axis) of geodetic points."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = WGS84_A_M / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    rxy = (n + h_m) * np.cos(lat)
    return np.stack(
        [
            rxy * np.cos(lon),
            rxy * np.sin(lon),
            (n * (1 - WGS84_E2) + h_m) * np.sin(lat),
        ],
        axis=-1,
    )


def ecef_to_lat_lon_deg(ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Geodetic latitude and longitude of Earth-fixed points (along the last
    axis; Bowring's one-step formula: well under 0.01 deg off near the
    ground)."""
    x, y, z = ecef[..., 0], ecef[..., 1], ecef[..., 2]
    p = np.hypot(x, y)
    a, b, e2 = WGS84_A_M, WGS84_B_M, WGS84_E2
    theta = np.arctan2(z * a, p * b)
    ep2 = e2 / (1 - e2)
    lat = np.arctan2(z + ep2 * b * np.sin(theta) ** 3, p - e2 * a * np.cos(theta) ** 3)
    return np.degrees(lat), np.degrees(np.arctan2(y, x))


def ray_to_ellipsoid_m(
    origin_m: np.ndarray, dirs: np.ndarray, height_m: float = 0.0
) -> np.ndarray:
    """Where rays from `origin_m` along unit `dirs` (broadcast along the last
    axis) first meet the WGS84 ellipsoid raised `height_m`, Earth-fixed (NaN
    where they miss it)."""
    # As an ellipsoid of (a + h, b + h), scaled to a unit sphere.
    radii = np.array([WGS84_A_M, WGS84_A_M, WGS84_B_M]) + height_m
    o, d = origin_m / radii, dirs / radii
    a = np.sum(d * d, axis=-1)
    b = 2 * np.sum(d * o, axis=-1)
    c = np.sum(o * o, axis=-1) - 1
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore"):
        dist = (-b - np.sqrt(disc)) / (2 * a)
    dist = np.where((disc < 0) | (dist <= 0), np.nan, dist)
    return origin_m + dist[..., None] * dirs


def tracking_target(
    lat_deg: float, lon_deg: float, h_m: float
) -> tuple[float, float, float]:
    """`(lon, geocentric lat, altitude above the equatorial radius in m)` of
    the geodetic point -- what the tracking-reference command takes.

    On the ellipsoid (h = 0) the latitude is atan((1 - e^2) tan lat): 53.5 ->
    53.32 deg. Above it, it's the elevated point's own (differing from that by
    under 0.003 deg at aurora heights).
    """
    x, y, z = (float(v) for v in geodetic_to_ecef_m(lat_deg, lon_deg, h_m))
    rxy = math.hypot(x, y)
    return lon_deg, math.degrees(math.atan2(z, rxy)), math.hypot(rxy, z) - WGS84_A_M


def tracked_point(
    lon_deg: float, lat_gc_deg: float, alt_m: float
) -> tuple[float, float, float]:
    """`tracking_target`'s inverse: the geodetic (lat, lon, height above the
    ellipsoid in m) of a tracking reference."""
    r, lat, lon = WGS84_A_M + alt_m, math.radians(lat_gc_deg), math.radians(lon_deg)
    return ecef_to_geodetic(
        r * math.cos(lat) * math.cos(lon),
        r * math.cos(lat) * math.sin(lon),
        r * math.sin(lat),
    )


def tracking_reference_command(
    lat_deg: float, lon_deg: float, h_m: float, decimals: int = 2
) -> str:
    """The command to track the geodetic point (lat, lon, h m above the
    ellipsoid) once in tracking mode (`TRACKING_MODE_COMMAND`)."""
    lon, lat_gc, alt = tracking_target(lat_deg, lon_deg, h_m)
    return (
        "CTS1+adcs_set_tracking_controller_target_reference("
        f"{lon:.{decimals}f},{lat_gc:.{decimals}f},{alt:.0f})"
    )


def up_vector(lat_deg: float | np.ndarray, lon_deg: float | np.ndarray) -> np.ndarray:
    """Unit vector(s) straight up (along the ellipsoid normal) at geodetic points."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = np.sum(a * b, axis=-1) / (
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    )
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def off_nadir_deg(sat_m: np.ndarray, target_m: np.ndarray) -> np.ndarray:
    """How far from straight down (towards Earth's centre) the satellite at
    `sat_m` looks to see `target_m` (Earth-fixed, m): 0 overhead, up to the
    horizon's `horizon_off_nadir_deg`."""
    return _angle_deg(-sat_m, target_m - sat_m)


def elevation_deg(
    target_m: np.ndarray, lat_deg: float, lon_deg: float, sat_m: np.ndarray
) -> np.ndarray:
    """The satellite's elevation above the horizon, seen from the target."""
    return 90 - _angle_deg(up_vector(lat_deg, lon_deg), sat_m - target_m)


def horizon_off_nadir_deg(altitude_km: float) -> float:
    """Off-nadir angle of the horizon from `altitude_km` (spherical Earth)."""
    r = WGS84_A_M / 1000
    return math.degrees(math.asin(r / (r + altitude_km)))
