import math

import numpy as np
from cts1_mo_tools import adcs_pointing as p


def _close(a: float | np.ndarray, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - b) <= tol


def test_tracking_target_examples() -> None:
    # The surface conversion: atan((1 - e^2) tan lat).
    lon, lat_gc, _ = p.tracking_target(53.5, -113.5, 0)
    assert lon == -113.5
    assert _close(lat_gc, 53.32, 0.005)
    assert _close(
        lat_gc,
        math.degrees(math.atan((1 - p.WGS84_E2) * math.tan(math.radians(53.5)))),
    )
    # Altitude above the equatorial radius, for the aurora and STEVE heights.
    assert _close(p.tracking_target(53.5, 0, 110e3)[2], 96_200, 100)
    assert _close(p.tracking_target(53.5, 0, 200e3)[2], 186_200, 100)
    assert p.tracking_reference_command(76.32, 87.84, 110e3) == (
        "CTS1+adcs_set_tracking_controller_target_reference(87.84,76.23,89821)"
    )


def test_look_angles() -> None:
    target = p.geodetic_to_ecef_m(0, 0, 0)
    overhead = p.geodetic_to_ecef_m(0, 0, 500e3)
    assert _close(p.off_nadir_deg(overhead, target), 0, 1e-6)
    assert _close(p.elevation_deg(target, 0, 0, overhead), 90, 1e-6)
    # Far enough round, the place is at the horizon -- and then below it.
    edge = p.geodetic_to_ecef_m(0, 21.9, 500e3)
    assert _close(p.off_nadir_deg(edge, target), p.horizon_off_nadir_deg(500), 0.5)
    assert p.elevation_deg(target, 0, 0, p.geodetic_to_ecef_m(0, 30, 500e3)) < 0
    # Vectorised over satellite positions.
    many = p.geodetic_to_ecef_m(np.zeros(3), np.array([0, 5, 10]), 500e3)
    assert np.all(np.diff(p.off_nadir_deg(many, target)) > 0)


def test_tracked_point_inverts_tracking_target() -> None:
    for point in ((53.5, -113.5, 0.0), (76.32, 87.84, 110e3), (-60.0, 179.0, 200e3)):
        lat, lon, h_m = p.tracked_point(*p.tracking_target(*point))
        assert _close(lat, point[0], 1e-6)
        assert _close(lon, point[1], 1e-6)
        assert _close(h_m, point[2], 0.1)
    # As in an image's metadata: aimed at the aurora's layer.
    lat, _, h_m = p.tracked_point(-8.69, 65.33, 92326)
    assert _close(lat, 65.47, 0.01)
    assert _close(h_m, 110e3, 100)


def test_roll_response() -> None:
    """The two-command +30 deg roll's figures, from its write-up."""
    kick = p.roll_response([(0, 120), (6, 30)], [6, 8, 10, 20, 40])
    assert [round(roll) for roll, _ in kick] == [18, 24, 28, 32, 31]
    direct = p.roll_response([(0, 30)], [5, 10, 20, 30, 60])
    assert [round(roll) for roll, _ in direct] == [4, 10, 20, 25, 29]
