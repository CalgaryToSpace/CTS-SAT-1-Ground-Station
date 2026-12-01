"""3D view of the satellite's estimated attitude and body rates.

A 3U CubeSat (10 x 10 x 34 cm) drawn in the orbit reference frame, rotated
by the ADCS-estimated roll/pitch/yaw, with the estimated body angular rates
drawn as an arrow (the angular velocity vector) plus per-axis readouts.
`AttitudePlayer` wraps that view with playback controls, stepping through
every extended beacon in a time window.

Frames:
    - Orbit frame: +X = ram (along-track velocity), +Z = nadir, +Y = orbit
      anti-normal (right-handed). The scene is z-up, so orbit coordinates
      are mapped into the scene with `_ORBIT_TO_SCENE` = diag(1, -1, -1):
      ram stays +x, nadir becomes down, and orbit normal (-Y orbit, the
      orbital angular momentum direction r x v) becomes +y.
    - Body frame: at zero attitude, it coincides with the orbit frame. The
      3U long axis is body +X, so the +X 1U face (the one with the slit)
      points into ram. The slit runs along body Y, so it's horizontal
      (perpendicular to nadir) at zero attitude.
    - Euler angles are applied as a 2-1-3 (pitch, then roll, then yaw)
      intrinsic sequence: R_orbit_from_body = Ry(pitch) @ Rx(roll) @ Rz(yaw).
      2-1-3 fits the measured vs. IGRF-modeled magnetic field far better
      than 3-2-1 (~3° vs ~14° median error where the two orders disagree).

Scene units are decimetres (1 unit = 10 cm = 1U), which keeps the default
camera near-plane comfortably out of the way.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = ["AttitudePlayer", "AttitudeView", "Pacing"]

import bisect
import math
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson
from nicegui import run, ui

from cts1_mo_tools.time_str import duration_str

from . import data as beacon_data

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from nicegui import events
    from nicegui.elements.scene.scene_object3d import Object3D

Matrix = list[list[float]]
Vector = tuple[float, float, float]

_ORBIT_TO_SCENE: Matrix = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]

_HALF_LENGTH = 1.7  # 34 cm / 2, in decimetres
_HALF_WIDTH = 0.5  # 10 cm / 2

_BODY_COLOR = "#9aa4ad"
_FRONT_FACE_COLOR = "#d5dade"
_SLIT_COLOR = "#0b0d10"
_PANEL_COLOR = "#1f3a68"
_AXIS_COLORS = {"x": "#ef4444", "y": "#22c55e", "z": "#3b82f6"}
_RATE_COLOR = "#facc15"
_ORBIT_AXIS_COLOR = "#94a3b8"

_LABEL_STYLE = (
    "color: #f8fafc; font-size: 11px; background: rgba(15, 23, 42, 0.7); "
    "padding: 1px 5px; border-radius: 3px; white-space: nowrap;"
)

_SCENE_WIDTH = 640
_SCENE_HEIGHT = 440

# Quasar's expansion slide transition is 300ms; wait it out before asking
# three.js to re-measure (see `AttitudeView._on_expand`).
_EXPAND_TRANSITION_SEC = 0.4


def _matmul(a: Matrix, b: Matrix) -> Matrix:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)
    ]


def _rot_x(angle_rad: float) -> Matrix:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _rot_y(angle_rad: float) -> Matrix:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def _rot_z(angle_rad: float) -> Matrix:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def scene_from_body(roll_deg: float, pitch_deg: float, yaw_deg: float) -> Matrix:
    """Rotation taking body-frame vectors into scene coordinates (2-1-3
    Euler sequence -- see the module docstring).
    """
    orbit_from_body = _matmul(
        _rot_y(math.radians(pitch_deg)),
        _matmul(_rot_x(math.radians(roll_deg)), _rot_z(math.radians(yaw_deg))),
    )
    return _matmul(_ORBIT_TO_SCENE, orbit_from_body)


def _align_y_to(direction: Vector) -> Matrix:
    """A rotation taking local +Y onto `direction` (three.js cylinders are
    built along +Y, so this is what points an arrow).
    """
    norm = math.sqrt(sum(c * c for c in direction))
    y = [c / norm for c in direction]
    # Any reference not parallel to `y` works for building the basis.
    ref = [1.0, 0.0, 0.0] if abs(y[0]) < 0.9 else [0.0, 0.0, 1.0]  # noqa: PLR2004
    dot = sum(r * c for r, c in zip(ref, y, strict=True))
    x = [r - dot * c for r, c in zip(ref, y, strict=True)]
    x_norm = math.sqrt(sum(c * c for c in x))
    x = [c / x_norm for c in x]
    z = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ]
    return [[x[i], y[i], z[i]] for i in range(3)]


def _arrow(
    scene: ui.scene,
    direction: Vector,
    length: float,
    color: str,
    *,
    radius: float = 0.03,
) -> Object3D:
    """An arrow from the current parent's origin along `direction`."""
    head_length = min(0.3, length * 0.3)
    shaft_length = length - head_length
    with scene.group().rotate_R(_align_y_to(direction)) as arrow:
        scene.cylinder(radius, radius, shaft_length, radial_segments=12).move(
            0, shaft_length / 2, 0
        ).material(color)
        scene.cylinder(0, radius * 3, head_length, radial_segments=16).move(
            0, shaft_length + head_length / 2, 0
        ).material(color)
    return arrow


# The rate arrow's head is a fixed size; only its shaft stretches with the
# rate (`_rate_arrow_length` never drops below ~2.2, so `_arrow`'s
# `min(0.3, length * 0.3)` head length is always 0.3 anyway).
_RATE_ARROW_RADIUS = 0.04
_RATE_HEAD_LENGTH = 0.3


def _rate_arrow_length(rate_norm_deg_per_sec: float) -> float:
    """Log-scaled so both a slow drift (~0.1 deg/s) and a tumble (~tens of
    deg/s) read sensibly without the arrow leaving the view. The floor is
    past the body's furthest corner (~1.8), so the arrow always pokes out
    of the satellite whatever direction it points.
    """
    return min(3.6, 2.2 + 0.9 * math.log10(1.0 + rate_norm_deg_per_sec))


def _fmt(value: float | None, unit: str) -> str:
    return "?" if value is None else f"{value:+.2f}{unit}"


def _mode(row: dict[str, Any] | None, column: str) -> str:
    value = row.get(column) if row else None
    return "?" if value is None else str(value)


_READOUT_NAMES = (
    "Roll",
    "Pitch",
    "Yaw",
    "ωx",
    "ωy",
    "ωz",
    "Estimation mode",
    "Control mode",
)


class AttitudeView:
    """A collapsible panel holding the 3D scene plus a numeric readout.

    Built once per page; `update(row)` re-poses it in place, so a periodic
    refresh doesn't reset whatever camera angle the user has orbited to.
    """

    def __init__(self) -> None:
        with ui.expansion(
            "Attitude & Body Rates", value=False, on_value_change=self._on_expand
        ).classes("w-full border rounded") as self.container:
            self._caption = ui.label().classes("text-caption text-grey")
            with ui.row().classes("w-full gap-6 items-start flex-wrap"):
                with ui.scene(
                    width=_SCENE_WIDTH,
                    height=_SCENE_HEIGHT,
                    grid=False,
                    camera=ui.scene.perspective_camera(fov=45),
                    background_color="#0f172a",
                    # `ui.scene` leaves its own element unsized and lets the
                    # canvas size it -- which `_on_expand` can't undo once
                    # the canvas has been zeroed. Pinning the element means
                    # it measures the intended size as soon as it's shown.
                ).style(f"width: {_SCENE_WIDTH}px; height: {_SCENE_HEIGHT}px") as (
                    self._scene
                ):
                    self._build_static()
                    self._build_dynamic()
                with ui.column().classes("gap-2"):
                    self._no_attitude = ui.label(
                        "No attitude estimate -- shown at zero attitude."
                    ).classes("text-warning")
                    self._readout: dict[str, ui.label] = {}
                    for name in _READOUT_NAMES:
                        with ui.row().classes("gap-3 items-baseline no-wrap"):
                            ui.label(name).classes("text-caption text-grey w-28")
                            self._readout[name] = ui.label().classes(
                                "text-base font-medium font-mono"
                            )
                    # Off by default: the arrow swings around a lot from frame
                    # to frame, which is distracting during playback.
                    self._show_rate_vector = ui.checkbox(
                        "Show angular velocity vector",
                        value=False,
                        on_change=self._apply_rate_visibility,
                    ).tooltip(
                        "Yellow arrow along the instantaneous rotation axis, "
                        "length log-scaled by the rotation rate."
                    )
                    ui.icon("info_outline", size="sm").classes(
                        "text-grey cursor-help"
                    ).tooltip(
                        "Orbit frame: +X ram, +Z nadir, -Y orbit normal. "
                        "Euler 2-1-3 (pitch, roll, yaw). Body rates drawn in "
                        "body axes; yellow arrow (optional) = angular velocity "
                        "vector (log-scaled). Drag to orbit the camera."
                    )
        self._scene.move_camera(3.4, -4.6, 2.6, 0.3, 0, -0.2, duration=0)

    def _on_expand(self, e: events.ValueChangeEventArguments) -> None:
        """Re-measure the scene whenever the panel opens.

        `ui.scene` sizes its renderer and camera from its element's client
        box, which is 0x0 while the panel is collapsed (its content is
        `display: none`), and it only re-measures on a window resize. Built
        collapsed, it would otherwise stay a 0x0 (i.e. invisible) canvas
        forever.
        """
        if not e.value:
            return
        with self.container:
            ui.timer(
                _EXPAND_TRANSITION_SEC,
                lambda: self._scene.run_method("resize"),
                once=True,
            )

    def _build_static(self) -> None:
        scene = self._scene

        # Orbit reference axes, fixed in the scene.
        _arrow(scene, (1, 0, 0), 3.2, _ORBIT_AXIS_COLOR, radius=0.015)
        scene.text("Ram", _LABEL_STYLE).move(3.45, 0, 0)
        _arrow(scene, (0, 0, -1), 2.4, _ORBIT_AXIS_COLOR, radius=0.015)
        scene.text("Nadir", _LABEL_STYLE).move(0, 0, -2.65)
        _arrow(scene, (0, 1, 0), 2.4, _ORBIT_AXIS_COLOR, radius=0.015)
        scene.text("Orbit normal", _LABEL_STYLE).move(0, 2.65, 0)

        # The satellite body, in body coordinates.
        with scene.group() as self._body:
            scene.box(2 * _HALF_LENGTH, 2 * _HALF_WIDTH, 2 * _HALF_WIDTH).material(
                _BODY_COLOR
            )
            # One solar panel per 1U segment on each long face.
            for x_center in (-1.0, 0.0, 1.0):
                for sign in (-1, 1):
                    offset = sign * (_HALF_WIDTH + 0.01)
                    scene.box(0.92, 0.02, 0.8).move(x_center, offset, 0).material(
                        _PANEL_COLOR
                    )
                    scene.box(0.92, 0.8, 0.02).move(x_center, 0, offset).material(
                        _PANEL_COLOR
                    )
            # Ram-facing 1U face, with the horizontal (body-Y) slit.
            scene.box(0.02, 0.96, 0.96).move(_HALF_LENGTH + 0.01, 0, 0).material(
                _FRONT_FACE_COLOR
            )
            scene.box(0.03, 0.7, 0.08).move(_HALF_LENGTH + 0.025, 0, 0).material(
                _SLIT_COLOR
            )

            # Body axes.
            for axis, direction, length in (
                ("x", (1, 0, 0), 2.6),
                ("y", (0, 1, 0), 1.4),
                ("z", (0, 0, 1), 1.4),
            ):
                _arrow(scene, direction, length, _AXIS_COLORS[axis], radius=0.02)

    def _build_dynamic(self) -> None:
        """The per-frame objects, built once and re-posed by `update`.

        Re-creating them per frame (as an earlier version did) leaks: the
        scene's client-side `delete` never disposes three.js geometries or
        materials, so a long playback piles up GPU memory and gets steadily
        choppier, besides the churn of ~10 create/delete messages a frame.
        """
        scene = self._scene
        with self._body:
            tips = {"x": (2.8, 0, 0), "y": (0, 1.6, 0), "z": (0, 0, 1.6)}
            self._axis_labels = {
                axis: scene.text("", _LABEL_STYLE).move(*tip)
                for axis, tip in tips.items()
            }
            # A unit-length shaft stretched along +Y by `_shaft`'s scale, with
            # the head moved to its tip; `_rate_arrow` points the lot.
            with scene.group() as self._rate_arrow:
                with scene.group() as self._shaft:
                    scene.cylinder(
                        _RATE_ARROW_RADIUS, _RATE_ARROW_RADIUS, 1.0, radial_segments=12
                    ).move(0, 0.5, 0).material(_RATE_COLOR)
                self._head = scene.cylinder(
                    0, _RATE_ARROW_RADIUS * 3, _RATE_HEAD_LENGTH, radial_segments=16
                ).material(_RATE_COLOR)
            self._rate_label = scene.text("", _LABEL_STYLE)
        self._label_text: dict[str, str] = {}
        # Whether the current frame has a rate worth drawing; the arrow is
        # shown only if this and the "Show angular velocity vector" box are
        # both set.
        self._has_rate = False

    def _apply_rate_visibility(self) -> None:
        show = self._has_rate and bool(self._show_rate_vector.value)
        self._rate_arrow.visible(show)
        self._rate_label.visible(show)

    def _set_label_texts(self, texts: dict[Object3D, str]) -> None:
        """Change scene text labels in place. `ui.scene` has no API for this,
        so poke the CSS2D elements directly, and update each object's args
        so a reconnecting client (`init_objects`) gets the current text.
        """
        changed: dict[str, str] = {}
        for obj, text in texts.items():
            if self._label_text.get(obj.id) != text:
                self._label_text[obj.id] = text
                obj.args[0] = text
                changed[obj.id] = text
        if not changed:
            return
        changed_json = orjson.dumps(changed).decode()
        self._scene.client.run_javascript(
            f"const scene = getElement({self._scene.id});"
            f"for (const [id, text] of Object.entries({changed_json})) {{"
            "  const obj = scene?.objects?.get(id);"
            "  if (obj?.element) obj.element.textContent = text;"
            "}"
        )

    def client_ids(self) -> dict[str, Any]:
        """The ids `attitude_player.js` needs to re-pose this view itself:
        scene object ids (for the scene's `rotate`/`move`/...) and NiceGUI
        element ids (for the client-side element store).
        """
        return {
            "scene": self._scene.id,
            "body": self._body.id,
            "rate_arrow": self._rate_arrow.id,
            "shaft": self._shaft.id,
            "head": self._head.id,
            "rate_label": self._rate_label.id,
            "axis_labels": {a: label.id for a, label in self._axis_labels.items()},
            "readout": {name: label.id for name, label in self._readout.items()},
            "caption": self._caption.id,
            "no_attitude": self._no_attitude.id,
            "show_rate_vector": self._show_rate_vector.id,
        }

    def update(self, row: dict[str, Any] | None, caption: str) -> None:
        """Re-pose the model from an extended-beacon `row` (None or missing
        attitude fields leaves it at zero attitude, with a note).
        """
        self._caption.set_text(caption)

        roll = row.get("adcs_estimated_roll_angle_deg") if row else None
        pitch = row.get("adcs_estimated_pitch_angle_deg") if row else None
        yaw = row.get("adcs_estimated_yaw_angle_deg") if row else None
        rates: Sequence[float | None] = (
            [row.get(f"adcs_estimated_rate_{a}_deg_per_sec") for a in "xyz"]
            if row
            else [None, None, None]
        )
        has_attitude = None not in (roll, pitch, yaw)

        self._body.rotate_R(
            scene_from_body(roll or 0.0, pitch or 0.0, yaw or 0.0)
            if has_attitude
            else scene_from_body(0.0, 0.0, 0.0)
        )

        texts: dict[Object3D, str] = {
            label: f"{axis.upper()}  ω{axis} {_fmt(rate, '°/s')}"
            for (axis, label), rate in zip(
                self._axis_labels.items(), rates, strict=True
            )
        }
        norm = (
            math.sqrt(sum(c * c for c in rates))  # type: ignore[operator]
            if None not in rates
            else 0.0
        )
        show_rate = norm > 0.01  # noqa: PLR2004
        if show_rate:
            omega: Vector = (rates[0], rates[1], rates[2])  # type: ignore[assignment]
            length = _rate_arrow_length(norm)
            shaft_length = length - _RATE_HEAD_LENGTH
            self._rate_arrow.rotate_R(_align_y_to(omega))
            self._shaft.scale(1, shaft_length, 1)
            self._head.move(0, shaft_length + _RATE_HEAD_LENGTH / 2, 0)
            self._rate_label.move(*(c / norm * (length + 0.25) for c in omega))
            texts[self._rate_label] = f"ω {norm:.2f}°/s"
        self._has_rate = show_rate
        self._apply_rate_visibility()
        self._set_label_texts(texts)

        self._no_attitude.set_visibility(not has_attitude)
        for name, value in (
            ("Roll", _fmt(roll, "°")),
            ("Pitch", _fmt(pitch, "°")),
            ("Yaw", _fmt(yaw, "°")),
            ("ωx", _fmt(rates[0], " °/s")),
            ("ωy", _fmt(rates[1], " °/s")),
            ("ωz", _fmt(rates[2], " °/s")),
            ("Estimation mode", _mode(row, "adcs_attitude_estimation_mode")),
            ("Control mode", _mode(row, "adcs_control_mode")),
        ):
            self._readout[name].set_text(value)


class Pacing(StrEnum):
    """How playback time maps onto the (irregularly spaced) beacons."""

    PER_BEACON = "Per beacon"
    """Every beacon gets the same screen time, however far apart they were
    received. Smooth to watch; distorts time (a pass and the hours-long gap
    after it each take one frame)."""

    REAL_TIME = "Real time"
    """A playback clock runs at a multiple of real time, showing whichever
    beacon was most recent at that instant. Timing is true to life, so an
    irregular cadence shows up as irregular motion."""


# Per-beacon speeds: frames per second of playback.
_FRAME_RATE_CHOICES: dict[float, str] = {
    1.0: "1 beacon/s",
    2.0: "2 beacons/s",
    5.0: "5 beacons/s",
    10.0: "10 beacons/s",
    20.0: "20 beacons/s",
    50.0: "50 beacons/s",
    100.0: "100 beacons/s",
}
# Real-time speeds: seconds of satellite time per second of playback.
_TIME_SCALE_CHOICES: dict[float, str] = {
    1.0: "1x (real time)",
    10.0: "10x",
    20.0: "20x",
    30.0: "30x",
    50.0: "50x",
    60.0: "60x (1 min/s)",
    100.0: "100x",
    300.0: "300x (5 min/s)",
    3600.0: "3600x (1 h/s)",
}
_DEFAULT_FRAME_RATE = 20.0
_DEFAULT_TIME_SCALE = 3600.0

# Real-time mode (in `attitude_player.js`) ticks at a fixed rate and
# advances the clock by however much wall time actually elapsed, so a slow
# tick doesn't slow playback.
_REAL_TIME_TICK_SEC = 0.1
# "Skip gaps": no frame is held on screen longer than this -- once it has
# been, the clock jumps straight to the next beacon. So the hours between
# passes don't mean minutes of a frozen frame, while shorter waits keep
# their true (scaled) length and a longer gap never plays shorter than a
# shorter one.
_MAX_HOLD_SEC = 1.5


# How long to wait for the browser to report where playback stopped before
# falling back to the frame playback started from.
_PAUSE_SYNC_TIMEOUT_SEC = 5.0

_PLAYER_JS = Path(__file__).with_name("attitude_player.js").read_text()


def _to_epoch(t: datetime) -> float:
    """Seconds since the epoch, taking a naive `t` as UTC (see `_from_epoch`)."""
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).timestamp()


def _from_epoch(seconds: float, like: datetime) -> datetime:
    """Inverse of `_to_epoch`, naive or aware to match `like`."""
    t = datetime.fromtimestamp(seconds, like.tzinfo or UTC)
    return t if like.tzinfo else t.replace(tzinfo=None)


class AttitudePlayer:
    """`AttitudeView` plus playback: a scrubber over every extended beacon
    in a selectable window, play/pause, stepping, speed, and a `Pacing`
    mode.

    Frames are the beacons themselves -- no interpolation between them.
    Extended beacons arrive in bursts during passes with hours-long gaps in
    between, and slerping across a gap would invent an attitude history
    that was never measured. The caption shows each frame's gap to the
    previous one instead, so a jump across a gap is obvious.

    Playback runs in the browser (`attitude_player.js`): pressing play
    sends every frame in the window at once, and the client re-poses the
    view itself, so a dropped request can't stall or stutter it. While
    playing, the server only forwards control changes (seek, speed,
    pacing); when playback stops it asks the client where it got to and
    re-renders that frame server-side, which re-syncs every element.

    `reload()` (called on the page's periodic refresh) re-queries the
    window, keeping the current frame by timestamp -- or, if the scrubber
    is parked on the newest frame, following the newest one as new
    beacons arrive. A reload that lands mid-playback is held until
    playback stops.
    """

    def __init__(
        self,
        path: Path,
        window_choices: dict[str, float],
        default_window: str,
        format_time: Callable[[datetime], str],
    ) -> None:
        self._path = path
        self._window_choices = window_choices
        self._hours = window_choices[default_window]
        self._format_time = format_time
        self._frames: list[dict[str, Any]] = []
        self._times: list[datetime] = []
        self._index = 0
        self._showing_fallback = False

        self._pacing = Pacing.REAL_TIME
        self._speed = _DEFAULT_TIME_SCALE
        # Real-time mode: the satellite-time instant being shown.
        self._clock: datetime | None = None
        self._playing = False
        # A reload that arrived mid-playback, applied once playback stops.
        self._pending: tuple[list[dict[str, Any]], bool] | None = None

        ui.add_head_html(f"<script>{_PLAYER_JS}</script>")
        self._view = AttitudeView()
        self._client = self._view.container.client
        with self._view.container:
            with ui.row().classes("w-full items-center gap-1 flex-wrap"):
                ui.select(
                    list(window_choices),
                    value=default_window,
                    label="Playback window",
                    on_change=lambda e: self._set_window(e.value),
                ).classes("w-40 mr-2")
                ui.button(icon="first_page", on_click=lambda: self._jump(0)).props(
                    "flat round"
                ).tooltip("Oldest")
                ui.button(icon="skip_previous", on_click=lambda: self._step(-1)).props(
                    "flat round"
                ).tooltip("Previous beacon")
                self._play_button = (
                    ui.button(icon="play_arrow", on_click=self._toggle_play)
                    .props("round")
                    .tooltip("Play / pause")
                )
                ui.button(icon="skip_next", on_click=lambda: self._step(1)).props(
                    "flat round"
                ).tooltip("Next beacon")
                ui.button(
                    icon="last_page", on_click=lambda: self._jump(len(self._frames) - 1)
                ).props("flat round").tooltip("Latest")
                ui.toggle(
                    [p.value for p in Pacing],
                    value=self._pacing.value,
                    on_change=lambda e: self._set_pacing(Pacing(e.value)),
                ).props("dense no-caps").classes("ml-2").tooltip(
                    "Per beacon: every beacon gets equal screen time. "
                    "Real time: a playback clock at a multiple of real time "
                    "(true timing between beacons)."
                )
                self._speed_select = ui.select(
                    _TIME_SCALE_CHOICES,
                    value=self._speed,
                    label="Speed",
                    on_change=self._set_speed,
                ).classes("w-40 ml-2")
                self._skip_gaps = (
                    ui.checkbox(
                        "Skip gaps", value=True, on_change=self._push_client_config
                    )
                    .tooltip(
                        f"Hold each beacon for at most {_MAX_HOLD_SEC:g}s, "
                        "skipping long waits (e.g. between passes)."
                    )
                    .classes("ml-1")
                )
                self._skip_gaps.set_visibility(self._pacing is Pacing.REAL_TIME)
                self._position = ui.label().classes("text-caption text-grey ml-2")
            self._slider = ui.slider(
                min=0, max=1, value=0, on_change=self._on_slider
            ).classes("w-full px-2")

        self._client_ids = {
            **self._view.client_ids(),
            "position": self._position.id,
            "slider": self._slider.id,
            "ended_event": f"cts1_attitude_ended_{self._view.client_ids()['scene']}",
        }
        self._client_ids_json = orjson.dumps(self._client_ids).decode()
        ui.on(self._client_ids["ended_event"], self._on_client_ended)
        self.reload()

    # -- data ---------------------------------------------------------------

    def reload(self) -> None:
        """Re-query the window, keeping the current frame (by timestamp)
        unless parked on the newest frame, in which case follow the newest.

        Blocks the event loop for the query -- prefer `reload_async` from
        anything but the initial page build.
        """
        frames, showing_fallback = self._load_frames(self._hours)
        self._apply_frames(frames, showing_fallback=showing_fallback)

    async def reload_async(self) -> None:
        """`reload`, with the query run off the event loop."""
        loaded = await run.io_bound(self._load_frames, self._hours)
        if loaded is None:  # Only when the server's shutting down.
            return
        if self._playing:
            self._pending = loaded
            return
        frames, showing_fallback = loaded
        self._apply_frames(frames, showing_fallback=showing_fallback)

    def _load_frames(self, hours: float) -> tuple[list[dict[str, Any]], bool]:
        """Blocking: the frames in the last `hours`, and whether they're the
        fallback (newest extended beacon ever) because the window was empty.
        """
        now = beacon_data.round_down_datetime(datetime.now(UTC), timedelta(minutes=5))
        since = now - timedelta(hours=hours)
        frames = beacon_data.load_attitude_window(self._path, since=since).to_dicts()
        if frames:
            return frames, False
        # Nothing in the window: still show the newest extended beacon ever,
        # the same way the summary cards ignore the chart window.
        fallback = beacon_data.latest_beacons(
            self._path, n=1, packet_types=beacon_data.BEACON_EXTENDED_PACKET_TYPES
        ).to_dicts()
        return fallback, True

    def _apply_frames(
        self, frames: list[dict[str, Any]], *, showing_fallback: bool
    ) -> None:
        # Decided here rather than before loading: the user may have moved
        # the scrubber while `reload_async` was waiting on the query.
        at_latest = not self._frames or self._index >= len(self._frames) - 1
        current_time = None if at_latest else self._times[self._index]

        self._frames = frames
        self._showing_fallback = showing_fallback
        self._times = [f[beacon_data.BEACON_TIME_COLUMN] for f in self._frames]

        last = max(len(self._frames) - 1, 0)
        self._slider.props(f"max={max(last, 1)}")
        self._slider.set_enabled(len(self._frames) > 1)
        if current_time is None:
            index = last
        else:
            index = min(bisect.bisect_left(self._times, current_time), last)
        self._seek(index, force=True)

    async def _set_window(self, label: str) -> None:
        self._hours = self._window_choices[label]
        await self._pause()
        await self.reload_async()

    # -- navigation ---------------------------------------------------------

    def _seek(self, index: int, *, force: bool = False) -> None:
        """Move to frame `index`. Every path goes through the slider's value
        so it always reflects the frame shown; `_on_slider` does the render.
        """
        index = max(0, min(index, len(self._frames) - 1))
        if self._slider.value == index:
            if force or index != self._index:
                self._on_frame(index)
        else:
            self._slider.set_value(index)

    def _jump(self, index: int) -> None:
        """Oldest/latest buttons: move there, keep playing if playing."""
        if self._playing:
            self._client_call("seek", index)
        else:
            self._seek(index)

    async def _step(self, delta: int) -> None:
        await self._pause()
        self._seek(self._index + delta)

    def _on_slider(self, e: events.ValueChangeEventArguments) -> None:
        if e.value is None or not self._frames:
            return
        if self._playing:  # The user dragged the scrubber mid-playback.
            self._client_call("seek", int(e.value))
            return
        self._on_frame(int(e.value))

    def _on_frame(self, index: int) -> None:
        self._index = max(0, min(index, len(self._frames) - 1))
        # Keep the real-time clock inside the shown frame's span. A clock the
        # client's playback left inside this frame keeps its sub-frame
        # progress; a manual seek snaps it to the frame.
        if self._frames:
            start = self._times[self._index]
            end = (
                self._times[self._index + 1]
                if self._index + 1 < len(self._times)
                else None
            )
            if self._clock is None or not (
                start <= self._clock and (end is None or self._clock < end)
            ):
                self._clock = start
        self._show()

    # -- playback -----------------------------------------------------------

    def _set_pacing(self, pacing: Pacing) -> None:
        self._pacing = pacing
        if pacing is Pacing.PER_BEACON:
            options, self._speed = _FRAME_RATE_CHOICES, _DEFAULT_FRAME_RATE
        else:
            options, self._speed = _TIME_SCALE_CHOICES, _DEFAULT_TIME_SCALE
        self._speed_select.set_options(options, value=self._speed)
        self._skip_gaps.set_visibility(pacing is Pacing.REAL_TIME)
        self._push_client_config()

    def _set_speed(self, e: events.ValueChangeEventArguments) -> None:
        if e.value is None:
            return
        self._speed = float(e.value)
        self._push_client_config()

    def _client_config(self) -> dict[str, Any]:
        return {
            "pacing": self._pacing.value,
            "speed": self._speed,
            "skipGaps": bool(self._skip_gaps.value),
            "maxHoldSec": _MAX_HOLD_SEC,
            "realTimeTickSec": _REAL_TIME_TICK_SEC,
        }

    def _push_client_config(self) -> None:
        if self._playing:
            self._client_call("configure", self._client_config())

    def _client_call(self, method: str, *args: Any) -> None:
        """Fire-and-forget `cts1Attitude.<method>(sceneId, ...args)`."""
        args_js = "".join(f", {orjson.dumps(a).decode()}" for a in args)
        self._client.run_javascript(
            f"cts1Attitude.{method}({self._client_ids['scene']}{args_js})"
        )

    def _client_frames(self) -> dict[str, list[Any]]:
        """Every frame, column-wise, for `attitude_player.js`: just the
        values its render needs, with the caption pre-formatted.
        """
        rows = self._frames

        def col(name: str) -> list[Any]:
            return [row.get(name) for row in rows]

        return {
            "t": [_to_epoch(t) for t in self._times],
            "roll": col("adcs_estimated_roll_angle_deg"),
            "pitch": col("adcs_estimated_pitch_angle_deg"),
            "yaw": col("adcs_estimated_yaw_angle_deg"),
            "wx": col("adcs_estimated_rate_x_deg_per_sec"),
            "wy": col("adcs_estimated_rate_y_deg_per_sec"),
            "wz": col("adcs_estimated_rate_z_deg_per_sec"),
            "est": [_mode(row, "adcs_attitude_estimation_mode") for row in rows],
            "ctrl": [_mode(row, "adcs_control_mode") for row in rows],
            "caption": [self._caption(i) for i in range(len(rows))],
        }

    async def _toggle_play(self) -> None:
        if self._playing:
            await self._pause()
        else:
            self._play()

    def _play(self) -> None:
        if len(self._frames) <= 1:
            return
        if self._index >= len(self._frames) - 1:
            self._seek(0)  # at the end: play again from the start
        self._playing = True
        self._play_button.props("icon=pause")
        state = {
            **self._client_config(),
            "index": self._index,
            "clock": None if self._clock is None else _to_epoch(self._clock),
        }
        # orjson writes NaN as null, which the client reads as "no value".
        frames_json = orjson.dumps(self._client_frames()).decode()
        self._client.run_javascript(
            f"cts1Attitude.play({self._client_ids_json}, {frames_json}, "
            f"{orjson.dumps(state).decode()})"
        )

    async def _pause(self) -> None:
        """Stop playback, then re-sync to wherever the client got to."""
        if not self._playing:
            return
        self._playing = False
        self._play_button.props("icon=play_arrow")
        try:
            state = await self._client.run_javascript(
                f"return cts1Attitude.pause({self._client_ids['scene']})",
                timeout=_PAUSE_SYNC_TIMEOUT_SEC,
            )
        except TimeoutError:
            state = None  # Fall back to the frame playback started from.
        self._sync_from_client(state)

    def _on_client_ended(self, e: events.GenericEventArguments) -> None:
        """The client's playback reached the last frame and stopped."""
        if not self._playing:
            return
        self._playing = False
        self._play_button.props("icon=play_arrow")
        self._sync_from_client(e.args)

    def _sync_from_client(self, state: Any) -> None:
        """Re-render, server-side, the frame the client stopped on (`state`
        is `{index, clock}` from `attitude_player.js`, or None if unknown).
        That brings every element's server-side state back in line with
        what the client shows. Then apply any reload held during playback.
        """
        index = self._index
        if isinstance(state, dict) and self._frames:
            index = int(state.get("index", index))
            clock = state.get("clock")
            if clock is not None:
                self._clock = _from_epoch(float(clock), self._times[0])
        self._seek(index, force=True)
        if self._pending is not None:
            (frames, showing_fallback), self._pending = self._pending, None
            self._apply_frames(frames, showing_fallback=showing_fallback)

    # -- rendering ----------------------------------------------------------

    def _caption(self, index: int) -> str:
        beacon_time = self._times[index]
        caption = f"From extended beacon at {self._format_time(beacon_time)}"
        if self._showing_fallback:
            caption += " -- none in the playback window, showing the latest"
        elif index > 0:
            gap = beacon_time - self._times[index - 1]
            caption += f" -- {duration_str(gap)} after the previous frame"
        return caption

    def _show(self) -> None:
        if not self._frames:
            self._view.update(None, "No extended beacon packets decoded yet.")
            self._position.set_text("")
            return

        self._view.update(self._frames[self._index], self._caption(self._index))
        self._position.set_text(f"Frame {self._index + 1} of {len(self._frames)}")
