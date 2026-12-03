"""Qt/SDL operator-input runtime with no turret-side policy.

The runtime has one responsibility: sample configured physical inputs and expose a
normalized action snapshot.  It deliberately does not choose a turret control
mode or send motion commands; those decisions belong to the control owner.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from ctypes import create_string_buffer
from dataclasses import dataclass
from enum import Enum
from time import monotonic_ns
from typing import Protocol

from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtGui import QKeyEvent, QKeySequence, QMouseEvent
from PyQt6.QtWidgets import QApplication

from navmin.config.models import (
    AxisDirection,
    HatDirection,
    InputActionBindingsConfig,
    InputBindingConfig,
    JoystickAxisBindingConfig,
    JoystickButtonBindingConfig,
    JoystickHatBindingConfig,
    KeyboardKeyBindingConfig,
    MouseButtonBindingConfig,
    OperatorInputConfig,
)

LOGGER = logging.getLogger(__name__)

_POLL_INTERVAL_MS = 20
_DEVICE_REFRESH_INTERVAL_NS = 500_000_000
_DIGITAL_PRESS_THRESHOLD = 0.60
_DIGITAL_RELEASE_THRESHOLD = 0.40
_CAPTURE_AXIS_THRESHOLD = 0.60


class OperatorInputAction(Enum):
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"
    TOGGLE_CONTROL_MODE = "toggle-control-mode"
    CROSSHAIR_ACTION = "crosshair-action"
    AIM_POINT_TOGGLE = "aim-point-toggle"
    AIM_POINT_LEFT = "aim-point-left"
    AIM_POINT_RIGHT = "aim-point-right"
    AIM_POINT_UP = "aim-point-up"
    AIM_POINT_DOWN = "aim-point-down"
    TOGGLE_RECORDING = "toggle-recording"
    TOGGLE_MOTOR = "toggle-motor"
    TOGGLE_TURRET_MODE = "toggle-turret-mode"
    EMERGENCY_STOP = "emergency-stop"
    PREDICTION_HORIZON_DECREASE = "prediction-horizon-decrease"
    PREDICTION_HORIZON_INCREASE = "prediction-horizon-increase"
    CYCLE_CAMERA = "cycle-camera"


_MOVEMENT_ACTIONS = (
    OperatorInputAction.LEFT,
    OperatorInputAction.RIGHT,
    OperatorInputAction.UP,
    OperatorInputAction.DOWN,
)
_DIGITAL_ACTIONS = (
    OperatorInputAction.TOGGLE_CONTROL_MODE,
    OperatorInputAction.CROSSHAIR_ACTION,
    OperatorInputAction.AIM_POINT_TOGGLE,
    OperatorInputAction.AIM_POINT_LEFT,
    OperatorInputAction.AIM_POINT_RIGHT,
    OperatorInputAction.AIM_POINT_UP,
    OperatorInputAction.AIM_POINT_DOWN,
    OperatorInputAction.TOGGLE_RECORDING,
    OperatorInputAction.TOGGLE_MOTOR,
    OperatorInputAction.TOGGLE_TURRET_MODE,
    OperatorInputAction.EMERGENCY_STOP,
    OperatorInputAction.PREDICTION_HORIZON_DECREASE,
    OperatorInputAction.PREDICTION_HORIZON_INCREASE,
    OperatorInputAction.CYCLE_CAMERA,
)
_PASSIVE_AIM_ACTIONS = (
    OperatorInputAction.AIM_POINT_TOGGLE,
    OperatorInputAction.AIM_POINT_LEFT,
    OperatorInputAction.AIM_POINT_RIGHT,
    OperatorInputAction.AIM_POINT_UP,
    OperatorInputAction.AIM_POINT_DOWN,
)


@dataclass(frozen=True)
class JoystickDeviceState:
    """One current joystick sample in normalized SDL-independent form."""

    guid: str
    name: str
    axes: tuple[float, ...]
    buttons: tuple[bool, ...]
    hats: tuple[frozenset[HatDirection], ...]


@dataclass(frozen=True)
class OperatorInputSnapshot:
    """Normalized current action state produced by one 50 Hz poll."""

    timestamp_ns: int
    enabled: bool
    left: float = 0.0
    right: float = 0.0
    up: float = 0.0
    down: float = 0.0
    toggle_control_mode_pressed: bool = False
    crosshair_action_pressed: bool = False
    toggle_control_mode_activated: bool = False
    crosshair_action_activated: bool = False
    aim_point_toggle_pressed: bool = False
    aim_point_left_pressed: bool = False
    aim_point_right_pressed: bool = False
    aim_point_up_pressed: bool = False
    aim_point_down_pressed: bool = False
    aim_point_toggle_activated: bool = False
    aim_point_left_activated: bool = False
    aim_point_right_activated: bool = False
    aim_point_up_activated: bool = False
    aim_point_down_activated: bool = False
    toggle_recording_pressed: bool = False
    toggle_motor_pressed: bool = False
    toggle_turret_mode_pressed: bool = False
    emergency_stop_pressed: bool = False
    prediction_horizon_decrease_pressed: bool = False
    prediction_horizon_increase_pressed: bool = False
    cycle_camera_pressed: bool = False
    toggle_recording_activated: bool = False
    toggle_motor_activated: bool = False
    toggle_turret_mode_activated: bool = False
    emergency_stop_activated: bool = False
    prediction_horizon_decrease_activated: bool = False
    prediction_horizon_increase_activated: bool = False
    cycle_camera_activated: bool = False
    connected_joysticks: tuple[tuple[str, str], ...] = ()
    joystick_backend_ok: bool = True

    @property
    def horizontal(self) -> float:
        return self.right - self.left

    @property
    def vertical(self) -> float:
        return self.up - self.down


class JoystickBackend(Protocol):
    def poll(self) -> tuple[JoystickDeviceState, ...]: ...

    def close(self) -> None: ...


@dataclass
class _OpenJoystick:
    handle: object
    guid: str
    name: str


class SdlJoystickBackend:
    """Small SDL2 polling backend; no SDL window, audio or rendering subsystems."""

    def __init__(
        self,
        *,
        clock_ns: Callable[[], int] = monotonic_ns,
        sdl_module: object | None = None,
    ) -> None:
        self._clock_ns = clock_ns
        self._sdl = sdl_module or importlib.import_module("sdl2")
        self._opened: dict[int, _OpenJoystick] = {}
        self._next_refresh_ns = 0
        self._closed = False
        self._initialized_here = False
        self._previous_event_state: int | None = None

        was_init = int(self._sdl.SDL_WasInit(self._sdl.SDL_INIT_JOYSTICK))
        if not (was_init & int(self._sdl.SDL_INIT_JOYSTICK)):
            if int(self._sdl.SDL_InitSubSystem(self._sdl.SDL_INIT_JOYSTICK)) != 0:
                raise RuntimeError(f"SDL joystick init failed: {self._sdl_error()}")
            self._initialized_here = True
        self._previous_event_state = int(
            self._sdl.SDL_JoystickEventState(self._sdl.SDL_QUERY)
        )
        self._sdl.SDL_JoystickEventState(self._sdl.SDL_IGNORE)
        self._refresh_devices(force=True)

    def poll(self) -> tuple[JoystickDeviceState, ...]:
        if self._closed:
            return ()
        self._sdl.SDL_PumpEvents()
        self._sdl.SDL_JoystickUpdate()
        self._remove_detached()
        self._refresh_devices()
        states: list[JoystickDeviceState] = []
        for instance_id in sorted(self._opened):
            item = self._opened[instance_id]
            handle = item.handle
            if not self._attached(handle):
                continue
            axes = tuple(
                self._normalize_axis(int(self._sdl.SDL_JoystickGetAxis(handle, index)))
                for index in range(max(0, int(self._sdl.SDL_JoystickNumAxes(handle))))
            )
            buttons = tuple(
                bool(self._sdl.SDL_JoystickGetButton(handle, index))
                for index in range(max(0, int(self._sdl.SDL_JoystickNumButtons(handle))))
            )
            hats = tuple(
                self._hat_directions(int(self._sdl.SDL_JoystickGetHat(handle, index)))
                for index in range(max(0, int(self._sdl.SDL_JoystickNumHats(handle))))
            )
            states.append(
                JoystickDeviceState(
                    guid=item.guid,
                    name=item.name,
                    axes=axes,
                    buttons=buttons,
                    hats=hats,
                )
            )
        return tuple(states)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for item in tuple(self._opened.values()):
            self._sdl.SDL_JoystickClose(item.handle)
        self._opened.clear()
        if self._previous_event_state is not None:
            self._sdl.SDL_JoystickEventState(self._previous_event_state)
        if self._initialized_here:
            self._sdl.SDL_QuitSubSystem(self._sdl.SDL_INIT_JOYSTICK)

    def _refresh_devices(self, *, force: bool = False) -> None:
        now_ns = self._clock_ns()
        if not force and now_ns < self._next_refresh_ns:
            return
        self._next_refresh_ns = now_ns + _DEVICE_REFRESH_INTERVAL_NS
        count = int(self._sdl.SDL_NumJoysticks())
        if count < 0:
            raise RuntimeError(f"SDL joystick enumeration failed: {self._sdl_error()}")
        for device_index in range(count):
            instance_id = int(self._sdl.SDL_JoystickGetDeviceInstanceID(device_index))
            if instance_id < 0 or instance_id in self._opened:
                continue
            handle = self._sdl.SDL_JoystickOpen(device_index)
            if not handle:
                LOGGER.warning(
                    "SDL could not open joystick index %s: %s",
                    device_index,
                    self._sdl_error(),
                )
                continue
            guid = self._device_guid(device_index)
            name = self._decode_name(self._sdl.SDL_JoystickName(handle))
            self._opened[instance_id] = _OpenJoystick(handle, guid, name)

    def _remove_detached(self) -> None:
        for instance_id, item in tuple(self._opened.items()):
            if self._attached(item.handle):
                continue
            self._sdl.SDL_JoystickClose(item.handle)
            del self._opened[instance_id]
            self._next_refresh_ns = 0

    def _attached(self, handle: object) -> bool:
        return bool(self._sdl.SDL_JoystickGetAttached(handle))

    def _device_guid(self, device_index: int) -> str:
        guid = self._sdl.SDL_JoystickGetDeviceGUID(device_index)
        buffer = create_string_buffer(64)
        self._sdl.SDL_JoystickGetGUIDString(guid, buffer, len(buffer))
        return buffer.value.decode("ascii", errors="replace")

    def _sdl_error(self) -> str:
        return self._decode_name(self._sdl.SDL_GetError()) or "unknown SDL error"

    @staticmethod
    def _decode_name(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        raw = getattr(value, "value", value)
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)

    @staticmethod
    def _normalize_axis(value: int) -> float:
        if value < 0:
            return max(-1.0, value / 32768.0)
        return min(1.0, value / 32767.0) if value else 0.0

    def _hat_directions(self, value: int) -> frozenset[HatDirection]:
        directions: set[HatDirection] = set()
        if value & int(self._sdl.SDL_HAT_LEFT):
            directions.add(HatDirection.LEFT)
        if value & int(self._sdl.SDL_HAT_RIGHT):
            directions.add(HatDirection.RIGHT)
        if value & int(self._sdl.SDL_HAT_UP):
            directions.add(HatDirection.UP)
        if value & int(self._sdl.SDL_HAT_DOWN):
            directions.add(HatDirection.DOWN)
        return frozenset(directions)


class _NullJoystickBackend:
    def poll(self) -> tuple[JoystickDeviceState, ...]:
        return ()

    def close(self) -> None:
        return None


class OperatorInputRuntime(QObject):
    """Poll physical inputs at 50 Hz and normalize them into configured actions."""

    def __init__(
        self,
        *,
        config: OperatorInputConfig,
        on_snapshot: Callable[[OperatorInputSnapshot], None] | None = None,
        joystick_backend: JoystickBackend | None = None,
        joystick_backend_factory: Callable[[], JoystickBackend] = SdlJoystickBackend,
        clock_ns: Callable[[], int] = monotonic_ns,
        parent: QObject | None = None,
        start_timer: bool = True,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._on_snapshot = on_snapshot
        self._clock_ns = clock_ns
        self._keyboard_down: set[str] = set()
        self._mouse_down: set[str] = set()
        self._digital_latches: dict[OperatorInputAction, bool] = {
            action: False for action in _DIGITAL_ACTIONS
        }
        self._previous_digital: dict[OperatorInputAction, bool] = {
            action: False for action in _DIGITAL_ACTIONS
        }
        self._backend_ok = True
        self._backend_owned = joystick_backend is None
        if joystick_backend is None:
            if config.enabled:
                try:
                    joystick_backend = joystick_backend_factory()
                except (ImportError, OSError, RuntimeError) as exc:
                    LOGGER.error("Joystick backend unavailable: %s", exc)
                    joystick_backend = _NullJoystickBackend()
                    self._backend_ok = False
            else:
                joystick_backend = _NullJoystickBackend()
        self._joystick_backend = joystick_backend
        self._joystick_backend_factory = joystick_backend_factory
        self._closed = False
        self._auto_start_timer = start_timer
        self._capture_callback: (
            Callable[[InputBindingConfig | None], None] | None
        ) = None
        self._capture_baseline: dict[tuple[str, str], JoystickDeviceState] = {}
        self._known_joysticks: tuple[tuple[str, str], ...] | None = None
        self._neutral_required = False
        self._event_filter_installed = False
        self._latest = self._neutral_snapshot(enabled=config.enabled)

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(_POLL_INTERVAL_MS)
        self._timer.timeout.connect(self.poll_once)
        self._install_event_filter()
        if start_timer:
            self._timer.start()

    @property
    def latest_snapshot(self) -> OperatorInputSnapshot:
        return self._latest

    @property
    def poll_interval_ms(self) -> int:
        return _POLL_INTERVAL_MS

    @property
    def config(self) -> OperatorInputConfig:
        return self._config

    @property
    def capture_active(self) -> bool:
        return self._capture_callback is not None

    def begin_capture(
        self, callback: Callable[[InputBindingConfig | None], None]
    ) -> None:
        """Capture one physical input; ``None`` means operator cancellation."""
        if self._closed:
            raise RuntimeError("operator input runtime is closed")
        if self.capture_active:
            self.cancel_capture()
        self._ensure_backend()
        self._install_event_filter()
        baseline: tuple[JoystickDeviceState, ...] = ()
        try:
            baseline = self._joystick_backend.poll()
            self._backend_ok = not (
                self._backend_owned
                and isinstance(self._joystick_backend, _NullJoystickBackend)
            )
        except (OSError, RuntimeError) as exc:
            LOGGER.error("Joystick capture baseline failed: %s", exc)
            self._backend_ok = False
        self._capture_baseline = {
            (state.guid, state.name): state for state in baseline
        }
        self._clear_transient_input()
        self._capture_callback = callback
        self._publish(self._neutral_snapshot(enabled=self._config.enabled))
        if self._auto_start_timer and not self._timer.isActive():
            self._timer.start()

    def cancel_capture(self) -> None:
        if self.capture_active:
            self._finish_capture(None)

    def apply_config(self, config: OperatorInputConfig) -> None:
        if self._closed:
            raise RuntimeError("operator input runtime is closed")
        was_enabled = self._config.enabled
        self._config = config
        if not config.enabled and not self.capture_active:
            self._clear_transient_input()
            self._release_owned_backend()
            self._install_event_filter()
            if self._auto_start_timer and not self._timer.isActive():
                self._timer.start()
            self.poll_once()
            return
        if config.enabled and not was_enabled:
            # Inputs held while extended input was disabled must not become an
            # immediate manual-motion command when it is re-enabled.
            self._clear_transient_input()
            self._ensure_backend()
            self._install_event_filter()
            if self._auto_start_timer and not self._timer.isActive():
                self._timer.start()
        self.poll_once()

    def poll_once(self) -> OperatorInputSnapshot:
        if self._closed:
            return self._latest
        if not self._config.enabled and not self.capture_active:
            snapshot = self._passive_aim_snapshot()
            self._publish(snapshot)
            return snapshot

        joystick_states: tuple[JoystickDeviceState, ...]
        try:
            joystick_states = self._joystick_backend.poll()
            self._backend_ok = not (
                self._backend_owned
                and isinstance(self._joystick_backend, _NullJoystickBackend)
            )
        except (OSError, RuntimeError) as exc:
            LOGGER.error("Joystick poll failed: %s", exc)
            joystick_states = ()
            self._backend_ok = False

        connected_joysticks = tuple(
            (state.guid, state.name) for state in joystick_states
        )
        previous_joysticks = self._known_joysticks
        if (
            previous_joysticks is not None
            and connected_joysticks
            and connected_joysticks != previous_joysticks
        ):
            self._neutral_required = True
        self._known_joysticks = connected_joysticks

        if self.capture_active:
            self._capture_from_joystick(joystick_states)
            snapshot = self._neutral_snapshot(
                enabled=self._config.enabled,
                connected_joysticks=connected_joysticks,
            )
            self._publish(snapshot)
            return snapshot

        if self._neutral_required:
            if self._bound_joystick_input_active(joystick_states):
                snapshot = self._neutral_snapshot(
                    enabled=self._config.enabled,
                    connected_joysticks=connected_joysticks,
                )
                self._publish(snapshot)
                return snapshot
            self._neutral_required = False

        values = {
            action: self._action_value(action, joystick_states)
            for action in _MOVEMENT_ACTIONS
        }
        digital_pressed = {
            action: self._digital_action_pressed(action, joystick_states)
            for action in _DIGITAL_ACTIONS
        }
        activated = {
            action: digital_pressed[action] and not self._previous_digital[action]
            for action in _DIGITAL_ACTIONS
        }
        self._previous_digital.update(digital_pressed)
        snapshot = OperatorInputSnapshot(
            timestamp_ns=self._clock_ns(),
            enabled=True,
            left=values[OperatorInputAction.LEFT],
            right=values[OperatorInputAction.RIGHT],
            up=values[OperatorInputAction.UP],
            down=values[OperatorInputAction.DOWN],
            toggle_control_mode_pressed=digital_pressed[
                OperatorInputAction.TOGGLE_CONTROL_MODE
            ],
            crosshair_action_pressed=digital_pressed[
                OperatorInputAction.CROSSHAIR_ACTION
            ],
            toggle_control_mode_activated=activated[
                OperatorInputAction.TOGGLE_CONTROL_MODE
            ],
            crosshair_action_activated=activated[
                OperatorInputAction.CROSSHAIR_ACTION
            ],
            aim_point_toggle_pressed=digital_pressed[
                OperatorInputAction.AIM_POINT_TOGGLE
            ],
            aim_point_left_pressed=digital_pressed[OperatorInputAction.AIM_POINT_LEFT],
            aim_point_right_pressed=digital_pressed[
                OperatorInputAction.AIM_POINT_RIGHT
            ],
            aim_point_up_pressed=digital_pressed[OperatorInputAction.AIM_POINT_UP],
            aim_point_down_pressed=digital_pressed[OperatorInputAction.AIM_POINT_DOWN],
            aim_point_toggle_activated=activated[
                OperatorInputAction.AIM_POINT_TOGGLE
            ],
            aim_point_left_activated=activated[OperatorInputAction.AIM_POINT_LEFT],
            aim_point_right_activated=activated[OperatorInputAction.AIM_POINT_RIGHT],
            aim_point_up_activated=activated[OperatorInputAction.AIM_POINT_UP],
            aim_point_down_activated=activated[OperatorInputAction.AIM_POINT_DOWN],
            toggle_recording_pressed=digital_pressed[
                OperatorInputAction.TOGGLE_RECORDING
            ],
            toggle_motor_pressed=digital_pressed[OperatorInputAction.TOGGLE_MOTOR],
            toggle_turret_mode_pressed=digital_pressed[
                OperatorInputAction.TOGGLE_TURRET_MODE
            ],
            emergency_stop_pressed=digital_pressed[OperatorInputAction.EMERGENCY_STOP],
            prediction_horizon_decrease_pressed=digital_pressed[
                OperatorInputAction.PREDICTION_HORIZON_DECREASE
            ],
            prediction_horizon_increase_pressed=digital_pressed[
                OperatorInputAction.PREDICTION_HORIZON_INCREASE
            ],
            cycle_camera_pressed=digital_pressed[OperatorInputAction.CYCLE_CAMERA],
            toggle_recording_activated=activated[
                OperatorInputAction.TOGGLE_RECORDING
            ],
            toggle_motor_activated=activated[OperatorInputAction.TOGGLE_MOTOR],
            toggle_turret_mode_activated=activated[
                OperatorInputAction.TOGGLE_TURRET_MODE
            ],
            emergency_stop_activated=activated[OperatorInputAction.EMERGENCY_STOP],
            prediction_horizon_decrease_activated=activated[
                OperatorInputAction.PREDICTION_HORIZON_DECREASE
            ],
            prediction_horizon_increase_activated=activated[
                OperatorInputAction.PREDICTION_HORIZON_INCREASE
            ],
            cycle_camera_activated=activated[OperatorInputAction.CYCLE_CAMERA],
            connected_joysticks=connected_joysticks,
            joystick_backend_ok=self._backend_ok,
        )
        self._publish(snapshot)
        return snapshot

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        self._remove_event_filter()
        self._clear_transient_input()
        if self._backend_owned:
            self._joystick_backend.close()

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:
        del watched
        if event is None or self._closed:
            return False
        event_type = event.type()
        if event_type is QEvent.Type.ApplicationDeactivate:
            self._keyboard_down.clear()
            self._mouse_down.clear()
            return False
        if isinstance(event, QKeyEvent) and event_type in {
            QEvent.Type.KeyPress,
            QEvent.Type.KeyRelease,
        }:
            if self.capture_active:
                if event_type is QEvent.Type.KeyPress and not event.isAutoRepeat():
                    if event.key() == Qt.Key.Key_Escape:
                        self._finish_capture(None)
                    else:
                        key = _qt_key_name(event)
                        if key is not None:
                            self._finish_capture(KeyboardKeyBindingConfig(key))
                return True
            key = _qt_key_name(event)
            if key is not None:
                if event_type is QEvent.Type.KeyPress:
                    self._keyboard_down.add(key)
                else:
                    self._keyboard_down.discard(key)
            return False
        if isinstance(event, QMouseEvent) and event_type in {
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonRelease,
        }:
            if self.capture_active:
                if event_type is QEvent.Type.MouseButtonPress:
                    button = _qt_mouse_button_name(event.button())
                    if button is not None:
                        self._finish_capture(MouseButtonBindingConfig(button))
                return True
            button = _qt_mouse_button_name(event.button())
            if button is not None:
                if event_type is QEvent.Type.MouseButtonPress:
                    self._mouse_down.add(button)
                else:
                    self._mouse_down.discard(button)
            return False
        return False

    def _capture_from_joystick(
        self, states: tuple[JoystickDeviceState, ...]
    ) -> None:
        if not self.capture_active:
            return
        for state in states:
            previous = self._capture_baseline.get((state.guid, state.name))
            previous_buttons = () if previous is None else previous.buttons
            for index, pressed in enumerate(state.buttons):
                was_pressed = (
                    index < len(previous_buttons) and previous_buttons[index]
                )
                if pressed and not was_pressed:
                    self._finish_capture(
                        JoystickButtonBindingConfig(state.guid, state.name, index)
                    )
                    return
            previous_hats = () if previous is None else previous.hats
            for index, directions in enumerate(state.hats):
                old = (
                    frozenset()
                    if index >= len(previous_hats)
                    else previous_hats[index]
                )
                for direction in (
                    HatDirection.LEFT,
                    HatDirection.RIGHT,
                    HatDirection.UP,
                    HatDirection.DOWN,
                ):
                    if direction in directions and direction not in old:
                        self._finish_capture(
                            JoystickHatBindingConfig(
                                state.guid, state.name, index, direction
                            )
                        )
                        return
            previous_axes = () if previous is None else previous.axes
            for index, value in enumerate(state.axes):
                old_value = (
                    previous_axes[index] if index < len(previous_axes) else 0.0
                )
                if abs(value) < _CAPTURE_AXIS_THRESHOLD:
                    continue
                if abs(old_value) >= _CAPTURE_AXIS_THRESHOLD:
                    continue
                direction = (
                    AxisDirection.NEGATIVE
                    if value < 0.0
                    else AxisDirection.POSITIVE
                )
                self._finish_capture(
                    JoystickAxisBindingConfig(
                        state.guid, state.name, index, direction
                    )
                )
                return
            self._capture_baseline[(state.guid, state.name)] = state

    def _finish_capture(self, binding: InputBindingConfig | None) -> None:
        callback = self._capture_callback
        if callback is None:
            return
        self._capture_callback = None
        self._capture_baseline.clear()
        self._neutral_required = True
        self._clear_transient_input()
        if not self._config.enabled:
            self._release_owned_backend()
            if self._auto_start_timer and not self._timer.isActive():
                self._timer.start()
        callback(binding)

    def _bound_joystick_input_active(
        self, states: tuple[JoystickDeviceState, ...]
    ) -> bool:
        for action in OperatorInputAction:
            action_bindings = self._action_bindings(action)
            for binding in (action_bindings.binding_1, action_bindings.binding_2):
                if isinstance(
                    binding,
                    (
                        JoystickButtonBindingConfig,
                        JoystickAxisBindingConfig,
                        JoystickHatBindingConfig,
                    ),
                ) and self._binding_value(binding, states) > 0.0:
                    return True
        return False

    def _action_bindings(self, action: OperatorInputAction) -> InputActionBindingsConfig:
        bindings = self._config.bindings
        return {
            OperatorInputAction.LEFT: bindings.left,
            OperatorInputAction.RIGHT: bindings.right,
            OperatorInputAction.UP: bindings.up,
            OperatorInputAction.DOWN: bindings.down,
            OperatorInputAction.TOGGLE_CONTROL_MODE: bindings.toggle_control_mode,
            OperatorInputAction.CROSSHAIR_ACTION: bindings.crosshair_action,
            OperatorInputAction.AIM_POINT_TOGGLE: bindings.aim_point_toggle,
            OperatorInputAction.AIM_POINT_LEFT: bindings.aim_point_left,
            OperatorInputAction.AIM_POINT_RIGHT: bindings.aim_point_right,
            OperatorInputAction.AIM_POINT_UP: bindings.aim_point_up,
            OperatorInputAction.AIM_POINT_DOWN: bindings.aim_point_down,
            OperatorInputAction.TOGGLE_RECORDING: bindings.toggle_recording,
            OperatorInputAction.TOGGLE_MOTOR: bindings.toggle_motor,
            OperatorInputAction.TOGGLE_TURRET_MODE: bindings.toggle_turret_mode,
            OperatorInputAction.EMERGENCY_STOP: bindings.emergency_stop,
            OperatorInputAction.PREDICTION_HORIZON_DECREASE: (
                bindings.prediction_horizon_decrease
            ),
            OperatorInputAction.PREDICTION_HORIZON_INCREASE: (
                bindings.prediction_horizon_increase
            ),
            OperatorInputAction.CYCLE_CAMERA: bindings.cycle_camera,
        }[action]

    def _action_value(
        self,
        action: OperatorInputAction,
        joystick_states: tuple[JoystickDeviceState, ...],
    ) -> float:
        bindings = self._action_bindings(action)
        return max(
            self._binding_value(bindings.binding_1, joystick_states),
            self._binding_value(bindings.binding_2, joystick_states),
        )

    def _digital_action_pressed(
        self,
        action: OperatorInputAction,
        joystick_states: tuple[JoystickDeviceState, ...],
    ) -> bool:
        value = self._action_value(action, joystick_states)
        current = self._digital_latches[action]
        if current:
            current = value > _DIGITAL_RELEASE_THRESHOLD
        else:
            current = value >= _DIGITAL_PRESS_THRESHOLD
        self._digital_latches[action] = current
        return current

    def _binding_value(
        self,
        binding: InputBindingConfig | None,
        joystick_states: tuple[JoystickDeviceState, ...],
    ) -> float:
        if binding is None:
            return 0.0
        if isinstance(binding, KeyboardKeyBindingConfig):
            return 1.0 if _normalize_key_name(binding.key) in self._keyboard_down else 0.0
        if isinstance(binding, MouseButtonBindingConfig):
            return 1.0 if binding.button.lower() in self._mouse_down else 0.0
        state = _matching_joystick(binding.device_guid, binding.device_name, joystick_states)
        if state is None:
            return 0.0
        if isinstance(binding, JoystickButtonBindingConfig):
            if binding.button >= len(state.buttons):
                return 0.0
            return 1.0 if state.buttons[binding.button] else 0.0
        if isinstance(binding, JoystickAxisBindingConfig):
            if binding.axis >= len(state.axes):
                return 0.0
            axis = state.axes[binding.axis]
            directed = -axis if binding.direction is AxisDirection.NEGATIVE else axis
            return _apply_deadzone(max(0.0, directed), self._config.deadzone)
        if isinstance(binding, JoystickHatBindingConfig):
            if binding.hat >= len(state.hats):
                return 0.0
            return 1.0 if binding.direction in state.hats[binding.hat] else 0.0
        return 0.0

    def _passive_aim_snapshot(self) -> OperatorInputSnapshot:
        digital_pressed = {
            action: self._digital_action_pressed(action, ())
            for action in _PASSIVE_AIM_ACTIONS
        }
        activated = {
            action: digital_pressed[action] and not self._previous_digital[action]
            for action in _PASSIVE_AIM_ACTIONS
        }
        self._previous_digital.update(digital_pressed)
        return OperatorInputSnapshot(
            timestamp_ns=self._clock_ns(),
            enabled=False,
            aim_point_toggle_pressed=digital_pressed[
                OperatorInputAction.AIM_POINT_TOGGLE
            ],
            aim_point_left_pressed=digital_pressed[OperatorInputAction.AIM_POINT_LEFT],
            aim_point_right_pressed=digital_pressed[
                OperatorInputAction.AIM_POINT_RIGHT
            ],
            aim_point_up_pressed=digital_pressed[OperatorInputAction.AIM_POINT_UP],
            aim_point_down_pressed=digital_pressed[OperatorInputAction.AIM_POINT_DOWN],
            aim_point_toggle_activated=activated[
                OperatorInputAction.AIM_POINT_TOGGLE
            ],
            aim_point_left_activated=activated[OperatorInputAction.AIM_POINT_LEFT],
            aim_point_right_activated=activated[OperatorInputAction.AIM_POINT_RIGHT],
            aim_point_up_activated=activated[OperatorInputAction.AIM_POINT_UP],
            aim_point_down_activated=activated[OperatorInputAction.AIM_POINT_DOWN],
            joystick_backend_ok=self._backend_ok,
        )

    def _release_owned_backend(self) -> None:
        if not self._backend_owned:
            return
        self._joystick_backend.close()
        self._joystick_backend = _NullJoystickBackend()
        self._backend_ok = True

    def _ensure_backend(self) -> None:
        if not isinstance(self._joystick_backend, _NullJoystickBackend):
            return
        if self._backend_owned:
            try:
                self._joystick_backend = self._joystick_backend_factory()
            except (ImportError, OSError, RuntimeError) as exc:
                LOGGER.error("Joystick backend unavailable: %s", exc)
                self._backend_ok = False
                return
        self._backend_ok = True

    def _install_event_filter(self) -> None:
        if self._event_filter_installed:
            return
        application = QApplication.instance()
        if application is None:
            raise RuntimeError("QApplication must exist before OperatorInputRuntime")
        application.installEventFilter(self)
        self._event_filter_installed = True

    def _remove_event_filter(self) -> None:
        if not self._event_filter_installed:
            return
        application = QApplication.instance()
        if application is not None:
            application.removeEventFilter(self)
        self._event_filter_installed = False

    def _clear_transient_input(self) -> None:
        self._keyboard_down.clear()
        self._mouse_down.clear()
        for action in _DIGITAL_ACTIONS:
            self._digital_latches[action] = False
            self._previous_digital[action] = False

    def _neutral_snapshot(
        self,
        *,
        enabled: bool,
        connected_joysticks: tuple[tuple[str, str], ...] = (),
    ) -> OperatorInputSnapshot:
        return OperatorInputSnapshot(
            timestamp_ns=self._clock_ns(),
            enabled=enabled,
            connected_joysticks=connected_joysticks,
            joystick_backend_ok=self._backend_ok,
        )

    def _publish(self, snapshot: OperatorInputSnapshot) -> None:
        self._latest = snapshot
        if self._on_snapshot is not None:
            self._on_snapshot(snapshot)


def _matching_joystick(
    guid: str,
    name: str,
    states: tuple[JoystickDeviceState, ...],
) -> JoystickDeviceState | None:
    guid_matches = tuple(state for state in states if state.guid == guid)
    if len(guid_matches) == 1:
        return guid_matches[0]
    named_matches = tuple(state for state in guid_matches if state.name == name)
    return named_matches[0] if len(named_matches) == 1 else None


def _apply_deadzone(value: float, deadzone: float) -> float:
    value = min(1.0, max(0.0, float(value)))
    if value <= deadzone:
        return 0.0
    return min(1.0, (value - deadzone) / (1.0 - deadzone))


def _normalize_key_name(value: str) -> str:
    value = value.strip()
    return value.upper() if len(value) == 1 else value.casefold()


def _qt_key_name(event: QKeyEvent) -> str | None:
    key = int(event.key())
    if key == int(Qt.Key.Key_unknown):
        return None
    portable = QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText)
    if not portable:
        text = event.text().strip()
        if not text:
            return None
        portable = text
    return _normalize_key_name(portable)


def _qt_mouse_button_name(button: Qt.MouseButton) -> str | None:
    return {
        Qt.MouseButton.LeftButton: "left",
        Qt.MouseButton.RightButton: "right",
        Qt.MouseButton.MiddleButton: "middle",
        Qt.MouseButton.BackButton: "back",
        Qt.MouseButton.ForwardButton: "forward",
    }.get(button)


__all__ = [
    "JoystickBackend",
    "JoystickDeviceState",
    "OperatorInputAction",
    "OperatorInputRuntime",
    "OperatorInputSnapshot",
    "SdlJoystickBackend",
]
