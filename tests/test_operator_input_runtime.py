from __future__ import annotations

from dataclasses import replace

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from navmin.config.models import (
    AxisDirection,
    HatDirection,
    InputActionBindingsConfig,
    JoystickAxisBindingConfig,
    JoystickButtonBindingConfig,
    JoystickHatBindingConfig,
    KeyboardKeyBindingConfig,
    MouseButtonBindingConfig,
    OperatorInputConfig,
)
from navmin.ui.input_runtime import (
    JoystickDeviceState,
    OperatorInputRuntime,
)


class _FakeJoystickBackend:
    def __init__(self) -> None:
        self.states: tuple[JoystickDeviceState, ...] = ()
        self.poll_count = 0
        self.closed = False
        self.error: RuntimeError | None = None

    def poll(self) -> tuple[JoystickDeviceState, ...]:
        self.poll_count += 1
        if self.error is not None:
            raise self.error
        return self.states

    def close(self) -> None:
        self.closed = True


@pytest.fixture(scope="session")
def qt_application() -> QApplication:
    return QApplication.instance() or QApplication([])


def _widget(qt_application: QApplication) -> QWidget:
    widget = QWidget()
    widget.show()
    widget.activateWindow()
    widget.setFocus()
    qt_application.processEvents()
    return widget


def _joystick_state(axis: float) -> JoystickDeviceState:
    return JoystickDeviceState(
        guid="03000000-test-guid",
        name="Test Stick",
        axes=(axis,),
        buttons=(False, False),
        hats=(frozenset(),),
    )


def test_disabled_runtime_keeps_keyboard_aim_actions_without_polling_joystick(
    qt_application: QApplication,
) -> None:
    backend = _FakeJoystickBackend()
    runtime = OperatorInputRuntime(
        config=OperatorInputConfig(enabled=False),
        joystick_backend=backend,
        start_timer=False,
    )
    widget = _widget(qt_application)
    try:
        snapshot = runtime.poll_once()
        assert snapshot.enabled is False
        assert snapshot.horizontal == 0.0
        assert snapshot.vertical == 0.0
        assert backend.poll_count == 0

        QTest.keyPress(widget, Qt.Key.Key_Left)
        pressed = runtime.poll_once()
        assert pressed.enabled is False
        assert pressed.aim_point_left_pressed is True
        assert pressed.aim_point_left_activated is True
        assert runtime.poll_once().aim_point_left_activated is False
        assert backend.poll_count == 0
        QTest.keyRelease(widget, Qt.Key.Key_Left)
        assert runtime.poll_once().aim_point_left_pressed is False
        assert backend.poll_count == 0
    finally:
        runtime.close()
        widget.close()


def test_keyboard_bindings_report_current_state_and_digital_edges(
    qt_application: QApplication,
) -> None:
    backend = _FakeJoystickBackend()
    runtime = OperatorInputRuntime(
        config=OperatorInputConfig(enabled=True),
        joystick_backend=backend,
        start_timer=False,
    )
    widget = _widget(qt_application)
    try:
        QTest.keyPress(widget, Qt.Key.Key_A)
        snapshot = runtime.poll_once()
        assert snapshot.left == 1.0
        assert snapshot.right == 0.0
        assert snapshot.horizontal == -1.0

        QTest.keyRelease(widget, Qt.Key.Key_A)
        assert runtime.poll_once().left == 0.0

        QTest.keyPress(widget, Qt.Key.Key_M)
        first = runtime.poll_once()
        held = runtime.poll_once()
        assert first.toggle_control_mode_pressed is True
        assert first.toggle_control_mode_activated is True
        assert held.toggle_control_mode_pressed is True
        assert held.toggle_control_mode_activated is False

        QTest.keyRelease(widget, Qt.Key.Key_M)
        assert runtime.poll_once().toggle_control_mode_pressed is False
        QTest.keyPress(widget, Qt.Key.Key_M)
        assert runtime.poll_once().toggle_control_mode_activated is True
        QTest.keyRelease(widget, Qt.Key.Key_M)
    finally:
        runtime.close()
        widget.close()



def test_aim_point_keyboard_actions_use_default_arrow_bindings_and_edges(
    qt_application: QApplication,
) -> None:
    backend = _FakeJoystickBackend()
    runtime = OperatorInputRuntime(
        config=OperatorInputConfig(enabled=True),
        joystick_backend=backend,
        start_timer=False,
    )
    widget = _widget(qt_application)
    try:
        QTest.keyPress(widget, Qt.Key.Key_Left)
        first = runtime.poll_once()
        held = runtime.poll_once()
        assert first.aim_point_left_pressed is True
        assert first.aim_point_left_activated is True
        assert held.aim_point_left_pressed is True
        assert held.aim_point_left_activated is False

        QTest.keyRelease(widget, Qt.Key.Key_Left)
        released = runtime.poll_once()
        assert released.aim_point_left_pressed is False
        QTest.keyPress(widget, Qt.Key.Key_Left)
        assert runtime.poll_once().aim_point_left_activated is True
        QTest.keyRelease(widget, Qt.Key.Key_Left)

        for key, field in (
            (Qt.Key.Key_Right, "aim_point_right_activated"),
            (Qt.Key.Key_Up, "aim_point_up_activated"),
            (Qt.Key.Key_Down, "aim_point_down_activated"),
        ):
            QTest.keyPress(widget, key)
            assert getattr(runtime.poll_once(), field) is True
            assert getattr(runtime.poll_once(), field) is False
            QTest.keyRelease(widget, key)
            runtime.poll_once()
    finally:
        runtime.close()
        widget.close()


def test_prediction_horizon_defaults_share_left_right_arrows_with_aim_point(
    qt_application: QApplication,
) -> None:
    backend = _FakeJoystickBackend()
    runtime = OperatorInputRuntime(
        config=OperatorInputConfig(enabled=True),
        joystick_backend=backend,
        start_timer=False,
    )
    widget = _widget(qt_application)
    try:
        QTest.keyPress(widget, Qt.Key.Key_Left)
        left = runtime.poll_once()
        assert left.aim_point_left_activated is True
        assert left.prediction_horizon_decrease_activated is True
        assert runtime.poll_once().prediction_horizon_decrease_activated is False
        QTest.keyRelease(widget, Qt.Key.Key_Left)
        runtime.poll_once()

        QTest.keyPress(widget, Qt.Key.Key_Right)
        right = runtime.poll_once()
        assert right.aim_point_right_activated is True
        assert right.prediction_horizon_increase_activated is True
        assert runtime.poll_once().prediction_horizon_increase_activated is False
        QTest.keyRelease(widget, Qt.Key.Key_Right)
    finally:
        runtime.close()
        widget.close()


@pytest.mark.parametrize(
    ("binding_field", "key", "snapshot_field"),
    [
        ("toggle_recording", Qt.Key.Key_R, "toggle_recording_activated"),
        ("toggle_motor", Qt.Key.Key_T, "toggle_motor_activated"),
        ("toggle_turret_mode", Qt.Key.Key_Y, "toggle_turret_mode_activated"),
        ("emergency_stop", Qt.Key.Key_E, "emergency_stop_activated"),
        ("cycle_camera", Qt.Key.Key_C, "cycle_camera_activated"),
    ],
)
def test_extended_digital_actions_activate_once_per_keyboard_press(
    qt_application: QApplication,
    binding_field: str,
    key: Qt.Key,
    snapshot_field: str,
) -> None:
    backend = _FakeJoystickBackend()
    base = OperatorInputConfig(enabled=True)
    key_name = QKeySequence(key).toString()
    config = replace(
        base,
        bindings=replace(
            base.bindings,
            **{
                binding_field: InputActionBindingsConfig(
                    binding_1=KeyboardKeyBindingConfig(key_name)
                )
            },
        ),
    )
    runtime = OperatorInputRuntime(
        config=config,
        joystick_backend=backend,
        start_timer=False,
    )
    widget = _widget(qt_application)
    try:
        QTest.keyPress(widget, key)
        assert getattr(runtime.poll_once(), snapshot_field) is True
        assert getattr(runtime.poll_once(), snapshot_field) is False
        QTest.keyRelease(widget, key)
        runtime.poll_once()
        QTest.keyPress(widget, key)
        assert getattr(runtime.poll_once(), snapshot_field) is True
        QTest.keyRelease(widget, key)
    finally:
        runtime.close()
        widget.close()


def test_extended_joystick_action_requires_release_before_reactivation(
    qt_application: QApplication,
) -> None:
    del qt_application
    backend = _FakeJoystickBackend()
    base = OperatorInputConfig(enabled=True, deadzone=0.0)
    axis = JoystickAxisBindingConfig(
        device_guid="03000000-test-guid",
        device_name="Test Stick",
        axis=0,
        direction=AxisDirection.POSITIVE,
    )
    runtime = OperatorInputRuntime(
        config=replace(
            base,
            bindings=replace(
                base.bindings,
                cycle_camera=InputActionBindingsConfig(binding_2=axis),
            ),
        ),
        joystick_backend=backend,
        start_timer=False,
    )
    try:
        backend.states = (_joystick_state(0.65),)
        assert runtime.poll_once().cycle_camera_activated is True
        assert runtime.poll_once().cycle_camera_activated is False
        backend.states = (_joystick_state(0.50),)
        assert runtime.poll_once().cycle_camera_activated is False
        backend.states = (_joystick_state(0.39),)
        assert runtime.poll_once().cycle_camera_pressed is False
        backend.states = (_joystick_state(0.61),)
        assert runtime.poll_once().cycle_camera_activated is True
    finally:
        runtime.close()


def test_aim_point_second_binding_accepts_joystick_button_without_repeating(
    qt_application: QApplication,
) -> None:
    del qt_application
    backend = _FakeJoystickBackend()
    base = OperatorInputConfig(enabled=True)
    button = JoystickButtonBindingConfig(
        device_guid="03000000-test-guid",
        device_name="Test Stick",
        button=1,
    )
    runtime = OperatorInputRuntime(
        config=replace(
            base,
            bindings=replace(
                base.bindings,
                aim_point_left=replace(
                    base.bindings.aim_point_left,
                    binding_2=button,
                ),
            ),
        ),
        joystick_backend=backend,
        start_timer=False,
    )
    try:
        backend.states = (
            replace(_joystick_state(0.0), buttons=(False, True)),
        )
        first = runtime.poll_once()
        assert first.aim_point_left_pressed is True
        assert first.aim_point_left_activated is True
        assert runtime.poll_once().aim_point_left_activated is False

        backend.states = (
            replace(_joystick_state(0.0), buttons=(False, False)),
        )
        assert runtime.poll_once().aim_point_left_pressed is False

        backend.states = (
            replace(_joystick_state(0.0), buttons=(False, True)),
        )
        assert runtime.poll_once().aim_point_left_activated is True
    finally:
        runtime.close()


def test_aim_point_axis_and_hat_require_release_before_next_activation(
    qt_application: QApplication,
) -> None:
    del qt_application
    backend = _FakeJoystickBackend()
    base = OperatorInputConfig(enabled=True, deadzone=0.0)
    axis = JoystickAxisBindingConfig(
        device_guid="03000000-test-guid",
        device_name="Test Stick",
        axis=0,
        direction=AxisDirection.POSITIVE,
    )
    hat = JoystickHatBindingConfig(
        device_guid="03000000-test-guid",
        device_name="Test Stick",
        hat=0,
        direction=HatDirection.UP,
    )
    runtime = OperatorInputRuntime(
        config=replace(
            base,
            bindings=replace(
                base.bindings,
                aim_point_right=InputActionBindingsConfig(binding_2=axis),
                aim_point_up=InputActionBindingsConfig(binding_2=hat),
            ),
        ),
        joystick_backend=backend,
        start_timer=False,
    )
    try:
        backend.states = (_joystick_state(0.65),)
        assert runtime.poll_once().aim_point_right_activated is True
        backend.states = (_joystick_state(0.50),)
        assert runtime.poll_once().aim_point_right_activated is False
        backend.states = (_joystick_state(0.39),)
        assert runtime.poll_once().aim_point_right_pressed is False
        backend.states = (_joystick_state(0.61),)
        assert runtime.poll_once().aim_point_right_activated is True

        backend.states = (
            replace(
                _joystick_state(0.0),
                hats=(frozenset({HatDirection.UP}),),
            ),
        )
        assert runtime.poll_once().aim_point_up_activated is True
        assert runtime.poll_once().aim_point_up_activated is False
        backend.states = (_joystick_state(0.0),)
        assert runtime.poll_once().aim_point_up_pressed is False
        backend.states = (
            replace(
                _joystick_state(0.0),
                hats=(frozenset({HatDirection.UP}),),
            ),
        )
        assert runtime.poll_once().aim_point_up_activated is True
    finally:
        runtime.close()

def test_mouse_button_binding_is_sampled_without_mouse_motion(
    qt_application: QApplication,
) -> None:
    backend = _FakeJoystickBackend()
    base = OperatorInputConfig(enabled=True)
    config = replace(
        base,
        bindings=replace(
            base.bindings,
            crosshair_action=InputActionBindingsConfig(
                binding_1=MouseButtonBindingConfig("middle")
            ),
        ),
    )
    runtime = OperatorInputRuntime(
        config=config,
        joystick_backend=backend,
        start_timer=False,
    )
    widget = _widget(qt_application)
    try:
        QTest.mousePress(widget, Qt.MouseButton.MiddleButton)
        pressed = runtime.poll_once()
        assert pressed.crosshair_action_pressed is True
        assert pressed.crosshair_action_activated is True
        assert runtime.poll_once().crosshair_action_activated is False
        QTest.mouseRelease(widget, Qt.MouseButton.MiddleButton)
        assert runtime.poll_once().crosshair_action_pressed is False
    finally:
        runtime.close()
        widget.close()


def test_joystick_axis_direction_and_deadzone_preserve_analog_magnitude(
    qt_application: QApplication,
) -> None:
    del qt_application
    backend = _FakeJoystickBackend()
    base = OperatorInputConfig(enabled=True, deadzone=0.10)
    left = JoystickAxisBindingConfig(
        device_guid="03000000-test-guid",
        device_name="Test Stick",
        axis=0,
        direction=AxisDirection.NEGATIVE,
    )
    right = replace(left, direction=AxisDirection.POSITIVE)
    config = replace(
        base,
        bindings=replace(
            base.bindings,
            left=InputActionBindingsConfig(binding_1=left),
            right=InputActionBindingsConfig(binding_1=right),
        ),
    )
    runtime = OperatorInputRuntime(
        config=config,
        joystick_backend=backend,
        start_timer=False,
    )
    try:
        backend.states = (_joystick_state(-0.55),)
        negative = runtime.poll_once()
        assert negative.left == pytest.approx(0.5)
        assert negative.right == 0.0
        assert negative.horizontal == pytest.approx(-0.5)

        backend.states = (_joystick_state(0.05),)
        assert runtime.poll_once().horizontal == 0.0

        backend.states = (_joystick_state(1.0),)
        positive = runtime.poll_once()
        assert positive.left == 0.0
        assert positive.right == 1.0
        assert positive.horizontal == 1.0
    finally:
        runtime.close()


def test_analog_binding_used_for_digital_action_has_hysteresis(
    qt_application: QApplication,
) -> None:
    del qt_application
    backend = _FakeJoystickBackend()
    base = OperatorInputConfig(enabled=True, deadzone=0.0)
    toggle = JoystickAxisBindingConfig(
        device_guid="03000000-test-guid",
        device_name="Test Stick",
        axis=0,
        direction=AxisDirection.POSITIVE,
    )
    config = replace(
        base,
        bindings=replace(
            base.bindings,
            toggle_control_mode=InputActionBindingsConfig(binding_1=toggle),
        ),
    )
    runtime = OperatorInputRuntime(
        config=config,
        joystick_backend=backend,
        start_timer=False,
    )
    try:
        backend.states = (_joystick_state(0.65),)
        first = runtime.poll_once()
        assert first.toggle_control_mode_pressed is True
        assert first.toggle_control_mode_activated is True

        backend.states = (_joystick_state(0.50),)
        held = runtime.poll_once()
        assert held.toggle_control_mode_pressed is True
        assert held.toggle_control_mode_activated is False

        backend.states = (_joystick_state(0.39),)
        assert runtime.poll_once().toggle_control_mode_pressed is False

        backend.states = (_joystick_state(0.61),)
        again = runtime.poll_once()
        assert again.toggle_control_mode_pressed is True
        assert again.toggle_control_mode_activated is True
    finally:
        runtime.close()


def test_joystick_reconnect_requires_neutral_before_motion(
    qt_application: QApplication,
) -> None:
    del qt_application
    backend = _FakeJoystickBackend()
    base = OperatorInputConfig(enabled=True, deadzone=0.0)
    right = JoystickAxisBindingConfig(
        device_guid="03000000-test-guid",
        device_name="Test Stick",
        axis=0,
        direction=AxisDirection.POSITIVE,
    )
    runtime = OperatorInputRuntime(
        config=replace(
            base,
            bindings=replace(
                base.bindings,
                right=InputActionBindingsConfig(binding_1=right),
            ),
        ),
        joystick_backend=backend,
        start_timer=False,
    )
    try:
        backend.states = (_joystick_state(0.0),)
        assert runtime.poll_once().right == 0.0
        backend.states = (_joystick_state(1.0),)
        assert runtime.poll_once().right == 1.0

        backend.states = ()
        disconnected = runtime.poll_once()
        assert disconnected.right == 0.0
        assert disconnected.connected_joysticks == ()

        backend.states = (_joystick_state(1.0),)
        reconnected_held = runtime.poll_once()
        assert reconnected_held.right == 0.0
        assert reconnected_held.connected_joysticks == (
            ("03000000-test-guid", "Test Stick"),
        )
        assert runtime.poll_once().right == 0.0

        backend.states = (_joystick_state(0.0),)
        assert runtime.poll_once().right == 0.0
        backend.states = (_joystick_state(1.0),)
        assert runtime.poll_once().right == 1.0
    finally:
        runtime.close()


def test_joystick_failure_neutralizes_joystick_bindings_without_crashing(
    qt_application: QApplication,
) -> None:
    del qt_application
    backend = _FakeJoystickBackend()
    base = OperatorInputConfig(enabled=True, deadzone=0.0)
    right = JoystickAxisBindingConfig(
        device_guid="03000000-test-guid",
        device_name="Test Stick",
        axis=0,
        direction=AxisDirection.POSITIVE,
    )
    config = replace(
        base,
        bindings=replace(
            base.bindings,
            right=InputActionBindingsConfig(binding_1=right),
        ),
    )
    runtime = OperatorInputRuntime(
        config=config,
        joystick_backend=backend,
        start_timer=False,
    )
    try:
        backend.states = (_joystick_state(1.0),)
        assert runtime.poll_once().right == 1.0

        backend.error = RuntimeError("device read failed")
        failed = runtime.poll_once()
        assert failed.right == 0.0
        assert failed.joystick_backend_ok is False
        assert failed.connected_joysticks == ()
    finally:
        runtime.close()



def test_disabled_runtime_ignores_joystick_aim_binding(
    qt_application: QApplication,
) -> None:
    del qt_application
    backend = _FakeJoystickBackend()
    backend.states = (_joystick_state(1.0),)
    base = OperatorInputConfig(enabled=False, deadzone=0.0)
    axis = JoystickAxisBindingConfig(
        device_guid="03000000-test-guid",
        device_name="Test Stick",
        axis=0,
        direction=AxisDirection.POSITIVE,
    )
    runtime = OperatorInputRuntime(
        config=replace(
            base,
            bindings=replace(
                base.bindings,
                aim_point_right=InputActionBindingsConfig(binding_2=axis),
            ),
        ),
        joystick_backend=backend,
        start_timer=False,
    )
    try:
        snapshot = runtime.poll_once()
        assert snapshot.enabled is False
        assert snapshot.aim_point_right_pressed is False
        assert snapshot.aim_point_right_activated is False
        assert backend.poll_count == 0
    finally:
        runtime.close()


def test_reenabling_extended_input_requires_new_manual_key_press(
    qt_application: QApplication,
) -> None:
    backend = _FakeJoystickBackend()
    runtime = OperatorInputRuntime(
        config=OperatorInputConfig(enabled=False),
        joystick_backend=backend,
        start_timer=False,
    )
    widget = _widget(qt_application)
    try:
        QTest.keyPress(widget, Qt.Key.Key_A)
        assert runtime.poll_once().left == 0.0

        runtime.apply_config(replace(runtime.config, enabled=True))
        assert runtime.poll_once().left == 0.0

        QTest.keyRelease(widget, Qt.Key.Key_A)
        runtime.poll_once()
        QTest.keyPress(widget, Qt.Key.Key_A)
        assert runtime.poll_once().left == 1.0
        QTest.keyRelease(widget, Qt.Key.Key_A)
    finally:
        runtime.close()
        widget.close()

def test_capture_accepts_keyboard_while_feature_disabled_and_escape_cancels(
    qt_application: QApplication,
) -> None:
    backend = _FakeJoystickBackend()
    runtime = OperatorInputRuntime(
        config=OperatorInputConfig(enabled=False),
        joystick_backend=backend,
        start_timer=False,
    )
    widget = _widget(qt_application)
    captured = []
    try:
        runtime.begin_capture(captured.append)
        assert runtime.capture_active is True
        QTest.keyClick(widget, Qt.Key.Key_Z)
        assert captured == [KeyboardKeyBindingConfig("Z")]
        assert runtime.capture_active is False

        runtime.begin_capture(captured.append)
        QTest.keyClick(widget, Qt.Key.Key_Escape)
        assert captured[-1] is None
        assert runtime.capture_active is False
    finally:
        runtime.close()
        widget.close()


def test_capture_requires_deliberate_joystick_axis_deflection(
    qt_application: QApplication,
) -> None:
    del qt_application
    backend = _FakeJoystickBackend()
    backend.states = (_joystick_state(0.0),)
    runtime = OperatorInputRuntime(
        config=OperatorInputConfig(enabled=False),
        joystick_backend=backend,
        start_timer=False,
    )
    captured = []
    try:
        runtime.begin_capture(captured.append)
        backend.states = (_joystick_state(0.30),)
        runtime.poll_once()
        assert captured == []
        assert runtime.capture_active is True

        backend.states = (_joystick_state(-0.75),)
        runtime.poll_once()
        assert captured == [
            JoystickAxisBindingConfig(
                device_guid="03000000-test-guid",
                device_name="Test Stick",
                axis=0,
                direction=AxisDirection.NEGATIVE,
            )
        ]
        assert runtime.capture_active is False

        still_held = runtime.poll_once()
        assert still_held.horizontal == 0.0
        backend.states = (_joystick_state(0.30),)
        assert runtime.poll_once().horizontal == 0.0
        backend.states = (_joystick_state(0.0),)
        runtime.poll_once()
        assert runtime.capture_active is False

        backend.states = (_joystick_state(0.80),)
        runtime.begin_capture(captured.append)
        backend.states = (_joystick_state(0.0),)
        runtime.poll_once()
        assert runtime.capture_active is True
        backend.states = (_joystick_state(0.80),)
        runtime.poll_once()
        assert captured[-1] == JoystickAxisBindingConfig(
            device_guid="03000000-test-guid",
            device_name="Test Stick",
            axis=0,
            direction=AxisDirection.POSITIVE,
        )
    finally:
        runtime.close()


def test_capture_neutral_gate_ignores_unbound_resting_joystick_axes(
    qt_application: QApplication,
) -> None:
    backend = _FakeJoystickBackend()
    backend.states = (
        replace(_joystick_state(0.0), axes=(0.0, 0.45)),
    )
    runtime = OperatorInputRuntime(
        config=OperatorInputConfig(enabled=True),
        joystick_backend=backend,
        start_timer=False,
    )
    widget = _widget(qt_application)
    try:
        def apply_captured(binding) -> None:
            assert binding == KeyboardKeyBindingConfig("Z")
            runtime.apply_config(
                replace(
                    runtime.config,
                    bindings=replace(
                        runtime.config.bindings,
                        crosshair_action=InputActionBindingsConfig(
                            binding_1=binding
                        ),
                    ),
                )
            )

        runtime.begin_capture(apply_captured)
        QTest.keyClick(widget, Qt.Key.Key_Z)
        assert runtime.capture_active is False

        QTest.keyPress(widget, Qt.Key.Key_A)
        snapshot = runtime.poll_once()
        assert snapshot.left == 1.0
        QTest.keyRelease(widget, Qt.Key.Key_A)
    finally:
        runtime.close()
        widget.close()
