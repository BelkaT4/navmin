from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from navmin.config import load_config
from navmin.config.models import (
    AxesConfig,
    AxisMechanicsConfig,
    PidControllerConfig,
    SerialConfig,
    Stm32Config,
    TurretConfig,
)
from navmin.contracts import (
    AxisVelocitySetpoint,
    CameraRole,
    ConfigUpdate,
    MotorState,
    MoveRelativeCommand,
    OperatorControlMode,
    OperatorMotionSample,
    TargetRef,
    TrackingControlSample,
    TurretControlMode,
)
from navmin.logging_setup import session_file_logging
from navmin.turret.controller import TrackingBacklashAxisInput, TurretController
from navmin.turret.hal import (
    RelativeMoveLimitError,
    TurretHal,
    preview_move_relative,
)
from navmin.turret.pid import AxisPid, PidGains
from navmin.turret.protocol import (
    CommandCode,
    MoveRelativePayload,
    ProtocolValueError,
    ResultCode,
    SetConfigPayload,
    SetVelocityPayload,
    decode_request,
)
from navmin.turret.session import TurretSession
from navmin.turret.simulator import FakeResponseSpec, FakeStm32Endpoint, FakeTransport


class _Clock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class _NsClock:
    def __init__(self, now: int = 0) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


class _CallbackTransport(FakeTransport):
    def __init__(self, endpoint: FakeStm32Endpoint | None = None) -> None:
        super().__init__(endpoint)
        self.after_write = None

    def write_frame(self, frame: bytes, timeout_s: float) -> None:
        super().write_frame(frame, timeout_s)
        callback = self.after_write
        if callback is not None:
            self.after_write = None
            callback()


def _config(
    *,
    invert_x: bool = True,
    invert_y: bool = False,
    full_steps_x: int = 200,
    full_steps_y: int = 200,
    microstep_x: int = 16,
    microstep_y: int = 16,
    max_relative_x: float = 180.0,
    max_relative_y: float = 180.0,
    kp_x: float = 2.0,
    ki_x: float = 1.0,
    kd_x: float = 0.5,
    kp_y: float = 2.0,
    ki_y: float = 1.0,
    kd_y: float = 0.5,
    max_speed_x: float = 90.0,
    max_speed_y: float = 90.0,
    acceleration_x: float = 180.0,
    acceleration_y: float = 180.0,
    watchdog_ms: int = 100,
) -> TurretConfig:
    return TurretConfig(
        serial=SerialConfig("fake", 9600, 100, 2, 2),
        axes=AxesConfig(
            x=AxisMechanicsConfig(
                invert_x, full_steps_x, microstep_x, max_relative_x
            ),
            y=AxisMechanicsConfig(
                invert_y, full_steps_y, microstep_y, max_relative_y
            ),
        ),
        controller=PidControllerConfig(kp_x, ki_x, kd_x, kp_y, ki_y, kd_y),
        stm32=Stm32Config(
            max_speed_x,
            max_speed_y,
            acceleration_x,
            acceleration_y,
            watchdog_ms,
        ),
        emulate_stm32=True,
    )


def _stack(
    config: TurretConfig | None = None,
    *,
    tracking_control_config=None,
    clock: _Clock | None = None,
    command_clock: _NsClock | None = None,
    transport: FakeTransport | None = None,
) -> tuple[TurretController, TurretHal, TurretSession, FakeTransport, _Clock]:
    cfg = config or _config()
    fake = transport or FakeTransport()
    fake.open()
    session = TurretSession(
        fake,
        response_timeout_s=0.1,
        max_retries=2,
        inter_request_delay_s=0.0,
    )
    hal = TurretHal(session, cfg, command_clock_ns=command_clock or _NsClock())
    test_clock = clock or _Clock()
    controller = TurretController(
        hal,
        cfg,
        tracking_control_config or _tracking_control_config(),
        clock=test_clock,
    )
    return controller, hal, session, fake, test_clock


def _target(track_id: int = 1) -> TargetRef:
    return TargetRef(CameraRole.OVERVIEW, generation=1, track_id=track_id)


def _tracking_error(
    target: TargetRef,
    x: float,
    y: float = 0.0,
    *,
    timestamp_ns: int = 1,
    target_rate_x: float | None = None,
    target_rate_y: float | None = None,
    prediction_x: float = 0.0,
    prediction_y: float = 0.0,
    valid_x: bool = False,
    valid_y: bool = False,
) -> TrackingControlSample:
    return TrackingControlSample(
        target=target,
        real_error_x_deg=x,
        real_error_y_deg=y,
        target_rate_x_deg_s=target_rate_x,
        target_rate_y_deg_s=target_rate_y,
        prediction_offset_x_deg=prediction_x,
        prediction_offset_y_deg=prediction_y,
        rate_valid_x=valid_x,
        rate_valid_y=valid_y,
        observation_timestamp_ns=timestamp_ns,
    )


def _operator_motion(
    *,
    mode: OperatorControlMode = OperatorControlMode.TRIM,
    x: float = 0.0,
    y: float = 0.0,
    enabled: bool = True,
    timestamp_ns: int = 10,
) -> OperatorMotionSample:
    return OperatorMotionSample(
        enabled=enabled,
        mode=mode,
        velocity_x_deg_s=x,
        velocity_y_deg_s=y,
        timestamp_ns=timestamp_ns,
    )


def _tracking_control_config():
    defaults = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "defaults"
        / "navmin.json"
    )
    return load_config(defaults).tracking_control


def _enter_tracking_off(
    controller: TurretController, transport: FakeTransport
) -> None:
    controller.motor_off()
    controller.set_control_mode(TurretControlMode.TRACKING)
    transport.raw_write_history.clear()


def _enter_tracking_on(
    controller: TurretController, transport: FakeTransport
) -> None:
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    transport.raw_write_history.clear()


def _backlash_axis(
    *,
    positive_to_negative_s: float = 0.5,
    negative_to_positive_s: float = 0.5,
    direction: int = 0,
    redirected_timestamp_s: float | None = None,
) -> TrackingBacklashAxisInput:
    return TrackingBacklashAxisInput(
        positive_to_negative_delay_s=positive_to_negative_s,
        negative_to_positive_delay_s=negative_to_positive_s,
        motion_direction=direction,
        motion_redirected_timestamp_s=redirected_timestamp_s,
    )


def test_hal_signed_conversion_inverts_direction_but_not_unsigned_magnitudes() -> None:
    _, hal, _, _, _ = _stack()

    assert hal.effective_steps_per_revolution("x") == 3200
    assert hal.degrees_to_steps("x", 90.0) == -800
    assert hal.velocity_to_steps_s("x", 45.0) == -400
    assert hal.degrees_to_steps("y", -90.0) == -800
    assert hal.speed_magnitude_to_steps_s("x", 90.0) == 800
    assert hal.acceleration_magnitude_to_steps_s2("x", 180.0) == 1600


def test_relative_move_preview_matches_hal_payload_for_4000_step_mechanics() -> None:
    config = _config(
        invert_x=False,
        invert_y=False,
        full_steps_x=4000,
        full_steps_y=4000,
        microstep_x=1,
        microstep_y=1,
        max_relative_x=45.0,
        max_relative_y=45.0,
    )
    command = MoveRelativeCommand(4.0, 0.0)

    preview = preview_move_relative(config, command)

    assert preview.effective_steps_per_revolution_x == 4000
    assert preview.payload == MoveRelativePayload(44, 0)
    assert preview.quantized_delta_x_deg == pytest.approx(3.96)

    _, hal, _, transport, _ = _stack(config)
    result = hal.move_relative(command)

    assert result.response is not None and result.response.result is ResultCode.OK
    request = decode_request(transport.raw_write_history[-1])
    assert request.command is CommandCode.MOVE_RELATIVE
    assert request.payload == preview.payload


def test_hal_relative_limit_is_checked_before_any_transmission() -> None:
    _, hal, _, transport, _ = _stack(_config(max_relative_x=10.0))

    with pytest.raises(RelativeMoveLimitError):
        hal.move_relative(MoveRelativeCommand(10.1, 0.0))

    assert transport.raw_write_history == []


def test_hal_move_and_velocity_reject_int32_overflow_before_transmission() -> None:
    config = _config(full_steps_x=1 << 31, microstep_x=1, max_relative_x=400.0)
    _, hal, _, transport, _ = _stack(config)

    with pytest.raises(ProtocolValueError):
        hal.move_relative(MoveRelativeCommand(361.0, 0.0))
    with pytest.raises(ProtocolValueError):
        hal.set_velocity(AxisVelocitySetpoint(361.0, 0.0, 1))

    assert transport.raw_write_history == []


def test_successful_velocity_uses_physical_command_timestamp_not_observation() -> None:
    command_clock = _NsClock(1_000_000_000)
    controller, hal, _, transport, _ = _stack(command_clock=command_clock)
    controller.motor_off()
    controller.set_control_mode(TurretControlMode.TRACKING)
    controller.motor_on()
    transport.raw_write_history.clear()
    command_clock.now = 1_100_000_000

    controller.submit_tracking_control(
        1,
        _tracking_error(_target(), 2.0, timestamp_ns=123),
    )
    controller.flush_pending_motion()

    snapshot = hal.platform_motion_snapshot
    assert snapshot.valid
    assert snapshot.anchors[-1].timestamp_ns == 1_100_000_000
    assert snapshot.anchors[-1].timestamp_ns != 123
    assert snapshot.anchors[-1].commanded_rate_x_deg_s == pytest.approx(4.05)


def test_successful_velocity_command_model_uses_quantized_logical_rate() -> None:
    config = _config(
        invert_x=True,
        invert_y=False,
        full_steps_x=200,
        full_steps_y=200,
        microstep_x=1,
        microstep_y=1,
    )
    command_clock = _NsClock(1_000_000_000)
    _, hal, _, transport, _ = _stack(config, command_clock=command_clock)
    hal.motor_off()
    transport.raw_write_history.clear()
    command_clock.now = 1_100_000_000

    result = hal.set_velocity(AxisVelocitySetpoint(1.0, -1.0, 7))

    assert result.response is not None and result.response.result is ResultCode.OK
    request = decode_request(transport.raw_write_history[-1])
    assert request.payload == SetVelocityPayload(-1, -1)
    anchor = hal.platform_motion_snapshot.anchors[-1]
    assert anchor.commanded_rate_x_deg_s == pytest.approx(1.8)
    assert anchor.commanded_rate_y_deg_s == pytest.approx(-1.8)


def test_command_model_uses_quantized_applied_acceleration() -> None:
    config = _config(
        full_steps_x=200,
        full_steps_y=400,
        microstep_x=1,
        microstep_y=1,
        acceleration_x=2.7,
        acceleration_y=2.7,
    )
    command_clock = _NsClock(1_000_000_000)
    _, hal, _, transport, _ = _stack(config, command_clock=command_clock)
    hal.motor_off()
    command_clock.now = 1_100_000_000

    result = hal.sync_stm32_config()

    assert result is not None and result.response is not None
    assert result.response.result is ResultCode.OK
    request = decode_request(transport.raw_write_history[-1])
    assert request.payload.acceleration_x_steps_s2 == 2
    assert request.payload.acceleration_y_steps_s2 == 3
    anchor = hal.platform_motion_snapshot.anchors[-1]
    assert anchor.acceleration_x_deg_s2 == pytest.approx(3.6)
    assert anchor.acceleration_y_deg_s2 == pytest.approx(2.7)


def test_failed_velocity_does_not_become_command_model_target() -> None:
    endpoint = FakeStm32Endpoint()
    command_clock = _NsClock(1_000_000_000)
    _, hal, _, _, _ = _stack(
        transport=FakeTransport(endpoint),
        command_clock=command_clock,
    )
    hal.motor_off()
    before = hal.platform_motion_snapshot
    endpoint.queue_response(FakeResponseSpec(result=ResultCode.INVALID_STATE))
    command_clock.now = 1_100_000_000

    result = hal.set_velocity(AxisVelocitySetpoint(20.0, 0.0, 7))

    assert result.response is not None
    assert result.response.result is ResultCode.INVALID_STATE
    assert hal.platform_motion_snapshot == before


def test_hal_set_config_full_snapshot_uses_positive_unsigned_step_units() -> None:
    config = _config()
    _, hal, _, transport, _ = _stack(config)

    result = hal.sync_stm32_config()

    assert result is not None and result.response is not None
    request = decode_request(transport.raw_write_history[-1])
    assert request.command is CommandCode.SET_CONFIG
    assert request.payload == SetConfigPayload(800, 800, 1600, 1600, 100)
    assert hal.applied_stm32_config == config.stm32


def test_hal_set_config_rejects_uint32_overflow_before_transmission() -> None:
    config = _config(full_steps_x=1 << 32, microstep_x=1, max_speed_x=1000.0)
    _, hal, _, transport, _ = _stack(config)

    with pytest.raises(ProtocolValueError):
        hal.sync_stm32_config()

    assert transport.raw_write_history == []


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("max_speed_x_deg_s", 0.01),
        ("acceleration_x_deg_s2", 0.01),
    ],
)
def test_hal_positive_set_config_magnitude_quantized_to_zero_is_rejected(
    field_name: str,
    value: float,
) -> None:
    config = _config()
    config = replace(config, stm32=replace(config.stm32, **{field_name: value}))
    _, hal, _, transport, _ = _stack(config)

    with pytest.raises(ProtocolValueError):
        hal.sync_stm32_config()

    assert transport.raw_write_history == []


def test_hal_extreme_finite_conversion_raises_protocol_error_not_overflow() -> None:
    config = _config(max_speed_x=1e308)
    _, hal, _, transport, _ = _stack(config)

    with pytest.raises(ProtocolValueError):
        hal.sync_stm32_config()

    assert transport.raw_write_history == []


def test_hal_runtime_mechanics_change_is_restart_only() -> None:
    config = _config(invert_x=True, max_relative_x=10.0)
    _, hal, session, transport, _ = _stack(config)
    changed_axes = replace(
        config.axes,
        x=replace(
            config.axes.x,
            invert=False,
            full_steps_per_revolution=400,
            max_relative_move_deg=20.0,
        ),
    )
    updated_config = replace(config, axes=changed_axes)

    result = hal.apply_config_update(ConfigUpdate(1, updated_config))

    assert result is None
    assert hal.degrees_to_steps("x", 90.0) == -800
    with pytest.raises(RelativeMoveLimitError):
        hal.move_relative(MoveRelativeCommand(15.0, 0.0))
    assert transport.raw_write_history == []

    restarted_hal = TurretHal(session, updated_config)
    move_result = restarted_hal.move_relative(MoveRelativeCommand(15.0, 0.0))

    assert move_result.response is not None
    assert move_result.response.result is ResultCode.OK
    request = decode_request(transport.raw_write_history[-1])
    assert request.command is CommandCode.MOVE_RELATIVE


def test_hal_dynamic_stm32_config_is_latest_only_during_in_flight_operation() -> None:
    config = _config()
    transport = _CallbackTransport()
    _, hal, _, _, _ = _stack(config, transport=transport)
    update_1 = ConfigUpdate(
        1,
        replace(config, stm32=replace(config.stm32, max_speed_x_deg_s=45.0)),
    )
    update_2 = ConfigUpdate(
        2,
        replace(config, stm32=replace(config.stm32, max_speed_x_deg_s=30.0)),
    )

    def publish_two_updates() -> None:
        assert hal.apply_config_update(update_1) is None
        assert hal.apply_config_update(update_2) is None

    transport.after_write = publish_two_updates
    hal.move_relative(MoveRelativeCommand(1.0, 0.0))

    requests = [decode_request(raw) for raw in transport.raw_write_history]
    assert [request.command for request in requests] == [
        CommandCode.MOVE_RELATIVE,
        CommandCode.SET_CONFIG,
    ]
    assert isinstance(requests[-1].payload, SetConfigPayload)
    assert requests[-1].payload.max_speed_x_steps_s == 267
    assert hal.applied_config_revision == 2
    assert hal.pending_config_revision is None


def test_get_status_synchronizes_confirmed_motor_state_without_other_side_effects() -> None:
    endpoint = FakeStm32Endpoint(configured=True, motors_on=True, motion_active=False)
    _, hal, _, _, _ = _stack(transport=FakeTransport(endpoint))

    assert hal.motor_state is MotorState.UNKNOWN
    result = hal.get_status()
    assert result.response is not None
    assert result.response.result is ResultCode.OK
    assert result.response.status is not None
    assert result.response.status.configured is True
    assert result.response.status.motion_active is False
    assert hal.motor_state is MotorState.ON

    endpoint.set_status(motors_on=False)
    hal.get_status()
    assert hal.motor_state is MotorState.OFF

    endpoint.queue_response(FakeResponseSpec(result=ResultCode.INTERNAL_ERROR))
    endpoint.set_status(motors_on=True)
    hal.get_status()
    assert hal.motor_state is MotorState.OFF


def test_motor_state_changes_only_after_matching_ok() -> None:
    endpoint = FakeStm32Endpoint()
    controller, hal, _, _, _ = _stack(transport=FakeTransport(endpoint))
    endpoint.queue_response(FakeResponseSpec(result=ResultCode.INVALID_STATE))

    controller.motor_on()
    assert hal.motor_state is MotorState.UNKNOWN

    controller.motor_on()
    assert hal.motor_state is MotorState.ON
    controller.motor_off()
    assert hal.motor_state is MotorState.OFF


def test_axis_pid_first_sample_is_p_only_and_next_sample_uses_real_dt() -> None:
    pid = AxisPid(PidGains(1.0, 1.0, 1.0), output_limit=10.0)

    assert pid.step(1.0, now_s=2.0) == pytest.approx(1.0)
    assert pid.i_term == 0.0
    assert pid.step(2.0, now_s=2.5) == pytest.approx(5.0)
    assert pid.i_term == pytest.approx(1.0)


def test_axis_pid_can_hold_integrator_without_changing_other_terms() -> None:
    pid = AxisPid(PidGains(1.0, 1.0, 1.0), output_limit=10.0)

    assert pid.step(1.0, now_s=0.0, feed_forward=0.5) == pytest.approx(1.5)
    assert pid.step(
        2.0,
        now_s=1.0,
        feed_forward=0.5,
        integrate=False,
    ) == pytest.approx(3.5)
    assert pid.i_term == 0.0
    assert pid.last_step is not None
    assert not pid.last_step.integrator_updated
    assert not pid.last_step.anti_windup_active
    assert pid.last_step.p_term == pytest.approx(2.0)
    assert pid.last_step.d_term == pytest.approx(1.0)
    assert pid.last_step.feed_forward == pytest.approx(0.5)

    assert pid.step(2.0, now_s=2.0, feed_forward=0.5) == pytest.approx(4.5)
    assert pid.i_term == pytest.approx(2.0)


def test_axis_pid_conditional_anti_windup_and_integral_limit() -> None:
    pid = AxisPid(
        PidGains(2.0, 1.0, 0.0),
        output_limit=1.0,
        integral_limit=0.25,
    )

    assert pid.step(1.0, now_s=0.0) == 1.0
    assert pid.step(1.0, now_s=1.0) == 1.0
    assert pid.i_term == 0.0

    assert pid.step(-0.2, now_s=2.0) == pytest.approx(-0.6)
    assert pid.i_term == pytest.approx(-0.2)
    assert pid.step(-0.2, now_s=3.0) == pytest.approx(-0.65)
    assert pid.i_term == pytest.approx(-0.25)

    pid.set_integral_limit(0.1)
    assert pid.i_term == pytest.approx(-0.1)
    pid.set_integral_limit(0.0)
    assert pid.i_term == 0.0


def test_axis_pid_prediction_is_p_only_and_ff_is_outside_i_and_d() -> None:
    pid = AxisPid(PidGains(2.0, 1.0, 3.0), output_limit=50.0)

    assert pid.step(
        1.0,
        now_s=0.0,
        proportional_offset=2.0,
        feed_forward=4.0,
    ) == pytest.approx(10.0)
    assert pid.step(
        1.0,
        now_s=1.0,
        proportional_offset=-1.0,
        feed_forward=4.0,
    ) == pytest.approx(5.0)
    assert pid.i_term == pytest.approx(1.0)


def test_axis_pid_prediction_can_drive_integral_without_entering_derivative() -> None:
    pid = AxisPid(PidGains(0.0, 1.0, 3.0), output_limit=50.0)

    assert pid.step(
        1.0,
        now_s=0.0,
        proportional_offset=2.0,
        integral_offset=2.0,
    ) == 0.0
    assert pid.step(
        1.0,
        now_s=1.0,
        proportional_offset=2.0,
        integral_offset=2.0,
    ) == pytest.approx(3.0)
    assert pid.i_term == pytest.approx(3.0)
    assert pid.last_step is not None
    assert pid.last_step.integral_error == pytest.approx(3.0)
    assert pid.last_step.d_term == 0.0

    assert pid.step(
        1.0,
        now_s=2.0,
        proportional_offset=-1.0,
        integral_offset=-1.0,
    ) == pytest.approx(3.0)
    assert pid.i_term == pytest.approx(3.0)
    assert pid.last_step is not None
    assert pid.last_step.integral_error == 0.0
    assert pid.last_step.d_term == 0.0


def test_axis_pid_full_candidate_saturation_blocks_real_error_windup() -> None:
    pid = AxisPid(PidGains(0.0, 1.0, 0.0), output_limit=5.0)
    pid.step(1.0, now_s=0.0, feed_forward=10.0)

    assert pid.step(1.0, now_s=1.0, feed_forward=10.0) == 5.0
    assert pid.i_term == 0.0
    assert pid.step(-1.0, now_s=2.0, feed_forward=10.0) == 5.0
    assert pid.i_term == pytest.approx(-1.0)


def test_axis_pid_anti_windup_uses_integral_error_direction() -> None:
    pid = AxisPid(PidGains(2.0, 1.0, 0.0), output_limit=1.0)

    assert pid.step(
        -1.0,
        now_s=0.0,
        proportional_offset=2.0,
        integral_offset=2.0,
    ) == 1.0
    assert pid.step(
        -1.0,
        now_s=1.0,
        proportional_offset=2.0,
        integral_offset=2.0,
    ) == 1.0
    assert pid.i_term == 0.0
    assert pid.last_step is not None
    assert pid.last_step.integral_error == pytest.approx(1.0)
    assert pid.last_step.anti_windup_active


def test_axis_pid_sums_opposite_sign_pid_and_ff_before_one_final_clamp() -> None:
    pid = AxisPid(PidGains(2.0, 0.0, 0.0), output_limit=5.0)

    assert pid.step(4.0, now_s=0.0, feed_forward=-6.0) == pytest.approx(2.0)


def test_axis_pid_limit_decrease_clamps_i_and_increase_preserves_it() -> None:
    pid = AxisPid(PidGains(0.0, 1.0, 0.0), output_limit=10.0)
    pid.step(2.0, now_s=0.0)
    pid.step(2.0, now_s=1.0)
    assert pid.i_term == pytest.approx(2.0)

    pid.set_output_limit(0.5)
    assert pid.i_term == pytest.approx(0.5)
    assert pid.has_sample

    pid.set_output_limit(20.0)
    assert pid.i_term == pytest.approx(0.5)
    assert pid.has_sample


def test_controller_relative_pending_motion_is_latest_only() -> None:
    controller, _, _, transport, _ = _stack()
    controller.submit_move_relative(MoveRelativeCommand(1.0, 0.0))
    latest = MoveRelativeCommand(2.0, -1.0)
    controller.submit_move_relative(latest)

    controller.flush_pending_motion()

    request = decode_request(transport.raw_write_history[-1])
    assert request.command is CommandCode.MOVE_RELATIVE
    assert request.payload == MoveRelativePayload(-18, -9)
    assert controller.pending_motion is None


def test_successful_relative_motion_invalidates_command_rate_model() -> None:
    controller, hal, _, _, _ = _stack()
    controller.motor_off()
    assert hal.platform_motion_snapshot.valid

    controller.submit_move_relative(MoveRelativeCommand(1.0, 0.0))
    controller.flush_pending_motion()

    assert not hal.platform_motion_snapshot.valid


def test_zero_effective_relative_motion_preserves_valid_command_rate_model() -> None:
    controller, hal, _, transport, _ = _stack()
    controller.motor_off()
    before = hal.platform_motion_snapshot
    assert before.valid

    transport.raw_write_history.clear()
    controller.submit_move_relative(MoveRelativeCommand(0.01, 0.0))
    controller.flush_pending_motion()

    request = decode_request(transport.raw_write_history[-1])
    assert request.command is CommandCode.MOVE_RELATIVE
    assert request.payload == MoveRelativePayload(0, 0)
    assert hal.platform_motion_snapshot == before


def test_zero_effective_relative_motion_does_not_revalidate_unknown_rate_model() -> None:
    controller, hal, _, _, _ = _stack()
    controller.motor_off()
    controller.submit_move_relative(MoveRelativeCommand(1.0, 0.0))
    controller.flush_pending_motion()
    assert not hal.platform_motion_snapshot.valid

    controller.submit_move_relative(MoveRelativeCommand(0.01, 0.0))
    controller.flush_pending_motion()

    assert not hal.platform_motion_snapshot.valid


def test_relative_to_tracking_without_relative_move_does_not_zero_settle() -> None:
    controller, hal, _, _, clock = _stack()
    controller.motor_on()

    result = controller.set_control_mode(TurretControlMode.TRACKING)

    assert result is not None and result.response is not None
    assert result.response.result is ResultCode.OK
    assert not hal.platform_motion_zero_settling
    clock.now = 0.1
    assert controller.submit_tracking_control(
        1, _tracking_error(_target(), 2.0)
    )
    assert controller.pid_x.has_sample
    assert controller.pending_motion is not None



def test_relative_to_tracking_recovers_command_model_after_zero_settle() -> None:
    config = _config(
        max_speed_x=90.0,
        max_speed_y=45.0,
        acceleration_x=180.0,
        acceleration_y=90.0,
    )
    clock = _Clock()
    command_clock = _NsClock(1_000_000_000)
    controller, hal, _, transport, _ = _stack(
        config,
        clock=clock,
        command_clock=command_clock,
    )
    controller.motor_off()
    controller.motor_on()
    controller.submit_move_relative(MoveRelativeCommand(1.0, 0.0))
    controller.flush_pending_motion()
    assert not hal.platform_motion_snapshot.valid

    transport.raw_write_history.clear()
    command_clock.now = 2_000_000_000
    result = controller.set_control_mode(TurretControlMode.TRACKING)

    assert result is not None and result.response is not None
    assert result.response.result is ResultCode.OK
    assert controller.control_mode is TurretControlMode.TRACKING
    assert hal.platform_motion_zero_settling
    assert not hal.platform_motion_snapshot.valid
    assert [decode_request(raw).payload for raw in transport.raw_write_history] == [
        SetVelocityPayload(0, 0)
    ]

    clock.now = 0.1
    assert not controller.submit_tracking_control(
        1, _tracking_error(_target(), 2.0)
    )
    assert controller.pending_motion is None
    assert len(transport.raw_write_history) == 1

    command_clock.now = 2_749_999_999
    assert hal.platform_motion_zero_settling
    assert not hal.platform_motion_snapshot.valid

    command_clock.now = 2_750_000_000
    assert not hal.platform_motion_zero_settling
    snapshot = hal.platform_motion_snapshot
    assert snapshot.valid
    assert snapshot.anchors[-1].timestamp_ns == 2_750_000_000
    assert snapshot.anchors[-1].modeled_rate_x_deg_s == 0.0
    assert snapshot.anchors[-1].modeled_rate_y_deg_s == 0.0

    clock.now = 0.8
    assert controller.submit_tracking_control(
        1, _tracking_error(_target(), 2.0)
    )
    assert controller.pending_motion is not None


def test_relative_to_tracking_uses_confirmed_relative_speed_bound(
    tmp_path: Path,
) -> None:
    config = _config(
        max_speed_x=90.0,
        max_speed_y=45.0,
        acceleration_x=180.0,
        acceleration_y=90.0,
    )
    clock = _Clock()
    command_clock = _NsClock(1_000_000_000)
    controller, hal, _, transport, _ = _stack(
        config,
        clock=clock,
        command_clock=command_clock,
    )
    controller.motor_off()
    assert hal.sync_stm32_config() is not None
    controller.motor_on()
    controller.submit_move_relative(MoveRelativeCommand(1.0, 0.0))
    controller.flush_pending_motion()

    transport.raw_write_history.clear()
    command_clock.now = 2_000_000_000
    runtime_log = tmp_path / "runtime.log"
    with session_file_logging(
        runtime_log,
        level=logging.DEBUG,
        run_id="relative-zero-settle-test",
        verbose=True,
    ):
        result = controller.set_control_mode(TurretControlMode.TRACKING)

        assert result is not None and result.response is not None
        assert result.response.result is ResultCode.OK
        assert hal.platform_motion_zero_settling
        assert not hal.platform_motion_snapshot.valid

        clock.now = 0.1
        assert not controller.submit_tracking_control(
            1, _tracking_error(_target(), 2.0)
        )
        assert controller.pending_motion is None

        command_clock.now = 2_367_260_393
        assert hal.platform_motion_zero_settling
        command_clock.now = 2_367_260_394
        assert not hal.platform_motion_zero_settling
        assert hal.platform_motion_snapshot.valid

    messages = runtime_log.read_text(encoding="utf-8")
    assert "PLATFORM_ZERO_SETTLE_START" in messages
    assert '"bound_source":"relative_motion_bound"' in messages
    assert '"settle_duration_ms":367.260394' in messages
    assert "PLATFORM_ZERO_SETTLE_END" in messages

    clock.now = 0.5
    assert controller.submit_tracking_control(
        2, _tracking_error(_target(), 2.0)
    )
    assert controller.pending_motion is not None


def test_relative_speed_bound_falls_back_after_live_stm32_config_change(
) -> None:
    config = _config(
        max_speed_x=90.0,
        max_speed_y=45.0,
        acceleration_x=180.0,
        acceleration_y=90.0,
    )
    command_clock = _NsClock(1_000_000_000)
    controller, hal, _, _, _ = _stack(config, command_clock=command_clock)
    controller.motor_off()
    assert hal.sync_stm32_config() is not None
    controller.motor_on()
    controller.submit_move_relative(MoveRelativeCommand(1.0, 0.0))
    controller.flush_pending_motion()

    changed = replace(
        config,
        stm32=replace(
            config.stm32,
            max_speed_x_deg_s=120.0,
            acceleration_x_deg_s2=120.0,
        ),
    )
    command_clock.now = 1_500_000_000
    result = hal.apply_config_update(ConfigUpdate(1, changed))
    assert result is not None and result.response is not None
    assert result.response.result is ResultCode.OK

    command_clock.now = 2_000_000_000
    result = controller.set_control_mode(TurretControlMode.TRACKING)
    assert result is not None and result.response is not None
    assert result.response.result is ResultCode.OK

    command_clock.now = 3_249_999_999
    assert hal.platform_motion_zero_settling
    command_clock.now = 3_250_000_000
    assert not hal.platform_motion_zero_settling
    assert hal.platform_motion_snapshot.valid


def test_relative_speed_bound_accumulates_across_small_relative_sequence() -> None:
    config = _config(
        invert_x=False,
        full_steps_x=4000,
        full_steps_y=4000,
        microstep_x=1,
        microstep_y=1,
        max_speed_x=800.0,
        max_speed_y=800.0,
        acceleration_x=150.0,
        acceleration_y=150.0,
    )
    command_clock = _NsClock(1_000_000_000)
    controller, hal, _, _, _ = _stack(config, command_clock=command_clock)
    controller.motor_off()
    assert hal.sync_stm32_config() is not None
    controller.motor_on()

    # Matches the small relative sequence observed in the reproduced runtime log:
    # (3, 33), (2, 42), (1, 42) physical steps with 4000 STEP/rev mechanics.
    controller.submit_move_relative(MoveRelativeCommand(0.27, 2.97))
    controller.flush_pending_motion()
    controller.submit_move_relative(MoveRelativeCommand(0.18, 3.78))
    controller.flush_pending_motion()
    controller.submit_move_relative(MoveRelativeCommand(0.09, 3.78))
    controller.flush_pending_motion()

    command_clock.now = 2_000_000_000
    result = controller.set_control_mode(TurretControlMode.TRACKING)
    assert result is not None and result.response is not None
    assert result.response.result is ResultCode.OK

    # Old Vmax/a recovery would wait ~5.58 s. The accumulated conservative
    # relative-motion bound needs only ~0.634 s including the 250 ms margin.
    command_clock.now = 2_634_149_041
    assert hal.platform_motion_zero_settling
    command_clock.now = 2_634_149_042
    assert not hal.platform_motion_zero_settling
    assert hal.platform_motion_snapshot.valid


def test_controller_tracking_pending_is_latest_and_revision_processed_once() -> None:
    controller, _, _, transport, clock = _stack()
    _enter_tracking_off(controller, transport)
    target = _target()

    assert controller.submit_tracking_control(1, _tracking_error(target, 1.0))
    first_pending = controller.pending_motion
    clock.now = 0.05
    assert not controller.submit_tracking_control(1, _tracking_error(target, 10.0))
    assert controller.pending_motion == first_pending
    assert controller.submit_tracking_control(2, _tracking_error(target, 2.0))

    controller.flush_pending_motion()

    assert len(transport.raw_write_history) == 1
    assert decode_request(transport.raw_write_history[0]).command is CommandCode.SET_VELOCITY
    assert controller.last_processed_revision == 2


def test_tracking_backlash_reversal_sends_new_direction_and_holds_integrator() -> None:
    config = _config(
        kp_x=1.0,
        ki_x=1.0,
        kd_x=0.0,
        kp_y=0.0,
        ki_y=0.0,
        kd_y=0.0,
        acceleration_x=10.0,
        watchdog_ms=2000,
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_on(controller, transport)
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(direction=1, redirected_timestamp_s=1.0),
        y=None,
    )
    target = _target()

    controller.submit_tracking_control(1, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.1
    controller.submit_tracking_control(2, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    before = controller.pid_x.i_term
    assert before == pytest.approx(0.1)

    clock.now = 0.2
    controller.submit_tracking_control(3, _tracking_error(target, -1.0))

    pending = controller.pending_motion
    assert isinstance(pending, AxisVelocitySetpoint)
    assert pending.velocity_x_deg_s < 0.0
    assert controller.pid_x.i_term == before
    assert controller.pid_x.last_step is not None
    assert not controller.pid_x.last_step.integrator_updated
    assert controller.flush_pending_motion() is not None


def test_tracking_backlash_hold_is_axis_specific_and_requires_matching_redirect() -> None:
    config = _config(
        kp_x=1.0,
        ki_x=1.0,
        kd_x=0.0,
        kp_y=1.0,
        ki_y=1.0,
        kd_y=0.0,
        acceleration_x=10.0,
        acceleration_y=10.0,
        watchdog_ms=2000,
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_on(controller, transport)
    target = _target()
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(direction=1, redirected_timestamp_s=1.0),
        y=_backlash_axis(direction=1, redirected_timestamp_s=10.0),
    )

    controller.submit_tracking_control(1, _tracking_error(target, 1.0, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.1
    controller.submit_tracking_control(2, _tracking_error(target, 1.0, 1.0))
    assert controller.flush_pending_motion() is not None
    x_before = controller.pid_x.i_term

    clock.now = 0.2
    controller.submit_tracking_control(3, _tracking_error(target, -1.0, 1.0))
    assert controller.flush_pending_motion() is not None
    assert controller.pid_x.i_term == x_before

    # A Y-axis redirect must not release an X-axis hold.
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(direction=1, redirected_timestamp_s=1.0),
        y=_backlash_axis(direction=-1, redirected_timestamp_s=11.0),
    )
    clock.now = 0.3
    controller.submit_tracking_control(4, _tracking_error(target, -1.0, 1.0))
    assert controller.pid_x.i_term == x_before
    assert controller.pid_x.last_step is not None
    assert not controller.pid_x.last_step.integrator_updated
    assert controller.flush_pending_motion() is not None

    # A new X redirect timestamp with the wrong direction also cannot release it.
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(direction=1, redirected_timestamp_s=2.0),
        y=_backlash_axis(direction=-1, redirected_timestamp_s=11.0),
    )
    clock.now = 0.4
    controller.submit_tracking_control(5, _tracking_error(target, -1.0, 1.0))
    assert controller.pid_x.i_term == x_before
    assert controller.pid_x.last_step is not None
    assert not controller.pid_x.last_step.integrator_updated
    assert controller.flush_pending_motion() is not None

    # Only the matching X-axis redirect releases the X hold.
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(direction=-1, redirected_timestamp_s=2.0),
        y=_backlash_axis(direction=-1, redirected_timestamp_s=11.0),
    )
    clock.now = 0.5
    controller.submit_tracking_control(6, _tracking_error(target, -1.0, 1.0))
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.integrator_updated
    assert controller.pid_x.i_term < x_before


def test_tracking_backlash_hold_releases_on_calibrated_timeout() -> None:
    config = _config(
        kp_x=1.0,
        ki_x=1.0,
        kd_x=0.0,
        acceleration_x=100.0,
        watchdog_ms=5000,
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_on(controller, transport)
    target = _target()
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(
            positive_to_negative_s=0.2,
            direction=1,
            redirected_timestamp_s=1.0,
        ),
        y=None,
    )

    controller.submit_tracking_control(1, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.1
    controller.submit_tracking_control(2, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    before = controller.pid_x.i_term

    clock.now = 0.2
    controller.submit_tracking_control(3, _tracking_error(target, -1.0))
    assert controller.pid_x.i_term == before
    assert controller.flush_pending_motion() is not None

    # Previous applied velocity is ~1.1 deg/s, so braking is ~0.011 s and the
    # calibrated hold expires well before t=0.5 s.
    clock.now = 0.5
    controller.submit_tracking_control(4, _tracking_error(target, -1.0))
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.integrator_updated
    assert controller.pid_x.i_term < before


def test_tracking_backlash_uses_negative_to_positive_directional_delay() -> None:
    config = _config(
        kp_x=1.0,
        ki_x=1.0,
        kd_x=0.0,
        acceleration_x=100.0,
        watchdog_ms=5000,
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_on(controller, transport)
    target = _target()
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(
            positive_to_negative_s=1.0,
            negative_to_positive_s=0.1,
            direction=-1,
            redirected_timestamp_s=1.0,
        ),
        y=None,
    )

    controller.submit_tracking_control(1, _tracking_error(target, -1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.1
    controller.submit_tracking_control(2, _tracking_error(target, -1.0))
    assert controller.flush_pending_motion() is not None
    before = controller.pid_x.i_term

    clock.now = 0.2
    controller.submit_tracking_control(3, _tracking_error(target, 1.0))
    assert controller.pid_x.i_term == before
    assert controller.flush_pending_motion() is not None

    # The -→+ delay is 0.1 s. If the opposite 1.0 s delay were selected by
    # mistake, this sample would still be held.
    clock.now = 0.35
    controller.submit_tracking_control(4, _tracking_error(target, 1.0))
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.integrator_updated
    assert controller.pid_x.i_term > before


def test_tracking_backlash_invalid_input_disables_hold_fail_closed() -> None:
    config = _config(
        kp_x=1.0,
        ki_x=1.0,
        kd_x=0.0,
        acceleration_x=10.0,
        watchdog_ms=2000,
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_on(controller, transport)
    target = _target()
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(direction=1, redirected_timestamp_s=1.0),
        y=None,
    )

    controller.submit_tracking_control(1, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.1
    controller.submit_tracking_control(2, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    before = controller.pid_x.i_term
    clock.now = 0.2
    controller.submit_tracking_control(3, _tracking_error(target, -1.0))
    assert controller.pid_x.i_term == before
    assert controller.flush_pending_motion() is not None

    controller.update_tracking_backlash_inputs(x=None, y=None)
    clock.now = 0.3
    controller.submit_tracking_control(4, _tracking_error(target, -1.0))

    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.integrator_updated
    assert controller.pid_x.i_term < before


def test_tracking_backlash_target_change_clears_previous_hold() -> None:
    config = _config(
        kp_x=1.0,
        ki_x=1.0,
        kd_x=0.0,
        acceleration_x=10.0,
        watchdog_ms=2000,
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_on(controller, transport)
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(direction=1, redirected_timestamp_s=1.0),
        y=None,
    )
    first = _target(1)
    second = _target(2)

    controller.submit_tracking_control(1, _tracking_error(first, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.1
    controller.submit_tracking_control(2, _tracking_error(first, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.2
    controller.submit_tracking_control(3, _tracking_error(first, -1.0))
    assert controller.pid_x.last_step is not None
    assert not controller.pid_x.last_step.integrator_updated

    clock.now = 0.3
    controller.submit_tracking_control(4, _tracking_error(second, -1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.4
    controller.submit_tracking_control(5, _tracking_error(second, -1.0))

    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.integrator_updated
    assert controller.pid_x.i_term < 0.0


def test_tracking_backlash_runtime_config_update_clears_active_hold() -> None:
    config = _config(
        kp_x=1.0,
        ki_x=1.0,
        kd_x=0.0,
        acceleration_x=10.0,
        watchdog_ms=2000,
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_on(controller, transport)
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(direction=1, redirected_timestamp_s=1.0),
        y=None,
    )
    target = _target()

    controller.submit_tracking_control(1, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.1
    controller.submit_tracking_control(2, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.2
    controller.submit_tracking_control(3, _tracking_error(target, -1.0))
    assert controller.pid_x.last_step is not None
    assert not controller.pid_x.last_step.integrator_updated
    assert controller.flush_pending_motion() is not None
    before = controller.pid_x.i_term

    updated = replace(
        config,
        stm32=replace(config.stm32, acceleration_x_deg_s2=20.0),
    )
    controller.apply_config_update(ConfigUpdate(1, updated))

    clock.now = 0.3
    controller.submit_tracking_control(4, _tracking_error(target, -1.0))
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.integrator_updated
    assert controller.pid_x.i_term < before


@pytest.mark.parametrize(
    "boundary",
    ["invalidate", "stop", "motor_off", "emergency", "recovery", "mode_change"],
)
def test_tracking_backlash_hold_does_not_survive_safety_boundaries(
    boundary: str,
) -> None:
    config = _config(
        kp_x=1.0,
        ki_x=1.0,
        kd_x=0.0,
        acceleration_x=10.0,
        watchdog_ms=2000,
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_on(controller, transport)
    target = _target()
    controller.update_tracking_backlash_inputs(
        x=_backlash_axis(direction=1, redirected_timestamp_s=1.0),
        y=None,
    )

    controller.submit_tracking_control(1, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.1
    controller.submit_tracking_control(2, _tracking_error(target, 1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.2
    controller.submit_tracking_control(3, _tracking_error(target, -1.0))
    assert controller.pid_x.last_step is not None
    assert not controller.pid_x.last_step.integrator_updated

    if boundary == "invalidate":
        assert controller.invalidate_tracking_control(4)
    elif boundary == "stop":
        controller.stop_motion()
    elif boundary == "motor_off":
        controller.motor_off()
        controller.motor_on()
    elif boundary == "emergency":
        controller.emergency_stop()
        controller.motor_on()
    elif boundary == "recovery":
        controller.reset_for_transport_recovery()
        controller.motor_on()
    elif boundary == "mode_change":
        controller.set_control_mode(TurretControlMode.RELATIVE)
        controller.set_control_mode(TurretControlMode.TRACKING)
    else:  # pragma: no cover
        raise AssertionError(boundary)

    # The old hold must be gone. A fresh same-direction pair after the boundary
    # therefore resumes ordinary integration instead of inheriting stale state.
    clock.now = 0.3
    controller.submit_tracking_control(5, _tracking_error(target, -1.0))
    assert controller.flush_pending_motion() is not None
    clock.now = 0.4
    controller.submit_tracking_control(6, _tracking_error(target, -1.0))
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.integrator_updated


def test_controller_applies_valid_prediction_and_velocity_feed_forward() -> None:
    tracking = _tracking_control_config()
    tracking = replace(
        tracking,
        feed_forward=replace(
            tracking.feed_forward,
            enabled=True,
            gain_x=0.5,
            gain_y=0.25,
        ),
        prediction=replace(tracking.prediction, enabled=True),
    )
    config = _config(
        kp_x=2.0,
        ki_x=0.0,
        kd_x=0.0,
        kp_y=2.0,
        ki_y=0.0,
        kd_y=0.0,
    )
    controller, _, _, transport, _ = _stack(
        config,
        tracking_control_config=tracking,
    )
    _enter_tracking_off(controller, transport)

    controller.submit_tracking_control(
        1,
        _tracking_error(
            _target(),
            1.0,
            -1.0,
            target_rate_x=4.0,
            target_rate_y=-8.0,
            prediction_x=0.5,
            prediction_y=-0.25,
            valid_x=True,
            valid_y=True,
        ),
    )

    assert controller.pending_motion == AxisVelocitySetpoint(5.0, -4.5, 1)
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.p_term == pytest.approx(3.0)
    assert controller.pid_x.last_step.feed_forward == pytest.approx(2.0)
    assert controller.pid_x.last_step.output == pytest.approx(5.0)
    assert controller.pid_y.last_step is not None
    assert controller.pid_y.last_step.feed_forward == pytest.approx(-2.0)


def test_controller_integral_targets_prediction_point_while_derivative_uses_real_error() -> None:
    tracking = _tracking_control_config()
    tracking = replace(
        tracking,
        prediction=replace(tracking.prediction, enabled=True),
    )
    config = _config(
        kp_x=0.0,
        ki_x=1.0,
        kd_x=2.0,
        kp_y=0.0,
        ki_y=0.0,
        kd_y=0.0,
        watchdog_ms=2000,
    )
    controller, _, _, transport, clock = _stack(
        config,
        tracking_control_config=tracking,
    )
    _enter_tracking_off(controller, transport)
    target = _target()

    # The turret is already on the predicted point: real error is exactly the
    # opposite of the prediction offset. P and I errors must therefore be zero.
    controller.submit_tracking_control(
        1,
        _tracking_error(
            target,
            -2.0,
            target_rate_x=4.0,
            prediction_x=2.0,
            valid_x=True,
        ),
    )
    clock.now = 1.0
    controller.submit_tracking_control(
        2,
        _tracking_error(
            target,
            -2.0,
            target_rate_x=4.0,
            prediction_x=2.0,
            valid_x=True,
        ),
    )

    assert controller.pid_x.i_term == 0.0
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.p_term == 0.0
    assert controller.pid_x.last_step.integral_error == 0.0
    assert controller.pid_x.last_step.d_term == 0.0

    # Moving only the prediction point must not produce derivative kick. The
    # derivative term remains based on the observed (real) tracking error.
    clock.now = 2.0
    controller.submit_tracking_control(
        3,
        _tracking_error(
            target,
            -2.0,
            target_rate_x=6.0,
            prediction_x=3.0,
            valid_x=True,
        ),
    )

    assert controller.pid_x.i_term == pytest.approx(1.0)
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.integral_error == pytest.approx(1.0)
    assert controller.pid_x.last_step.d_term == 0.0


def test_invalid_axis_suppresses_prediction_and_ff_but_keeps_pid() -> None:
    tracking = _tracking_control_config()
    tracking = replace(
        tracking,
        feed_forward=replace(
            tracking.feed_forward, enabled=True, gain_x=10.0
        ),
        prediction=replace(tracking.prediction, enabled=True),
    )
    config = _config(kp_x=2.0, ki_x=0.0, kd_x=0.0)
    controller, _, _, transport, _ = _stack(
        config,
        tracking_control_config=tracking,
    )
    _enter_tracking_off(controller, transport)

    controller.submit_tracking_control(
        1,
        _tracking_error(
            _target(),
            1.0,
            target_rate_x=20.0,
            prediction_x=1.0,
            valid_x=False,
        ),
    )

    assert controller.pending_motion == AxisVelocitySetpoint(2.0, 0.0, 1)
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.proportional_offset == 0.0
    assert controller.pid_x.last_step.integral_offset == 0.0
    assert controller.pid_x.last_step.integral_error == pytest.approx(1.0)
    assert controller.pid_x.last_step.feed_forward == 0.0


def test_ff_config_replacement_does_not_reset_pid_state() -> None:
    tracking = _tracking_control_config()
    config = _config(kp_x=0.0, ki_x=1.0, kd_x=0.0, watchdog_ms=1000)
    controller, _, _, transport, clock = _stack(
        config,
        tracking_control_config=tracking,
    )
    _enter_tracking_off(controller, transport)
    target = _target()
    controller.submit_tracking_control(1, _tracking_error(target, 1.0))
    clock.now = 0.5
    controller.submit_tracking_control(2, _tracking_error(target, 1.0))
    before = controller.pid_x.i_term

    controller.apply_tracking_control_config(
        replace(
            tracking,
            feed_forward=replace(
                tracking.feed_forward,
                enabled=True,
                gain_x=0.5,
            ),
        )
    )

    assert controller.pid_x.has_sample
    assert controller.pid_x.i_term == before

    clock.now = 1.0
    controller.submit_tracking_control(
        3,
        _tracking_error(
            target,
            1.0,
            target_rate_x=4.0,
            valid_x=True,
        ),
    )
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.feed_forward == pytest.approx(2.0)

    controller.apply_tracking_control_config(tracking)
    assert controller.pid_x.has_sample
    clock.now = 1.5
    controller.submit_tracking_control(
        4,
        _tracking_error(
            target,
            1.0,
            target_rate_x=4.0,
            valid_x=True,
        ),
    )
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.feed_forward == 0.0


def test_target_change_resets_pid_before_new_tracking_sample() -> None:
    controller, _, _, transport, clock = _stack()
    _enter_tracking_off(controller, transport)

    controller.submit_tracking_control(1, _tracking_error(_target(1), 1.0))
    clock.now = 0.05
    controller.submit_tracking_control(2, _tracking_error(_target(1), 2.0))
    assert controller.pid_x.i_term != 0.0

    clock.now = 0.06
    controller.submit_tracking_control(3, _tracking_error(_target(2), 1.0))

    assert controller.pid_x.i_term == 0.0
    assert controller.pending_motion == AxisVelocitySetpoint(2.0, 0.0, 1)


def test_long_tracking_gap_resets_pid_before_next_sample() -> None:
    controller, _, _, transport, clock = _stack(_config(watchdog_ms=100))
    _enter_tracking_off(controller, transport)
    target = _target()

    controller.submit_tracking_control(1, _tracking_error(target, 1.0))
    clock.now = 0.05
    controller.submit_tracking_control(2, _tracking_error(target, 2.0))
    assert controller.pid_x.i_term != 0.0

    clock.now = 0.2
    controller.submit_tracking_control(3, _tracking_error(target, 1.0))

    assert controller.pid_x.i_term == 0.0
    assert controller.pending_motion == AxisVelocitySetpoint(2.0, 0.0, 1)


def test_runtime_gain_change_resets_only_changed_axis_in_tracking() -> None:
    config = _config(kp_x=0.0, kd_x=0.0, kp_y=0.0, kd_y=0.0)
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_off(controller, transport)
    target = _target()
    controller.submit_tracking_control(1, _tracking_error(target, 1.0, 1.0))
    clock.now = 0.05
    controller.submit_tracking_control(2, _tracking_error(target, 1.0, 1.0))
    assert controller.pid_x.i_term > 0
    assert controller.pid_y.i_term > 0

    changed_pid = replace(config.controller, pid_kp_x=3.0)
    controller.apply_config_update(ConfigUpdate(1, replace(config, controller=changed_pid)))

    assert not controller.pid_x.has_sample
    assert controller.pid_x.i_term == 0.0
    assert controller.pid_y.has_sample
    assert controller.pid_y.i_term > 0


def test_runtime_limit_decrease_clamps_i_increase_preserves_and_gain_reset_wins() -> None:
    config = _config(
        kp_x=0.0, ki_x=1.0, kd_x=0.0, max_speed_x=10.0, watchdog_ms=1000
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_off(controller, transport)
    target = _target()
    controller.submit_tracking_control(1, _tracking_error(target, 4.0))
    clock.now = 0.5
    controller.submit_tracking_control(2, _tracking_error(target, 4.0))
    assert controller.pid_x.i_term == pytest.approx(2.0)

    lower = replace(config, stm32=replace(config.stm32, max_speed_x_deg_s=0.5))
    controller.apply_config_update(ConfigUpdate(1, lower))
    assert controller.pid_x.i_term == pytest.approx(0.5)
    assert controller.pid_x.has_sample

    higher = replace(lower, stm32=replace(lower.stm32, max_speed_x_deg_s=20.0))
    controller.apply_config_update(ConfigUpdate(2, higher))
    assert controller.pid_x.i_term == pytest.approx(0.5)
    assert controller.pid_x.has_sample

    gains_and_limit = replace(
        higher,
        controller=replace(higher.controller, pid_kp_x=1.0),
        stm32=replace(higher.stm32, max_speed_x_deg_s=0.25),
    )
    controller.apply_config_update(ConfigUpdate(3, gains_and_limit))
    assert controller.pid_x.i_term == 0.0
    assert not controller.pid_x.has_sample
    assert controller.pid_x.output_limit == 0.25



def test_runtime_integral_limit_update_clamps_without_resetting_pid_history() -> None:
    config = _config(
        kp_x=0.0, ki_x=1.0, kd_x=0.0, max_speed_x=10.0, watchdog_ms=1000
    )
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_off(controller, transport)
    target = _target()
    controller.submit_tracking_control(1, _tracking_error(target, 4.0))
    clock.now = 0.5
    controller.submit_tracking_control(2, _tracking_error(target, 4.0))
    assert controller.pid_x.i_term == pytest.approx(2.0)
    assert controller.pid_x.has_sample

    limited = replace(
        config,
        controller=replace(
            config.controller,
            pid_integral_limit_x_deg_s=0.75,
        ),
    )
    controller.apply_config_update(ConfigUpdate(1, limited))

    assert controller.pid_x.integral_limit == pytest.approx(0.75)
    assert controller.pid_x.i_term == pytest.approx(0.75)
    assert controller.pid_x.has_sample

    disabled = replace(
        limited,
        controller=replace(
            limited.controller,
            pid_integral_limit_x_deg_s=0.0,
        ),
    )
    controller.apply_config_update(ConfigUpdate(2, disabled))
    assert controller.pid_x.integral_limit == 0.0
    assert controller.pid_x.i_term == 0.0
    assert controller.pid_x.has_sample

def test_config_update_itself_does_not_change_mode_or_create_motion() -> None:
    config = _config()
    controller, _, _, _, _ = _stack(config)
    original = MoveRelativeCommand(1.0, 0.0)
    controller.submit_move_relative(original)
    changed = replace(config, controller=replace(config.controller, pid_kp_x=5.0))

    controller.apply_config_update(ConfigUpdate(1, changed))

    assert controller.control_mode is TurretControlMode.RELATIVE
    assert controller.pending_motion == original


def test_mode_transition_zero_handshake_applies_only_after_ok() -> None:
    endpoint = FakeStm32Endpoint()
    controller, hal, _, transport, _ = _stack(transport=FakeTransport(endpoint))
    controller.motor_on()
    transport.raw_write_history.clear()
    endpoint.queue_response(FakeResponseSpec(result=ResultCode.INVALID_STATE))

    failed = controller.set_control_mode(TurretControlMode.TRACKING)
    assert failed is not None and failed.response is not None
    assert failed.response.result is ResultCode.INVALID_STATE
    assert controller.control_mode is TurretControlMode.RELATIVE

    succeeded = controller.set_control_mode(TurretControlMode.TRACKING)
    assert succeeded is not None and succeeded.response is not None
    assert succeeded.response.result is ResultCode.OK
    assert controller.control_mode is TurretControlMode.TRACKING
    requests = [decode_request(raw) for raw in transport.raw_write_history]
    assert all(request.command is CommandCode.SET_VELOCITY for request in requests)
    assert all(request.payload == SetVelocityPayload(0, 0) for request in requests)
    assert hal.motor_state is MotorState.ON


def test_mode_transition_zero_updates_command_model_target() -> None:
    command_clock = _NsClock(1_000_000_000)
    controller, hal, _, _, _ = _stack(command_clock=command_clock)
    controller.motor_off()
    controller.motor_on()
    command_clock.now = 1_100_000_000
    hal.set_velocity(AxisVelocitySetpoint(10.0, 0.0, 5))
    command_clock.now = 1_200_000_000

    controller.set_control_mode(TurretControlMode.TRACKING)

    anchor = hal.platform_motion_snapshot.anchors[-1]
    assert anchor.timestamp_ns == 1_200_000_000
    assert anchor.commanded_rate_x_deg_s == 0.0
    assert anchor.commanded_rate_y_deg_s == 0.0


@pytest.mark.parametrize("mode", [TurretControlMode.RELATIVE, TurretControlMode.TRACKING])
def test_stop_motion_invalidates_pending_keeps_mode_and_sends_zero_when_on(
    mode: TurretControlMode,
) -> None:
    controller, _, _, transport, _ = _stack()
    controller.motor_on()
    if mode is TurretControlMode.TRACKING:
        controller.set_control_mode(mode)
        controller.submit_tracking_control(1, _tracking_error(_target(), 1.0))
    else:
        controller.submit_move_relative(MoveRelativeCommand(1.0, 0.0))
    transport.raw_write_history.clear()

    result = controller.stop_motion()

    assert result is not None and result.response is not None
    assert result.response.result is ResultCode.OK
    assert controller.control_mode is mode
    assert controller.pending_motion is None
    request = decode_request(transport.raw_write_history[-1])
    assert request.command is CommandCode.SET_VELOCITY
    assert request.payload == SetVelocityPayload(0, 0)


def test_stop_motion_zero_updates_command_model_target() -> None:
    command_clock = _NsClock(1_000_000_000)
    controller, hal, _, _transport, _ = _stack(command_clock=command_clock)
    controller.motor_off()
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    command_clock.now = 1_100_000_000
    controller.submit_tracking_control(1, _tracking_error(_target(), 2.0))
    controller.flush_pending_motion()
    command_clock.now = 1_200_000_000

    controller.stop_motion()

    anchor = hal.platform_motion_snapshot.anchors[-1]
    assert anchor.timestamp_ns == 1_200_000_000
    assert anchor.commanded_rate_x_deg_s == 0.0
    assert anchor.commanded_rate_y_deg_s == 0.0


def test_motor_off_invalidates_motion_and_motor_on_does_not_replay_it() -> None:
    controller, hal, _, transport, _ = _stack()
    controller.submit_move_relative(MoveRelativeCommand(5.0, 0.0))

    controller.motor_off()
    assert controller.pending_motion is None
    assert hal.motor_state is MotorState.OFF

    transport.raw_write_history.clear()
    controller.submit_move_relative(MoveRelativeCommand(3.0, 0.0))
    controller.motor_on()

    assert hal.motor_state is MotorState.ON
    assert controller.pending_motion is None
    assert [decode_request(raw).command for raw in transport.raw_write_history] == [
        CommandCode.MOTOR_ON
    ]


def test_zero_velocity_tracking_setpoint_is_ordinary_motion_not_hidden_stop() -> None:
    controller, _, _, transport, _ = _stack()
    _enter_tracking_off(controller, transport)

    controller.submit_tracking_control(1, _tracking_error(_target(), 0.0, 0.0))
    assert controller.pid_x.has_sample and controller.pid_y.has_sample
    controller.flush_pending_motion()

    request = decode_request(transport.raw_write_history[-1])
    assert request.command is CommandCode.SET_VELOCITY
    assert request.payload == SetVelocityPayload(0, 0)
    assert controller.control_mode is TurretControlMode.TRACKING
    assert controller.pid_x.has_sample and controller.pid_y.has_sample


def test_emergency_clears_pending_and_resets_pid_via_existing_session_path() -> None:
    controller, _, session, transport, _ = _stack()
    _enter_tracking_off(controller, transport)
    controller.submit_tracking_control(1, _tracking_error(_target(), 1.0))
    transport.raw_write_history.clear()

    response = controller.emergency_stop()

    assert response is not None and response.result is ResultCode.OK
    assert controller.pending_motion is None
    assert not controller.pid_x.has_sample and not controller.pid_y.has_sample
    assert [decode_request(raw).command for raw in transport.raw_write_history] == [
        CommandCode.EMERGENCY_STOP
    ]
    assert session.next_request_id == 2


def test_emergency_motor_off_and_transport_loss_update_model_validity() -> None:
    command_clock = _NsClock(1_000_000_000)
    controller, hal, _, _transport, _ = _stack(command_clock=command_clock)
    controller.motor_off()
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    command_clock.now = 1_100_000_000
    controller.submit_tracking_control(1, _tracking_error(_target(), 2.0))
    controller.flush_pending_motion()
    assert hal.platform_motion_snapshot.valid

    command_clock.now = 1_200_000_000
    response = controller.emergency_stop()
    assert response is not None and response.result is ResultCode.OK
    emergency_anchor = hal.platform_motion_snapshot.anchors[-1]
    assert emergency_anchor.modeled_rate_x_deg_s == 0.0

    command_clock.now = 1_300_000_000
    controller.motor_off()
    motor_off_anchor = hal.platform_motion_snapshot.anchors[-1]
    assert motor_off_anchor.timestamp_ns == 1_300_000_000
    assert motor_off_anchor.modeled_rate_x_deg_s == 0.0

    controller.reset_for_transport_recovery()
    assert not hal.platform_motion_snapshot.valid
    assert hal.platform_motion_snapshot.anchors == ()


def test_tracking_invalidation_and_recovery_boundary_reset_controller_state() -> None:
    controller, hal, _, transport, _ = _stack()
    _enter_tracking_off(controller, transport)
    controller.submit_tracking_control(4, _tracking_error(_target(), 1.0))

    assert controller.invalidate_tracking_control(5)
    assert controller.pending_motion is None
    assert not controller.pid_x.has_sample
    assert controller.last_processed_revision == 5

    controller.submit_tracking_control(6, _tracking_error(_target(), 1.0))
    controller.reset_for_transport_recovery()
    assert controller.pending_motion is None
    assert not controller.pid_x.has_sample
    assert hal.motor_state is MotorState.UNKNOWN


def test_gain_change_outside_tracking_does_not_force_immediate_pid_reset() -> None:
    config = _config(kp_x=0.0, ki_x=1.0, kd_x=0.0, watchdog_ms=1000)
    controller, _, _, transport, clock = _stack(config)
    _enter_tracking_off(controller, transport)
    target = _target()
    controller.submit_tracking_control(1, _tracking_error(target, 2.0))
    clock.now = 0.5
    controller.submit_tracking_control(2, _tracking_error(target, 2.0))
    assert controller.pid_x.i_term == pytest.approx(1.0)

    controller.set_control_mode(TurretControlMode.RELATIVE)
    # The mode exit is itself a reset boundary; build state explicitly to prove
    # the config update does not add another hidden reset outside TRACKING.
    controller.pid_x.step(1.0, now_s=1.0)
    controller.pid_x.step(1.0, now_s=1.5)
    before = controller.pid_x.i_term
    changed = replace(config, controller=replace(config.controller, pid_kp_x=3.0))

    controller.apply_config_update(ConfigUpdate(1, changed))

    assert controller.pid_x.has_sample
    assert controller.pid_x.i_term == before
    assert controller.pid_x.gains.kp == 3.0


def test_tracking_to_relative_uses_zero_handshake_before_applying_mode() -> None:
    endpoint = FakeStm32Endpoint()
    controller, _, _, transport, _ = _stack(transport=FakeTransport(endpoint))
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    transport.raw_write_history.clear()
    endpoint.queue_response(FakeResponseSpec(result=ResultCode.INVALID_STATE))

    failed = controller.set_control_mode(TurretControlMode.RELATIVE)
    assert failed is not None and failed.response is not None
    assert failed.response.result is ResultCode.INVALID_STATE
    assert controller.control_mode is TurretControlMode.TRACKING

    succeeded = controller.set_control_mode(TurretControlMode.RELATIVE)
    assert succeeded is not None and succeeded.response is not None
    assert succeeded.response.result is ResultCode.OK
    assert controller.control_mode is TurretControlMode.RELATIVE
    assert [decode_request(raw).payload for raw in transport.raw_write_history] == [
        SetVelocityPayload(0, 0),
        SetVelocityPayload(0, 0),
    ]


def test_motor_off_invalidates_tracking_motion_and_resets_pid() -> None:
    controller, hal, _, transport, _ = _stack()
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    controller.submit_tracking_control(1, _tracking_error(_target(), 1.0))
    assert controller.pid_x.has_sample
    assert controller.pending_motion is not None
    transport.raw_write_history.clear()

    result = controller.motor_off()

    assert result.response is not None and result.response.result is ResultCode.OK
    assert controller.pending_motion is None
    assert not controller.pid_x.has_sample and not controller.pid_y.has_sample
    assert hal.motor_state is MotorState.OFF
    assert [decode_request(raw).command for raw in transport.raw_write_history] == [
        CommandCode.MOTOR_OFF
    ]


def test_disabled_prediction_and_ff_ignore_valid_rate_after_time_compensation() -> None:
    tracking = _tracking_control_config()
    assert not tracking.prediction.enabled
    assert not tracking.feed_forward.enabled
    config = _config(kp_x=2.0, ki_x=0.0, kd_x=0.0)
    controller, _, _, transport, _ = _stack(
        config,
        tracking_control_config=tracking,
    )
    _enter_tracking_off(controller, transport)

    controller.submit_tracking_control(
        1,
        _tracking_error(
            _target(),
            1.5,
            target_rate_x=80.0,
            prediction_x=5.0,
            valid_x=True,
        ),
    )

    assert controller.pending_motion == AxisVelocitySetpoint(3.0, 0.0, 1)
    assert controller.pid_x.last_step is not None
    assert controller.pid_x.last_step.proportional_offset == 0.0
    assert controller.pid_x.last_step.feed_forward == 0.0


def test_verbose_tracking_control_correlates_control_id_to_uart_tx(tmp_path) -> None:
    runtime_log = tmp_path / "runtime.log"
    with session_file_logging(
        runtime_log,
        level=logging.DEBUG,
        run_id="verbose-control-test",
        verbose=True,
    ):
        controller, _, _, transport, _ = _stack()
        _enter_tracking_off(controller, transport)
        sample = replace(
            _tracking_error(
                _target(),
                1.0,
                target_rate_x=2.0,
                target_rate_y=0.0,
                valid_x=True,
                valid_y=True,
            ),
            frame_id=42,
        )
        assert controller.submit_tracking_control(1, sample)
        controller.flush_pending_motion()

    events: dict[str, list[dict[str, object]]] = {}
    for line in runtime_log.read_text(encoding="utf-8").splitlines():
        for event_name in ("TRACK_CONTROL", "CONTROL_DECISION", "UART_TX", "UART_RX"):
            marker = f"{event_name} "
            if marker in line:
                events.setdefault(event_name, []).append(
                    json.loads(line.split(marker, 1)[1])
                )
                break

    control = events["TRACK_CONTROL"][-1]
    assert control["frame_id"] == 42
    control_id = control["control_id"]
    decision = events["CONTROL_DECISION"][-1]
    assert decision["control_id"] == control_id
    tx = next(
        event
        for event in reversed(events["UART_TX"])
        if event["command_type"] == "SET_VELOCITY"
    )
    assert tx["control_id"] == control_id
    assert tx["protocol_payload"]["velocity_x_steps_s"] != 0
    rx = next(
        event
        for event in reversed(events["UART_RX"])
        if event["command_type"] == "SET_VELOCITY"
    )
    assert rx["control_id"] == control_id
    assert rx["transaction_result"] == "ok"


def test_continue_tracking_motion_repeats_last_confirmed_velocity_without_pid_step() -> None:
    controller, _, _, transport, clock = _stack(_config(watchdog_ms=1000))
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    transport.raw_write_history.clear()
    target = _target()

    controller.submit_tracking_control(1, _tracking_error(target, 2.0, timestamp_ns=123))
    first_pending = controller.pending_motion
    assert isinstance(first_pending, AxisVelocitySetpoint)
    first_result = controller.flush_pending_motion()
    assert first_result is not None and first_result.response is not None
    assert first_result.response.result is ResultCode.OK
    first_payload = decode_request(transport.raw_write_history[-1]).payload
    pid_step_before = controller.pid_x.last_step
    i_term_before = controller.pid_x.i_term

    clock.now = 0.5
    assert controller.continue_tracking_motion(2)
    repeated = controller.pending_motion
    assert isinstance(repeated, AxisVelocitySetpoint)
    assert repeated.velocity_x_deg_s == first_pending.velocity_x_deg_s
    assert repeated.velocity_y_deg_s == first_pending.velocity_y_deg_s
    assert repeated.timestamp_ns == first_pending.timestamp_ns
    assert repeated.control_id != first_pending.control_id
    assert controller.pid_x.last_step is pid_step_before
    assert controller.pid_x.i_term == i_term_before

    repeated_result = controller.flush_pending_motion()
    assert repeated_result is not None and repeated_result.response is not None
    assert repeated_result.response.result is ResultCode.OK
    assert decode_request(transport.raw_write_history[-1]).payload == first_payload
    assert controller.pid_x.last_step is pid_step_before
    assert controller.pid_x.i_term == i_term_before


def test_verbose_continue_tracking_motion_records_repeat_decision(tmp_path) -> None:
    runtime_log = tmp_path / "runtime.log"
    with session_file_logging(
        runtime_log,
        level=logging.DEBUG,
        run_id="target-loss-hold-test",
        verbose=True,
    ):
        controller, _, _, transport, _ = _stack(_config(watchdog_ms=1000))
        controller.motor_on()
        controller.set_control_mode(TurretControlMode.TRACKING)
        transport.raw_write_history.clear()
        target = _target()
        assert controller.submit_tracking_control(1, _tracking_error(target, 2.0))
        first_pending = controller.pending_motion
        assert isinstance(first_pending, AxisVelocitySetpoint)
        controller.flush_pending_motion()
        assert controller.continue_tracking_motion(2)
        repeated = controller.pending_motion
        assert isinstance(repeated, AxisVelocitySetpoint)
        controller.flush_pending_motion()

    repeat_events: list[dict[str, object]] = []
    for line in runtime_log.read_text(encoding="utf-8").splitlines():
        marker = "CONTROL_DECISION "
        if marker not in line:
            continue
        payload = json.loads(line.split(marker, 1)[1])
        if payload.get("decision") == "repeat":
            repeat_events.append(payload)

    assert len(repeat_events) == 1
    repeat = repeat_events[0]
    assert repeat["control_id"] == repeated.control_id
    assert repeat["replaced_control_id"] == first_pending.control_id
    assert repeat["reason"] == "target_temporarily_missing"
    assert repeat["command_type"] == "SET_VELOCITY"


def test_continue_tracking_motion_requires_confirmed_velocity_and_is_cleared_by_invalidation() -> None:
    controller, _, _, transport, _ = _stack()
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    transport.raw_write_history.clear()

    assert not controller.continue_tracking_motion(1)
    assert controller.flush_pending_motion() is None
    assert transport.raw_write_history == []

    controller.submit_tracking_control(2, _tracking_error(_target(), 2.0))
    controller.flush_pending_motion()
    history_after_tracking = len(transport.raw_write_history)
    assert controller.invalidate_tracking_control(3)
    assert not controller.continue_tracking_motion(4)
    assert controller.flush_pending_motion() is None
    assert len(transport.raw_write_history) == history_after_tracking


@pytest.mark.parametrize(
    "boundary",
    ["stop", "motor_off", "emergency", "recovery", "mode_change"],
)
def test_tracking_velocity_hold_does_not_survive_safety_boundaries(boundary: str) -> None:
    controller, _, _, transport, _ = _stack()
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    controller.submit_tracking_control(1, _tracking_error(_target(), 2.0))
    controller.flush_pending_motion()

    if boundary == "stop":
        controller.stop_motion()
    elif boundary == "motor_off":
        controller.motor_off()
    elif boundary == "emergency":
        controller.emergency_stop()
    elif boundary == "recovery":
        controller.reset_for_transport_recovery()
    elif boundary == "mode_change":
        controller.set_control_mode(TurretControlMode.RELATIVE)
    else:  # pragma: no cover
        raise AssertionError(boundary)

    history_start = len(transport.raw_write_history)
    assert not controller.continue_tracking_motion(2)
    assert controller.flush_pending_motion() is None
    assert len(transport.raw_write_history) == history_start


def test_operator_trim_adds_to_tracking_and_survives_tracking_invalidation() -> None:
    config = _config(
        kp_x=1.0, ki_x=0.0, kd_x=0.0,
        kp_y=1.0, ki_y=0.0, kd_y=0.0,
        max_speed_x=20.0, max_speed_y=20.0, watchdog_ms=1000,
    )
    controller, _, _, transport, _ = _stack(config)
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    transport.raw_write_history.clear()

    assert not controller.submit_operator_motion(_operator_motion())
    assert controller.flush_pending_motion() is None
    transport.raw_write_history.clear()

    assert controller.submit_tracking_control(1, _tracking_error(_target(), 4.0))
    base = controller.pending_motion
    assert isinstance(base, AxisVelocitySetpoint)
    assert base.velocity_x_deg_s == pytest.approx(4.0)
    controller.flush_pending_motion()

    assert controller.submit_operator_motion(_operator_motion(x=3.0, timestamp_ns=20))
    combined = controller.pending_motion
    assert isinstance(combined, AxisVelocitySetpoint)
    assert combined.velocity_x_deg_s == pytest.approx(7.0)
    controller.flush_pending_motion()

    assert controller.continue_tracking_motion(2)
    held = controller.pending_motion
    assert isinstance(held, AxisVelocitySetpoint)
    assert held.velocity_x_deg_s == pytest.approx(7.0)
    controller.flush_pending_motion()

    assert controller.invalidate_tracking_control(3)
    manual_only = controller.pending_motion
    assert isinstance(manual_only, AxisVelocitySetpoint)
    assert manual_only.velocity_x_deg_s == pytest.approx(3.0)
    controller.flush_pending_motion()


def test_operator_trim_final_sum_is_clamped_by_existing_stm32_speed_limit() -> None:
    config = _config(
        kp_x=1.0, ki_x=0.0, kd_x=0.0, max_speed_x=5.0, watchdog_ms=1000
    )
    controller, _, _, _, _ = _stack(config)
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    controller.submit_operator_motion(_operator_motion())
    controller.flush_pending_motion()
    controller.submit_operator_motion(_operator_motion(x=4.0, timestamp_ns=20))
    controller.flush_pending_motion()

    assert controller.submit_tracking_control(1, _tracking_error(_target(), 4.0))
    pending = controller.pending_motion
    assert isinstance(pending, AxisVelocitySetpoint)
    assert pending.velocity_x_deg_s == pytest.approx(5.0)


def test_operator_full_suppresses_tracking_pid_and_full_to_trim_waits_for_fresh_sample() -> None:
    config = _config(
        kp_x=1.0, ki_x=1.0, kd_x=0.0, max_speed_x=20.0, watchdog_ms=1000
    )
    controller, _, _, _, _ = _stack(config)
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)

    controller.submit_operator_motion(_operator_motion())
    controller.flush_pending_motion()
    controller.submit_tracking_control(1, _tracking_error(_target(), 4.0))
    controller.flush_pending_motion()
    assert controller.pid_x.last_step is not None

    assert controller.submit_operator_motion(
        _operator_motion(mode=OperatorControlMode.FULL, x=6.0, timestamp_ns=20)
    )
    full_pending = controller.pending_motion
    assert isinstance(full_pending, AxisVelocitySetpoint)
    assert full_pending.velocity_x_deg_s == pytest.approx(6.0)
    controller.flush_pending_motion()
    assert controller.pid_x.last_step is None

    assert controller.submit_tracking_control(2, _tracking_error(_target(), 8.0))
    assert controller.pending_motion is None
    assert controller.pid_x.last_step is None

    assert controller.submit_operator_motion(
        _operator_motion(mode=OperatorControlMode.TRIM, x=2.0, timestamp_ns=30)
    )
    trim_before_fresh_tracking = controller.pending_motion
    assert isinstance(trim_before_fresh_tracking, AxisVelocitySetpoint)
    assert trim_before_fresh_tracking.velocity_x_deg_s == pytest.approx(2.0)
    controller.flush_pending_motion()

    assert controller.submit_tracking_control(3, _tracking_error(_target(), 3.0))
    fresh = controller.pending_motion
    assert isinstance(fresh, AxisVelocitySetpoint)
    assert fresh.velocity_x_deg_s == pytest.approx(5.0)


def test_operator_relative_motion_interrupts_move_relative_and_neutral_stops_once() -> None:
    controller, _, _, transport, _ = _stack(_config(watchdog_ms=1000))
    controller.motor_on()
    transport.raw_write_history.clear()

    controller.submit_move_relative(MoveRelativeCommand(5.0, 0.0))
    controller.flush_pending_motion()
    assert decode_request(transport.raw_write_history[-1]).command is CommandCode.MOVE_RELATIVE

    assert not controller.submit_operator_motion(_operator_motion())
    assert controller.flush_pending_motion() is None
    assert controller.submit_operator_motion(_operator_motion(x=8.0, timestamp_ns=20))
    controller.flush_pending_motion()
    assert decode_request(transport.raw_write_history[-1]).command is CommandCode.SET_VELOCITY

    assert controller.submit_operator_motion(_operator_motion(timestamp_ns=30))
    zero = controller.pending_motion
    assert isinstance(zero, AxisVelocitySetpoint)
    assert zero.velocity_x_deg_s == pytest.approx(0.0)
    controller.flush_pending_motion()
    history_after_zero = len(transport.raw_write_history)

    assert not controller.submit_operator_motion(_operator_motion(timestamp_ns=40))
    assert controller.flush_pending_motion() is None
    assert len(transport.raw_write_history) == history_after_zero


def test_operator_motion_requires_neutral_rearm_after_emergency() -> None:
    controller, _, _, transport, _ = _stack(_config(watchdog_ms=1000))
    controller.motor_on()
    controller.submit_operator_motion(_operator_motion())
    controller.submit_operator_motion(_operator_motion(x=7.0, timestamp_ns=20))
    controller.flush_pending_motion()

    controller.emergency_stop()
    transport.raw_write_history.clear()

    assert not controller.submit_operator_motion(_operator_motion(x=7.0, timestamp_ns=30))
    assert controller.flush_pending_motion() is None
    assert transport.raw_write_history == []

    assert not controller.submit_operator_motion(_operator_motion(timestamp_ns=40))
    assert controller.flush_pending_motion() is None
    assert controller.submit_operator_motion(_operator_motion(x=7.0, timestamp_ns=50))
    controller.flush_pending_motion()
    assert decode_request(transport.raw_write_history[-1]).command is CommandCode.SET_VELOCITY

def test_operator_motion_does_not_send_velocity_while_motor_is_off() -> None:
    controller, _, _, transport, _ = _stack(_config(watchdog_ms=1000))
    controller.motor_off()
    transport.raw_write_history.clear()

    assert not controller.submit_operator_motion(_operator_motion())
    assert not controller.submit_operator_motion(
        _operator_motion(x=9.0, timestamp_ns=20)
    )
    assert controller.flush_pending_motion() is None
    assert transport.raw_write_history == []

    controller.motor_on()
    transport.raw_write_history.clear()

    assert not controller.submit_operator_motion(
        _operator_motion(x=9.0, timestamp_ns=30)
    )
    assert controller.flush_pending_motion() is None
    assert not controller.submit_operator_motion(_operator_motion(timestamp_ns=40))
    assert controller.submit_operator_motion(
        _operator_motion(x=9.0, timestamp_ns=50)
    )
    controller.flush_pending_motion()
    assert decode_request(transport.raw_write_history[-1]).command is CommandCode.SET_VELOCITY

def test_tracking_invalidation_with_neutral_trim_sends_one_zero() -> None:
    config = _config(
        kp_x=1.0, ki_x=0.0, kd_x=0.0, max_speed_x=20.0, watchdog_ms=1000
    )
    controller, _, _, transport, _ = _stack(config)
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)
    transport.raw_write_history.clear()

    assert not controller.submit_operator_motion(_operator_motion())
    assert controller.submit_tracking_control(1, _tracking_error(_target(), 4.0))
    controller.flush_pending_motion()
    history_start = len(transport.raw_write_history)

    assert controller.invalidate_tracking_control(2)
    zero = controller.pending_motion
    assert isinstance(zero, AxisVelocitySetpoint)
    assert zero.velocity_x_deg_s == pytest.approx(0.0)
    assert zero.velocity_y_deg_s == pytest.approx(0.0)
    controller.flush_pending_motion()
    assert len(transport.raw_write_history) == history_start + 1

    assert not controller.submit_operator_motion(_operator_motion(timestamp_ns=30))
    assert controller.flush_pending_motion() is None
    assert len(transport.raw_write_history) == history_start + 1


def test_full_mode_keeps_manual_velocity_after_tracking_invalidation() -> None:
    controller, _, _, _, _ = _stack(_config(watchdog_ms=1000))
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)

    # Startup/re-enable requires one neutral sample before motion is armed.
    assert controller.submit_operator_motion(
        _operator_motion(mode=OperatorControlMode.FULL)
    )
    controller.flush_pending_motion()
    assert controller.submit_operator_motion(
        _operator_motion(mode=OperatorControlMode.FULL, x=6.0, timestamp_ns=20)
    )
    controller.flush_pending_motion()

    assert controller.submit_tracking_control(1, _tracking_error(_target(), 8.0))
    assert controller.pending_motion is None

    assert controller.invalidate_tracking_control(2)
    manual = controller.pending_motion
    assert isinstance(manual, AxisVelocitySetpoint)
    assert manual.velocity_x_deg_s == pytest.approx(6.0)

def test_operator_input_state_events_cover_stale_and_neutral_rearm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[dict[str, object]] = []

    def capture_event(_logger, event_name: str, **fields: object) -> None:
        if event_name == "OPERATOR_INPUT_STATE":
            events.append(fields)

    monkeypatch.setattr("navmin.turret.controller.emit_event", capture_event)
    controller, _, _, _, _ = _stack(_config(watchdog_ms=1000))
    controller.motor_on()

    assert not controller.submit_operator_motion(_operator_motion(timestamp_ns=10))
    assert controller.submit_operator_motion(_operator_motion(x=3.0, timestamp_ns=20))
    controller.flush_pending_motion()
    assert controller.mark_operator_input_stale(30)
    controller.flush_pending_motion()
    assert not controller.submit_operator_motion(
        _operator_motion(x=3.0, timestamp_ns=40)
    )
    assert not controller.submit_operator_motion(_operator_motion(timestamp_ns=50))

    assert [event["state"] for event in events] == ["armed", "stale", "armed"]
    assert [event["event_monotonic_ns"] for event in events] == [10, 30, 50]
    assert events[1]["reason"] == "input_timeout"
    assert events[1]["manual_active"] is True
    assert events[2]["reason"] == "neutral_observed"


def test_stale_trim_input_removes_only_manual_correction_and_requires_rearm() -> None:
    config = _config(
        kp_x=1.0, ki_x=0.0, kd_x=0.0, max_speed_x=20.0, watchdog_ms=1000
    )
    controller, _, _, _, _ = _stack(config)
    controller.motor_on()
    controller.set_control_mode(TurretControlMode.TRACKING)

    assert not controller.submit_operator_motion(_operator_motion())
    assert controller.submit_tracking_control(1, _tracking_error(_target(), 4.0))
    controller.flush_pending_motion()
    assert controller.submit_operator_motion(_operator_motion(x=3.0, timestamp_ns=20))
    controller.flush_pending_motion()

    assert controller.mark_operator_input_stale(30)
    auto_only = controller.pending_motion
    assert isinstance(auto_only, AxisVelocitySetpoint)
    assert auto_only.velocity_x_deg_s == pytest.approx(4.0)
    controller.flush_pending_motion()

    # Held input after a stale boundary is ignored until neutral is observed.
    assert not controller.submit_operator_motion(_operator_motion(x=3.0, timestamp_ns=40))
    assert controller.flush_pending_motion() is None
    assert not controller.submit_operator_motion(_operator_motion(timestamp_ns=50))
    assert controller.flush_pending_motion() is None
    assert controller.submit_operator_motion(_operator_motion(x=3.0, timestamp_ns=60))
    resumed = controller.pending_motion
    assert isinstance(resumed, AxisVelocitySetpoint)
    assert resumed.velocity_x_deg_s == pytest.approx(7.0)
