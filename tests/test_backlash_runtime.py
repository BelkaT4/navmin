from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic

import pytest

from navmin.backlash_calibration import (
    BacklashCalibrationRuntime,
    BacklashMeasurementKind,
    BacklashMeasurementPhase,
)
from navmin.backlash_runtime import (
    BacklashCalibrationController,
    BacklashCalibrationPhase,
)
from navmin.concurrency import LatestValue
from navmin.config.models import AxesConfig, AxisMechanicsConfig
from navmin.contracts import (
    MotorState,
    MoveRelativeCommand,
    TurretConnectionState,
    TurretControlMode,
    TurretState,
)
from navmin.imu import GyroBiasState, ImuAxisMotionState, ImuRuntimeState


def _axes() -> AxesConfig:
    axis = AxisMechanicsConfig(False, 4000, 1, 45.0)
    return AxesConfig(x=axis, y=axis)


def _turret_state(
    *,
    connection: TurretConnectionState = TurretConnectionState.READY,
    motor: MotorState = MotorState.ON,
    mode: TurretControlMode = TurretControlMode.RELATIVE,
) -> TurretState:
    return TurretState(connection, motor, mode, 800.0, 800.0, 150.0, 150.0)


def _imu_state(
    *,
    host_s: float,
    ready: bool,
    fresh: bool = True,
    motion_x: ImuAxisMotionState | None = None,
    motion_y: ImuAxisMotionState | None = None,
) -> ImuRuntimeState:
    return ImuRuntimeState(
        running=True,
        fresh=fresh,
        stale=not fresh,
        source=None,
        sender_timestamp_s=host_s,
        receive_timestamp_s=host_s,
        accel_g=(0.0, 0.0, 1.0),
        gyro_raw_dps=(0.0, 0.0, 0.0),
        gyro_corrected_dps=(0.0, 0.0, 0.0) if ready else None,
        mag_raw=None,
        mag_corrected=None,
        gyro_bias_state=GyroBiasState.READY if ready else GyroBiasState.ACQUIRING,
        gyro_bias_dps=(0.0, 0.0, 0.0),
        gyro_bias_sample_count=0,
        accel_calibrated=False,
        mag_calibrated=False,
        orientation_quaternion=(1.0, 0.0, 0.0, 0.0),
        relative_quaternion=(1.0, 0.0, 0.0, 0.0),
        euler_degrees=(0.0, 0.0, 0.0),
        orientation_valid=ready and fresh,
        heading_valid=False,
        mounting_axes=(1, 2, 3),
        relative_zero=(1.0, 0.0, 0.0, 0.0),
        invalid_packets=0,
        duplicate_packets=0,
        out_of_order_packets=0,
        foreign_packets=0,
        last_error=None,
        motion_x=motion_x or ImuAxisMotionState(),
        motion_y=motion_y or ImuAxisMotionState(),
    )


class _Clock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


@dataclass
class _ImuControls:
    accepted: bool = True
    requests: int = 0

    def request_gyro_bias_calibration(self) -> bool:
        self.requests += 1
        return self.accepted

    def request_accelerometer_face(self, face: int) -> bool:
        return False

    def request_magnetometer_start(self) -> bool:
        return False

    def request_magnetometer_finish(self) -> bool:
        return False

    def request_relative_zero(self) -> bool:
        return False


class _Turret:
    def __init__(self) -> None:
        self.current_state = _turret_state()
        self.backlash_calibration_active = False
        self.moves: list[MoveRelativeCommand] = []
        self.abort_count = 0
        self.end_count = 0

    def begin_backlash_calibration(self) -> bool:
        if self.backlash_calibration_active:
            return False
        self.backlash_calibration_active = True
        return True

    def submit_backlash_calibration_move(self, command: MoveRelativeCommand) -> bool:
        if not self.backlash_calibration_active:
            return False
        self.moves.append(command)
        return True

    def end_backlash_calibration(self) -> bool:
        if not self.backlash_calibration_active:
            return False
        self.backlash_calibration_active = False
        self.end_count += 1
        return True

    def abort_backlash_calibration(self) -> bool:
        if not self.backlash_calibration_active:
            return False
        self.backlash_calibration_active = False
        self.abort_count += 1
        return True


def _wait(predicate, timeout: float = 1.0) -> None:
    deadline = monotonic() + timeout
    while not predicate():
        assert monotonic() < deadline
        Event().wait(0.002)


def _controller(tmp_path: Path):
    axes = _axes()
    runtime = BacklashCalibrationRuntime.load(
        path=tmp_path / "backlash.json",
        axes=axes,
    )
    imu_states: LatestValue[ImuRuntimeState] = LatestValue()
    imu_states.publish(_imu_state(host_s=100.0, ready=True))
    imu_controls = _ImuControls()
    turret = _Turret()
    clock = _Clock()
    controller = BacklashCalibrationController(
        runtime=runtime,
        axes=axes,
        imu_states=imu_states,
        imu_controls=imu_controls,
        turret=turret,
        clock=clock,
        poll_interval_s=0.001,
    )
    controller.start()
    return controller, runtime, imu_states, imu_controls, turret, clock


def test_runtime_reacquires_gyro_bias_then_aborts_on_stale_imu(tmp_path: Path) -> None:
    controller, _runtime, imu_states, controls, turret, clock = _controller(tmp_path)
    try:
        assert controller.begin(5.0)
        assert controls.requests == 1
        assert controller.state.phase is BacklashCalibrationPhase.GYRO_BIAS

        imu_states.publish(_imu_state(host_s=clock.value, ready=False))
        Event().wait(0.02)
        _wait(lambda: controller.state.phase is BacklashCalibrationPhase.GYRO_BIAS)
        imu_states.publish(_imu_state(host_s=clock.value, ready=True))
        _wait(lambda: len(turret.moves) == 1)
        assert controller.state.phase is BacklashCalibrationPhase.MEASURING

        imu_states.publish(_imu_state(host_s=clock.value, ready=True, fresh=False))
        _wait(lambda: controller.state.phase is BacklashCalibrationPhase.CANCELLED)
        assert turret.abort_count == 1
        assert not turret.backlash_calibration_active
    finally:
        controller.shutdown()


def test_runtime_cancels_when_turret_ownership_is_revoked(tmp_path: Path) -> None:
    controller, _runtime, imu_states, _controls, turret, clock = _controller(tmp_path)
    try:
        assert controller.begin(5.0)
        imu_states.publish(_imu_state(host_s=clock.value, ready=False))
        Event().wait(0.02)
        imu_states.publish(_imu_state(host_s=clock.value, ready=True))
        _wait(lambda: len(turret.moves) == 1)

        turret.backlash_calibration_active = False
        _wait(lambda: controller.state.phase is BacklashCalibrationPhase.CANCELLED)
        assert "отозвано" in controller.state.message
    finally:
        controller.shutdown()


def test_runtime_completes_full_plan_and_atomically_saves_profile(tmp_path: Path) -> None:
    controller, runtime, imu_states, _controls, turret, clock = _controller(tmp_path)
    last_started = {"x": None, "y": None}
    last_redirected = {"x": None, "y": None}
    try:
        assert controller.begin(5.0)
        imu_states.publish(_imu_state(host_s=clock.value, ready=False))
        Event().wait(0.02)
        imu_states.publish(_imu_state(host_s=clock.value, ready=True))
        _wait(lambda: len(turret.moves) == 1)

        for command_index in range(24):
            _wait(lambda command_index=command_index: len(turret.moves) > command_index)
            _wait(
                lambda: controller.state.measurement is not None
                and controller.state.measurement.phase
                is BacklashMeasurementPhase.WAITING_FOR_MOTION
            )
            measurement = controller.state.measurement
            assert measurement is not None
            step = measurement.current_step
            assert step is not None
            axis = step.axis
            if step.kind is BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE:
                delay = 0.30
            elif step.kind is BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE:
                delay = 0.25
            else:
                delay = 0.10

            command_time = clock.value
            started = command_time + delay
            last_started[axis] = started
            if step.kind in (
                BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE,
                BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE,
            ):
                last_redirected[axis] = started
            clock.value = started + 0.02
            x_motion = ImuAxisMotionState(
                moving=axis == "x",
                direction=step.direction if axis == "x" else 0,
                started_timestamp_s=last_started["x"],
                redirected_timestamp_s=last_redirected["x"],
            )
            y_motion = ImuAxisMotionState(
                moving=axis == "y",
                direction=step.direction if axis == "y" else 0,
                started_timestamp_s=last_started["y"],
                redirected_timestamp_s=last_redirected["y"],
            )
            imu_states.publish(
                _imu_state(
                    host_s=clock.value,
                    ready=True,
                    motion_x=x_motion,
                    motion_y=y_motion,
                )
            )
            _wait(
                lambda: controller.state.measurement is not None
                and controller.state.measurement.phase
                is BacklashMeasurementPhase.WAITING_FOR_STOP
            )

            clock.value += 0.05
            x_stopped = ImuAxisMotionState(
                moving=False,
                direction=0,
                started_timestamp_s=last_started["x"],
                redirected_timestamp_s=last_redirected["x"],
            )
            y_stopped = ImuAxisMotionState(
                moving=False,
                direction=0,
                started_timestamp_s=last_started["y"],
                redirected_timestamp_s=last_redirected["y"],
            )
            imu_states.publish(
                _imu_state(
                    host_s=clock.value,
                    ready=True,
                    motion_x=x_stopped,
                    motion_y=y_stopped,
                )
            )

        _wait(lambda: controller.state.phase is BacklashCalibrationPhase.COMPLETE)
        assert turret.end_count == 1
        assert runtime.profile is not None
        assert runtime.profile.x.positive_to_negative_s == pytest.approx(0.20)
        assert runtime.profile.x.negative_to_positive_s == pytest.approx(0.15)
        assert runtime.profile.y.positive_to_negative_s == pytest.approx(0.20)
        assert runtime.profile.y.negative_to_positive_s == pytest.approx(0.15)
        assert runtime.path.exists()
    finally:
        controller.shutdown()
