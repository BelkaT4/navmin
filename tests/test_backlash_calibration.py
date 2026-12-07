from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from navmin.backlash_calibration import (
    DEFAULT_BACKLASH_MEASUREMENT_PLAN,
    AxisBacklashDelay,
    BacklashCalibrationError,
    BacklashCalibrationRuntime,
    BacklashMeasurementKind,
    BacklashMeasurementPhase,
    BacklashMeasurementSession,
    axes_identity,
    recommended_max_test_angle_deg,
    sender_event_to_receive_clock,
)
from navmin.config.models import AxesConfig, AxisMechanicsConfig
from navmin.imu import GyroBiasState, ImuAxisMotionState, ImuRuntimeState


def _mechanics(*, invert: bool = False, limit: float = 45.0) -> AxisMechanicsConfig:
    return AxisMechanicsConfig(
        invert=invert,
        full_steps_per_revolution=4000,
        microstep_divider=1,
        max_relative_move_deg=limit,
    )


def _axes(*, invert_x: bool = False, limit: float = 45.0) -> AxesConfig:
    return AxesConfig(
        x=_mechanics(invert=invert_x, limit=limit),
        y=_mechanics(limit=limit),
    )


def _imu_state(
    *,
    host_s: float,
    sender_s: float,
    motion_x: ImuAxisMotionState | None = None,
    motion_y: ImuAxisMotionState | None = None,
    fresh: bool = True,
    ready: bool = True,
) -> ImuRuntimeState:
    return ImuRuntimeState(
        running=True,
        fresh=fresh,
        stale=not fresh,
        source=None,
        sender_timestamp_s=sender_s,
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


def test_backlash_profile_roundtrip_is_atomic_and_mechanics_scoped(
    tmp_path: Path,
) -> None:
    path = tmp_path / "calibration" / "backlash.json"
    axes = _axes()
    runtime = BacklashCalibrationRuntime.load(path=path, axes=axes)

    assert runtime.profile is None
    saved = runtime.save(AxisBacklashDelay(0.12, 0.21), AxisBacklashDelay(0.08, 0.11))

    assert path.exists()
    assert runtime.profile == saved
    assert list(path.parent.glob(".backlash.json.*.tmp")) == []
    reloaded = BacklashCalibrationRuntime.load(path=path, axes=axes)
    assert reloaded.profile == saved
    assert reloaded.delay("x", 1) == pytest.approx(0.12)
    assert reloaded.delay("x", -1) == pytest.approx(0.21)
    assert reloaded.delay("y", 1) == pytest.approx(0.08)
    assert reloaded.delay("y", -1) == pytest.approx(0.11)

    incompatible = BacklashCalibrationRuntime.load(path=path, axes=_axes(invert_x=True))
    assert incompatible.profile is None


def test_backlash_profile_rejects_corruption_and_out_of_range_delay(
    tmp_path: Path,
) -> None:
    path = tmp_path / "backlash.json"
    path.write_text('{"schema_version": 99}', encoding="utf-8")
    with pytest.raises(BacklashCalibrationError):
        BacklashCalibrationRuntime.load(path=path, axes=_axes())

    runtime = BacklashCalibrationRuntime.load(path=tmp_path / "new.json", axes=_axes())
    with pytest.raises(BacklashCalibrationError):
        runtime.save(AxisBacklashDelay(5.1, 0.0), AxisBacklashDelay(0.0, 0.0))


def test_axes_identity_and_test_angle_follow_mechanics() -> None:
    axes = _axes(limit=20.0)
    assert axes_identity(axes) == axes_identity(_axes(limit=20.0))
    assert axes_identity(axes) != axes_identity(_axes(limit=21.0))
    assert axes_identity(axes) != axes_identity(_axes(invert_x=True, limit=20.0))
    assert recommended_max_test_angle_deg(axes) == pytest.approx(5.0)
    assert recommended_max_test_angle_deg(_axes(limit=100.0)) == pytest.approx(10.0)


def test_measurement_plan_is_symmetric_and_returns_to_zero() -> None:
    assert len(DEFAULT_BACKLASH_MEASUREMENT_PLAN) == 24
    for axis in ("x", "y"):
        steps = [
            step for step in DEFAULT_BACKLASH_MEASUREMENT_PLAN if step.axis == axis
        ]
        assert sum(step.direction for step in steps) == 0
        kinds = [step.kind for step in steps]
        assert kinds.count(BacklashMeasurementKind.PRIME) == 2
        assert kinds.count(BacklashMeasurementKind.BASELINE_POSITIVE) == 2
        assert kinds.count(BacklashMeasurementKind.BASELINE_NEGATIVE) == 2
        assert kinds.count(BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE) == 3
        assert kinds.count(BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE) == 3


def test_sender_event_maps_to_host_receive_clock() -> None:
    state = _imu_state(host_s=100.0, sender_s=250.0)
    assert sender_event_to_receive_clock(state, 249.75) == pytest.approx(99.75)
    assert sender_event_to_receive_clock(state, 250.25) is None
    assert sender_event_to_receive_clock(
        replace(state, receive_timestamp_s=None), 249.75
    ) is None


def test_measurement_session_ignores_wrong_axis_onset_and_cancels_cross_axis_motion(
) -> None:
    session = BacklashMeasurementSession(axes=_axes(), test_angle_deg=5.0)
    initial = _imu_state(host_s=10.0, sender_s=110.0)
    session.mark_command_accepted(initial, command_timestamp_s=10.0)

    wrong_axis = replace(
        initial,
        receive_timestamp_s=10.2,
        sender_timestamp_s=110.2,
        motion_y=ImuAxisMotionState(
            moving=True,
            direction=1,
            started_timestamp_s=110.1,
        ),
    )
    session.advance(wrong_axis, now_s=10.2)

    assert session.progress.phase is BacklashMeasurementPhase.CANCELLED
    assert session.progress.failure_reason == "unexpected motion on axis Y"


def test_measurement_session_cancels_when_imu_becomes_stale() -> None:
    session = BacklashMeasurementSession(axes=_axes(), test_angle_deg=5.0)
    initial = _imu_state(host_s=10.0, sender_s=110.0)
    session.mark_command_accepted(initial, command_timestamp_s=10.0)

    session.advance(
        _imu_state(host_s=10.2, sender_s=110.2, fresh=False),
        now_s=10.2,
    )

    assert session.progress.phase is BacklashMeasurementPhase.CANCELLED
    assert session.progress.failure_reason == "fresh IMU data is required"


def test_measurement_session_requires_fresh_ready_stationary_imu_before_command(
) -> None:
    session = BacklashMeasurementSession(axes=_axes(), test_angle_deg=5.0)
    with pytest.raises(BacklashCalibrationError, match="gyro bias"):
        session.mark_command_accepted(
            _imu_state(host_s=1.0, sender_s=10.0, ready=False),
            command_timestamp_s=1.0,
        )

    moving = _imu_state(
        host_s=1.0,
        sender_s=10.0,
        motion_x=ImuAxisMotionState(moving=True, direction=1, started_timestamp_s=9.9),
    )
    with pytest.raises(BacklashCalibrationError, match="already moving"):
        session.mark_command_accepted(moving, command_timestamp_s=1.0)


def test_measurement_session_computes_directional_delays_from_axis_events() -> None:
    session = BacklashMeasurementSession(axes=_axes(), test_angle_deg=5.0)
    host_s = 100.0
    sender_offset = 1000.0
    started: dict[str, float | None] = {"x": None, "y": None}
    redirected: dict[str, float | None] = {"x": None, "y": None}
    last_direction: dict[str, int] = {"x": 0, "y": 0}

    expected_delays = {
        BacklashMeasurementKind.PRIME: 0.10,
        BacklashMeasurementKind.BASELINE_POSITIVE: 0.10,
        BacklashMeasurementKind.BASELINE_NEGATIVE: 0.12,
        BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE: 0.32,
        BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE: 0.35,
    }

    while session.progress.phase is not BacklashMeasurementPhase.COMPLETE:
        progress = session.progress
        assert progress.phase is BacklashMeasurementPhase.READY
        step = progress.current_step
        assert step is not None
        command = session.command_for_current_step()
        if step.axis == "x":
            assert command.delta_x_deg == pytest.approx(5.0 * step.direction)
            assert command.delta_y_deg == 0.0
        else:
            assert command.delta_y_deg == pytest.approx(5.0 * step.direction)
            assert command.delta_x_deg == 0.0

        sender_s = host_s + sender_offset
        stopped = _imu_state(
            host_s=host_s,
            sender_s=sender_s,
            motion_x=ImuAxisMotionState(
                moving=False,
                direction=0,
                started_timestamp_s=started["x"],
                redirected_timestamp_s=redirected["x"],
            ),
            motion_y=ImuAxisMotionState(
                moving=False,
                direction=0,
                started_timestamp_s=started["y"],
                redirected_timestamp_s=redirected["y"],
            ),
        )
        session.mark_command_accepted(stopped, command_timestamp_s=host_s)

        delay = expected_delays[step.kind]
        event_host_s = host_s + delay
        event_sender_s = event_host_s + sender_offset
        started[step.axis] = event_sender_s
        if (
            last_direction[step.axis] != 0
            and last_direction[step.axis] != step.direction
        ):
            redirected[step.axis] = event_sender_s
        last_direction[step.axis] = step.direction
        motion = ImuAxisMotionState(
            moving=True,
            direction=step.direction,
            started_timestamp_s=started[step.axis],
            redirected_timestamp_s=redirected[step.axis],
        )
        moving = replace(
            stopped,
            receive_timestamp_s=event_host_s + 0.02,
            sender_timestamp_s=event_sender_s + 0.02,
            motion_x=motion if step.axis == "x" else stopped.motion_x,
            motion_y=motion if step.axis == "y" else stopped.motion_y,
        )
        session.advance(moving, now_s=event_host_s + 0.02)
        assert session.progress.phase is BacklashMeasurementPhase.WAITING_FOR_STOP

        stop_host_s = event_host_s + 0.20
        stop_sender_s = stop_host_s + sender_offset
        stopped_after = replace(
            moving,
            receive_timestamp_s=stop_host_s,
            sender_timestamp_s=stop_sender_s,
            motion_x=(
                replace(moving.motion_x, moving=False, direction=0)
                if step.axis == "x"
                else moving.motion_x
            ),
            motion_y=(
                replace(moving.motion_y, moving=False, direction=0)
                if step.axis == "y"
                else moving.motion_y
            ),
        )
        session.advance(stopped_after, now_s=stop_host_s)
        host_s = stop_host_s + 0.10

    result = session.result
    assert result is not None
    x, y = result
    assert x.positive_to_negative_s == pytest.approx(0.20)
    assert x.negative_to_positive_s == pytest.approx(0.25)
    assert y.positive_to_negative_s == pytest.approx(0.20)
    assert y.negative_to_positive_s == pytest.approx(0.25)


def test_measurement_session_reset_clears_cancelled_lifecycle() -> None:
    session = BacklashMeasurementSession(axes=_axes(), test_angle_deg=5.0)
    session.cancel("operator abort")
    assert session.progress.phase is BacklashMeasurementPhase.CANCELLED

    session.reset()
    assert session.progress.phase is BacklashMeasurementPhase.READY
    assert session.progress.step_index == 0
    assert session.progress.failure_reason is None
    assert session.result is None


def test_profile_json_shape_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "backlash.json"
    runtime = BacklashCalibrationRuntime.load(path=path, axes=_axes())
    runtime.save(AxisBacklashDelay(0.1, 0.2), AxisBacklashDelay(0.3, 0.4))

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert set(raw) == {"schema_version", "axes_identity", "x", "y"}
    assert raw["schema_version"] == 1
