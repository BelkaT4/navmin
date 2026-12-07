"""Gyro-based gearbox backlash calibration profile and measurement state machine."""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any, Literal

from navmin.config.models import AxesConfig
from navmin.contracts import MoveRelativeCommand
from navmin.imu import GyroBiasState, ImuAxisMotionState, ImuRuntimeState

AxisName = Literal["x", "y"]

_START_TIMEOUT_S = 5.0
_STOP_TIMEOUT_S = 10.0
_MAX_DELAY_S = 5.0


class BacklashCalibrationError(ValueError):
    """Invalid profile data or an invalid/incomplete measurement session."""


@dataclass(frozen=True, slots=True)
class AxisBacklashDelay:
    """Measured extra onset delay after reversing one logical turret axis."""

    positive_to_negative_s: float
    negative_to_positive_s: float


@dataclass(frozen=True, slots=True)
class BacklashCalibrationProfile:
    """Mechanics-scoped directional backlash timing profile."""

    axes_identity: str
    x: AxisBacklashDelay
    y: AxisBacklashDelay
    schema_version: int = 1


class BacklashCalibrationRuntime:
    """Load/save one mechanics-scoped backlash profile without controlling motion."""

    def __init__(
        self,
        *,
        path: Path,
        expected_axes_identity: str,
        max_relative_move: dict[AxisName, float],
        profile: BacklashCalibrationProfile | None = None,
    ) -> None:
        self.path = Path(path)
        self.expected_axes_identity = expected_axes_identity
        self.max_relative_move = dict(max_relative_move)
        self._profile = profile

    @classmethod
    def load(cls, *, path: Path, axes: AxesConfig) -> BacklashCalibrationRuntime:
        identity = axes_identity(axes)
        limits: dict[AxisName, float] = {
            "x": axes.x.max_relative_move_deg,
            "y": axes.y.max_relative_move_deg,
        }
        target = Path(path)
        if not target.exists():
            return cls(
                path=target,
                expected_axes_identity=identity,
                max_relative_move=limits,
            )
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            profile = backlash_profile_from_mapping(raw)
        except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
            raise BacklashCalibrationError(
                f"cannot read backlash profile {target}: {exc}"
            ) from exc
        if profile.axes_identity != identity:
            profile = None
        return cls(
            path=target,
            expected_axes_identity=identity,
            max_relative_move=limits,
            profile=profile,
        )

    @property
    def profile(self) -> BacklashCalibrationProfile | None:
        return self._profile

    def delay(self, axis: AxisName, from_direction: int) -> float | None:
        if axis not in ("x", "y"):
            raise ValueError("axis must be x or y")
        if from_direction not in (-1, 1):
            raise ValueError("from_direction must be -1 or 1")
        if self._profile is None:
            return None
        value = self._profile.x if axis == "x" else self._profile.y
        return (
            value.positive_to_negative_s
            if from_direction > 0
            else value.negative_to_positive_s
        )

    def save(
        self,
        x: AxisBacklashDelay,
        y: AxisBacklashDelay,
    ) -> BacklashCalibrationProfile:
        profile = BacklashCalibrationProfile(
            axes_identity=self.expected_axes_identity,
            x=_validate_axis_delay(x),
            y=_validate_axis_delay(y),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(asdict(profile), stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        self._profile = profile
        return profile


class BacklashMeasurementKind(Enum):
    PRIME = "prime"
    BASELINE_POSITIVE = "baseline-positive"
    BASELINE_NEGATIVE = "baseline-negative"
    REVERSE_POSITIVE_TO_NEGATIVE = "reverse-positive-to-negative"
    REVERSE_NEGATIVE_TO_POSITIVE = "reverse-negative-to-positive"


@dataclass(frozen=True, slots=True)
class BacklashMeasurementStep:
    axis: AxisName
    direction: int
    kind: BacklashMeasurementKind

    def __post_init__(self) -> None:
        if self.axis not in ("x", "y"):
            raise ValueError("axis must be x or y")
        if self.direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")


DEFAULT_BACKLASH_MEASUREMENT_PLAN: tuple[BacklashMeasurementStep, ...] = tuple(
    BacklashMeasurementStep(axis, direction, kind)
    for axis, direction, kind in (
        ("x", 1, BacklashMeasurementKind.PRIME),
        ("x", 1, BacklashMeasurementKind.BASELINE_POSITIVE),
        ("x", -1, BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE),
        ("x", -1, BacklashMeasurementKind.BASELINE_NEGATIVE),
        ("x", 1, BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE),
        ("x", -1, BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE),
        ("y", 1, BacklashMeasurementKind.PRIME),
        ("y", 1, BacklashMeasurementKind.BASELINE_POSITIVE),
        ("y", -1, BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE),
        ("y", -1, BacklashMeasurementKind.BASELINE_NEGATIVE),
        ("y", 1, BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE),
        ("y", -1, BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE),
        ("x", -1, BacklashMeasurementKind.PRIME),
        ("x", -1, BacklashMeasurementKind.BASELINE_NEGATIVE),
        ("x", 1, BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE),
        ("x", 1, BacklashMeasurementKind.BASELINE_POSITIVE),
        ("x", -1, BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE),
        ("x", 1, BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE),
        ("y", -1, BacklashMeasurementKind.PRIME),
        ("y", -1, BacklashMeasurementKind.BASELINE_NEGATIVE),
        ("y", 1, BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE),
        ("y", 1, BacklashMeasurementKind.BASELINE_POSITIVE),
        ("y", -1, BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE),
        ("y", 1, BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE),
    )
)


class BacklashMeasurementPhase(Enum):
    READY = "ready"
    WAITING_FOR_MOTION = "waiting-for-motion"
    WAITING_FOR_STOP = "waiting-for-stop"
    COMPLETE = "complete"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class BacklashMeasurementProgress:
    phase: BacklashMeasurementPhase
    step_index: int
    step_count: int
    current_step: BacklashMeasurementStep | None
    failure_reason: str | None = None


class BacklashMeasurementSession:
    """Pure measurement state machine; callers retain all motion ownership.

    The session never sends commands.  A future safety owner asks for the command
    for the current step, submits it through its own exclusive motion boundary,
    then calls :meth:`mark_command_accepted` and feeds immutable IMU snapshots to
    :meth:`advance` until the step is complete.
    """

    def __init__(
        self,
        *,
        axes: AxesConfig,
        test_angle_deg: float,
        plan: tuple[BacklashMeasurementStep, ...] = DEFAULT_BACKLASH_MEASUREMENT_PLAN,
    ) -> None:
        if isinstance(test_angle_deg, bool) or not isinstance(
            test_angle_deg, int | float
        ):
            raise TypeError("test_angle_deg must be a number")
        angle = float(test_angle_deg)
        max_angle = recommended_max_test_angle_deg(axes)
        if not isfinite(angle) or angle <= 0.0 or angle > max_angle:
            raise BacklashCalibrationError(
                f"test_angle_deg must be within 0..{max_angle:g} degrees"
            )
        if not plan:
            raise ValueError("plan must not be empty")
        self._test_angle_deg = angle
        self._plan = tuple(plan)
        self.reset()

    @property
    def test_angle_deg(self) -> float:
        return self._test_angle_deg

    @property
    def progress(self) -> BacklashMeasurementProgress:
        step = (
            None
            if self._step_index >= len(self._plan)
            else self._plan[self._step_index]
        )
        return BacklashMeasurementProgress(
            phase=self._phase,
            step_index=self._step_index,
            step_count=len(self._plan),
            current_step=step,
            failure_reason=self._failure_reason,
        )

    @property
    def result(self) -> tuple[AxisBacklashDelay, AxisBacklashDelay] | None:
        if self._phase is not BacklashMeasurementPhase.COMPLETE:
            return None
        return self._calculate_result()

    def reset(self) -> None:
        self._phase = BacklashMeasurementPhase.READY
        self._step_index = 0
        self._failure_reason: str | None = None
        self._command_timestamp_s: float | None = None
        self._step_deadline_s: float | None = None
        self._baseline_started_timestamp_s: float | None = None
        self._baseline_redirected_timestamp_s: float | None = None
        self._onset_delay_s: float | None = None
        self._measurements: dict[
            tuple[AxisName, BacklashMeasurementKind], list[float]
        ] = defaultdict(list)

    def cancel(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be non-empty")
        if self._phase in (
            BacklashMeasurementPhase.COMPLETE,
            BacklashMeasurementPhase.CANCELLED,
        ):
            return
        self._phase = BacklashMeasurementPhase.CANCELLED
        self._failure_reason = reason.strip()
        self._clear_step_runtime()

    def command_for_current_step(self) -> MoveRelativeCommand:
        if self._phase is not BacklashMeasurementPhase.READY:
            raise BacklashCalibrationError(
                "measurement session is not ready for a command"
            )
        step = self._current_step()
        delta = self._test_angle_deg * step.direction
        if step.axis == "x":
            return MoveRelativeCommand(delta, 0.0)
        return MoveRelativeCommand(0.0, delta)

    def mark_command_accepted(
        self,
        imu_state: ImuRuntimeState,
        *,
        command_timestamp_s: float,
    ) -> None:
        if self._phase is not BacklashMeasurementPhase.READY:
            raise BacklashCalibrationError(
                "measurement session is not ready for a command"
            )
        if not isfinite(command_timestamp_s):
            raise ValueError("command_timestamp_s must be finite")
        _require_measurement_imu(imu_state)
        step = self._current_step()
        axis_motion = _axis_motion(imu_state, step.axis)
        if axis_motion.moving:
            raise BacklashCalibrationError(
                f"axis {step.axis.upper()} is already moving before calibration command"
            )
        other_axis = "y" if step.axis == "x" else "x"
        if _axis_motion(imu_state, other_axis).moving:
            raise BacklashCalibrationError(
                f"axis {other_axis.upper()} is moving before calibration command"
            )
        self._command_timestamp_s = float(command_timestamp_s)
        self._step_deadline_s = float(command_timestamp_s) + _START_TIMEOUT_S
        self._baseline_started_timestamp_s = axis_motion.started_timestamp_s
        self._baseline_redirected_timestamp_s = axis_motion.redirected_timestamp_s
        self._onset_delay_s = None
        self._phase = BacklashMeasurementPhase.WAITING_FOR_MOTION

    def advance(self, imu_state: ImuRuntimeState, *, now_s: float) -> None:
        if self._phase in (
            BacklashMeasurementPhase.READY,
            BacklashMeasurementPhase.COMPLETE,
            BacklashMeasurementPhase.CANCELLED,
        ):
            return
        if not isfinite(now_s):
            raise ValueError("now_s must be finite")
        try:
            _require_measurement_imu(imu_state)
        except BacklashCalibrationError as exc:
            self.cancel(str(exc))
            return
        step = self._current_step()
        axis_motion = _axis_motion(imu_state, step.axis)
        other_axis = "y" if step.axis == "x" else "x"
        if _axis_motion(imu_state, other_axis).moving:
            self.cancel(f"unexpected motion on axis {other_axis.upper()}")
            return

        if self._phase is BacklashMeasurementPhase.WAITING_FOR_MOTION:
            started_timestamp = axis_motion.started_timestamp_s
            started_changed = (
                axis_motion.moving
                and started_timestamp is not None
                and started_timestamp != self._baseline_started_timestamp_s
            )
            if started_changed:
                host_started_s = sender_event_to_receive_clock(
                    imu_state, started_timestamp
                )
                if host_started_s is None:
                    self.cancel("cannot map gyro motion start onto host clock")
                    return
                assert self._command_timestamp_s is not None
                onset_delay_s = host_started_s - self._command_timestamp_s
                if not 0.0 <= onset_delay_s <= _MAX_DELAY_S:
                    self.cancel(
                        "gyro motion start timestamp is outside measurement bounds"
                    )
                    return
                if _is_reverse(step.kind):
                    redirected = axis_motion.redirected_timestamp_s
                    if (
                        redirected is None
                        or redirected == self._baseline_redirected_timestamp_s
                    ):
                        if self._deadline_expired(now_s):
                            self.cancel(
                                "gyro did not confirm the requested axis reversal"
                            )
                        return
                self._onset_delay_s = onset_delay_s
                self._phase = BacklashMeasurementPhase.WAITING_FOR_STOP
                self._step_deadline_s = float(now_s) + _STOP_TIMEOUT_S
                return
            if self._deadline_expired(now_s):
                self.cancel("gyro did not detect axis motion within 5 seconds")
            return

        if self._phase is BacklashMeasurementPhase.WAITING_FOR_STOP:
            if not axis_motion.moving:
                if step.kind is not BacklashMeasurementKind.PRIME:
                    assert self._onset_delay_s is not None
                    self._measurements[(step.axis, step.kind)].append(
                        self._onset_delay_s
                    )
                self._step_index += 1
                self._clear_step_runtime()
                if self._step_index >= len(self._plan):
                    self._calculate_result()
                    self._phase = BacklashMeasurementPhase.COMPLETE
                else:
                    self._phase = BacklashMeasurementPhase.READY
                return
            if self._deadline_expired(now_s):
                self.cancel("axis motion did not stop within 10 seconds")

    def _current_step(self) -> BacklashMeasurementStep:
        if self._step_index >= len(self._plan):
            raise BacklashCalibrationError("measurement plan is already complete")
        return self._plan[self._step_index]

    def _deadline_expired(self, now_s: float) -> bool:
        return self._step_deadline_s is not None and now_s >= self._step_deadline_s

    def _clear_step_runtime(self) -> None:
        self._command_timestamp_s = None
        self._step_deadline_s = None
        self._baseline_started_timestamp_s = None
        self._baseline_redirected_timestamp_s = None
        self._onset_delay_s = None

    def _calculate_result(self) -> tuple[AxisBacklashDelay, AxisBacklashDelay]:
        return (self._calculate_axis("x"), self._calculate_axis("y"))

    def _calculate_axis(self, axis: AxisName) -> AxisBacklashDelay:
        values = self._measurements
        baseline_positive = values[(axis, BacklashMeasurementKind.BASELINE_POSITIVE)]
        baseline_negative = values[(axis, BacklashMeasurementKind.BASELINE_NEGATIVE)]
        reverse_positive_to_negative = values[
            (axis, BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE)
        ]
        reverse_negative_to_positive = values[
            (axis, BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE)
        ]
        groups = (
            baseline_positive,
            baseline_negative,
            reverse_positive_to_negative,
            reverse_negative_to_positive,
        )
        if not all(groups):
            raise BacklashCalibrationError(
                f"not enough confirmed backlash measurements for axis {axis.upper()}"
            )
        baseline_positive_mean = sum(baseline_positive) / len(baseline_positive)
        baseline_negative_mean = sum(baseline_negative) / len(baseline_negative)
        reverse_pn_mean = sum(reverse_positive_to_negative) / len(
            reverse_positive_to_negative
        )
        reverse_np_mean = sum(reverse_negative_to_positive) / len(
            reverse_negative_to_positive
        )
        return _validate_axis_delay(
            AxisBacklashDelay(
                positive_to_negative_s=max(
                    0.0, reverse_pn_mean - baseline_negative_mean
                ),
                negative_to_positive_s=max(
                    0.0, reverse_np_mean - baseline_positive_mean
                ),
            )
        )


def recommended_max_test_angle_deg(axes: AxesConfig) -> float:
    """Return the conservative maximum used by the automatic calibration wizard."""
    if not isinstance(axes, AxesConfig):
        raise TypeError("axes must be AxesConfig")
    return max(
        0.01,
        min(
            10.0,
            axes.x.max_relative_move_deg / 4.0,
            axes.y.max_relative_move_deg / 4.0,
        ),
    )


def axes_identity(axes: AxesConfig) -> str:
    if not isinstance(axes, AxesConfig):
        raise TypeError("axes must be AxesConfig")
    payload = {
        name: {
            "invert": axis.invert,
            "full_steps_per_revolution": axis.full_steps_per_revolution,
            "microstep_divider": axis.microstep_divider,
            "max_relative_move_deg": axis.max_relative_move_deg,
        }
        for name, axis in (("x", axes.x), ("y", axes.y))
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def sender_event_to_receive_clock(
    state: ImuRuntimeState,
    event_timestamp_s: float,
) -> float | None:
    """Map one sender-monotonic gyro event onto the host receive clock."""
    if (
        state.receive_timestamp_s is None
        or state.sender_timestamp_s is None
        or not isfinite(event_timestamp_s)
    ):
        return None
    sample_age_s = state.sender_timestamp_s - event_timestamp_s
    if sample_age_s < 0.0:
        return None
    return state.receive_timestamp_s - sample_age_s


def backlash_profile_from_mapping(value: Any) -> BacklashCalibrationProfile:
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "axes_identity",
        "x",
        "y",
    }:
        raise BacklashCalibrationError("backlash profile has unsupported fields")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise BacklashCalibrationError("unsupported backlash profile schema")
    identity = value["axes_identity"]
    if (
        not isinstance(identity, str)
        or len(identity) != 64
        or any(character not in "0123456789abcdef" for character in identity)
    ):
        raise BacklashCalibrationError("invalid axes identity")
    return BacklashCalibrationProfile(
        axes_identity=identity,
        x=_axis_delay_from_mapping(value["x"]),
        y=_axis_delay_from_mapping(value["y"]),
    )


def _axis_delay_from_mapping(value: Any) -> AxisBacklashDelay:
    if not isinstance(value, dict) or set(value) != {
        "positive_to_negative_s",
        "negative_to_positive_s",
    }:
        raise BacklashCalibrationError("invalid axis backlash delay")
    if any(
        isinstance(value[field], bool) or not isinstance(value[field], int | float)
        for field in ("positive_to_negative_s", "negative_to_positive_s")
    ):
        raise BacklashCalibrationError("invalid axis backlash delay")
    return _validate_axis_delay(
        AxisBacklashDelay(
            positive_to_negative_s=float(value["positive_to_negative_s"]),
            negative_to_positive_s=float(value["negative_to_positive_s"]),
        )
    )


def _validate_axis_delay(value: AxisBacklashDelay) -> AxisBacklashDelay:
    if not isinstance(value, AxisBacklashDelay):
        raise TypeError("axis delay must be AxisBacklashDelay")
    for delay in (value.positive_to_negative_s, value.negative_to_positive_s):
        if not isfinite(delay) or not 0.0 <= delay <= _MAX_DELAY_S:
            raise BacklashCalibrationError("backlash delay must be within 0..5 seconds")
    return value


def _axis_motion(state: ImuRuntimeState, axis: AxisName) -> ImuAxisMotionState:
    return state.motion_x if axis == "x" else state.motion_y


def _require_measurement_imu(state: ImuRuntimeState) -> None:
    if not isinstance(state, ImuRuntimeState):
        raise TypeError("state must be ImuRuntimeState")
    if not state.running or not state.fresh or state.stale:
        raise BacklashCalibrationError("fresh IMU data is required")
    if state.gyro_bias_state is not GyroBiasState.READY or not state.orientation_valid:
        raise BacklashCalibrationError(
            "gyro bias must be READY before backlash measurement"
        )


def _is_reverse(kind: BacklashMeasurementKind) -> bool:
    return kind in (
        BacklashMeasurementKind.REVERSE_POSITIVE_TO_NEGATIVE,
        BacklashMeasurementKind.REVERSE_NEGATIVE_TO_POSITIVE,
    )


__all__ = [
    "DEFAULT_BACKLASH_MEASUREMENT_PLAN",
    "AxisBacklashDelay",
    "AxisName",
    "BacklashCalibrationError",
    "BacklashCalibrationProfile",
    "BacklashCalibrationRuntime",
    "BacklashMeasurementKind",
    "BacklashMeasurementPhase",
    "BacklashMeasurementProgress",
    "BacklashMeasurementSession",
    "BacklashMeasurementStep",
    "axes_identity",
    "backlash_profile_from_mapping",
    "recommended_max_test_angle_deg",
    "sender_event_to_receive_clock",
]
