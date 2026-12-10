"""PC-side Turret HAL: units, motor confirmation, and STM32 config sync."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from threading import Lock
from time import monotonic_ns
from typing import Literal

from navmin.config.models import AxisMechanicsConfig, Stm32Config, TurretConfig
from navmin.contracts import (
    AxisVelocitySetpoint,
    ConfigUpdate,
    MotorState,
    MoveRelativeCommand,
    PlatformMotionSnapshot,
)
from navmin.diagnostic_logging import emit_event

from .platform_motion import CommandMotionModel
from .protocol import (
    CommandCode,
    MoveRelativePayload,
    ProtocolResponse,
    ProtocolValueError,
    ResultCode,
    SetConfigPayload,
    SetVelocityPayload,
    TurretStatus,
    require_int32,
    require_uint32,
)
from .session import SessionResult, TurretSession

type AxisName = Literal["x", "y"]
type NanosecondClock = Callable[[], int]

_ZERO_SETTLE_MARGIN_NS = 250_000_000
_RELATIVE_BOUND_STEP_MARGIN = 2

_LOGGER = logging.getLogger(__name__)


class HalError(RuntimeError):
    """Base class for HAL-side validation failures."""


class RelativeMoveLimitError(HalError):
    """A requested relative move exceeds the configured PC-side limit."""


@dataclass(frozen=True, slots=True)
class RelativeMovePreview:
    """Exact restart-only mechanical conversion used by ``MOVE_RELATIVE``."""

    command: MoveRelativeCommand
    payload: MoveRelativePayload
    effective_steps_per_revolution_x: int
    effective_steps_per_revolution_y: int
    quantized_delta_x_deg: float
    quantized_delta_y_deg: float


def preview_move_relative(
    config: TurretConfig,
    command: MoveRelativeCommand,
) -> RelativeMovePreview:
    """Preview the exact HAL payload without opening a transport or moving hardware."""
    if not isinstance(config, TurretConfig):
        raise TypeError("config must be TurretConfig")
    return _preview_move_relative(
        command,
        mechanics_x=config.axes.x,
        mechanics_y=config.axes.y,
    )


def _preview_move_relative(
    command: MoveRelativeCommand,
    *,
    mechanics_x: AxisMechanicsConfig,
    mechanics_y: AxisMechanicsConfig,
) -> RelativeMovePreview:
    if not isinstance(command, MoveRelativeCommand):
        raise TypeError("command must be MoveRelativeCommand")
    _validate_relative_limit("x", command.delta_x_deg, mechanics_x)
    _validate_relative_limit("y", command.delta_y_deg, mechanics_y)
    x_steps = _degrees_to_steps("x", command.delta_x_deg, mechanics_x)
    y_steps = _degrees_to_steps("y", command.delta_y_deg, mechanics_y)
    payload = MoveRelativePayload(delta_x_steps=x_steps, delta_y_steps=y_steps)
    return RelativeMovePreview(
        command=command,
        payload=payload,
        effective_steps_per_revolution_x=_effective_steps_per_revolution(mechanics_x),
        effective_steps_per_revolution_y=_effective_steps_per_revolution(mechanics_y),
        quantized_delta_x_deg=_logical_degrees_from_steps(x_steps, mechanics_x),
        quantized_delta_y_deg=_logical_degrees_from_steps(y_steps, mechanics_y),
    )


def _effective_steps_per_revolution(mechanics: AxisMechanicsConfig) -> int:
    return mechanics.full_steps_per_revolution * mechanics.microstep_divider


def _degrees_to_steps(
    axis: AxisName,
    value_deg: float,
    mechanics: AxisMechanicsConfig,
) -> int:
    value = TurretHal._require_finite(value_deg, name="value_deg")
    try:
        steps = round(value * _effective_steps_per_revolution(mechanics) / 360.0)
    except OverflowError as exc:
        raise ProtocolValueError(
            f"{axis} step conversion exceeds protocol numeric range"
        ) from exc
    if mechanics.invert:
        steps = -steps
    return require_int32(steps, name=f"{axis}_steps")


def _logical_degrees_from_steps(
    physical_steps: int, mechanics: AxisMechanicsConfig
) -> float:
    logical_steps = -physical_steps if mechanics.invert else physical_steps
    return logical_steps * 360.0 / _effective_steps_per_revolution(mechanics)


def _validate_relative_limit(
    axis: AxisName,
    value_deg: float,
    mechanics: AxisMechanicsConfig,
) -> None:
    value = TurretHal._require_finite(value_deg, name=f"delta_{axis}_deg")
    limit = mechanics.max_relative_move_deg
    if abs(value) > limit:
        raise RelativeMoveLimitError(
            f"delta_{axis}_deg {value} exceeds ±{limit} degree limit"
        )


@dataclass(frozen=True)
class _PendingConfig:
    revision: int
    config: Stm32Config
    payload: SetConfigPayload


class TurretHal:
    """Application-unit HAL over the accepted Stage 3B ``TurretSession``."""

    def __init__(
        self,
        session: TurretSession,
        config: TurretConfig,
        *,
        command_clock_ns: NanosecondClock = monotonic_ns,
    ) -> None:
        if not isinstance(session, TurretSession):
            raise TypeError("session must be TurretSession")
        if not isinstance(config, TurretConfig):
            raise TypeError("config must be TurretConfig")
        self._session = session
        self._command_clock_ns = command_clock_ns
        # Mechanical conversion is restart-only in v1: keep this snapshot forever.
        self._mechanics_x = config.axes.x
        self._mechanics_y = config.axes.y
        self._desired_stm32_config = config.stm32
        self._latest_config_revision = 0
        self._pending_config: _PendingConfig | None = None
        self._applied_stm32_config: Stm32Config | None = None
        self._applied_config_revision: int | None = None
        self._motor_state = MotorState.UNKNOWN
        self._operation_active = False
        self._config_drain_defer_depth = 0
        self._platform_motion = CommandMotionModel(
            acceleration_x_deg_s2=config.stm32.acceleration_x_deg_s2,
            acceleration_y_deg_s2=config.stm32.acceleration_y_deg_s2,
        )
        self._platform_zero_settle_lock = Lock()
        self._platform_zero_settle_deadline_ns: int | None = None
        self._platform_zero_recovery_required = False
        self._platform_zero_speed_bound_x_deg_s = 0.0
        self._platform_zero_speed_bound_y_deg_s = 0.0
        self._relative_motion_speed_bound_x_deg_s: float | None = None
        self._relative_motion_speed_bound_y_deg_s: float | None = None

    @property
    def motor_state(self) -> MotorState:
        return self._motor_state

    @property
    def applied_stm32_config(self) -> Stm32Config | None:
        return self._applied_stm32_config

    @property
    def applied_config_revision(self) -> int | None:
        return self._applied_config_revision

    @property
    def pending_config_revision(self) -> int | None:
        return None if self._pending_config is None else self._pending_config.revision

    @property
    def platform_motion_snapshot(self) -> PlatformMotionSnapshot:
        with self._platform_zero_settle_lock:
            self._complete_platform_zero_settle_if_due_locked()
            return self._platform_motion.snapshot()

    @property
    def platform_motion_zero_settling(self) -> bool:
        with self._platform_zero_settle_lock:
            self._complete_platform_zero_settle_if_due_locked()
            return self._platform_zero_settle_deadline_ns is not None

    def rebind_session(self, session: TurretSession) -> None:
        """Bind a recovered session without changing restart-only mechanics."""
        if not isinstance(session, TurretSession):
            raise TypeError("session must be TurretSession")
        if self._operation_active:
            raise HalError("cannot rebind session during an active HAL operation")
        self._session = session

    @contextmanager
    def defer_pending_config_drain(self):
        """Suppress implicit SET_CONFIG drain across an explicit safety boundary."""
        self._config_drain_defer_depth += 1
        try:
            yield
        finally:
            self._config_drain_defer_depth -= 1

    def effective_steps_per_revolution(self, axis: AxisName) -> int:
        return _effective_steps_per_revolution(self._mechanics(axis))

    def degrees_to_steps(self, axis: AxisName, value_deg: float) -> int:
        return _degrees_to_steps(axis, value_deg, self._mechanics(axis))

    def velocity_to_steps_s(self, axis: AxisName, value_deg_s: float) -> int:
        value = self._require_finite(value_deg_s, name="value_deg_s")
        steps = self._round_steps(axis, value)
        if self._mechanics(axis).invert:
            steps = -steps
        return require_int32(steps, name=f"{axis}_steps_s")

    def speed_magnitude_to_steps_s(self, axis: AxisName, value_deg_s: float) -> int:
        value = self._require_nonnegative_finite(value_deg_s, name="value_deg_s")
        # Axis inversion must never affect unsigned magnitudes.
        steps = require_uint32(
            self._round_steps(axis, value), name=f"{axis}_max_speed_steps_s"
        )
        if steps == 0:
            raise ProtocolValueError(f"{axis}_max_speed_steps_s must be greater than 0")
        return steps

    def acceleration_magnitude_to_steps_s2(
        self, axis: AxisName, value_deg_s2: float
    ) -> int:
        value = self._require_nonnegative_finite(value_deg_s2, name="value_deg_s2")
        # Axis inversion must never affect unsigned magnitudes.
        steps = require_uint32(
            self._round_steps(axis, value), name=f"{axis}_acceleration_steps_s2"
        )
        if steps == 0:
            raise ProtocolValueError(
                f"{axis}_acceleration_steps_s2 must be greater than 0"
            )
        return steps

    def make_set_config_payload(self, config: Stm32Config) -> SetConfigPayload:
        if not isinstance(config, Stm32Config):
            raise TypeError("config must be Stm32Config")
        return SetConfigPayload(
            max_speed_x_steps_s=self.speed_magnitude_to_steps_s(
                "x", config.max_speed_x_deg_s
            ),
            max_speed_y_steps_s=self.speed_magnitude_to_steps_s(
                "y", config.max_speed_y_deg_s
            ),
            acceleration_x_steps_s2=self.acceleration_magnitude_to_steps_s2(
                "x", config.acceleration_x_deg_s2
            ),
            acceleration_y_steps_s2=self.acceleration_magnitude_to_steps_s2(
                "y", config.acceleration_y_deg_s2
            ),
            velocity_watchdog_timeout_ms=require_uint32(
                config.velocity_watchdog_timeout_ms,
                name="velocity_watchdog_timeout_ms",
            ),
        )

    def move_relative(self, command: MoveRelativeCommand) -> SessionResult:
        preview = _preview_move_relative(
            command,
            mechanics_x=self._mechanics_x,
            mechanics_y=self._mechanics_y,
        )
        result = self._ordinary(
            CommandCode.MOVE_RELATIVE,
            preview.payload,
            drain_pending_config=False,
        )
        if self._response_ok(result):
            effective_motion = (
                preview.payload.delta_x_steps != 0
                or preview.payload.delta_y_steps != 0
            )
            if effective_motion:
                # Relative target execution has no observable rate lifecycle.
                with self._platform_zero_settle_lock:
                    bound_timestamp_ns = self._read_command_timestamp()
                    self._update_relative_motion_speed_bound_locked(
                        preview=preview,
                        timestamp_ns=bound_timestamp_ns,
                    )
                    self._clear_platform_zero_settle_locked()
                    self._platform_zero_recovery_required = True
                    self._platform_motion.invalidate()
            self._record_confirmed_emergency(result)
        self._drain_pending_config_if_idle()
        return result

    def set_velocity(
        self,
        setpoint: AxisVelocitySetpoint,
        *,
        recover_command_model_after_zero: bool = False,
    ) -> SessionResult:
        if not isinstance(setpoint, AxisVelocitySetpoint):
            raise TypeError("setpoint must be AxisVelocitySetpoint")
        if not isinstance(recover_command_model_after_zero, bool):
            raise TypeError("recover_command_model_after_zero must be a boolean")
        payload = SetVelocityPayload(
            velocity_x_steps_s=self.velocity_to_steps_s(
                "x", setpoint.velocity_x_deg_s
            ),
            velocity_y_steps_s=self.velocity_to_steps_s(
                "y", setpoint.velocity_y_deg_s
            ),
        )
        if recover_command_model_after_zero and (
            payload.velocity_x_steps_s != 0 or payload.velocity_y_steps_s != 0
        ):
            raise HalError(
                "command-model zero recovery requires an effective zero setpoint"
            )
        command_timestamp_ns = self._read_command_timestamp()
        result = self._ordinary(
            CommandCode.SET_VELOCITY,
            payload,
            control_id=setpoint.control_id,
            logical_command={
                "requested_velocity_x_deg_s": setpoint.velocity_x_deg_s,
                "requested_velocity_y_deg_s": setpoint.velocity_y_deg_s,
                "effective_velocity_x_deg_s": self._logical_velocity_from_steps_s(
                    "x", payload.velocity_x_steps_s
                ),
                "effective_velocity_y_deg_s": self._logical_velocity_from_steps_s(
                    "y", payload.velocity_y_steps_s
                ),
            },
            drain_pending_config=False,
        )
        if self._response_ok(result):
            with self._platform_zero_settle_lock:
                self._complete_platform_zero_settle_if_due_locked()
                if (
                    recover_command_model_after_zero
                    and self._platform_zero_recovery_required
                    and not self._platform_motion.snapshot().valid
                ):
                    self._schedule_platform_zero_settle_locked(
                        confirmed_zero_target_ns=self._read_command_timestamp()
                    )
                else:
                    if (
                        payload.velocity_x_steps_s != 0
                        or payload.velocity_y_steps_s != 0
                    ):
                        self._clear_platform_zero_settle_locked()
                        if self._platform_zero_recovery_required:
                            self._clear_relative_motion_speed_bound_locked()
                    self._platform_motion.record_velocity_command(
                        timestamp_ns=command_timestamp_ns,
                        commanded_rate_x_deg_s=self._logical_velocity_from_steps_s(
                            "x", payload.velocity_x_steps_s
                        ),
                        commanded_rate_y_deg_s=self._logical_velocity_from_steps_s(
                            "y", payload.velocity_y_steps_s
                        ),
                    )
        self._record_confirmed_emergency(result)
        self._drain_pending_config_if_idle()
        return result

    def get_status(self) -> SessionResult:
        """Read STM32 status and synchronize confirmed motor state on success."""
        self._operation_active = True
        try:
            result = self._session.get_status()
        finally:
            self._operation_active = False
        self._record_confirmed_emergency(result)
        response = result.response
        if (
            response is not None
            and response.result is ResultCode.OK
            and isinstance(response.status, TurretStatus)
        ):
            self._motor_state = (
                MotorState.ON if response.status.motors_on else MotorState.OFF
            )
        return result

    def motor_on(self) -> SessionResult:
        result = self._ordinary(CommandCode.MOTOR_ON)
        if self._response_ok(result):
            self._motor_state = MotorState.ON
        return result

    def motor_off(self) -> SessionResult:
        result = self._ordinary(CommandCode.MOTOR_OFF)
        if self._response_ok(result):
            self._motor_state = MotorState.OFF
            with self._platform_zero_settle_lock:
                self._clear_platform_zero_settle_locked()
                self._platform_zero_recovery_required = False
                self._clear_relative_motion_speed_bound_locked()
                self._platform_motion.mark_known_zero(
                    timestamp_ns=self._read_command_timestamp()
                )
        return result

    def emergency_stop(self) -> ProtocolResponse | None:
        response = self._session.request_emergency()
        if response is not None and response.result is ResultCode.OK:
            with self._platform_zero_settle_lock:
                self._clear_platform_zero_settle_locked()
                self._platform_zero_recovery_required = False
                self._clear_relative_motion_speed_bound_locked()
                self._platform_motion.mark_known_zero(
                    timestamp_ns=self._read_command_timestamp()
                )
        self._drain_pending_config_if_idle()
        return response

    def stage_config_update(self, update: ConfigUpdate[TurretConfig]) -> bool:
        """Accept latest config without performing transport I/O.

        Recovery uses this so the final SET_CONFIG is emitted exactly once,
        after Emergency/status/baud synchronization.
        """
        if not isinstance(update, ConfigUpdate):
            raise TypeError("update must be ConfigUpdate[TurretConfig]")
        if not isinstance(update.config, TurretConfig):
            raise TypeError("update.config must be TurretConfig")
        if update.revision <= self._latest_config_revision:
            return False
        self._latest_config_revision = update.revision

        if update.config.stm32 != self._desired_stm32_config:
            self._desired_stm32_config = update.config.stm32
            self._pending_config = _PendingConfig(
                revision=update.revision,
                config=update.config.stm32,
                payload=self.make_set_config_payload(update.config.stm32),
            )
        elif self._pending_config is not None:
            # A newer global config revision may carry the same STM32 snapshot.
            # Keep latest-only revision ownership without creating a queue.
            self._pending_config = _PendingConfig(
                revision=update.revision,
                config=self._pending_config.config,
                payload=self._pending_config.payload,
            )
        return True

    def apply_config_update(
        self, update: ConfigUpdate[TurretConfig]
    ) -> SessionResult | None:
        if not self.stage_config_update(update):
            return None
        if self._operation_active:
            return None
        return self.flush_pending_config()

    def sync_stm32_config(self) -> SessionResult | None:
        """Queue and transmit the full current desired STM32 snapshot."""
        self._pending_config = _PendingConfig(
            revision=self._latest_config_revision,
            config=self._desired_stm32_config,
            payload=self.make_set_config_payload(self._desired_stm32_config),
        )
        if self._operation_active:
            return None
        return self.flush_pending_config()

    def flush_pending_config(self) -> SessionResult | None:
        if self._operation_active:
            return None
        last_result: SessionResult | None = None
        while self._pending_config is not None:
            pending = self._pending_config
            self._operation_active = True
            try:
                result = self._session.transact(CommandCode.SET_CONFIG, pending.payload)
            finally:
                self._operation_active = False
            last_result = result
            self._record_confirmed_emergency(result)
            if not self._response_ok(result):
                return result

            self._applied_stm32_config = pending.config
            self._applied_config_revision = pending.revision
            config_timestamp_ns = self._read_command_timestamp()
            with self._platform_zero_settle_lock:
                if self._platform_zero_recovery_required:
                    # A live SET_CONFIG can change both the speed ceiling and the
                    # acceleration used by an already-running relative planner.
                    # Without STM32 position/velocity feedback, the tighter bound
                    # can no longer be proven; fall back to configured Vmax.
                    self._clear_relative_motion_speed_bound_locked()
                self._platform_motion.record_acceleration_limits(
                    timestamp_ns=config_timestamp_ns,
                    acceleration_x_deg_s2=self._acceleration_from_steps_s2(
                        "x", pending.payload.acceleration_x_steps_s2
                    ),
                    acceleration_y_deg_s2=self._acceleration_from_steps_s2(
                        "y", pending.payload.acceleration_y_steps_s2
                    ),
                )
                self._extend_platform_zero_settle_after_config_locked(
                    timestamp_ns=config_timestamp_ns,
                    payload=pending.payload,
                )
            if (
                self._pending_config is not None
                and self._pending_config.revision == pending.revision
            ):
                self._pending_config = None
        return last_result

    def mark_transport_lost(self) -> None:
        """Invalidate only confirmed physical state; reconnect is owned by Stage 3D."""
        self._motor_state = MotorState.UNKNOWN
        self._applied_stm32_config = None
        self._applied_config_revision = None
        with self._platform_zero_settle_lock:
            self._clear_platform_zero_settle_locked()
            self._platform_zero_recovery_required = False
            self._clear_relative_motion_speed_bound_locked()
            self._platform_motion.invalidate()

    def _ordinary(
        self,
        command: CommandCode,
        payload=None,
        *,
        control_id: int | None = None,
        logical_command: object | None = None,
        drain_pending_config: bool = True,
    ) -> SessionResult:
        self._operation_active = True
        try:
            result = self._session.transact(
                command,
                payload,
                control_id=control_id,
                logical_command=logical_command,
            )
        finally:
            self._operation_active = False
        if command is not CommandCode.SET_VELOCITY:
            self._record_confirmed_emergency(result)
        if drain_pending_config:
            self._drain_pending_config_if_idle()
        return result

    def _record_confirmed_emergency(self, result: SessionResult) -> None:
        emergency = result.emergency_response
        if emergency is not None and emergency.result is ResultCode.OK:
            with self._platform_zero_settle_lock:
                self._clear_platform_zero_settle_locked()
                self._platform_zero_recovery_required = False
                self._clear_relative_motion_speed_bound_locked()
                self._platform_motion.mark_known_zero(
                    timestamp_ns=self._read_command_timestamp()
                )

    def _schedule_platform_zero_settle_locked(
        self, *, confirmed_zero_target_ns: int
    ) -> None:
        payload = self.make_set_config_payload(
            self._applied_stm32_config or self._desired_stm32_config
        )
        max_speed_x = self._speed_from_steps_s("x", payload.max_speed_x_steps_s)
        max_speed_y = self._speed_from_steps_s("y", payload.max_speed_y_steps_s)
        tight_bound_available = (
            self._relative_motion_speed_bound_x_deg_s is not None
            and self._relative_motion_speed_bound_y_deg_s is not None
        )
        self._platform_zero_speed_bound_x_deg_s = (
            min(self._relative_motion_speed_bound_x_deg_s, max_speed_x)
            if self._relative_motion_speed_bound_x_deg_s is not None
            else max_speed_x
        )
        self._platform_zero_speed_bound_y_deg_s = (
            min(self._relative_motion_speed_bound_y_deg_s, max_speed_y)
            if self._relative_motion_speed_bound_y_deg_s is not None
            else max_speed_y
        )
        settle_ns = self._zero_settle_duration_ns(
            payload=payload,
            speed_bound_x_deg_s=self._platform_zero_speed_bound_x_deg_s,
            speed_bound_y_deg_s=self._platform_zero_speed_bound_y_deg_s,
        )
        self._platform_zero_settle_deadline_ns = (
            confirmed_zero_target_ns + settle_ns
        )
        emit_event(
            _LOGGER,
            "PLATFORM_ZERO_SETTLE_START",
            source_instance="turret:hal",
            bound_source=(
                "relative_motion_bound"
                if tight_bound_available
                else "max_speed_fallback"
            ),
            confirmed_zero_target_ns=confirmed_zero_target_ns,
            settle_deadline_ns=self._platform_zero_settle_deadline_ns,
            settle_duration_ms=settle_ns / 1_000_000.0,
            speed_bound_x_deg_s=self._platform_zero_speed_bound_x_deg_s,
            speed_bound_y_deg_s=self._platform_zero_speed_bound_y_deg_s,
        )

    def _extend_platform_zero_settle_after_config_locked(
        self, *, timestamp_ns: int, payload: SetConfigPayload
    ) -> None:
        previous_deadline = self._platform_zero_settle_deadline_ns
        if previous_deadline is None:
            return
        self._platform_zero_speed_bound_x_deg_s = max(
            self._platform_zero_speed_bound_x_deg_s,
            self._speed_from_steps_s("x", payload.max_speed_x_steps_s),
        )
        self._platform_zero_speed_bound_y_deg_s = max(
            self._platform_zero_speed_bound_y_deg_s,
            self._speed_from_steps_s("y", payload.max_speed_y_steps_s),
        )
        candidate_deadline = timestamp_ns + self._zero_settle_duration_ns(
            payload=payload,
            speed_bound_x_deg_s=self._platform_zero_speed_bound_x_deg_s,
            speed_bound_y_deg_s=self._platform_zero_speed_bound_y_deg_s,
        )
        self._platform_zero_settle_deadline_ns = max(
            previous_deadline, candidate_deadline
        )
        if self._platform_zero_settle_deadline_ns > previous_deadline:
            emit_event(
                _LOGGER,
                "PLATFORM_ZERO_SETTLE_EXTEND",
                source_instance="turret:hal",
                reason="stm32_config_changed",
                previous_deadline_ns=previous_deadline,
                settle_deadline_ns=self._platform_zero_settle_deadline_ns,
                speed_bound_x_deg_s=self._platform_zero_speed_bound_x_deg_s,
                speed_bound_y_deg_s=self._platform_zero_speed_bound_y_deg_s,
            )

    def _complete_platform_zero_settle_if_due_locked(self) -> None:
        deadline_ns = self._platform_zero_settle_deadline_ns
        if deadline_ns is None:
            return
        observed_ns = self._read_command_timestamp()
        if observed_ns < deadline_ns:
            return
        self._platform_motion.mark_known_zero(timestamp_ns=deadline_ns)
        self._platform_zero_recovery_required = False
        self._clear_relative_motion_speed_bound_locked()
        emit_event(
            _LOGGER,
            "PLATFORM_ZERO_SETTLE_END",
            source_instance="turret:hal",
            settle_deadline_ns=deadline_ns,
            completion_observed_ns=observed_ns,
        )
        self._clear_platform_zero_settle_locked()

    def _clear_platform_zero_settle_locked(self) -> None:
        self._platform_zero_settle_deadline_ns = None
        self._platform_zero_speed_bound_x_deg_s = 0.0
        self._platform_zero_speed_bound_y_deg_s = 0.0

    def _update_relative_motion_speed_bound_locked(
        self,
        *,
        preview: RelativeMovePreview,
        timestamp_ns: int,
    ) -> None:
        applied = self._applied_stm32_config
        if applied is None:
            self._clear_relative_motion_speed_bound_locked()
            return

        payload = self.make_set_config_payload(applied)
        max_speed_x = self._speed_from_steps_s("x", payload.max_speed_x_steps_s)
        max_speed_y = self._speed_from_steps_s("y", payload.max_speed_y_steps_s)
        acceleration_x = self._acceleration_from_steps_s2(
            "x", payload.acceleration_x_steps_s2
        )
        acceleration_y = self._acceleration_from_steps_s2(
            "y", payload.acceleration_y_steps_s2
        )

        if self._platform_zero_recovery_required:
            base_x = self._relative_motion_speed_bound_x_deg_s
            base_y = self._relative_motion_speed_bound_y_deg_s
        else:
            rate = self._platform_motion.snapshot().rate_at(timestamp_ns)
            base_x = None if rate is None else rate.rate_x_deg_s
            base_y = None if rate is None else rate.rate_y_deg_s

        if base_x is None or base_y is None:
            self._clear_relative_motion_speed_bound_locked()
            return

        self._relative_motion_speed_bound_x_deg_s = self._relative_speed_bound(
            base_speed_deg_s=abs(base_x),
            delta_deg=preview.quantized_delta_x_deg,
            delta_steps=preview.payload.delta_x_steps,
            acceleration_deg_s2=acceleration_x,
            max_speed_deg_s=max_speed_x,
            mechanics=self._mechanics_x,
        )
        self._relative_motion_speed_bound_y_deg_s = self._relative_speed_bound(
            base_speed_deg_s=abs(base_y),
            delta_deg=preview.quantized_delta_y_deg,
            delta_steps=preview.payload.delta_y_steps,
            acceleration_deg_s2=acceleration_y,
            max_speed_deg_s=max_speed_y,
            mechanics=self._mechanics_y,
        )

    @staticmethod
    def _relative_speed_bound(
        *,
        base_speed_deg_s: float,
        delta_deg: float,
        delta_steps: int,
        acceleration_deg_s2: float,
        max_speed_deg_s: float,
        mechanics: AxisMechanicsConfig,
    ) -> float:
        if delta_steps == 0:
            return min(base_speed_deg_s, max_speed_deg_s)
        step_deg = 360.0 / _effective_steps_per_revolution(mechanics)
        # The firmware planner rebases each MOVE_RELATIVE on the current emitted
        # STEP position. Its sub-step phase is not observable on the PC. Two STEP
        # widths conservatively cover that hidden phase/quantization boundary;
        # the energy bound then limits the greatest speed reachable before the
        # relative target can be crossed, including reversal/overshoot cases.
        distance_bound_deg = (
            abs(delta_deg) + _RELATIVE_BOUND_STEP_MARGIN * step_deg
        )
        reachable = sqrt(
            base_speed_deg_s * base_speed_deg_s
            + 2.0 * acceleration_deg_s2 * distance_bound_deg
        )
        return min(reachable, max_speed_deg_s)

    def _clear_relative_motion_speed_bound_locked(self) -> None:
        self._relative_motion_speed_bound_x_deg_s = None
        self._relative_motion_speed_bound_y_deg_s = None

    def _zero_settle_duration_ns(
        self,
        *,
        payload: SetConfigPayload,
        speed_bound_x_deg_s: float,
        speed_bound_y_deg_s: float,
    ) -> int:
        acceleration_x = self._acceleration_from_steps_s2(
            "x", payload.acceleration_x_steps_s2
        )
        acceleration_y = self._acceleration_from_steps_s2(
            "y", payload.acceleration_y_steps_s2
        )
        stop_seconds = max(
            speed_bound_x_deg_s / acceleration_x,
            speed_bound_y_deg_s / acceleration_y,
        )
        return ceil(stop_seconds * 1_000_000_000) + _ZERO_SETTLE_MARGIN_NS

    def _read_command_timestamp(self) -> int:
        value = self._command_clock_ns()
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("command_clock_ns must return an integer")
        if value < 0:
            raise ValueError("command_clock_ns must return a non-negative value")
        return value

    def _drain_pending_config_if_idle(self) -> None:
        if self._config_drain_defer_depth > 0:
            return
        if self._pending_config is not None and not self._operation_active:
            self.flush_pending_config()

    def _speed_from_steps_s(self, axis: AxisName, steps_s: int) -> float:
        return abs(steps_s) * 360.0 / self.effective_steps_per_revolution(axis)

    def _logical_velocity_from_steps_s(self, axis: AxisName, steps_s: int) -> float:
        logical_steps_s = -steps_s if self._mechanics(axis).invert else steps_s
        return logical_steps_s * 360.0 / self.effective_steps_per_revolution(axis)

    def _acceleration_from_steps_s2(self, axis: AxisName, steps_s2: int) -> float:
        return steps_s2 * 360.0 / self.effective_steps_per_revolution(axis)

    def _round_steps(self, axis: AxisName, value: float) -> int:
        try:
            return round(value * self.effective_steps_per_revolution(axis) / 360.0)
        except OverflowError as exc:
            raise ProtocolValueError(
                f"{axis} step conversion exceeds protocol numeric range"
            ) from exc

    def _mechanics(self, axis: AxisName) -> AxisMechanicsConfig:
        if axis == "x":
            return self._mechanics_x
        if axis == "y":
            return self._mechanics_y
        raise ValueError("axis must be 'x' or 'y'")

    def _validate_relative_limit(self, axis: AxisName, value_deg: float) -> None:
        _validate_relative_limit(axis, value_deg, self._mechanics(axis))

    @staticmethod
    def _response_ok(result: SessionResult) -> bool:
        return result.response is not None and result.response.result is ResultCode.OK

    @staticmethod
    def _require_finite(value: float, *, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{name} must be a number")
        result = float(value)
        if not isfinite(result):
            raise ValueError(f"{name} must be finite")
        return result

    @classmethod
    def _require_nonnegative_finite(cls, value: float, *, name: str) -> float:
        result = cls._require_finite(value, name=name)
        if result < 0:
            raise ValueError(f"{name} must be non-negative")
        return result


__all__ = [
    "HalError",
    "NanosecondClock",
    "RelativeMoveLimitError",
    "RelativeMovePreview",
    "TurretHal",
    "preview_move_relative",
]
