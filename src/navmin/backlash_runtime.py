"""Automatic gyro-based backlash calibration orchestration.

This module owns only calibration sequencing.  Physical Turret I/O remains inside
:class:`navmin.turret.worker.TurretWorker`, which provides the exclusive motion
boundary used here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from threading import RLock, Thread
from time import monotonic
from typing import Protocol

from navmin.backlash_calibration import (
    BacklashCalibrationError,
    BacklashCalibrationProfile,
    BacklashCalibrationRuntime,
    BacklashMeasurementPhase,
    BacklashMeasurementProgress,
    BacklashMeasurementSession,
)
from navmin.concurrency import LatestValue
from navmin.config.models import AxesConfig
from navmin.contracts import (
    MotorState,
    MoveRelativeCommand,
    TurretConnectionState,
    TurretControlMode,
    TurretState,
)
from navmin.imu import GyroBiasState, ImuCalibrationControls, ImuRuntimeState
from navmin.lifecycle import StopToken, stop_and_join

LOGGER = logging.getLogger(__name__)

_GYRO_BIAS_TIMEOUT_S = 10.0
_POLL_INTERVAL_S = 0.02
_DEFAULT_SHUTDOWN_TIMEOUT_S = 2.0


class BacklashCalibrationPhase(StrEnum):
    IDLE = "idle"
    GYRO_BIAS = "gyro-bias"
    MEASURING = "measuring"
    COMPLETE = "complete"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class BacklashCalibrationState:
    phase: BacklashCalibrationPhase
    active: bool
    message: str
    measurement: BacklashMeasurementProgress | None = None
    profile: BacklashCalibrationProfile | None = None
    failure_reason: str | None = None


class BacklashTurretPort(Protocol):
    @property
    def current_state(self) -> TurretState: ...

    @property
    def backlash_calibration_active(self) -> bool: ...

    def begin_backlash_calibration(self) -> bool: ...

    def submit_backlash_calibration_move(
        self, command: MoveRelativeCommand
    ) -> bool: ...

    def end_backlash_calibration(self) -> bool: ...

    def abort_backlash_calibration(self) -> bool: ...


class BacklashCalibrationController:
    """Long-lived automatic calibration controller independent from Qt timers."""

    def __init__(
        self,
        *,
        runtime: BacklashCalibrationRuntime,
        axes: AxesConfig,
        imu_states: LatestValue[ImuRuntimeState],
        imu_controls: ImuCalibrationControls,
        turret: BacklashTurretPort,
        clock: Callable[[], float] = monotonic,
        poll_interval_s: float = _POLL_INTERVAL_S,
    ) -> None:
        if not isinstance(runtime, BacklashCalibrationRuntime):
            raise TypeError("runtime must be BacklashCalibrationRuntime")
        if not isinstance(axes, AxesConfig):
            raise TypeError("axes must be AxesConfig")
        if poll_interval_s <= 0.0:
            raise ValueError("poll_interval_s must be > 0")
        self.runtime = runtime
        self.axes = axes
        self._imu_states = imu_states
        self._imu_controls = imu_controls
        self._turret = turret
        self._clock = clock
        self._poll_interval_s = float(poll_interval_s)
        self._lock = RLock()
        self._stop_token = StopToken()
        self._thread: Thread | None = None
        self._started = False
        self._session: BacklashMeasurementSession | None = None
        self._gyro_bias_deadline_s: float | None = None
        self._gyro_reacquisition_seen = False
        self.state_updates: LatestValue[BacklashCalibrationState] = LatestValue()
        self._publish(
            BacklashCalibrationPhase.IDLE,
            active=False,
            message="Калибровка люфта не запущена.",
        )

    @property
    def state(self) -> BacklashCalibrationState:
        state = self.state_updates.get()
        assert state is not None
        return state

    @property
    def active(self) -> bool:
        return self.state.active

    def start(self) -> None:
        with self._lock:
            if self._started:
                raise RuntimeError("BacklashCalibrationController is one-shot")
            self._started = True
            self._thread = Thread(
                target=self._run,
                name="backlash-calibration",
                daemon=False,
            )
            self._thread.start()

    def begin(self, test_angle_deg: float) -> bool:
        """Reserve motion, restart gyro bias, then run the full plan automatically."""
        session = BacklashMeasurementSession(
            axes=self.axes,
            test_angle_deg=test_angle_deg,
        )
        with self._lock:
            if not self._started or self._stop_token.is_stop_requested():
                return False
            if self.active:
                return False
            imu = self._imu_states.get()
            reason = self._readiness_error(imu, self._turret.current_state)
            if reason is not None:
                self._publish(
                    BacklashCalibrationPhase.CANCELLED,
                    active=False,
                    message=f"Калибровка не запущена: {reason}",
                    failure_reason=reason,
                )
                return False
            if not self._turret.begin_backlash_calibration():
                reason = "не удалось зарезервировать управление турелью"
                self._publish(
                    BacklashCalibrationPhase.CANCELLED,
                    active=False,
                    message=f"Калибровка не запущена: {reason}",
                    failure_reason=reason,
                )
                return False
            if not self._imu_controls.request_gyro_bias_calibration():
                self._turret.abort_backlash_calibration()
                reason = "IMU не принял запрос на калибровку смещения гироскопа"
                self._publish(
                    BacklashCalibrationPhase.CANCELLED,
                    active=False,
                    message=f"Калибровка не запущена: {reason}",
                    failure_reason=reason,
                )
                return False
            self._session = session
            self._gyro_reacquisition_seen = False
            self._gyro_bias_deadline_s = self._clock() + _GYRO_BIAS_TIMEOUT_S
            self._publish(
                BacklashCalibrationPhase.GYRO_BIAS,
                active=True,
                message=(
                    "Не двигайте турель: выполняется новая стационарная "
                    "калибровка гироскопа."
                ),
            )
            LOGGER.info(
                "Backlash calibration started test_angle_deg=%.3f",
                session.test_angle_deg,
            )
            return True

    def cancel(self, reason: str = "остановлено оператором") -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be non-empty")
        with self._lock:
            if not self.active:
                return
            self._cancel_locked(reason.strip(), request_turret_abort=True)

    def shutdown(self, timeout: float = _DEFAULT_SHUTDOWN_TIMEOUT_S) -> None:
        if timeout <= 0.0:
            raise ValueError("timeout must be > 0")
        with self._lock:
            if self.active:
                self._cancel_locked(
                    "остановка приложения",
                    request_turret_abort=True,
                )
            self._stop_token.request_stop()
        thread = self._thread
        if thread is not None and not stop_and_join(self, timeout):
            raise RuntimeError(
                f"backlash calibration controller did not stop within {timeout:.3f}s"
            )

    def request_stop(self) -> None:
        self._stop_token.request_stop()

    def join(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def is_alive(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def _run(self) -> None:
        LOGGER.info("Backlash calibration controller started")
        try:
            while not self._stop_token.wait(self._poll_interval_s):
                try:
                    with self._lock:
                        if self.active:
                            self._advance_locked()
                except Exception as exc:
                    LOGGER.exception("Backlash calibration controller failure")
                    with self._lock:
                        if self.active:
                            self._cancel_locked(
                                f"внутренняя ошибка: {exc}",
                                request_turret_abort=True,
                                phase=BacklashCalibrationPhase.ERROR,
                            )
        finally:
            LOGGER.info("Backlash calibration controller stopped")

    def _advance_locked(self) -> None:
        if not self._turret.backlash_calibration_active:
            self._cancel_locked(
                "управление калибровкой турели было отозвано",
                request_turret_abort=False,
            )
            return
        imu = self._imu_states.get()
        turret_state = self._turret.current_state
        reason = self._readiness_error(imu, turret_state)
        if reason is not None:
            self._cancel_locked(reason, request_turret_abort=True)
            return
        assert imu is not None
        state = self.state
        if state.phase is BacklashCalibrationPhase.GYRO_BIAS:
            self._advance_gyro_bias_locked(imu)
            return
        if state.phase is not BacklashCalibrationPhase.MEASURING:
            return
        session = self._session
        assert session is not None
        now = self._clock()
        session.advance(imu, now_s=now)
        progress = session.progress
        if progress.phase is BacklashMeasurementPhase.CANCELLED:
            self._cancel_locked(
                progress.failure_reason or "измерение люфта отменено",
                request_turret_abort=True,
            )
            return
        if progress.phase is BacklashMeasurementPhase.COMPLETE:
            self._complete_locked()
            return
        if progress.phase is BacklashMeasurementPhase.READY:
            self._issue_current_step_locked(imu)
            return
        self._publish_measurement_locked()

    def _advance_gyro_bias_locked(self, imu: ImuRuntimeState) -> None:
        if imu.gyro_bias_state is not GyroBiasState.READY:
            self._gyro_reacquisition_seen = True
        if (
            self._gyro_reacquisition_seen
            and imu.gyro_bias_state is GyroBiasState.READY
            and imu.orientation_valid
        ):
            self._publish(
                BacklashCalibrationPhase.MEASURING,
                active=True,
                message="Гироскоп готов. Начинаю автоматические движения X/Y.",
            )
            self._issue_current_step_locked(imu)
            return
        deadline = self._gyro_bias_deadline_s
        if deadline is not None and self._clock() >= deadline:
            self._cancel_locked(
                "гироскоп не завершил стационарную калибровку за 10 секунд",
                request_turret_abort=True,
            )

    def _issue_current_step_locked(self, imu: ImuRuntimeState) -> None:
        session = self._session
        assert session is not None
        command = session.command_for_current_step()
        command_timestamp_s = self._clock()
        if not self._turret.submit_backlash_calibration_move(command):
            self._cancel_locked(
                "турель отклонила MOVE_RELATIVE калибровки",
                request_turret_abort=True,
            )
            return
        try:
            session.mark_command_accepted(
                imu,
                command_timestamp_s=command_timestamp_s,
            )
        except (BacklashCalibrationError, TypeError, ValueError) as exc:
            self._cancel_locked(
                f"не удалось начать шаг измерения: {exc}",
                request_turret_abort=True,
            )
            return
        self._publish_measurement_locked()

    def _publish_measurement_locked(self) -> None:
        session = self._session
        assert session is not None
        progress = session.progress
        step = progress.current_step
        if step is None:
            detail = "измерение завершено"
        else:
            sign = "+" if step.direction > 0 else "−"
            detail = (
                f"шаг {progress.step_index + 1}/{progress.step_count}: "
                f"{step.axis.upper()} {sign}, {step.kind.value}"
            )
        self._publish(
            BacklashCalibrationPhase.MEASURING,
            active=True,
            message=detail,
            measurement=progress,
        )

    def _complete_locked(self) -> None:
        session = self._session
        assert session is not None
        result = session.result
        if result is None:
            raise RuntimeError("completed backlash session has no result")
        x, y = result
        if not self._turret.end_backlash_calibration():
            self._cancel_locked(
                "турель отозвала управление до завершения калибровки",
                request_turret_abort=False,
            )
            return
        profile = self.runtime.save(x, y)
        self._session = None
        self._gyro_bias_deadline_s = None
        self._publish(
            BacklashCalibrationPhase.COMPLETE,
            active=False,
            message=f"Профиль люфта сохранён: {self.runtime.path}",
            profile=profile,
        )
        LOGGER.info("Backlash calibration completed path=%s", self.runtime.path)

    def _cancel_locked(
        self,
        reason: str,
        *,
        request_turret_abort: bool,
        phase: BacklashCalibrationPhase = BacklashCalibrationPhase.CANCELLED,
    ) -> None:
        session = self._session
        if session is not None:
            session.cancel(reason)
        if request_turret_abort:
            self._turret.abort_backlash_calibration()
        self._session = None
        self._gyro_bias_deadline_s = None
        self._publish(
            phase,
            active=False,
            message=f"Калибровка люфта прервана: {reason}",
            failure_reason=reason,
        )
        LOGGER.warning("Backlash calibration cancelled: %s", reason)

    def _publish(
        self,
        phase: BacklashCalibrationPhase,
        *,
        active: bool,
        message: str,
        measurement: BacklashMeasurementProgress | None = None,
        profile: BacklashCalibrationProfile | None = None,
        failure_reason: str | None = None,
    ) -> None:
        self.state_updates.publish(
            BacklashCalibrationState(
                phase=phase,
                active=active,
                message=message,
                measurement=measurement,
                profile=self.runtime.profile if profile is None else profile,
                failure_reason=failure_reason,
            )
        )

    @staticmethod
    def _readiness_error(
        imu: ImuRuntimeState | None,
        turret: TurretState,
    ) -> str | None:
        if imu is None or not imu.running or not imu.fresh or imu.stale:
            return "нет свежих данных GY-85"
        if turret.connection_state is not TurretConnectionState.READY:
            return "контроллер турели не READY"
        if turret.motor_state is not MotorState.ON:
            return "моторы должны быть включены"
        if turret.control_mode is not TurretControlMode.RELATIVE:
            return "турель должна быть в режиме RELATIVE"
        return None


__all__ = [
    "BacklashCalibrationController",
    "BacklashCalibrationPhase",
    "BacklashCalibrationState",
    "BacklashTurretPort",
]
