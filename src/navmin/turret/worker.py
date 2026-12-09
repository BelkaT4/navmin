"""Turret worker: UART ownership, reconnect/recovery, state publication."""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from threading import Event, Lock, Thread

from navmin.backlash_calibration import (
    AxisBacklashDelay,
    BacklashCalibrationRuntime,
    axes_identity,
)
from navmin.concurrency import InvalidatableLatest, LatestValue
from navmin.config.models import SerialConfig, TrackingControlConfig, TurretConfig
from navmin.contracts import (
    AxisVelocitySetpoint,
    ConfigUpdate,
    MotorState,
    MoveRelativeCommand,
    OperatorMotionSample,
    PlatformMotionSnapshot,
    PlatformMotionSource,
    TrackingControlSample,
    TurretConnectionState,
    TurretControlMode,
    TurretState,
)
from navmin.diagnostic_logging import emit_event
from navmin.imu import GyroBiasState, ImuAxisMotionState, ImuRuntimeState
from navmin.lifecycle import StopToken, stop_and_join

from .controller import (
    ControllerError,
    TrackingBacklashAxisInput,
    TurretController,
)
from .hal import RelativeMoveLimitError, TurretHal
from .protocol import ResultCode, TurretStatus
from .session import (
    SessionError,
    SessionResult,
    TurretSession,
)
from .simulator import FakeStm32Endpoint, FakeTransport
from .transport import PhysicalTransport, SerialTransport, TransportError

_LOGGER = logging.getLogger(__name__)
_BACKOFF_SECONDS = (0.25, 0.5, 1.0, 2.0)
_IDLE_WAIT_SECONDS = 0.01
_STATUS_IDLE_INTERVAL_SECONDS = 1.0
_OPERATOR_INPUT_STALE_SECONDS = 0.2
_DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 2.0


class WorkerShutdownError(RuntimeError):
    """A Turret worker did not stop within its bounded shutdown deadline."""


class _ControlKind(Enum):
    SET_MODE = "set_mode"
    STOP_MOTION = "stop_motion"
    MOTOR_ON = "motor_on"
    MOTOR_OFF = "motor_off"


class _RecoveryConfigStatus(Enum):
    COMPLETE = "complete"
    EMERGENCY_HANDLED = "emergency_handled"
    FAILED = "failed"


class _CalibrationKind(Enum):
    BEGIN = "begin"
    SET_Y_VELOCITY = "set_y_velocity"
    END = "end"
    BEGIN_BACKLASH = "begin_backlash"
    MOVE_RELATIVE_BACKLASH = "move_relative_backlash"
    END_BACKLASH = "end_backlash"
    ABORT_BACKLASH = "abort_backlash"


@dataclass(frozen=True)
class _CalibrationIntent:
    kind: _CalibrationKind
    rate_y_deg_s: float = 0.0
    move_relative: MoveRelativeCommand | None = None


@dataclass(frozen=True)
class _ControlIntent:
    kind: _ControlKind
    mode: TurretControlMode | None = None


@dataclass(frozen=True)
class _ContinueTrackingMotion:
    pass


_CONTINUE_TRACKING_MOTION = _ContinueTrackingMotion()

type MotionInput = (
    MoveRelativeCommand | TrackingControlSample | _ContinueTrackingMotion
)
type TransportFactory = Callable[[str, int, bool], PhysicalTransport]
type CooperativeWait = Callable[[StopToken, float], bool]


def _default_wait(stop_token: StopToken, timeout_s: float) -> bool:
    return stop_token.wait(timeout_s)


def _deduplicate_candidates(*values: int | None) -> tuple[int, ...]:
    result: list[int] = []
    for value in values:
        if value is not None and value not in result:
            result.append(value)
    return tuple(result)


def _session_settings(serial: SerialConfig) -> tuple[float, int, float]:
    return (
        serial.response_timeout_ms / 1000.0,
        serial.max_retries,
        serial.inter_request_delay_ms / 1000.0,
    )


def _reconnect_signature(config: TurretConfig) -> tuple[str, int, int, int]:
    serial = config.serial
    return (
        serial.port,
        serial.response_timeout_ms,
        serial.max_retries,
        serial.inter_request_delay_ms,
    )


class TurretWorker:
    """Single owner of physical Turret I/O and automatic recovery."""

    def __init__(
        self,
        config: TurretConfig,
        tracking_control_config: TrackingControlConfig,
        *,
        transport_factory: TransportFactory | None = None,
        cooperative_wait: CooperativeWait = _default_wait,
        imu_states: LatestValue[ImuRuntimeState] | None = None,
        backlash_calibration: BacklashCalibrationRuntime | None = None,
    ) -> None:
        if not isinstance(config, TurretConfig):
            raise TypeError("config must be TurretConfig")
        if not isinstance(tracking_control_config, TrackingControlConfig):
            raise TypeError("tracking_control_config must be TrackingControlConfig")
        if backlash_calibration is not None and not isinstance(
            backlash_calibration, BacklashCalibrationRuntime
        ):
            raise TypeError(
                "backlash_calibration must be BacklashCalibrationRuntime or None"
            )
        self._startup_config = config
        self._desired_config = config
        self._startup_tracking_control_config = tracking_control_config
        self._desired_tracking_control_config = tracking_control_config
        self._startup_emulate_stm32 = config.emulate_stm32
        self._fake_endpoint = (
            FakeStm32Endpoint() if self._startup_emulate_stm32 else None
        )
        self._transport_factory = transport_factory or self._default_transport_factory
        self._cooperative_wait = cooperative_wait
        self._imu_states = imu_states
        self._backlash_calibration = backlash_calibration

        self._stop_token = StopToken()
        self._thread: Thread | None = None
        self._ready = False
        self._transport: PhysicalTransport | None = None
        self._session: TurretSession | None = None
        self._hal: TurretHal | None = None
        self._controller: TurretController | None = None
        self._last_known_port: str | None = None
        self._last_known_baud: int | None = None
        self._next_request_id = 0
        self._connection_epoch = 0

        self._motion_inputs: InvalidatableLatest[MotionInput] = InvalidatableLatest()
        self._operator_motion_inputs: InvalidatableLatest[OperatorMotionSample] = (
            InvalidatableLatest()
        )
        self._control_mailbox: deque[_ControlIntent] = deque()
        self._config_updates: LatestValue[ConfigUpdate[TurretConfig]] = LatestValue()
        self._config_updates.publish(ConfigUpdate(0, config))
        self._tracking_config_updates: LatestValue[
            ConfigUpdate[TrackingControlConfig]
        ] = LatestValue()
        self._tracking_config_updates.publish(ConfigUpdate(0, tracking_control_config))
        self._emergency_signal = Event()
        self._emergency_signal_lock = Lock()
        self._normal_ingress_lock = Lock()
        self._normal_ingress_open = False
        self._calibration_mailbox: deque[_CalibrationIntent] = deque()
        self._video_latency_calibration_requested = False
        self._video_latency_calibration_active = False
        self._backlash_calibration_requested = False
        self._backlash_calibration_active = False
        self._last_motion_revision = 0
        self._last_operator_motion_revision = 0
        self._last_operator_input_publish_ns: int | None = None
        self._operator_input_processed_enabled = False
        self._operator_input_stale_latched = False
        self._last_config_revision = 0
        self._last_tracking_config_slot_revision = 0
        self._tracking_control_config_revision = 0

        self._state_updates: LatestValue[TurretState] = LatestValue()
        self._publish_state(TurretConnectionState.DISCONNECTED)

    @property
    def state_updates(self) -> LatestValue[TurretState]:
        return self._state_updates

    @property
    def current_state(self) -> TurretState:
        state = self._state_updates.get()
        if state is None:
            raise RuntimeError("TurretState has not been initialized")
        return state

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def video_latency_calibration_active(self) -> bool:
        with self._normal_ingress_lock:
            return (
                self._video_latency_calibration_requested
                or self._video_latency_calibration_active
            )

    @property
    def backlash_calibration_active(self) -> bool:
        """Whether backlash calibration currently owns or is acquiring motion."""
        with self._normal_ingress_lock:
            return (
                self._backlash_calibration_requested
                or self._backlash_calibration_active
            )

    def platform_motion_snapshot(self) -> PlatformMotionSnapshot:
        hal = self._hal
        if hal is None:
            return PlatformMotionSnapshot(
                source=PlatformMotionSource.COMMAND_MODEL,
                valid=False,
                anchors=(),
            )
        return hal.platform_motion_snapshot

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("TurretWorker is one-shot and has already been started")
        self._thread = Thread(target=self._run, name="turret-worker", daemon=False)
        self._thread.start()

    def request_stop(self) -> None:
        self._stop_token.request_stop()

    def join(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def is_alive(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def shutdown(self, timeout: float = _DEFAULT_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        """Bounded application-facing cooperative shutdown boundary."""
        if stop_and_join(self, timeout):
            return
        _LOGGER.error("Turret worker failed to stop within %.3f s", timeout)
        raise WorkerShutdownError(
            f"Turret worker did not stop within {timeout:.3f} seconds"
        )

    # Cross-thread ingress. These methods only accept typed intent/state.
    def submit_move_relative(self, command: MoveRelativeCommand) -> None:
        if not isinstance(command, MoveRelativeCommand):
            raise TypeError("command must be MoveRelativeCommand")
        with self._normal_ingress_lock:
            if self._normal_ingress_open:
                self._motion_inputs.publish(command)

    def submit_operator_motion(self, sample: OperatorMotionSample) -> None:
        if not isinstance(sample, OperatorMotionSample):
            raise TypeError("sample must be OperatorMotionSample")
        # Operator input is current state, not a discrete motion command. Keep the
        # newest sample across recovery/video-latency ownership, but never queue
        # manual motion behind backlash calibration: nonzero input aborts that
        # calibration and the triggering sample is deliberately dropped.
        with self._normal_ingress_lock:
            if self._backlash_ownership_held_locked():
                if sample.enabled and (
                    sample.velocity_x_deg_s != 0.0
                    or sample.velocity_y_deg_s != 0.0
                ):
                    self._queue_backlash_abort_locked()
                    _LOGGER.warning(
                        "Backlash calibration aborted by manual operator motion"
                    )
                return
            self._last_operator_input_publish_ns = time.monotonic_ns()
            self._operator_motion_inputs.publish(sample)

    def submit_tracking_control(self, sample: TrackingControlSample) -> None:
        if not isinstance(sample, TrackingControlSample):
            raise TypeError("sample must be TrackingControlSample")
        with self._normal_ingress_lock:
            if self._normal_ingress_open:
                self._motion_inputs.publish(sample)

    def continue_tracking_motion(self) -> None:
        with self._normal_ingress_lock:
            if self._normal_ingress_open:
                self._motion_inputs.publish(_CONTINUE_TRACKING_MOTION)

    def invalidate_tracking_control(self) -> None:
        with self._normal_ingress_lock:
            if self._normal_ingress_open:
                self._motion_inputs.invalidate()

    def set_control_mode(self, mode: TurretControlMode) -> bool:
        if not isinstance(mode, TurretControlMode):
            raise TypeError("mode must be TurretControlMode")
        with self._normal_ingress_lock:
            if self._backlash_ownership_held_locked():
                self._queue_backlash_abort_locked()
                self._control_mailbox.append(_ControlIntent(_ControlKind.SET_MODE, mode))
                return True
            if not self._normal_ingress_open:
                return False
            self._control_mailbox.append(_ControlIntent(_ControlKind.SET_MODE, mode))
            return True

    def stop_motion(self) -> bool:
        with self._normal_ingress_lock:
            if self._backlash_ownership_held_locked():
                self._queue_backlash_abort_locked()
                return True
            if not self._normal_ingress_open:
                return False
            self._control_mailbox.append(_ControlIntent(_ControlKind.STOP_MOTION))
            return True

    def motor_on(self) -> bool:
        with self._normal_ingress_lock:
            if not self._normal_ingress_open:
                return False
            self._control_mailbox.append(_ControlIntent(_ControlKind.MOTOR_ON))
            return True

    def motor_off(self) -> bool:
        with self._normal_ingress_lock:
            if self._backlash_ownership_held_locked():
                self._queue_backlash_abort_locked()
                self._control_mailbox.append(_ControlIntent(_ControlKind.MOTOR_OFF))
                return True
            if not self._normal_ingress_open:
                return False
            self._control_mailbox.append(_ControlIntent(_ControlKind.MOTOR_OFF))
            return True

    def request_emergency(self) -> None:
        """Signal Emergency without performing UART I/O in the caller thread."""
        with self._emergency_signal_lock:
            session = self._session
            if session is None:
                self._emergency_signal.set()
                return
            if session.signal_emergency():
                self._emergency_signal.set()

    def begin_video_latency_calibration(self) -> bool:
        """Reserve Turret motion ownership for an in-runtime calibration session."""
        state = self.current_state
        if (
            state.connection_state is not TurretConnectionState.READY
            or state.motor_state is not MotorState.ON
        ):
            return False
        with self._normal_ingress_lock:
            if (
                not self._normal_ingress_open
                or self._video_latency_calibration_requested
                or self._video_latency_calibration_active
                or self._backlash_calibration_requested
                or self._backlash_calibration_active
            ):
                return False
            self._video_latency_calibration_requested = True
            self._normal_ingress_open = False
            self._motion_inputs.invalidate()
            self._last_motion_revision = self._motion_inputs.snapshot().revision
            self._operator_motion_inputs.invalidate()
            self._last_operator_motion_revision = (
                self._operator_motion_inputs.snapshot().revision
            )
            self._control_mailbox.clear()
            self._calibration_mailbox.append(
                _CalibrationIntent(_CalibrationKind.BEGIN)
            )
            return True

    def submit_video_latency_calibration_velocity_y(
        self, rate_y_deg_s: float
    ) -> bool:
        """Queue one calibration-owned logical Y velocity; X is always zero."""
        if isinstance(rate_y_deg_s, bool) or not isinstance(
            rate_y_deg_s, int | float
        ):
            raise TypeError("rate_y_deg_s must be a number")
        value = float(rate_y_deg_s)
        if not math.isfinite(value):
            raise ValueError("rate_y_deg_s must be finite")
        if abs(value) > self._desired_config.stm32.max_speed_y_deg_s:
            raise ValueError("rate_y_deg_s exceeds configured Y speed limit")
        with self._normal_ingress_lock:
            if not (
                self._video_latency_calibration_requested
                or self._video_latency_calibration_active
            ):
                return False
            self._calibration_mailbox.append(
                _CalibrationIntent(_CalibrationKind.SET_Y_VELOCITY, value)
            )
            return True

    def end_video_latency_calibration(self) -> bool:
        """Queue zero velocity and release calibration ownership after confirmation."""
        with self._normal_ingress_lock:
            if not (
                self._video_latency_calibration_requested
                or self._video_latency_calibration_active
            ):
                return False
            self._calibration_mailbox.append(_CalibrationIntent(_CalibrationKind.END))
            return True

    def begin_backlash_calibration(self) -> bool:
        """Reserve relative-motion ownership for automatic backlash calibration."""
        state = self.current_state
        if (
            state.connection_state is not TurretConnectionState.READY
            or state.motor_state is not MotorState.ON
            or state.control_mode is not TurretControlMode.RELATIVE
        ):
            return False
        with self._normal_ingress_lock:
            if (
                not self._normal_ingress_open
                or self._video_latency_calibration_requested
                or self._video_latency_calibration_active
                or self._backlash_calibration_requested
                or self._backlash_calibration_active
            ):
                return False
            self._backlash_calibration_requested = True
            self._normal_ingress_open = False
            self._motion_inputs.invalidate()
            self._last_motion_revision = self._motion_inputs.snapshot().revision
            self._operator_motion_inputs.invalidate()
            self._last_operator_motion_revision = (
                self._operator_motion_inputs.snapshot().revision
            )
            self._control_mailbox.clear()
            self._calibration_mailbox.append(
                _CalibrationIntent(_CalibrationKind.BEGIN_BACKLASH)
            )
            return True

    def submit_backlash_calibration_move(
        self, command: MoveRelativeCommand
    ) -> bool:
        """Queue one calibration-owned relative move while normal ingress is closed."""
        if not isinstance(command, MoveRelativeCommand):
            raise TypeError("command must be MoveRelativeCommand")
        with self._normal_ingress_lock:
            if not self._backlash_ownership_held_locked():
                return False
            if self._has_backlash_abort_queued_locked():
                return False
            self._calibration_mailbox.append(
                _CalibrationIntent(
                    _CalibrationKind.MOVE_RELATIVE_BACKLASH,
                    move_relative=command,
                )
            )
            return True

    def end_backlash_calibration(self) -> bool:
        """Stop motion and release successful backlash-calibration ownership."""
        with self._normal_ingress_lock:
            if not self._backlash_ownership_held_locked():
                return False
            self._calibration_mailbox.append(
                _CalibrationIntent(_CalibrationKind.END_BACKLASH)
            )
            return True

    def abort_backlash_calibration(self) -> bool:
        """Request a fail-safe stop and release of backlash-calibration ownership."""
        with self._normal_ingress_lock:
            if not self._backlash_ownership_held_locked():
                return False
            self._queue_backlash_abort_locked()
            return True

    def _backlash_ownership_held_locked(self) -> bool:
        return self._backlash_calibration_requested or self._backlash_calibration_active

    def _has_backlash_abort_queued_locked(self) -> bool:
        return any(
            intent.kind is _CalibrationKind.ABORT_BACKLASH
            for intent in self._calibration_mailbox
        )

    def _queue_backlash_abort_locked(self) -> None:
        if not self._has_backlash_abort_queued_locked():
            self._calibration_mailbox.appendleft(
                _CalibrationIntent(_CalibrationKind.ABORT_BACKLASH)
            )

    def submit_config_update(self, update: ConfigUpdate[TurretConfig]) -> None:
        if not isinstance(update, ConfigUpdate):
            raise TypeError("update must be ConfigUpdate[TurretConfig]")
        if not isinstance(update.config, TurretConfig):
            raise TypeError("update.config must be TurretConfig")
        self._config_updates.publish(update)

    def submit_tracking_control_config_update(
        self,
        update: ConfigUpdate[TrackingControlConfig],
    ) -> None:
        if not isinstance(update, ConfigUpdate):
            raise TypeError("update must be ConfigUpdate[TrackingControlConfig]")
        if not isinstance(update.config, TrackingControlConfig):
            raise TypeError("update.config must be TrackingControlConfig")
        self._tracking_config_updates.publish(update)

    def _run(self) -> None:
        _LOGGER.info("Turret worker started")
        self._publish_state(TurretConnectionState.CONNECTING)
        backoff_index = 0
        fatal_error = False
        try:
            while not self._stop_token.is_stop_requested():
                if not self._ready:
                    self._discard_normal_ingress()
                    try:
                        recovered = self._recover_once()
                    except Exception:
                        _LOGGER.exception("Unrecoverable local Turret recovery failure")
                        fatal_error = True
                        break
                    if recovered:
                        backoff_index = 0
                        continue
                    if self._stop_token.is_stop_requested():
                        break
                    delay = _BACKOFF_SECONDS[min(backoff_index, len(_BACKOFF_SECONDS) - 1)]
                    backoff_index += 1
                    _LOGGER.info("Turret reconnect backoff %.2f s", delay)
                    if self._cooperative_wait(self._stop_token, delay):
                        break
                    continue

                try:
                    did_work = self._process_ready_once()
                except (SessionError, TransportError) as exc:
                    self._begin_recovery(str(exc))
                    continue
                except ControllerError as exc:
                    _LOGGER.warning("Rejected Turret control intent: %s", exc)
                    continue
                except RelativeMoveLimitError as exc:
                    _LOGGER.warning("Rejected Turret relative move: %s", exc)
                    continue
                except Exception:
                    _LOGGER.exception("Unrecoverable local Turret worker failure")
                    fatal_error = True
                    break

                if not did_work and self._stop_token.wait(_IDLE_WAIT_SECONDS):
                    break
        finally:
            self._discard_normal_ingress()
            self._ready = False
            controller = self._controller
            if controller is not None:
                controller.reset_for_transport_recovery()
            self._close_transport()
            final_state = (
                TurretConnectionState.ERROR
                if fatal_error
                else TurretConnectionState.DISCONNECTED
            )
            self._publish_state(final_state)
            _LOGGER.info("Turret worker stopped")

    def _recover_once(self) -> bool:
        update = self._latest_config_update()
        self._desired_config = update.config
        self._stage_latest_config(update)
        serial = self._desired_config.serial
        last_known = (
            self._last_known_baud
            if self._last_known_port == serial.port
            else None
        )
        candidates = _deduplicate_candidates(last_known, serial.baudrate, 9600)
        _LOGGER.info("Turret recovery started on port %s", serial.port)

        for candidate in candidates:
            if self._stop_token.is_stop_requested():
                return False
            _LOGGER.debug("Trying Turret baud candidate %d", candidate)
            transport: PhysicalTransport | None = None
            try:
                transport = self._transport_factory(
                    serial.port, candidate, self._startup_emulate_stm32
                )
                transport.open()
                session = self._make_session(transport, self._desired_config)
                self._transport = transport
                self._session = session
                self._bind_stack(session)
                with self._emergency_signal_lock:
                    if self._emergency_signal.is_set():
                        session.signal_emergency()

                if not self._complete_recovery_emergency_boundary():
                    self._close_transport()
                    return False
                self._last_known_port = serial.port
                self._last_known_baud = candidate
                if self._startup_emulate_stm32:
                    _LOGGER.info(
                        "Turret simulated connection ready at %d baud",
                        candidate,
                    )
                else:
                    _LOGGER.info(
                        "Turret physical connection found on %s at %d baud",
                        serial.port,
                        candidate,
                    )
                self._publish_state(TurretConnectionState.CONNECTING)

                while not self._stop_token.is_stop_requested():
                    if not self._stabilize_recovery_config():
                        self._close_transport()
                        return False

                    config_status = self._sync_freshest_stm32_config()
                    if config_status is _RecoveryConfigStatus.FAILED:
                        self._close_transport()
                        return False
                    if config_status is _RecoveryConfigStatus.EMERGENCY_HANDLED:
                        if not self._complete_recovery_status_boundary():
                            self._close_transport()
                            return False
                        continue

                    with self._emergency_signal_lock:
                        session = self._session_required()
                        if self._emergency_signal.is_set() or session.emergency_pending:
                            pending_emergency = True
                        else:
                            pending_emergency = False
                            with self._normal_ingress_lock:
                                self._ready = True
                                self._publish_state(TurretConnectionState.READY)
                                self._normal_ingress_open = True
                    if not pending_emergency:
                        _LOGGER.info("Turret READY")
                        emit_event(
                            _LOGGER,
                            "UART_CONNECTION",
                            source_instance=f"uart:connection_epoch:{self._connection_epoch}",
                            connection_epoch=self._connection_epoch,
                            state="ready",
                            port_redacted=self._redacted_serial_port(serial.port),
                            baud=self._transport_required().baudrate,
                            reason=None,
                            retry_index=None,
                        )
                        return True
                    if not self._complete_recovery_emergency_boundary():
                        self._close_transport()
                        return False
            except (SessionError, TransportError) as exc:
                _LOGGER.debug("Turret baud candidate %d failed: %s", candidate, exc)
                self._close_transport()
                continue
            except ControllerError as exc:
                _LOGGER.warning("Turret recovery control boundary failed: %s", exc)
                self._close_transport()
                return False
            finally:
                if transport is not None and transport is not self._transport:
                    try:
                        transport.close()
                    except TransportError:
                        pass
        return False

    def _complete_recovery_emergency_boundary(self) -> bool:
        hal = self._hal_required()
        with hal.defer_pending_config_drain():
            emergency = self._controller_required().emergency_stop()
            if emergency is None or emergency.result is not ResultCode.OK:
                return False
            self._clear_emergency_signal_if_serviced()
            return self._complete_recovery_status_boundary()

    def _complete_recovery_status_boundary(self) -> bool:
        status = self._read_status_snapshot()
        if status is None:
            return False
        if status.motion_active:
            _LOGGER.error(
                "STM32 still reports active motion after recovery Emergency"
            )
            return False
        return True

    def _stabilize_recovery_config(self) -> bool:
        """Apply freshest accepted config before final SET_CONFIG/READY."""
        while not self._stop_token.is_stop_requested():
            update = self._latest_config_update()
            if _reconnect_signature(update.config) != _reconnect_signature(
                self._desired_config
            ):
                self._desired_config = update.config
                self._stage_latest_config(update)
                return False

            self._desired_config = update.config
            self._stage_latest_config(update)
            desired_baud = update.config.serial.baudrate
            transport = self._transport_required()
            if transport.baudrate != desired_baud:
                response = self._session_required().set_baudrate(desired_baud)
                if response.result is not ResultCode.OK:
                    return False
                self._last_known_port = update.config.serial.port
                self._last_known_baud = desired_baud
                _LOGGER.info("Turret baud transitioned to %d", desired_baud)
                self._clear_emergency_signal_if_serviced()

            latest = self._latest_config_update()
            if latest.revision == update.revision:
                return True
        return False

    def _sync_freshest_stm32_config(self) -> _RecoveryConfigStatus:
        while not self._stop_token.is_stop_requested():
            update = self._latest_config_update()
            self._desired_config = update.config
            if _reconnect_signature(update.config) != _reconnect_signature(
                self._session_config_required()
            ):
                self._stage_latest_config(update)
                return _RecoveryConfigStatus.FAILED
            self._stage_latest_config(update)
            transport = self._transport_required()
            desired_baud = update.config.serial.baudrate
            if transport.baudrate != desired_baud:
                response = self._session_required().set_baudrate(desired_baud)
                if response.result is not ResultCode.OK:
                    return _RecoveryConfigStatus.FAILED
                self._last_known_port = update.config.serial.port
                self._last_known_baud = desired_baud
                _LOGGER.info("Turret baud transitioned to %d", desired_baud)
                self._clear_emergency_signal_if_serviced()
            result = self._hal_required().sync_stm32_config()
            if result is not None and result.preempted_by_emergency:
                emergency = result.emergency_response
                if emergency is not None and emergency.result is ResultCode.OK:
                    self._clear_emergency_signal_if_serviced()
                    return _RecoveryConfigStatus.EMERGENCY_HANDLED
                return _RecoveryConfigStatus.FAILED
            if not self._session_result_ok(result):
                return _RecoveryConfigStatus.FAILED
            latest = self._latest_config_update()
            if latest.revision == update.revision:
                return _RecoveryConfigStatus.COMPLETE
        return _RecoveryConfigStatus.FAILED

    def _process_ready_once(self) -> bool:
        if self._emergency_signal.is_set():
            self._service_emergency()
            return True

        tracking_config_snapshot = self._tracking_config_updates.snapshot()
        if (
            tracking_config_snapshot.revision
            > self._last_tracking_config_slot_revision
        ):
            self._last_tracking_config_slot_revision = tracking_config_snapshot.revision
            update = tracking_config_snapshot.value
            if update is not None:
                self._handle_tracking_control_config_update(update)
            return True

        config_snapshot = self._config_updates.snapshot()
        if config_snapshot.revision > self._last_config_revision:
            self._last_config_revision = config_snapshot.revision
            update = config_snapshot.value
            if update is not None:
                self._handle_config_update(update)
            return True

        with self._normal_ingress_lock:
            calibration_intent = (
                self._calibration_mailbox.popleft()
                if self._calibration_mailbox
                else None
            )
        if calibration_intent is not None:
            self._handle_calibration(calibration_intent)
            return True

        with self._normal_ingress_lock:
            control_intent = (
                self._control_mailbox.popleft() if self._control_mailbox else None
            )
        if control_intent is not None:
            self._handle_control(control_intent)
            return True

        with self._normal_ingress_lock:
            normal_ingress_open = self._normal_ingress_open
        if normal_ingress_open and self._expire_operator_input_if_stale():
            return True
        if normal_ingress_open and self._process_motion_inputs():
            return True

        if self._status_poll_due():
            self._poll_status_and_apply_pending_baud()
            return True

        return False

    def _handle_calibration(self, intent: _CalibrationIntent) -> None:
        controller = self._controller_required()
        if intent.kind is _CalibrationKind.BEGIN:
            result = controller.stop_motion()
            if result is not None:
                self._handle_session_result(result)
            with self._normal_ingress_lock:
                self._video_latency_calibration_requested = False
                self._video_latency_calibration_active = True
            self._publish_state(TurretConnectionState.READY)
            return
        if intent.kind is _CalibrationKind.SET_Y_VELOCITY:
            if not self._video_latency_calibration_active:
                return
            result = controller.set_calibration_velocity(
                AxisVelocitySetpoint(
                    velocity_x_deg_s=0.0,
                    velocity_y_deg_s=intent.rate_y_deg_s,
                    timestamp_ns=time.monotonic_ns(),
                )
            )
            self._handle_session_result(result)
            self._publish_state(TurretConnectionState.READY)
            return
        if intent.kind is _CalibrationKind.END:
            result = controller.stop_motion()
            if result is not None:
                self._handle_session_result(result)
            self._release_video_latency_calibration()
            self._publish_state(TurretConnectionState.READY)
            return
        if intent.kind is _CalibrationKind.BEGIN_BACKLASH:
            result = controller.stop_motion()
            if result is not None:
                self._handle_session_result(result)
            with self._normal_ingress_lock:
                self._backlash_calibration_requested = False
                self._backlash_calibration_active = True
            self._publish_state(TurretConnectionState.READY)
            return
        if intent.kind is _CalibrationKind.MOVE_RELATIVE_BACKLASH:
            if not self._backlash_calibration_active:
                return
            command = intent.move_relative
            if command is None:
                raise RuntimeError("backlash calibration move requires command")
            controller.submit_move_relative(command)
            result = controller.flush_pending_motion()
            if result is not None:
                self._handle_session_result(result)
            self._publish_state(TurretConnectionState.READY)
            return
        if intent.kind in (
            _CalibrationKind.END_BACKLASH,
            _CalibrationKind.ABORT_BACKLASH,
        ):
            result = controller.stop_motion()
            if result is not None:
                self._handle_session_result(result)
            self._release_backlash_calibration()
            self._publish_state(TurretConnectionState.READY)
            return
        raise RuntimeError(f"unsupported calibration intent: {intent.kind}")

    def _release_video_latency_calibration(self) -> None:
        with self._normal_ingress_lock:
            self._video_latency_calibration_requested = False
            self._video_latency_calibration_active = False
            self._calibration_mailbox.clear()
            self._normal_ingress_open = self._ready

    def _release_backlash_calibration(self) -> None:
        with self._normal_ingress_lock:
            self._backlash_calibration_requested = False
            self._backlash_calibration_active = False
            self._calibration_mailbox.clear()
            self._normal_ingress_open = self._ready

    def _handle_tracking_control_config_update(
        self,
        update: ConfigUpdate[TrackingControlConfig],
    ) -> None:
        if update.revision <= self._tracking_control_config_revision:
            return
        self._desired_tracking_control_config = update.config
        self._controller_required().apply_tracking_control_config(update.config)
        self._tracking_control_config_revision = update.revision

    def _handle_config_update(self, update: ConfigUpdate[TurretConfig]) -> None:
        old = self._desired_config
        new = update.config
        self._desired_config = new

        if _reconnect_signature(old) != _reconnect_signature(new):
            self._controller_required().apply_config_update(update, defer_stm32=True)
            self._begin_recovery("serial port/timing configuration changed")
            return

        result = self._controller_required().apply_config_update(update)
        if result is not None:
            self._handle_session_result(result)
            if (
                result.preempted_by_emergency
                and result.emergency_response is not None
                and result.emergency_response.result is ResultCode.OK
                and self._hal_required().pending_config_revision is not None
            ):
                pending_result = self._hal_required().flush_pending_config()
                if pending_result is not None:
                    self._handle_session_result(pending_result)
                if not self._session_result_ok(pending_result):
                    raise SessionError(
                        "SET_CONFIG remained unconfirmed after Emergency preemption"
                    )

        if old.serial.baudrate != new.serial.baudrate:
            status = self._read_status_snapshot()
            if status is not None and not self._apply_pending_baud_if_safe(status):
                _LOGGER.info(
                    "Turret baud transition to %d deferred until motion stops",
                    new.serial.baudrate,
                )
        self._publish_state(TurretConnectionState.READY)

    def _handle_control(self, intent: _ControlIntent) -> None:
        controller = self._controller_required()
        if intent.kind is _ControlKind.SET_MODE:
            if intent.mode is None:
                raise RuntimeError("SET_MODE control intent requires mode")
            result = controller.set_control_mode(intent.mode)
            if result is not None:
                self._handle_session_result(result)
        elif intent.kind is _ControlKind.STOP_MOTION:
            result = controller.stop_motion()
            if result is not None:
                self._handle_session_result(result)
        elif intent.kind is _ControlKind.MOTOR_OFF:
            result = controller.motor_off()
            self._handle_session_result(result)
            if (
                self._session_result_ok(result)
                and self._transport_required().baudrate
                != self._desired_config.serial.baudrate
            ):
                self._poll_status_and_apply_pending_baud()
        elif intent.kind is _ControlKind.MOTOR_ON:
            if (
                self._transport_required().baudrate
                != self._desired_config.serial.baudrate
            ):
                self._poll_status_and_apply_pending_baud()
            result = controller.motor_on()
            self._handle_session_result(result)
        self._publish_state(TurretConnectionState.READY)

    def _process_motion_inputs(self) -> bool:
        operator_snapshot = self._operator_motion_inputs.snapshot()
        motion_snapshot = self._motion_inputs.snapshot()
        operator_due = (
            operator_snapshot.revision > self._last_operator_motion_revision
        )
        motion_due = motion_snapshot.revision > self._last_motion_revision
        if not operator_due and not motion_due:
            return False

        controller = self._controller_required()
        motion = motion_snapshot.value

        # A relative click is a discrete command. Apply it first so an active
        # manual velocity from the same scheduling turn can safely override it.
        # Tracking is the opposite: refresh operator state first so the newest
        # trim/full mode participates in the new automatic control decision.
        if motion_due and isinstance(motion, MoveRelativeCommand):
            self._last_motion_revision = motion_snapshot.revision
            self._apply_motion_input(controller, motion_snapshot.revision, motion)
            if operator_due:
                self._last_operator_motion_revision = operator_snapshot.revision
                if operator_snapshot.value is not None:
                    sample = operator_snapshot.value
                    controller.submit_operator_motion(sample)
                    self._operator_input_processed_enabled = sample.enabled
                    self._operator_input_stale_latched = not sample.enabled
        else:
            if operator_due:
                self._last_operator_motion_revision = operator_snapshot.revision
                if operator_snapshot.value is not None:
                    sample = operator_snapshot.value
                    controller.submit_operator_motion(sample)
                    self._operator_input_processed_enabled = sample.enabled
                    self._operator_input_stale_latched = not sample.enabled
            if motion_due:
                self._last_motion_revision = motion_snapshot.revision
                self._apply_motion_input(controller, motion_snapshot.revision, motion)

        result = controller.flush_pending_motion()
        if result is not None:
            self._handle_session_result(result)
        self._publish_state(TurretConnectionState.READY)
        return result is not None

    def _apply_motion_input(
        self,
        controller: TurretController,
        revision: int,
        motion: MotionInput | None,
    ) -> None:
        if motion is None:
            if controller.control_mode is TurretControlMode.TRACKING:
                controller.invalidate_tracking_control(revision)
        elif isinstance(motion, MoveRelativeCommand):
            controller.submit_move_relative(motion)
        elif isinstance(motion, TrackingControlSample):
            x_input, y_input = self._tracking_backlash_inputs()
            controller.update_tracking_backlash_inputs(x=x_input, y=y_input)
            controller.submit_tracking_control(revision, motion)
        else:
            controller.continue_tracking_motion(revision)

    def _tracking_backlash_inputs(
        self,
    ) -> tuple[TrackingBacklashAxisInput | None, TrackingBacklashAxisInput | None]:
        if (
            self._startup_emulate_stm32
            or self._imu_states is None
            or self._backlash_calibration is None
        ):
            return None, None
        profile = self._backlash_calibration.profile
        state = self._imu_states.get()
        if (
            profile is None
            or profile.axes_identity != axes_identity(self._desired_config.axes)
            or state is None
            or not state.running
            or not state.fresh
            or state.stale
            or state.gyro_bias_state is not GyroBiasState.READY
            or not state.orientation_valid
        ):
            return None, None
        return (
            self._tracking_backlash_axis_input(profile.x, state.motion_x),
            self._tracking_backlash_axis_input(profile.y, state.motion_y),
        )

    @staticmethod
    def _tracking_backlash_axis_input(
        delay: AxisBacklashDelay, motion: ImuAxisMotionState
    ) -> TrackingBacklashAxisInput:
        return TrackingBacklashAxisInput(
            positive_to_negative_delay_s=delay.positive_to_negative_s,
            negative_to_positive_delay_s=delay.negative_to_positive_s,
            motion_direction=motion.direction,
            motion_redirected_timestamp_s=motion.redirected_timestamp_s,
        )

    def _expire_operator_input_if_stale(self) -> bool:
        if (
            not self._operator_input_processed_enabled
            or self._operator_input_stale_latched
        ):
            return False
        with self._normal_ingress_lock:
            published_ns = self._last_operator_input_publish_ns
        if published_ns is None:
            return False
        now_ns = time.monotonic_ns()
        if now_ns - published_ns < int(_OPERATOR_INPUT_STALE_SECONDS * 1_000_000_000):
            return False

        self._operator_input_stale_latched = True
        controller = self._controller_required()
        controller.mark_operator_input_stale(now_ns)
        result = controller.flush_pending_motion()
        if result is not None:
            self._handle_session_result(result)
        self._publish_state(TurretConnectionState.READY)
        return result is not None

    def _service_emergency(self) -> None:
        response = self._controller_required().emergency_stop()
        if response is not None and response.result is ResultCode.OK:
            self._clear_emergency_signal_if_serviced()
            if (
                self._transport_required().baudrate
                != self._desired_config.serial.baudrate
            ):
                self._poll_status_and_apply_pending_baud()
        if self.video_latency_calibration_active:
            self._release_video_latency_calibration()
        if self.backlash_calibration_active:
            self._release_backlash_calibration()
        self._publish_state(TurretConnectionState.READY)

    def _handle_session_result(self, result: SessionResult) -> None:
        if (
            result.emergency_response is not None
            and result.emergency_response.result is ResultCode.OK
        ):
            self._clear_emergency_signal_if_serviced()
        response = result.response
        if response is None or response.result is not ResultCode.INVALID_REQUEST_ID:
            return
        # Sequence loss is not a physical disconnect. Resync on the same link.
        emergency = self._controller_required().emergency_stop()
        if emergency is not None and emergency.result is ResultCode.OK:
            self._clear_emergency_signal_if_serviced()
            return
        raise SessionError("Emergency resync failed after INVALID_REQUEST_ID")

    def _clear_emergency_signal_if_serviced(self) -> None:
        with self._emergency_signal_lock:
            session = self._session
            if session is not None and not session.emergency_pending:
                self._emergency_signal.clear()

    def _read_status_snapshot(self) -> TurretStatus | None:
        result = self._hal_required().get_status()
        self._handle_session_result(result)
        response = result.response
        if (
            response is None
            or response.result is not ResultCode.OK
            or not isinstance(response.status, TurretStatus)
        ):
            return None
        return response.status

    def _status_poll_due(self) -> bool:
        idle_seconds = self._session_required().successful_exchange_idle_seconds()
        return (
            idle_seconds is not None
            and idle_seconds >= _STATUS_IDLE_INTERVAL_SECONDS
        )

    def _poll_status_and_apply_pending_baud(self) -> TurretStatus | None:
        status = self._read_status_snapshot()
        if status is None:
            return None
        if not status.motion_active:
            self._apply_pending_baud_if_safe(status)
        self._publish_state(TurretConnectionState.READY)
        return status

    def _apply_pending_baud_if_safe(self, status: TurretStatus) -> bool:
        if not isinstance(status, TurretStatus):
            raise TypeError("status must be TurretStatus")
        transport = self._transport_required()
        desired = self._desired_config.serial.baudrate
        if transport.baudrate == desired:
            return True
        if status.motion_active:
            return False
        response = self._session_required().set_baudrate(desired)
        if response.result is not ResultCode.OK:
            return False
        self._clear_emergency_signal_if_serviced()
        self._last_known_port = self._desired_config.serial.port
        self._last_known_baud = desired
        _LOGGER.info("Turret baud transitioned to %d", desired)
        emit_event(
            _LOGGER,
            "UART_CONNECTION",
            source_instance=f"uart:connection_epoch:{self._connection_epoch}",
            connection_epoch=self._connection_epoch,
            state="baud_transition",
            port_redacted=self._redacted_serial_port(
                self._desired_config.serial.port
            ),
            baud=desired,
            reason=None,
            retry_index=None,
        )
        return True

    def _begin_recovery(self, reason: str) -> None:
        if (
            not self._ready
            and self.current_state.connection_state is TurretConnectionState.CONNECTING
        ):
            return
        _LOGGER.info("Turret entering recovery: %s", reason)
        if self._connection_epoch > 0:
            emit_event(
                _LOGGER,
                "UART_CONNECTION",
                source_instance=f"uart:connection_epoch:{self._connection_epoch}",
                connection_epoch=self._connection_epoch,
                state="lost",
                port_redacted=self._redacted_serial_port(self._desired_config.serial.port),
                baud=(None if self._transport is None else self._transport.baudrate),
                reason=reason,
                retry_index=None,
            )
        self._discard_normal_ingress()
        self._ready = False
        controller = self._controller
        if controller is not None:
            controller.reset_for_transport_recovery()
        self._close_transport()
        self._publish_state(TurretConnectionState.CONNECTING)

    def _discard_normal_ingress(self) -> None:
        with self._normal_ingress_lock:
            self._normal_ingress_open = False
            self._motion_inputs.invalidate()
            self._last_motion_revision = self._motion_inputs.snapshot().revision
            self._operator_motion_inputs.invalidate()
            self._last_operator_motion_revision = (
                self._operator_motion_inputs.snapshot().revision
            )
            self._control_mailbox.clear()
            self._calibration_mailbox.clear()
            self._video_latency_calibration_requested = False
            self._video_latency_calibration_active = False
            self._backlash_calibration_requested = False
            self._backlash_calibration_active = False

    def _bind_stack(self, session: TurretSession) -> None:
        if self._hal is None or self._controller is None:
            self._hal = TurretHal(session, self._startup_config)
            self._controller = TurretController(
                self._hal,
                self._startup_config,
                self._startup_tracking_control_config,
            )
        else:
            self._hal.rebind_session(session)
        self._stage_latest_config(self._latest_config_update())
        self._stage_latest_tracking_control_config(
            self._latest_tracking_control_config_update()
        )

    def _stage_latest_config(self, update: ConfigUpdate[TurretConfig]) -> None:
        controller = self._controller
        if controller is not None:
            controller.apply_config_update(update, defer_stm32=True)

    def _stage_latest_tracking_control_config(
        self,
        update: ConfigUpdate[TrackingControlConfig],
    ) -> None:
        if update.revision <= self._tracking_control_config_revision:
            return
        self._desired_tracking_control_config = update.config
        controller = self._controller
        if controller is not None:
            controller.apply_tracking_control_config(update.config)
        self._tracking_control_config_revision = update.revision

    def _make_session(
        self, transport: PhysicalTransport, config: TurretConfig
    ) -> TurretSession:
        timeout_s, retries, delay_s = _session_settings(config.serial)
        self._connection_epoch += 1
        session = TurretSession(
            transport,
            response_timeout_s=timeout_s,
            max_retries=retries,
            inter_request_delay_s=delay_s,
            initial_request_id=self._next_request_id,
            connection_epoch=self._connection_epoch,
        )
        emit_event(
            _LOGGER,
            "UART_CONNECTION",
            source_instance=f"uart:connection_epoch:{self._connection_epoch}",
            connection_epoch=self._connection_epoch,
            state="open",
            port_redacted=self._redacted_serial_port(config.serial.port),
            baud=transport.baudrate,
            reason=None,
            retry_index=None,
        )
        # Store the serial/session snapshot used by this concrete boundary.
        self._session_config = config
        return session

    @staticmethod
    def _redacted_serial_port(port: str) -> str:
        normalized = str(port).replace("\\", "/")
        return normalized.rsplit("/", 1)[-1] or "serial"

    def _latest_config_update(self) -> ConfigUpdate[TurretConfig]:
        update = self._config_updates.get()
        if update is None:
            raise RuntimeError("Turret config update slot is empty")
        return update

    def _latest_tracking_control_config_update(
        self,
    ) -> ConfigUpdate[TrackingControlConfig]:
        update = self._tracking_config_updates.get()
        if update is None:
            raise RuntimeError("Turret tracking config update slot is empty")
        return update

    def _session_config_required(self) -> TurretConfig:
        config = getattr(self, "_session_config", None)
        if config is None:
            raise RuntimeError("session config is not available")
        return config

    def _publish_state(self, connection_state: TurretConnectionState) -> None:
        controller = self._controller
        hal = self._hal
        mode = (
            TurretControlMode.RELATIVE
            if controller is None
            else controller.control_mode
        )
        motor = MotorState.UNKNOWN if hal is None else hal.motor_state
        applied = None if hal is None else hal.applied_stm32_config
        self._state_updates.publish(
            TurretState(
                connection_state=connection_state,
                motor_state=motor,
                control_mode=mode,
                max_speed_x_deg_s=(
                    None if applied is None else applied.max_speed_x_deg_s
                ),
                max_speed_y_deg_s=(
                    None if applied is None else applied.max_speed_y_deg_s
                ),
                acceleration_x_deg_s2=(
                    None if applied is None else applied.acceleration_x_deg_s2
                ),
                acceleration_y_deg_s2=(
                    None if applied is None else applied.acceleration_y_deg_s2
                ),
            )
        )

    def _close_transport(self) -> None:
        transport = self._transport
        session = self._session
        if session is not None:
            self._next_request_id = session.next_request_id
        self._transport = None
        self._session = None
        if transport is None:
            return
        emit_event(
            _LOGGER,
            "UART_CONNECTION",
            source_instance=f"uart:connection_epoch:{self._connection_epoch}",
            connection_epoch=self._connection_epoch,
            state="close",
            port_redacted=self._redacted_serial_port(
                self._desired_config.serial.port
            ),
            baud=transport.baudrate,
            reason=None,
            retry_index=None,
        )
        try:
            transport.close()
        except TransportError as exc:
            _LOGGER.warning("Failed to close Turret transport cleanly: %s", exc)

    def _default_transport_factory(
        self, port: str, baudrate: int, emulate_stm32: bool
    ) -> PhysicalTransport:
        if emulate_stm32:
            endpoint = self._fake_endpoint
            if endpoint is None:
                raise RuntimeError("fake STM32 endpoint is not initialized")
            return FakeTransport(endpoint, baudrate=baudrate)
        return SerialTransport(port, baudrate)

    def _controller_required(self) -> TurretController:
        if self._controller is None:
            raise RuntimeError("Turret Controller is not initialized")
        return self._controller

    def _hal_required(self) -> TurretHal:
        if self._hal is None:
            raise RuntimeError("Turret HAL is not initialized")
        return self._hal

    def _session_required(self) -> TurretSession:
        if self._session is None:
            raise RuntimeError("Turret session is not initialized")
        return self._session

    def _transport_required(self) -> PhysicalTransport:
        if self._transport is None:
            raise RuntimeError("Turret transport is not initialized")
        return self._transport

    @staticmethod
    def _session_result_ok(result: SessionResult | None) -> bool:
        return bool(
            result is not None
            and result.response is not None
            and result.response.result is ResultCode.OK
        )


__all__ = ["TransportFactory", "TurretWorker", "WorkerShutdownError"]
