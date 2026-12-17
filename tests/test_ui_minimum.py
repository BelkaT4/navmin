from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic_ns

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QPoint, QPointF, QSize, Qt
from PyQt6.QtGui import QPixmap, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDoubleSpinBox, QMessageBox, QScrollArea

import navmin.ui.motion_calibration_window as motion_calibration_window_module
from navmin.backlash_calibration import BacklashCalibrationRuntime
from navmin.backlash_runtime import (
    BacklashCalibrationPhase,
    BacklashCalibrationState,
)
from navmin.calibration import load_stereo_calibration, stereo_camera_models
from navmin.concurrency import (
    CameraSessionBarrierChannel,
    LatestValue,
    TargetControlChannel,
    TargetLifecycleEventChannel,
)
from navmin.config import load_config
from navmin.config.models import (
    AimingConfig,
    AimPointConfig,
    AimPointsConfig,
    AxesConfig,
    AxisMechanicsConfig,
    KeyboardKeyBindingConfig,
    OperatorInputConfig,
    PidControllerConfig,
    ProcessingScope,
    Stm32Config,
    TrackingControlConfig,
    TrackingVisualizationConfig,
    UiConfig,
    Vt11UiConfig,
)
from navmin.contracts import (
    BBox,
    CameraRay,
    CameraRole,
    CameraSessionStarted,
    CameraState,
    CameraStatus,
    ConfigUpdate,
    DistanceResult,
    DistanceSource,
    FramePacket,
    MotorState,
    MoveRelativeCommand,
    OperatorControlMode,
    OperatorMotionSample,
    PlatformMotionAnchor,
    PlatformMotionSnapshot,
    PlatformMotionSource,
    TargetAcquired,
    TargetCandidateProposal,
    TargetCandidateSelectionRequest,
    TargetCandidateSet,
    TargetRef,
    TrackedObject,
    TrackingControlSample,
    TurretConnectionState,
    TurretControlMode,
    TurretState,
    VisionResult,
)
from navmin.core import (
    AxisTrackingEstimate,
    DistanceMeasurementMode,
    Mediator,
    TrackingControlVisualization,
    TrackingEstimateInvalidReason,
    TrackingEstimatorDiagnostics,
)
from navmin.imu import GyroBiasState, ImuRuntimeState, ImuSourceIdentity
from navmin.motion_calibration import (
    MotionCalibrationRuntime,
    MotionCalibrationWizard,
    MotionProfile,
)
from navmin.recording import RecordingRuntime, RecordingSessionInfo, RecordingState
from navmin.ui import (
    CameraUiBinding,
    MainWindow,
    PreparedVisionFrame,
    UiStatePump,
    VideoView,
    is_camera_stale,
    map_widget_to_source,
    prepare_vision_frame,
    rendered_image_rect,
)
from navmin.ui.input_runtime import OperatorInputSnapshot
from navmin.ui.video_view import (
    _zoomed_image_rect,
    map_bbox_to_widget,
    map_source_radius_to_widget,
    map_source_to_widget,
    project_control_prediction,
    reticle_segments,
)
from navmin.vision.focus_feedback import (
    FocusFeedbackMode,
    FocusFeedbackSample,
    FocusFeedbackState,
)
from navmin.vision.processor import (
    DEFAULT_VISION_PROCESSOR_CLASS,
    VT11_VISION_PROCESSOR_CLASS,
    VisionProcessorSelection,
    VisionTrackingDiagnostics,
)
from navmin.vision.stereo_distance_worker import StereoDistanceCandidate
from navmin.vision.stereo_target_join import StereoPairingKind, StereoTargetJoiner


class _FakeRecordingWriter:
    codec = "TEST"
    backend = "memory"

    def __init__(self, path: Path, *, width: int, height: int, nominal_fps: float) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.nominal_fps = nominal_fps
        self.frames: list[np.ndarray] = []
        path.touch()

    def write(self, image: np.ndarray) -> None:
        self.frames.append(image.copy())

    def close(self) -> None:
        return


class _Clock:
    def __init__(self, now_ns: int = 1_000_000_000) -> None:
        self.now_ns = now_ns

    def __call__(self) -> int:
        return self.now_ns


class _WallClock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def __call__(self) -> datetime:
        return self.value


class _CameraModel:
    def pixel_to_ray(self, x_px: float, y_px: float) -> CameraRay:
        return CameraRay((x_px - 50.0) / 50.0, (y_px - 25.0) / 25.0, 1.0)

    def ray_to_pixel(self, ray: CameraRay) -> tuple[float, float]:
        if ray.z <= 0.0:
            raise ValueError("ray is behind camera")
        return (
            50.0 + 50.0 * ray.x / ray.z,
            25.0 + 25.0 * ray.y / ray.z,
        )


class _FakeTurret:
    def __init__(self, state: TurretState) -> None:
        self._state = state
        self.relative_commands: list[MoveRelativeCommand] = []
        self.tracking_controls: list[TrackingControlSample] = []
        self.operator_motions: list[OperatorMotionSample] = []
        self.continue_tracking_requests = 0
        self.invalidations = 0
        self.mode_requests: list[TurretControlMode] = []
        self.stop_requests = 0
        self.motor_on_requests = 0
        self.motor_off_requests = 0
        self.emergency_requests = 0
        self.platform_snapshot = PlatformMotionSnapshot(
            PlatformMotionSource.COMMAND_MODEL, False, ()
        )

    @property
    def current_state(self) -> TurretState:
        return self._state

    def submit_move_relative(self, command: MoveRelativeCommand) -> None:
        self.relative_commands.append(command)

    def submit_tracking_control(self, sample: TrackingControlSample) -> None:
        self.tracking_controls.append(sample)

    def submit_operator_motion(self, sample: OperatorMotionSample) -> None:
        self.operator_motions.append(sample)

    def continue_tracking_motion(self) -> None:
        self.continue_tracking_requests += 1

    def invalidate_tracking_control(self) -> None:
        self.invalidations += 1

    def platform_motion_snapshot(self) -> PlatformMotionSnapshot:
        return self.platform_snapshot

    def set_control_mode(self, mode: TurretControlMode) -> bool:
        self.mode_requests.append(mode)
        return True

    def stop_motion(self) -> bool:
        self.stop_requests += 1
        return True

    def motor_on(self) -> bool:
        self.motor_on_requests += 1
        return True

    def motor_off(self) -> bool:
        self.motor_off_requests += 1
        return True

    def request_emergency(self) -> None:
        self.emergency_requests += 1


class _CountingMediator(Mediator):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.vision_accept_calls = 0
        self.turret_accept_calls = 0
        self.accept_order: list[str] = []

    def accept_camera_session(self, session: CameraSessionStarted) -> bool:
        self.accept_order.append("session")
        return super().accept_camera_session(session)

    def accept_target_lifecycle_event(self, event) -> bool:
        self.accept_order.append("target_event")
        return super().accept_target_lifecycle_event(event)

    def accept_vision_result(self, result: VisionResult) -> bool:
        self.accept_order.append("vision_result")
        self.vision_accept_calls += 1
        return super().accept_vision_result(result)

    def accept_turret_state(self, state: TurretState) -> None:
        self.turret_accept_calls += 1
        super().accept_turret_state(state)


@pytest.fixture(scope="session")
def qt_application() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _cleanup_qt_widgets_after_test(qt_application: QApplication):
    yield
    for widget in list(qt_application.topLevelWidgets()):
        try:
            widget.close()
            widget.deleteLater()
        except RuntimeError:
            # The C++ object may already have been deleted by its parent.
            continue
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qt_application.processEvents()


def _turret_state(
    *,
    mode: TurretControlMode = TurretControlMode.RELATIVE,
    motor: MotorState = MotorState.ON,
    connection: TurretConnectionState = TurretConnectionState.READY,
    speed: float = 40.0,
    acceleration: float = 80.0,
) -> TurretState:
    return TurretState(
        connection, motor, mode, speed, speed, acceleration, acceleration
    )


def _mediator(
    *,
    mode: TurretControlMode = TurretControlMode.RELATIVE,
    motor: MotorState = MotorState.ON,
    counting: bool = False,
    aim_points: AimPointsConfig | None = None,
    stereo_target_joiner: StereoTargetJoiner | None = None,
    stereo_distance_results: LatestValue[StereoDistanceCandidate] | None = None,
    imu_states: LatestValue[ImuRuntimeState] | None = None,
    camera_motion_control_roles: frozenset[CameraRole] | None = None,
    include_right: bool = False,
    default_camera: CameraRole = CameraRole.OVERVIEW,
) -> tuple[Mediator, _FakeTurret]:
    turret = _FakeTurret(_turret_state(mode=mode, motor=motor))
    mediator_type = _CountingMediator if counting else Mediator
    control_cameras = [CameraRole.OVERVIEW, CameraRole.STEREO_LEFT]
    if include_right:
        control_cameras.append(CameraRole.STEREO_RIGHT)
    mediator = mediator_type(
        aiming_config=AimingConfig(
            target_lost_timeout_ms=500,
            aim_points=aim_points
            or AimPointsConfig(
                overview=AimPointConfig(50, 25),
                stereo_left=AimPointConfig(50, 25),
                stereo_right=AimPointConfig(50, 25),
            ),
        ),
        tracking_control_config=load_config(
            Path(__file__).resolve().parents[1]
            / "config"
            / "defaults"
            / "navmin.json"
        ).tracking_control,
        tracking_gap_timeout_ms=200,
        ui_config=UiConfig(default_camera, False, False, True),
        turret=turret,
        target_controls={
            camera: TargetControlChannel(camera) for camera in control_cameras
        },
        stereo_target_joiner=stereo_target_joiner,
        stereo_distance_results=stereo_distance_results,
        tracking_stereo_left_nominal_hfov_deg=6.3,
        tracking_stereo_right_nominal_hfov_deg=(6.5 if include_right else None),
        camera_motion_control_roles=camera_motion_control_roles,
    )
    return mediator, turret


def _session(camera: CameraRole, generation: int) -> CameraSessionStarted:
    return CameraSessionStarted(camera, generation, _CameraModel(), generation)


def _result(
    camera: CameraRole,
    generation: int,
    *,
    frame_id: int = 1,
    timestamp_ns: int = 1_000_000_000,
    objects: tuple[TrackedObject, ...] | None = None,
) -> VisionResult:
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[:, :, 1] = frame_id
    image.flags.writeable = False
    return VisionResult(
        FramePacket(camera, generation, frame_id, None, timestamp_ns, image),
        objects
        if objects is not None
        else (TrackedObject(7, BBox(40, 15, 20, 20), 0.0, 0.0, 3),),
        10,
    )


_DEFAULT_TRACKING_DIAGNOSTIC_BBOX = BBox(10, 8, 20, 12)


def _tracking_diagnostics(
    camera: CameraRole,
    generation: int,
    frame_id: int,
    *,
    predicted_xy: tuple[float, float] = (50.0, 25.0),
    search_radius_px: int = 10,
    full_frame_search: bool = False,
    best_candidate_bbox: BBox | None = _DEFAULT_TRACKING_DIAGNOSTIC_BBOX,
) -> VisionTrackingDiagnostics:
    return VisionTrackingDiagnostics(
        camera=camera,
        generation=generation,
        frame_id=frame_id,
        phase="REACQ" if full_frame_search else "TRACK",
        status="SEARCHING" if full_frame_search else "TRACK",
        predicted_xy=predicted_xy,
        search_radius_px=search_radius_px,
        full_frame_search=full_frame_search,
        search_mode="GLOBAL_EMERGENCY_SCAN" if full_frame_search else "TRACK",
        candidate_count=1 if best_candidate_bbox is not None else 0,
        best_candidate_center=(20.0, 14.0) if best_candidate_bbox is not None else None,
        best_candidate_bbox=best_candidate_bbox,
        confidence=0.8,
        prediction_error_px=2.0,
        diagnostic_reason="test",
    )


def _control_visualization(
    camera: CameraRole,
    generation: int,
    frame_id: int,
    *,
    rate_valid_x: bool = True,
    rate_valid_y: bool = True,
    raw_x_deg: float = 5.0,
    raw_y_deg: float = 2.0,
    applied_x_deg: float | None = None,
    applied_y_deg: float | None = None,
    observed_center_px: tuple[float, float] = (50.0, 25.0),
) -> TrackingControlVisualization:
    target = TargetRef(camera, generation, 7)
    return TrackingControlVisualization(
        target=target,
        camera=camera,
        generation=generation,
        frame_id=frame_id,
        observation_timestamp_ns=1_000_000_000,
        observed_center_px=observed_center_px,
        rate_valid_x=rate_valid_x,
        rate_valid_y=rate_valid_y,
        target_rate_x_deg_s=10.0 if rate_valid_x else None,
        target_rate_y_deg_s=4.0 if rate_valid_y else None,
        raw_prediction_offset_x_deg=raw_x_deg if rate_valid_x else 0.0,
        raw_prediction_offset_y_deg=raw_y_deg if rate_valid_y else 0.0,
        applied_prediction_offset_x_deg=(
            raw_x_deg if applied_x_deg is None else applied_x_deg
        )
        if rate_valid_x
        else 0.0,
        applied_prediction_offset_y_deg=(
            raw_y_deg if applied_y_deg is None else applied_y_deg
        )
        if rate_valid_y
        else 0.0,
    )


def _status(
    camera: CameraRole,
    generation: int,
    *,
    timestamp_ns: int = 1_000_000_000,
    state: CameraState = CameraState.ONLINE,
    message: str | None = None,
) -> CameraStatus:
    return CameraStatus(camera, state, generation, timestamp_ns, message=message)


def _bindings(
    *,
    include_right: bool = False,
) -> dict[CameraRole, CameraUiBinding]:
    cameras = [CameraRole.OVERVIEW, CameraRole.STEREO_LEFT]
    if include_right:
        cameras.append(CameraRole.STEREO_RIGHT)
    return {
        camera: CameraUiBinding(
            camera,
            CameraSessionBarrierChannel(),
            TargetLifecycleEventChannel(),
            LatestValue(),
            LatestValue(),
            LatestValue(),
            LatestValue(),
        )
        for camera in cameras
    }


def _pid_config() -> PidControllerConfig:
    return PidControllerConfig(
        pid_kp_x=0.25,
        pid_ki_x=0.01,
        pid_kd_x=0.04,
        pid_kp_y=0.30,
        pid_ki_y=0.02,
        pid_kd_y=0.05,
        pid_integral_limit_x_deg_s=12.0,
        pid_integral_limit_y_deg_s=13.0,
    )


def _window(
    qt_application: QApplication,
    *,
    mode: TurretControlMode = TurretControlMode.RELATIVE,
    motor: MotorState = MotorState.ON,
    clock: _Clock | None = None,
    wall_clock: _WallClock | None = None,
    show_diagnostic_clock: bool = False,
    frame_preparer=prepare_vision_frame,
    camera_stale_timeout_ms: int = 500,
    aim_points: AimPointsConfig | None = None,
    apply_aiming_tuning: Callable[[AimingConfig], None] | None = None,
    pid_controller_config: PidControllerConfig | None = None,
    apply_pid_tuning: Callable[[PidControllerConfig], None] | None = None,
    stm32_config: Stm32Config | None = None,
    apply_motion_limits_tuning: Callable[[Stm32Config], None] | None = None,
    vision_processor_selections: (
        dict[CameraRole, VisionProcessorSelection] | None
    ) = None,
    apply_vision_processor_selection: (
        Callable[[CameraRole, VisionProcessorSelection], None] | None
    ) = None,
    include_right: bool = False,
    ui_config: UiConfig | None = None,
    persist_ui_config: Callable[[UiConfig], None] | None = None,
    apply_vt11_ui_config: Callable[[Vt11UiConfig], None] | None = None,
    vision_processing_scope: ProcessingScope = ProcessingScope.MAIN_AND_PREVIEW,
    apply_vision_processing_scope: (
        Callable[[ProcessingScope, CameraRole], None] | None
    ) = None,
    focus_feedback_state_provider: Callable[[], FocusFeedbackState] | None = None,
    set_focus_feedback_mode: (
        Callable[[FocusFeedbackMode], FocusFeedbackState] | None
    ) = None,
    apply_tracking_control_tuning: (
        Callable[[TrackingControlConfig], None] | None
    ) = None,
    tracking_visualization_config: TrackingVisualizationConfig | None = None,
    persist_tracking_visualization: (
        Callable[[TrackingVisualizationConfig], None] | None
    ) = None,
    stereo_target_joiner: StereoTargetJoiner | None = None,
    stereo_distance_results: LatestValue[StereoDistanceCandidate] | None = None,
    imu_states: LatestValue[ImuRuntimeState] | None = None,
    imu_controls=None,
    recording_runtime: RecordingRuntime | None = None,
    start_recording: (
        Callable[[CameraRole, int, int], RecordingSessionInfo] | None
    ) = None,
    motion_calibration_runtime: MotionCalibrationRuntime | None = None,
    begin_motion_calibration_profile: Callable[[MotionProfile], None] | None = None,
    restore_motion_calibration_profile: Callable[[], None] | None = None,
    backlash_calibration_runtime: BacklashCalibrationRuntime | None = None,
    backlash_calibration_states: LatestValue[BacklashCalibrationState] | None = None,
    start_backlash_calibration: Callable[[float], bool] | None = None,
    cancel_backlash_calibration: Callable[[str], None] | None = None,
    backlash_max_test_angle_deg: float | None = None,
    camera_motion_control_roles: frozenset[CameraRole] | None = None,
) -> tuple[
    MainWindow,
    Mediator,
    _FakeTurret,
    dict[CameraRole, CameraUiBinding],
    LatestValue[TurretState],
]:
    mediator, turret = _mediator(
        mode=mode,
        motor=motor,
        aim_points=aim_points,
        stereo_target_joiner=stereo_target_joiner,
        stereo_distance_results=stereo_distance_results,
        camera_motion_control_roles=camera_motion_control_roles,
        include_right=include_right,
        default_camera=(
            ui_config.default_camera if ui_config is not None else CameraRole.OVERVIEW
        ),
    )
    bindings = _bindings(include_right=include_right)
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    if vision_processor_selections is None:
        vision_processor_selections = {
            camera: VisionProcessorSelection(DEFAULT_VISION_PROCESSOR_CLASS, "default")
            for camera in bindings
        }
    turret_states: LatestValue[TurretState] = LatestValue()
    window = MainWindow(
        mediator=mediator,
        camera_bindings=bindings,
        turret_states=turret_states,
        camera_stale_timeout_ms=camera_stale_timeout_ms,
        aiming_config=mediator.aiming.config,
        apply_aiming_tuning=(
            apply_aiming_tuning or mediator.aiming.replace_config
        ),
        pid_controller_config=pid_controller_config or _pid_config(),
        apply_pid_tuning=apply_pid_tuning or (lambda _config: None),
        stm32_config=stm32_config or defaults.turret.stm32,
        apply_motion_limits_tuning=(
            apply_motion_limits_tuning or (lambda _config: None)
        ),
        vision_processor_selections=vision_processor_selections,
        apply_vision_processor_selection=(
            apply_vision_processor_selection or (lambda _camera, _selection: None)
        ),
        ui_config=ui_config or replace(
            defaults.ui,
            show_stereo_right_camera=include_right,
        ),
        persist_ui_config=persist_ui_config,
        apply_vt11_ui_config=apply_vt11_ui_config,
        vision_processing_scope=vision_processing_scope,
        apply_vision_processing_scope=apply_vision_processing_scope,
        focus_feedback_state_provider=focus_feedback_state_provider,
        set_focus_feedback_mode=set_focus_feedback_mode,
        tracking_control_config=mediator.tracking_estimator.config,
        apply_tracking_control_tuning=(
            apply_tracking_control_tuning or (lambda _config: None)
        ),
        tracking_stereo_left_hfov_deg=mediator.tracking_stereo_left_hfov_deg,
        apply_tracking_stereo_left_hfov_deg=(
            mediator.set_tracking_stereo_left_hfov_deg
        ),
        tracking_stereo_right_hfov_deg=mediator.tracking_stereo_right_hfov_deg,
        apply_tracking_stereo_right_hfov_deg=(
            mediator.set_tracking_stereo_right_hfov_deg
        ),
        tracking_visualization_config=(
            tracking_visualization_config
            or TrackingVisualizationConfig(False, False, False)
        ),
        persist_tracking_visualization=persist_tracking_visualization,
        recording_runtime=recording_runtime,
        start_recording=start_recording,
        motion_calibration_runtime=motion_calibration_runtime,
        begin_motion_calibration_profile=begin_motion_calibration_profile,
        restore_motion_calibration_profile=restore_motion_calibration_profile,
        backlash_calibration_runtime=backlash_calibration_runtime,
        backlash_calibration_states=backlash_calibration_states,
        start_backlash_calibration=start_backlash_calibration,
        cancel_backlash_calibration=cancel_backlash_calibration,
        backlash_max_test_angle_deg=backlash_max_test_angle_deg,
        imu_states=imu_states,
        imu_controls=imu_controls,
        clock_ns=clock or _Clock(),
        wall_clock=wall_clock
        or _WallClock(datetime(2026, 9, 22, 12, 0, 0, tzinfo=UTC)),
        show_diagnostic_clock=show_diagnostic_clock,
        frame_preparer=frame_preparer,
        start_timer=False,
        start_fullscreen=False,
    )
    window.resize(900, 650)
    window.show()
    qt_application.processEvents()
    return window, mediator, turret, bindings, turret_states


def test_operator_input_scales_modes_and_rate_limits_motion_updates(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    input_config = OperatorInputConfig(
        enabled=True,
        deadzone=defaults.ui.input.deadzone,
        full_max_speed_x_deg_s=40.0,
        full_max_speed_y_deg_s=30.0,
        trim_max_speed_x_deg_s=8.0,
        trim_max_speed_y_deg_s=6.0,
        bindings=defaults.ui.input.bindings,
    )
    window, _mediator_value, turret, _bindings_value, _turret_states_value = _window(
        qt_application,
        ui_config=replace(defaults.ui, input=input_config),
    )

    def submit(
        timestamp_ns: int,
        *,
        horizontal: float = 0.0,
        vertical: float = 0.0,
        toggle: bool = False,
    ) -> None:
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=timestamp_ns,
                enabled=True,
                left=max(0.0, -horizontal),
                right=max(0.0, horizontal),
                up=max(0.0, vertical),
                down=max(0.0, -vertical),
                toggle_control_mode_activated=toggle,
            )
        )

    base_ns = 1_000_000_000
    submit(base_ns)
    assert turret.operator_motions[-1] == OperatorMotionSample(
        True,
        OperatorControlMode.TRIM,
        0.0,
        0.0,
        base_ns,
    )

    submit(base_ns + 10_000_000, horizontal=1.0, vertical=-0.5)
    assert turret.operator_motions[-1] == OperatorMotionSample(
        True,
        OperatorControlMode.TRIM,
        8.0,
        -3.0,
        base_ns + 10_000_000,
    )
    count_after_start = len(turret.operator_motions)

    submit(base_ns + 20_000_000, horizontal=0.5, vertical=-0.25)
    assert len(turret.operator_motions) == count_after_start

    submit(base_ns + 60_000_000, horizontal=0.5, vertical=-0.25)
    assert turret.operator_motions[-1] == OperatorMotionSample(
        True,
        OperatorControlMode.TRIM,
        4.0,
        -1.5,
        base_ns + 60_000_000,
    )

    submit(base_ns + 65_000_000, horizontal=0.5, vertical=-0.25, toggle=True)
    assert window.operator_control_label.text() == "УПРАВЛЕНИЕ: ПОЛНОЕ"
    assert turret.operator_motions[-1] == OperatorMotionSample(
        True,
        OperatorControlMode.FULL,
        20.0,
        -7.5,
        base_ns + 65_000_000,
    )

    submit(base_ns + 70_000_000)
    assert turret.operator_motions[-1] == OperatorMotionSample(
        True,
        OperatorControlMode.FULL,
        0.0,
        0.0,
        base_ns + 70_000_000,
    )

    window.close()


def test_input_settings_capture_persist_reset_and_conflict_status(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    persisted: list[UiConfig] = []
    window, *_ = _window(
        qt_application,
        ui_config=replace(
            defaults.ui,
            input=replace(defaults.ui.input, enabled=False),
        ),
        persist_ui_config=persisted.append,
    )
    operator = window.operator_window
    try:
        navigation = [
            operator.navigation.item(index).text()
            for index in range(operator.navigation.count())
        ]
        assert "Настройки ввода" in navigation
        assert window.operator_control_label.text() == "УПРАВЛЕНИЕ: ДОВОДКА"
        assert window.operator_control_label.isEnabled() is False
        for action in (
            "toggle_recording",
            "toggle_motor",
            "toggle_turret_mode",
            "emergency_stop",
            "prediction_horizon_decrease",
            "prediction_horizon_increase",
            "cycle_camera",
            "aim_point_toggle",
            "aim_point_left",
            "aim_point_right",
            "aim_point_up",
            "aim_point_down",
        ):
            assert (action, 1) in operator.input_binding_buttons
            assert (action, 2) in operator.input_binding_buttons
        assert (
            operator.input_binding_buttons[("aim_point_left", 1)].text()
            == "Клавиша Left"
        )
        assert (
            operator.input_binding_buttons[("aim_point_right", 1)].text()
            == "Клавиша Right"
        )
        assert (
            operator.input_binding_buttons[("aim_point_up", 1)].text()
            == "Клавиша Up"
        )
        assert (
            operator.input_binding_buttons[("aim_point_down", 1)].text()
            == "Клавиша Down"
        )
        assert (
            operator.input_binding_buttons[("aim_point_toggle", 1)].text()
            == "Не назначено"
        )
        assert (
            operator.input_binding_buttons[("prediction_horizon_decrease", 1)].text()
            == "Клавиша Left"
        )
        assert (
            operator.input_binding_buttons[("prediction_horizon_increase", 1)].text()
            == "Клавиша Right"
        )
        for action in (
            "toggle_recording",
            "toggle_motor",
            "toggle_turret_mode",
            "emergency_stop",
            "cycle_camera",
        ):
            assert operator.input_binding_buttons[(action, 1)].text() == "Не назначено"
        assert operator.input_conflict_label.text() == "Конфликты назначений: нет"

        QTest.mouseClick(
            operator.input_binding_buttons[("left", 2)],
            Qt.MouseButton.LeftButton,
        )
        QTest.keyClick(operator, Qt.Key.Key_Z)
        assert persisted[-1].input.bindings.left.binding_2 == (
            KeyboardKeyBindingConfig("Z")
        )
        assert operator.input_binding_buttons[("left", 2)].text() == "Клавиша Z"

        QTest.mouseClick(
            operator.input_binding_buttons[("aim_point_left", 2)],
            Qt.MouseButton.LeftButton,
        )
        QTest.keyClick(operator, Qt.Key.Key_J)
        assert persisted[-1].input.bindings.aim_point_left.binding_1 == (
            KeyboardKeyBindingConfig("Left")
        )
        assert persisted[-1].input.bindings.aim_point_left.binding_2 == (
            KeyboardKeyBindingConfig("J")
        )
        assert (
            operator.input_binding_buttons[("aim_point_left", 2)].text()
            == "Клавиша J"
        )

        QTest.mouseClick(
            operator.input_binding_buttons[("right", 2)],
            Qt.MouseButton.LeftButton,
        )
        QTest.keyClick(operator, Qt.Key.Key_Z)
        assert "Конфликт назначений" in operator.input_conflict_label.text()
        assert "Влево [2]" in operator.input_conflict_label.text()
        assert "Вправо [2]" in operator.input_conflict_label.text()

        QTest.mouseClick(
            operator.input_binding_buttons[("cycle_camera", 1)],
            Qt.MouseButton.LeftButton,
        )
        QTest.keyClick(operator, Qt.Key.Key_Left)
        assert "Конфликт назначений" in operator.input_conflict_label.text()
        assert "Следующая камера [1]" in operator.input_conflict_label.text()
        assert "Пристрелка — влево [1]" in operator.input_conflict_label.text()
        assert "Горизонт прогноза — уменьшить [1]" in operator.input_conflict_label.text()

        QTest.mouseClick(
            operator.input_action_reset_buttons["left"],
            Qt.MouseButton.LeftButton,
        )
        assert persisted[-1].input.bindings.left.binding_1 == (
            KeyboardKeyBindingConfig("A")
        )
        assert persisted[-1].input.bindings.left.binding_2 is None

        QTest.mouseClick(
            operator.input_action_reset_buttons["aim_point_left"],
            Qt.MouseButton.LeftButton,
        )
        assert persisted[-1].input.bindings.aim_point_left.binding_1 == (
            KeyboardKeyBindingConfig("Left")
        )
        assert persisted[-1].input.bindings.aim_point_left.binding_2 is None

        operator.input_enabled_checkbox.setChecked(True)
        assert persisted[-1].input.enabled is True
        assert window.operator_input_runtime.config.enabled is True
        assert window.operator_control_label.isEnabled() is True

        operator.input_deadzone.setValue(0.15)
        operator.input_speed_fields["full_max_speed_x_deg_s"].setValue(60.0)
        operator.input_speed_fields["trim_max_speed_x_deg_s"].setValue(12.0)
        QTest.mouseClick(operator.input_apply_button, Qt.MouseButton.LeftButton)
        assert persisted[-1].input.deadzone == pytest.approx(0.15)
        assert persisted[-1].input.full_max_speed_x_deg_s == pytest.approx(60.0)
        assert persisted[-1].input.trim_max_speed_x_deg_s == pytest.approx(12.0)
    finally:
        window.close()


def test_crosshair_input_action_reuses_main_click_path(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    window, *_ = _window(
        qt_application,
        ui_config=replace(
            defaults.ui,
            input=replace(defaults.ui.input, enabled=True),
        ),
    )
    result = _result(CameraRole.OVERVIEW, 1)
    window.main_view.set_prepared_frame(prepare_vision_frame(result))
    window.main_view.set_aim_point((37.0, 19.0), configured=False)
    calls: list[tuple[VisionResult, float, float]] = []
    window._handle_main_click = lambda item, x, y: calls.append((item, x, y))
    try:
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_000_000_000,
                enabled=True,
                crosshair_action_activated=True,
            )
        )
        assert calls == [(result, 37.0, 19.0)]
    finally:
        window.close()


@pytest.mark.parametrize(
    "termination",
    [
        "emergency",
        "motor_off",
        "mode_change",
        "disconnect",
        "camera_loss",
        "generation_change",
        "calibration_close",
        "main_close",
    ],
)
def test_motion_calibration_lifecycle_always_restores_temporary_profile(
    qt_application: QApplication,
    tmp_path: Path,
    termination: str,
) -> None:
    axis = AxisMechanicsConfig(False, 200, 16, 45.0)
    runtime = MotionCalibrationRuntime(
        path=tmp_path / "motion.json",
        axes=AxesConfig(axis, axis),
        camera_identities={
            CameraRole.OVERVIEW: "sha256:overview",
            CameraRole.STEREO_LEFT: "sha256:stereo",
        },
    )
    begun: list[MotionProfile] = []
    restored: list[bool] = []
    window, mediator, turret, _bindings_value, _turret_states_value = _window(
        qt_application,
        motion_calibration_runtime=runtime,
        begin_motion_calibration_profile=begun.append,
        restore_motion_calibration_profile=lambda: restored.append(True),
    )
    assert mediator.accept_camera_session(_session(CameraRole.OVERVIEW, 1))
    calibration = window.motion_calibration_window
    assert calibration is not None
    calibration.accept_vision_result(_result(CameraRole.OVERVIEW, 1))

    calibration._start()

    assert calibration.calibration_active
    assert len(begun) == 1
    assert turret.relative_commands == []
    calibration.accept_turret_state(
        _turret_state(speed=5.0, acceleration=10.0)
    )
    assert turret.relative_commands == [MoveRelativeCommand(4.0, 0.0)]

    if termination == "emergency":
        window._emergency_stop()
    elif termination == "motor_off":
        window._toggle_motor()
    elif termination == "mode_change":
        window._request_other_mode()
    elif termination == "disconnect":
        calibration.accept_turret_state(
            _turret_state(connection=TurretConnectionState.DISCONNECTED)
        )
    elif termination == "camera_loss":
        calibration.accept_camera_status(
            CameraStatus(
                CameraRole.OVERVIEW,
                CameraState.ERROR,
                1,
                None,
                "lost",
                "lost",
            )
        )
    elif termination == "generation_change":
        calibration.accept_camera_session(_session(CameraRole.OVERVIEW, 2))
    elif termination == "calibration_close":
        calibration.close()
    else:
        window.close()
    qt_application.processEvents()

    assert restored == [True]
    assert not calibration.calibration_active
    assert runtime.document.profiles == {}
    window.close()
    qt_application.processEvents()


def test_motion_calibration_supports_stereo_right_as_independent_camera(
    qt_application: QApplication,
    tmp_path: Path,
) -> None:
    axis = AxisMechanicsConfig(False, 200, 16, 45.0)
    runtime = MotionCalibrationRuntime(
        path=tmp_path / "motion.json",
        axes=AxesConfig(axis, axis),
        camera_identities={
            CameraRole.OVERVIEW: "sha256:overview",
            CameraRole.STEREO_LEFT: "sha256:stereo",
            CameraRole.STEREO_RIGHT: "sha256:stereo",
        },
    )
    begun: list[MotionProfile] = []
    window, mediator, _turret, _bindings_value, _turret_states_value = _window(
        qt_application,
        include_right=True,
        motion_calibration_runtime=runtime,
        begin_motion_calibration_profile=begun.append,
        restore_motion_calibration_profile=lambda: None,
        camera_motion_control_roles=frozenset(
            {CameraRole.OVERVIEW, CameraRole.STEREO_LEFT, CameraRole.STEREO_RIGHT}
        ),
    )
    assert mediator.accept_camera_session(_session(CameraRole.STEREO_RIGHT, 1))
    mediator.select_main_camera(CameraRole.STEREO_RIGHT)
    calibration = window.motion_calibration_window
    assert calibration is not None
    calibration.camera_combo.setCurrentIndex(2)
    calibration.accept_vision_result(_result(CameraRole.STEREO_RIGHT, 1))

    calibration._start()

    assert len(begun) == 1
    assert calibration.calibration_active
    assert calibration.calibration_camera is CameraRole.STEREO_RIGHT
    wizard = calibration._wizard
    assert wizard is not None
    assert wizard.settings.camera is CameraRole.STEREO_RIGHT
    assert wizard.camera_calibration_identity == "sha256:stereo"
    calibration.abort("test complete")
    window.close()
    qt_application.processEvents()


def test_motion_calibration_preflight_blocks_unmeasurable_real_stereo_plan_before_profile(
    qt_application: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    axis = AxisMechanicsConfig(False, 200, 16, 45.0)
    runtime = MotionCalibrationRuntime(
        path=tmp_path / "motion.json",
        axes=AxesConfig(axis, axis),
        camera_identities={
            CameraRole.OVERVIEW: "sha256:overview",
            CameraRole.STEREO_LEFT: "sha256:stereo",
        },
    )
    begun: list[MotionProfile] = []
    window, mediator, turret, _bindings_value, _turret_states_value = _window(
        qt_application,
        motion_calibration_runtime=runtime,
        begin_motion_calibration_profile=begun.append,
        restore_motion_calibration_profile=lambda: None,
    )
    repo_root = Path(__file__).resolve().parents[1]
    stereo = load_stereo_calibration(repo_root / "config/calibration/stereo.json")
    left_model, _right_model = stereo_camera_models(stereo)
    session = CameraSessionStarted(CameraRole.STEREO_LEFT, 1, left_model, 1_000_000_000)
    assert mediator.accept_camera_session(session)
    mediator.swap_main_preview()
    calibration = window.motion_calibration_window
    assert calibration is not None
    calibration.camera_combo.setCurrentIndex(1)
    for axis_name in ("x", "y"):
        for index, value in enumerate((2.0, 4.0, 8.0), start=1):
            calibration.angle_inputs[f"{axis_name}{index}"].setValue(value)
    image = np.zeros((stereo.image_height, stereo.image_width, 3), dtype=np.uint8)
    result = VisionResult(
        FramePacket(
            CameraRole.STEREO_LEFT,
            1,
            1,
            None,
            1_000_000_000,
            image,
        ),
        (),
        0,
    )
    calibration.accept_vision_result(result)
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _owner, _title, message: messages.append(str(message)),
    )

    calibration._start()

    assert begun == []
    assert turret.relative_commands == []
    assert not calibration.calibration_active
    assert messages
    assert "Набор углов нельзя измерить" in messages[-1]
    assert "+8°" in messages[-1]
    assert "X ≈" in messages[-1]
    assert "Y ≈" in messages[-1]
    window.close()
    qt_application.processEvents()


def test_motion_calibration_rejects_camera_without_motion_control_before_profile(
    qt_application: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    axis = AxisMechanicsConfig(False, 200, 16, 45.0)
    runtime = MotionCalibrationRuntime(
        path=tmp_path / "motion.json",
        axes=AxesConfig(axis, axis),
        camera_identities={
            CameraRole.OVERVIEW: "sha256:overview",
            CameraRole.STEREO_LEFT: "sha256:stereo",
        },
    )
    begun: list[MotionProfile] = []
    restored: list[bool] = []
    window, mediator, turret, _bindings_value, _turret_states_value = _window(
        qt_application,
        motion_calibration_runtime=runtime,
        begin_motion_calibration_profile=begun.append,
        restore_motion_calibration_profile=lambda: restored.append(True),
        camera_motion_control_roles=frozenset({CameraRole.STEREO_LEFT}),
    )
    assert mediator.accept_camera_session(_session(CameraRole.OVERVIEW, 1))
    calibration = window.motion_calibration_window
    assert calibration is not None
    calibration.accept_vision_result(_result(CameraRole.OVERVIEW, 1))
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _owner, _title, message: messages.append(str(message)),
    )

    calibration._start()

    assert begun == []
    assert restored == []
    assert turret.relative_commands == []
    assert not calibration.calibration_active
    assert messages
    assert "запрещает использовать её для управления турелью" in messages[-1]
    window.close()
    qt_application.processEvents()


def test_motion_calibration_waits_for_confirmed_profile_before_first_move(
    qt_application: QApplication,
    tmp_path: Path,
) -> None:
    axis = AxisMechanicsConfig(False, 200, 16, 45.0)
    runtime = MotionCalibrationRuntime(
        path=tmp_path / "motion.json",
        axes=AxesConfig(axis, axis),
        camera_identities={
            CameraRole.OVERVIEW: "sha256:overview",
            CameraRole.STEREO_LEFT: "sha256:stereo",
        },
    )
    begun: list[MotionProfile] = []
    restored: list[bool] = []
    clock = _Clock()
    window, mediator, turret, _bindings_value, _turret_states_value = _window(
        qt_application,
        clock=clock,
        motion_calibration_runtime=runtime,
        begin_motion_calibration_profile=begun.append,
        restore_motion_calibration_profile=lambda: restored.append(True),
    )
    assert mediator.accept_camera_session(_session(CameraRole.OVERVIEW, 1))
    calibration = window.motion_calibration_window
    assert calibration is not None
    calibration.accept_vision_result(_result(CameraRole.OVERVIEW, 1))

    calibration._start()

    assert len(begun) == 1
    assert turret.relative_commands == []
    calibration.accept_turret_state(_turret_state(speed=40.0, acceleration=80.0))
    assert turret.relative_commands == []
    calibration.accept_turret_state(_turret_state(speed=5.0, acceleration=10.0))
    assert turret.relative_commands == [MoveRelativeCommand(4.0, 0.0)]
    wizard = calibration._wizard
    assert wizard is not None
    assert wizard.settle_deadline_ns is not None
    clock.now_ns = wizard.settle_deadline_ns
    calibration._tick()
    assert "Допустимая зона:" in calibration.progress_label.text()
    window.refresh_presentation()
    guide = window.main_view.calibration_click_guide
    assert guide is not None
    assert guide.axis == "x"
    assert guide.command_deg == pytest.approx(4.0)

    calibration.handle_click(
        _result(CameraRole.OVERVIEW, 1, frame_id=2, timestamp_ns=clock.now_ns),
        0.0,
        25.0,
    )
    assert turret.relative_commands == [MoveRelativeCommand(4.0, 0.0)]
    assert "Измерение отклонено:" in calibration.progress_label.text()
    assert "Допустимая зона для этого шага:" in calibration.progress_label.text()
    assert restored == []
    calibration.close()
    qt_application.processEvents()


def test_motion_calibration_profile_confirmation_timeout_aborts_without_move(
    qt_application: QApplication,
    tmp_path: Path,
) -> None:
    axis = AxisMechanicsConfig(False, 200, 16, 45.0)
    runtime = MotionCalibrationRuntime(
        path=tmp_path / "motion.json",
        axes=AxesConfig(axis, axis),
        camera_identities={
            CameraRole.OVERVIEW: "sha256:overview",
            CameraRole.STEREO_LEFT: "sha256:stereo",
        },
    )
    restored: list[bool] = []
    clock = _Clock()
    window, mediator, turret, _bindings_value, _turret_states_value = _window(
        qt_application,
        clock=clock,
        motion_calibration_runtime=runtime,
        begin_motion_calibration_profile=lambda _profile: None,
        restore_motion_calibration_profile=lambda: restored.append(True),
    )
    assert mediator.accept_camera_session(_session(CameraRole.OVERVIEW, 1))
    calibration = window.motion_calibration_window
    assert calibration is not None
    calibration.accept_vision_result(_result(CameraRole.OVERVIEW, 1))

    calibration._start()
    assert turret.relative_commands == []
    clock.now_ns += 5_000_000_000
    calibration._tick()

    assert turret.relative_commands == []
    assert restored == [True]
    assert not calibration.calibration_active
    calibration.close()
    qt_application.processEvents()


def _imu_state(
    *,
    running: bool = True,
    fresh: bool = True,
    gyro_bias_state: GyroBiasState = GyroBiasState.READY,
    orientation_valid: bool = True,
    euler: tuple[float, float, float] = (1.0, 2.0, 3.0),
    accel_faces_captured: tuple[int, ...] = (),
    mag_calibration_active: bool = False,
    mag_calibration_sample_count: int = 0,
    mag_calibration_octants: int = 0,
    calibration_message: str | None = None,
) -> ImuRuntimeState:
    return ImuRuntimeState(
        running=running,
        fresh=fresh,
        stale=not fresh,
        source=ImuSourceIdentity("192.0.2.10", 54321),
        sender_timestamp_s=12.5,
        receive_timestamp_s=33.25,
        accel_g=(0.0, 0.0, 1.0),
        gyro_raw_dps=(1.0, 2.0, 3.0),
        gyro_corrected_dps=(0.1, 0.2, 0.3),
        mag_raw=(100.0, 200.0, 300.0),
        mag_corrected=(10.0, 20.0, 30.0),
        gyro_bias_state=gyro_bias_state,
        gyro_bias_dps=(0.9, 1.8, 2.7),
        gyro_bias_sample_count=17,
        accel_calibrated=True,
        mag_calibrated=True,
        orientation_quaternion=(1.0, 0.0, 0.0, 0.0),
        relative_quaternion=(1.0, 0.0, 0.0, 0.0),
        euler_degrees=euler,
        orientation_valid=orientation_valid,
        heading_valid=True,
        mounting_axes=(1, 2, 3),
        relative_zero=(1.0, 0.0, 0.0, 0.0),
        invalid_packets=1,
        duplicate_packets=2,
        out_of_order_packets=3,
        foreign_packets=4,
        last_error=None,
        accel_faces_captured=accel_faces_captured,
        mag_calibration_active=mag_calibration_active,
        mag_calibration_sample_count=mag_calibration_sample_count,
        mag_calibration_octants=mag_calibration_octants,
        calibration_message=calibration_message,
    )

def _publish_camera(
    window: MainWindow,
    bindings: dict[CameraRole, CameraUiBinding],
    result: VisionResult,
    *,
    status: CameraStatus | None = None,
) -> None:
    binding = bindings[result.frame.camera]
    binding.session_barriers.publish(_session(result.frame.camera, result.frame.generation))
    binding.latest_result.publish(result)
    binding.status.publish(status or _status(result.frame.camera, result.frame.generation))
    window.state_pump.pump_once()


def _publish_acquired(
    window: MainWindow,
    mediator: Mediator,
    bindings: dict[CameraRole, CameraUiBinding],
    *,
    track_id: int = 7,
) -> TargetRef:
    request = mediator.pending_selection
    assert request is not None
    target = TargetRef(request.camera, request.generation, track_id)
    bindings[request.camera].target_events.publish(
        TargetAcquired(
            selection_id=request.selection_id,
            target=target,
            request_frame_id=request.frame_id,
            decision_frame_id=request.frame_id,
            decision_frame_timestamp_ns=1_000_000_000,
        )
    )
    window.state_pump.pump_once()
    return target


def test_rendered_rect_and_widget_mapping_cover_letterbox_boundaries() -> None:
    matching = rendered_image_rect(QSize(200, 100), QSize(100, 50))
    assert (
        matching.left(),
        matching.top(),
        matching.width(),
        matching.height(),
    ) == (0.0, 0.0, 200.0, 100.0)
    rect = rendered_image_rect(QSize(200, 200), QSize(100, 50))
    assert (rect.left(), rect.top(), rect.width(), rect.height()) == (0.0, 50.0, 200.0, 100.0)
    assert map_widget_to_source(QPointF(0, 50), rect, QSize(100, 50)) == (0.0, 0.0)
    bottom_right = map_widget_to_source(QPointF(199, 149), rect, QSize(100, 50))
    assert bottom_right == pytest.approx((99.0, 49.0))
    assert map_widget_to_source(QPointF(100, 49), rect, QSize(100, 50)) is None
    assert map_widget_to_source(QPointF(200, 100), rect, QSize(100, 50)) is None


def test_zoomed_rect_keeps_off_center_aim_point_fixed_and_scales_overlays() -> None:
    widget_size = QSize(200, 200)
    source_size = QSize(100, 50)
    aim_point = (74.5, 14.5)
    base_rect = rendered_image_rect(widget_size, source_size)
    zoomed_rect = _zoomed_image_rect(widget_size, source_size, 4.0, aim_point)

    base_aim = map_source_to_widget(aim_point, base_rect, source_size)
    zoomed_aim = map_source_to_widget(aim_point, zoomed_rect, source_size)
    assert base_aim == QPointF(150.0, 80.0)
    assert zoomed_aim == base_aim
    assert (
        zoomed_rect.width(),
        zoomed_rect.height(),
    ) == pytest.approx((800.0, 400.0))

    bbox = BBox(10, 5, 20, 10)
    base_bbox = map_bbox_to_widget(bbox, base_rect, source_size)
    zoomed_bbox = map_bbox_to_widget(bbox, zoomed_rect, source_size)
    assert base_bbox is not None
    assert zoomed_bbox is not None
    assert zoomed_bbox.width() == pytest.approx(base_bbox.width() * 4.0)
    assert zoomed_bbox.height() == pytest.approx(base_bbox.height() * 4.0)


def test_source_to_widget_and_reticle_geometry_keep_center_clear() -> None:
    display_rect = rendered_image_rect(QSize(200, 200), QSize(100, 50))
    center = map_source_to_widget((49.5, 24.5), display_rect, QSize(100, 50))
    assert center == QPointF(100.0, 100.0)

    segments = reticle_segments(center)
    assert len(segments) == 4
    assert [(line.x1(), line.y1(), line.x2(), line.y2()) for line in segments] == [
        (86.0, 100.0, 96.0, 100.0),
        (104.0, 100.0, 114.0, 100.0),
        (100.0, 86.0, 100.0, 96.0),
        (100.0, 104.0, 100.0, 114.0),
    ]


def test_tracking_overlay_geometry_maps_radius_and_bbox_through_letterbox() -> None:
    display_rect = rendered_image_rect(QSize(200, 200), QSize(100, 50))
    radius = map_source_radius_to_widget(10, display_rect, QSize(100, 50))
    assert radius == pytest.approx((20.0, 20.0))

    bbox = map_bbox_to_widget(BBox(10, 5, 20, 10), display_rect, QSize(100, 50))
    assert bbox is not None
    assert (bbox.left(), bbox.top(), bbox.width(), bbox.height()) == pytest.approx(
        (20.0, 60.0, 40.0, 20.0)
    )


def test_video_view_tracking_diagnostics_are_exact_frame_and_main_only(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 3, frame_id=7)
    prepared = prepare_vision_frame(result)
    exact = _tracking_diagnostics(CameraRole.OVERVIEW, 3, 7)
    stale = _tracking_diagnostics(CameraRole.OVERVIEW, 3, 6)

    main = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    main.set_prepared_frame(prepared)
    main.set_tracking_diagnostics(exact)
    assert main.tracking_diagnostics == exact
    main.set_tracking_diagnostics(stale)
    assert main.tracking_diagnostics is None

    preview = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=True,
        stale_timeout_ns=500_000_000,
    )
    preview.set_prepared_frame(prepared)
    preview.set_tracking_diagnostics(exact)
    assert preview.tracking_diagnostics is None


def test_video_view_fps_uses_frame_identity_receive_time_and_resets(
    qt_application: QApplication,
) -> None:
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
        show_fps=True,
    )

    view.set_prepared_frame(
        prepare_vision_frame(
            _result(
                CameraRole.OVERVIEW,
                1,
                frame_id=10,
                timestamp_ns=1_000_000_000,
            )
        )
    )
    assert view.displayed_fps is None

    view.set_prepared_frame(
        prepare_vision_frame(
            _result(
                CameraRole.OVERVIEW,
                1,
                frame_id=20,
                timestamp_ns=1_500_000_000,
            )
        )
    )
    assert view.displayed_fps == pytest.approx(20.0)

    view.set_prepared_frame(
        prepare_vision_frame(
            _result(
                CameraRole.OVERVIEW,
                2,
                frame_id=0,
                timestamp_ns=2_000_000_000,
            )
        )
    )
    assert view.displayed_fps is None

    view.set_camera(CameraRole.STEREO_LEFT)
    assert view.displayed_fps is None


def test_processing_scope_checkbox_follows_large_camera_and_uses_existing_scope(
    qt_application: QApplication,
) -> None:
    applied: list[tuple[ProcessingScope, CameraRole]] = []
    window, mediator, _turret, _bindings_value, _states = _window(
        qt_application,
        vision_processing_scope=ProcessingScope.MAIN_ONLY,
        apply_vision_processing_scope=(
            lambda scope, camera: applied.append((scope, camera))
        ),
    )

    assert window.operator_window.detector_main_camera_only_checkbox.isChecked()

    window.swap_main_preview()
    assert mediator.main_camera is CameraRole.STEREO_LEFT
    assert applied[-1] == (ProcessingScope.MAIN_ONLY, CameraRole.STEREO_LEFT)

    window.operator_window.detector_main_camera_only_checkbox.setChecked(False)
    qt_application.processEvents()
    assert applied[-1] == (
        ProcessingScope.MAIN_AND_PREVIEW,
        CameraRole.STEREO_LEFT,
    )
    window.close()


def test_focus_feedback_buttons_toggle_modes_and_show_current_best_percent(
    qt_application: QApplication,
) -> None:
    holder = {
        "state": FocusFeedbackState(
            mode=FocusFeedbackMode.OFF,
            session_id=0,
            active_camera=None,
            active_generation=None,
            latest_sample=None,
        )
    }
    requested: list[FocusFeedbackMode] = []

    def set_mode(mode: FocusFeedbackMode) -> FocusFeedbackState:
        requested.append(mode)
        if mode is FocusFeedbackMode.OFF:
            state = FocusFeedbackState(
                mode=mode,
                session_id=len(requested),
                active_camera=None,
                active_generation=None,
                latest_sample=None,
            )
        else:
            camera = (
                CameraRole.STEREO_LEFT
                if mode is FocusFeedbackMode.LEFT
                else CameraRole.STEREO_RIGHT
            )
            sample = FocusFeedbackSample(
                session_id=len(requested),
                camera=camera,
                generation=3,
                frame_id=17,
                receive_timestamp_ns=123_000_000,
                raw_score=130.0,
                smoothed_score=120.0,
                best_score=150.0,
                relative_score=0.8,
                frequency_hz=1890.0,
            )
            state = FocusFeedbackState(
                mode=mode,
                session_id=len(requested),
                active_camera=camera,
                active_generation=3,
                latest_sample=sample,
            )
        holder["state"] = state
        return state

    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        include_right=True,
        focus_feedback_state_provider=lambda: holder["state"],
        set_focus_feedback_mode=set_mode,
    )
    operator = window.operator_window

    assert not operator.focus_left_button.isChecked()
    assert not operator.focus_right_button.isChecked()
    assert "ВЫКЛ" in operator.focus_status_label.text()

    operator.focus_left_button.click()
    assert requested[-1] is FocusFeedbackMode.LEFT
    assert operator.focus_left_button.isChecked()
    assert not operator.focus_right_button.isChecked()
    assert "текущий: 120.0" in operator.focus_status_label.text()
    assert "лучший: 150.0" in operator.focus_status_label.text()
    assert "80.0 %" in operator.focus_status_label.text()

    operator.focus_left_button.click()
    assert requested[-1] is FocusFeedbackMode.OFF
    assert not operator.focus_left_button.isChecked()
    assert not operator.focus_right_button.isChecked()

    operator.focus_right_button.click()
    assert requested[-1] is FocusFeedbackMode.RIGHT
    assert not operator.focus_left_button.isChecked()
    assert operator.focus_right_button.isChecked()
    window.close()
    assert requested[-1] is FocusFeedbackMode.OFF


def test_hiding_operator_window_stops_active_focus_feedback(
    qt_application: QApplication,
) -> None:
    state = FocusFeedbackState(
        mode=FocusFeedbackMode.OFF,
        session_id=0,
        active_camera=None,
        active_generation=None,
        latest_sample=None,
    )
    requested: list[FocusFeedbackMode] = []

    def set_mode(mode: FocusFeedbackMode) -> FocusFeedbackState:
        nonlocal state
        requested.append(mode)
        active_camera = (
            CameraRole.STEREO_LEFT
            if mode is FocusFeedbackMode.LEFT
            else CameraRole.STEREO_RIGHT
            if mode is FocusFeedbackMode.RIGHT
            else None
        )
        state = FocusFeedbackState(
            mode=mode,
            session_id=len(requested),
            active_camera=active_camera,
            active_generation=1 if active_camera is not None else None,
            latest_sample=None,
        )
        return state

    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        include_right=True,
        focus_feedback_state_provider=lambda: state,
        set_focus_feedback_mode=set_mode,
    )
    operator = window.operator_window
    operator.show()
    qt_application.processEvents()
    operator.focus_left_button.click()
    assert requested[-1] is FocusFeedbackMode.LEFT

    operator.hide()
    qt_application.processEvents()
    assert requested[-1] is FocusFeedbackMode.OFF
    assert state.mode is FocusFeedbackMode.OFF
    window.close()


def test_focus_right_button_is_disabled_when_right_camera_is_unavailable(
    qt_application: QApplication,
) -> None:
    state = FocusFeedbackState(
        mode=FocusFeedbackMode.OFF,
        session_id=0,
        active_camera=None,
        active_generation=None,
        latest_sample=None,
    )
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        include_right=False,
        focus_feedback_state_provider=lambda: state,
        set_focus_feedback_mode=lambda mode: replace(
            state,
            mode=mode,
            active_camera=(
                CameraRole.STEREO_LEFT if mode is FocusFeedbackMode.LEFT else None
            ),
        ),
    )
    assert window.operator_window.focus_left_button.isEnabled()
    assert not window.operator_window.focus_right_button.isEnabled()
    window.close()


def test_main_window_binds_tracking_diagnostics_only_to_matching_displayed_frame(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, bindings, _states = _window(qt_application)
    first = _result(CameraRole.OVERVIEW, 1, frame_id=1)
    exact = _tracking_diagnostics(CameraRole.OVERVIEW, 1, 1)
    bindings[CameraRole.OVERVIEW].tracking_diagnostics.publish(exact)
    _publish_camera(window, bindings, first)

    assert window.main_view.tracking_diagnostics == exact
    assert window.preview_view.tracking_diagnostics is None

    second = _result(CameraRole.OVERVIEW, 1, frame_id=2)
    bindings[CameraRole.OVERVIEW].latest_result.publish(second)
    bindings[CameraRole.OVERVIEW].status.publish(_status(CameraRole.OVERVIEW, 1))
    window.state_pump.pump_once()

    assert window.main_view.displayed_result == second
    assert window.main_view.tracking_diagnostics is None
    window.close()


class _OverlayPainterSpy:
    def __init__(self) -> None:
        self.pen = None
        self.brush = None
        self.ellipses = []
        self.rects = []
        self.rect_brushes = []
        self.lines = []
        self._states = []

    def save(self) -> None:
        self._states.append((self.pen, self.brush))

    def restore(self) -> None:
        self.pen, self.brush = self._states.pop()

    def setPen(self, pen) -> None:
        self.pen = pen

    def setBrush(self, brush) -> None:
        self.brush = brush

    def drawEllipse(self, center, radius_x, radius_y) -> None:
        self.ellipses.append((center, radius_x, radius_y, self.pen))

    def drawRect(self, rect) -> None:
        self.rects.append((rect, self.pen))
        self.rect_brushes.append(self.brush)

    def drawLine(self, line) -> None:
        self.lines.append((line, self.pen))


def test_tracking_overlays_draw_local_search_and_unaccepted_best_candidate(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 1, frame_id=1, objects=())
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    view.resize(200, 200)
    view.set_prepared_frame(prepare_vision_frame(result))
    view.set_tracking_diagnostics(_tracking_diagnostics(CameraRole.OVERVIEW, 1, 1))
    view.set_tracking_visualization(
        show_search_region=True,
        show_best_candidate=True,
    )
    painter = _OverlayPainterSpy()

    view._draw_tracking_overlays(painter, view.rendered_rect(), result)

    assert len(painter.ellipses) == 1
    center, radius_x, radius_y, search_pen = painter.ellipses[0]
    assert center == QPointF(101.0, 101.0)
    assert (radius_x, radius_y) == pytest.approx((20.0, 20.0))
    assert search_pen.color().getRgb()[:3] == (255, 80, 180)
    assert search_pen.style() == Qt.PenStyle.DashLine

    assert len(painter.rects) == 1
    candidate_rect, candidate_pen = painter.rects[0]
    assert (
        candidate_rect.left(),
        candidate_rect.top(),
        candidate_rect.width(),
        candidate_rect.height(),
    ) == pytest.approx((20.0, 66.0, 40.0, 24.0))
    assert candidate_pen.color().getRgb()[:3] == (255, 145, 40)
    assert candidate_pen.style() == Qt.PenStyle.DashLine


def test_tracking_overlay_uses_global_border_and_hides_accepted_candidate(
    qt_application: QApplication,
) -> None:
    target = TargetRef(CameraRole.OVERVIEW, 1, 7)
    accepted_bbox = BBox(40, 15, 20, 20)
    result = _result(
        CameraRole.OVERVIEW,
        1,
        frame_id=1,
        objects=(TrackedObject(7, accepted_bbox, 0.0, 0.0, 3),),
    )
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    view.resize(200, 200)
    view.set_prepared_frame(prepare_vision_frame(result))
    view.set_selected_target(target)
    view.set_tracking_diagnostics(
        _tracking_diagnostics(
            CameraRole.OVERVIEW,
            1,
            1,
            full_frame_search=True,
            best_candidate_bbox=accepted_bbox,
        )
    )
    view.set_tracking_visualization(
        show_search_region=True,
        show_best_candidate=True,
    )
    painter = _OverlayPainterSpy()

    view._draw_tracking_overlays(painter, view.rendered_rect(), result)

    assert painter.ellipses == []
    assert len(painter.rects) == 1
    border_rect, border_pen = painter.rects[0]
    assert (
        border_rect.left(),
        border_rect.top(),
        border_rect.width(),
        border_rect.height(),
    ) == pytest.approx((1.0, 51.0, 198.0, 98.0))
    assert border_pen.color().getRgb()[:3] == (255, 80, 180)
    assert border_pen.style() == Qt.PenStyle.DashLine


def test_tracking_overlays_are_not_drawn_on_preview(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 1, frame_id=1, objects=())
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=True,
        stale_timeout_ns=500_000_000,
    )
    view.resize(200, 200)
    view.set_prepared_frame(prepare_vision_frame(result))
    view.set_tracking_visualization(
        show_search_region=True,
        show_best_candidate=True,
    )
    painter = _OverlayPainterSpy()

    view._draw_tracking_overlays(painter, view.rendered_rect(), result)

    assert painter.ellipses == []
    assert painter.rects == []


def test_control_prediction_projection_handles_zero_and_partial_axes() -> None:
    model = _CameraModel()
    zero = _control_visualization(
        CameraRole.OVERVIEW,
        1,
        1,
        raw_x_deg=0.0,
        raw_y_deg=0.0,
    )
    assert project_control_prediction(zero, model) is None

    x_only = _control_visualization(
        CameraRole.OVERVIEW,
        1,
        1,
        rate_valid_x=True,
        rate_valid_y=False,
        raw_x_deg=10.0,
        observed_center_px=(60.0, 30.0),
    )
    x_overlay = project_control_prediction(x_only, model)
    assert x_overlay is not None
    assert x_overlay.predicted_px[0] != pytest.approx(60.0)
    assert x_overlay.predicted_px[1] == pytest.approx(30.0)

    y_only = _control_visualization(
        CameraRole.OVERVIEW,
        1,
        1,
        rate_valid_x=False,
        rate_valid_y=True,
        raw_y_deg=10.0,
        observed_center_px=(60.0, 30.0),
    )
    y_overlay = project_control_prediction(y_only, model)
    assert y_overlay is not None
    assert y_overlay.predicted_px[0] == pytest.approx(60.0)
    assert y_overlay.predicted_px[1] != pytest.approx(30.0)

    invalid = _control_visualization(
        CameraRole.OVERVIEW,
        1,
        1,
        rate_valid_x=False,
        rate_valid_y=False,
    )
    assert project_control_prediction(invalid, model) is None


def test_control_prediction_uses_raw_forecast_when_control_is_disabled(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 1, frame_id=1)
    target = TargetRef(CameraRole.OVERVIEW, 1, 7)
    visualization = _control_visualization(
        CameraRole.OVERVIEW,
        1,
        1,
        raw_x_deg=8.0,
        raw_y_deg=0.0,
        applied_x_deg=0.0,
        applied_y_deg=0.0,
    )
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    view.resize(200, 200)
    view.set_prepared_frame(prepare_vision_frame(result))
    view.set_selected_target(target)
    view.set_tracking_control_visualization(visualization, _CameraModel())
    view.set_tracking_visualization(
        show_search_region=False,
        show_best_candidate=False,
        show_control_prediction=True,
    )
    painter = _OverlayPainterSpy()

    view._draw_control_prediction_overlay(painter, view.rendered_rect(), result)

    assert visualization.applied_prediction_offset_x_deg == 0.0
    assert len(painter.lines) == 1
    assert len(painter.ellipses) == 1
    _line, pen = painter.lines[0]
    assert pen.color().getRgb()[:3] == (40, 185, 255)
    endpoint, radius_x, radius_y, endpoint_pen = painter.ellipses[0]
    assert radius_x == pytest.approx(4.0)
    assert radius_y == pytest.approx(4.0)
    assert endpoint_pen.color().getRgb()[:3] == (40, 185, 255)
    assert endpoint != QPointF(101.0, 101.0)
    view.close()


def test_main_window_prediction_overlay_survives_observed_twelve_fps_cadence(
    qt_application: QApplication,
) -> None:
    window, mediator, turret, bindings, _states = _window(
        qt_application,
        mode=TurretControlMode.TRACKING,
        tracking_visualization_config=TrackingVisualizationConfig(False, False, True),
    )
    tracking_config = mediator.tracking_estimator.config
    assert mediator.apply_tracking_control_config_update(
        ConfigUpdate(
            1,
            replace(
                tracking_config,
                prediction=replace(
                    tracking_config.prediction,
                    enabled=True,
                    horizon_ms=200,
                ),
            ),
        )
    )

    turret.platform_snapshot = PlatformMotionSnapshot(
        source=PlatformMotionSource.COMMAND_MODEL,
        valid=True,
        anchors=(
            PlatformMotionAnchor(
                timestamp_ns=900_000_000,
                modeled_rate_x_deg_s=0.0,
                modeled_rate_y_deg_s=0.0,
                commanded_rate_x_deg_s=0.0,
                commanded_rate_y_deg_s=0.0,
                acceleration_x_deg_s2=100.0,
                acceleration_y_deg_s2=100.0,
            ),
        ),
    )

    first = _result(
        CameraRole.OVERVIEW,
        1,
        frame_id=1,
        timestamp_ns=1_000_000_000,
        objects=(TrackedObject(7, BBox(40, 15, 20, 20), 0.0, 0.0, 3),),
    )
    _publish_camera(window, bindings, first)
    assert mediator.request_target_selection(first, 50.0, 25.0)
    target = _publish_acquired(window, mediator, bindings)
    assert target == TargetRef(CameraRole.OVERVIEW, 1, 7)

    binding = bindings[CameraRole.OVERVIEW]
    for frame_id, delta_ms, bbox_x in (
        (2, 85, 42),
        (3, 170, 44),
        (4, 255, 46),
    ):
        binding.latest_result.publish(
            _result(
                CameraRole.OVERVIEW,
                1,
                frame_id=frame_id,
                timestamp_ns=1_000_000_000 + delta_ms * 1_000_000,
                objects=(
                    TrackedObject(7, BBox(bbox_x, 15, 20, 20), 0.0, 0.0, 3),
                ),
            )
        )
        window.state_pump.pump_once()

    visualization = mediator.tracking_control_visualization
    assert visualization is not None
    assert visualization.rate_valid_x
    assert visualization.raw_prediction_offset_x_deg != 0.0
    assert window.main_view.tracking_control_visualization == visualization
    assert window.main_view.control_prediction_overlay is not None
    window.close()


def test_prediction_overlay_does_not_fill_target_bbox(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 1, frame_id=1)
    target = TargetRef(CameraRole.OVERVIEW, 1, 7)
    visualization = _control_visualization(
        CameraRole.OVERVIEW,
        1,
        1,
        raw_x_deg=8.0,
    )
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    view.resize(200, 200)
    view.set_prepared_frame(prepare_vision_frame(result))
    view.set_selected_target(target)
    view.set_tracking_control_visualization(visualization, _CameraModel())
    view.set_tracking_visualization(
        show_search_region=False,
        show_best_candidate=False,
        show_control_prediction=True,
    )
    painter = _OverlayPainterSpy()

    view._draw_control_prediction_overlay(painter, view.rendered_rect(), result)
    view._draw_objects(painter, view.rendered_rect(), result)

    assert painter.rects
    assert all(brush == Qt.BrushStyle.NoBrush for brush in painter.rect_brushes)
    view.close()


def test_control_prediction_display_off_is_independent_of_control_on(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 1, frame_id=1)
    target = TargetRef(CameraRole.OVERVIEW, 1, 7)
    visualization = _control_visualization(
        CameraRole.OVERVIEW,
        1,
        1,
        raw_x_deg=8.0,
        applied_x_deg=5.0,
    )
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    view.resize(200, 200)
    view.set_prepared_frame(prepare_vision_frame(result))
    view.set_selected_target(target)
    view.set_tracking_control_visualization(visualization, _CameraModel())
    view.set_tracking_visualization(
        show_search_region=False,
        show_best_candidate=False,
        show_control_prediction=False,
    )
    painter = _OverlayPainterSpy()

    view._draw_control_prediction_overlay(painter, view.rendered_rect(), result)

    assert visualization.applied_prediction_offset_x_deg == 5.0
    assert painter.lines == []
    assert painter.ellipses == []
    view.close()


def test_control_prediction_is_exact_frame_target_bound_and_preview_hidden(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 2, frame_id=7)
    target = TargetRef(CameraRole.OVERVIEW, 2, 7)
    exact = _control_visualization(CameraRole.OVERVIEW, 2, 7)
    stale = _control_visualization(CameraRole.OVERVIEW, 2, 6)
    model = _CameraModel()

    main = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    main.set_prepared_frame(prepare_vision_frame(result))
    main.set_selected_target(target)
    main.set_tracking_control_visualization(exact, model)
    assert main.tracking_control_visualization == exact
    assert main.control_prediction_overlay is not None

    main.set_tracking_control_visualization(stale, model)
    assert main.tracking_control_visualization is None
    assert main.control_prediction_overlay is None

    main.set_tracking_control_visualization(exact, model)
    main.set_selected_target(None)
    assert main.tracking_control_visualization is None
    assert main.control_prediction_overlay is None

    main.set_selected_target(target)
    main.set_tracking_control_visualization(exact, model)
    next_frame = _result(CameraRole.OVERVIEW, 2, frame_id=8)
    main.set_prepared_frame(prepare_vision_frame(next_frame))
    assert main.tracking_control_visualization is None
    assert main.control_prediction_overlay is None

    preview = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=True,
        stale_timeout_ns=500_000_000,
    )
    preview.set_prepared_frame(prepare_vision_frame(result))
    preview.set_selected_target(target)
    preview.set_tracking_control_visualization(exact, model)
    assert preview.tracking_control_visualization is None
    assert preview.control_prediction_overlay is None
    main.close()
    preview.close()


def test_main_reticle_draw_uses_red_three_pixel_pen_and_preview_draws_none(
    qt_application: QApplication,
) -> None:
    class _PainterSpy:
        def __init__(self) -> None:
            self.pen = None
            self.lines = []
            self.line_pens = []
            self._states = []

        def save(self) -> None:
            self._states.append(self.pen)

        def restore(self) -> None:
            self.pen = self._states.pop()

        def setPen(self, pen) -> None:
            self.pen = pen

        def drawLine(self, line) -> None:
            self.lines.append(line)
            self.line_pens.append(self.pen)

    result = _result(CameraRole.OVERVIEW, 1)
    prepared = prepare_vision_frame(result)
    main = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    main.resize(200, 200)
    main.set_prepared_frame(prepared)
    main.set_aim_point((49.5, 24.5))
    painter = _PainterSpy()
    main._draw_reticle(painter, main.rendered_rect(), result)

    assert len(painter.lines) == 8
    assert all(pen.color().getRgb()[:3] == (0, 0, 0) for pen in painter.line_pens[:4])
    assert all(pen.color().getRgb()[:3] == (255, 0, 0) for pen in painter.line_pens[4:])
    assert all(pen.capStyle() == Qt.PenCapStyle.FlatCap for pen in painter.line_pens)

    main.set_aim_point((49.5, 24.5), configured=False)
    unconfigured_painter = _PainterSpy()
    main._draw_reticle(unconfigured_painter, main.rendered_rect(), result)
    assert len(unconfigured_painter.lines) == 8
    assert all(
        pen.color().getRgb()[:3] == (255, 255, 255)
        for pen in unconfigured_painter.line_pens[4:]
    )

    preview = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=True,
        stale_timeout_ns=500_000_000,
    )
    preview.resize(200, 200)
    preview.set_prepared_frame(prepared)
    preview.set_aim_point((49.5, 24.5))
    preview_painter = _PainterSpy()
    preview._draw_reticle(preview_painter, preview.rendered_rect(), result)
    assert preview_painter.pen is None
    assert preview_painter.lines == []
    main.close()
    preview.close()


def test_main_video_wheel_zoom_is_bounded_and_preview_ignores_wheel(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 1)
    prepared = prepare_vision_frame(result)
    preview_prepared = prepare_vision_frame(_result(CameraRole.STEREO_LEFT, 1))
    main = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    preview = VideoView(
        camera=CameraRole.STEREO_LEFT,
        preview=True,
        stale_timeout_ns=500_000_000,
    )
    main.resize(200, 200)
    preview.resize(200, 200)
    main.set_prepared_frame(prepared)
    preview.set_prepared_frame(preview_prepared)
    main.set_aim_point((74.5, 14.5))

    def send_wheel(view: VideoView, delta: int) -> None:
        event = QWheelEvent(
            QPointF(100.0, 100.0),
            QPointF(100.0, 100.0),
            QPoint(),
            QPoint(0, delta),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate,
            False,
        )
        QApplication.sendEvent(view, event)

    assert main._zoom_factor == 1.0
    send_wheel(main, 120)
    assert main._zoom_factor == 1.5
    assert main.rendered_rect().width() == pytest.approx(300.0)

    for _ in range(20):
        send_wheel(main, 120)
    assert main._zoom_factor == 8.0

    for _ in range(20):
        send_wheel(main, -120)
    assert main._zoom_factor == 1.0

    send_wheel(preview, 120)
    assert preview._zoom_factor == 1.0
    assert preview.rendered_rect() == rendered_image_rect(
        preview.size(), preview_prepared.pixmap.size()
    )

    send_wheel(main, 120)
    assert main._zoom_factor == 1.5
    main.set_camera(CameraRole.STEREO_LEFT)
    assert main._zoom_factor == 1.0
    main.close()
    preview.close()


def test_zoom_keeps_reticle_size_and_bbox_pen_width_in_widget_pixels(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 1)
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    view.resize(200, 200)
    view.set_prepared_frame(prepare_vision_frame(result))
    view.set_aim_point((74.5, 14.5))

    before_reticle = _OverlayPainterSpy()
    before_objects = _OverlayPainterSpy()
    view._draw_reticle(before_reticle, view.rendered_rect(), result)
    view._draw_objects(before_objects, view.rendered_rect(), result)

    for _ in range(2):
        event = QWheelEvent(
            QPointF(100.0, 100.0),
            QPointF(100.0, 100.0),
            QPoint(),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate,
            False,
        )
        QApplication.sendEvent(view, event)
    assert view._zoom_factor == 2.0

    after_reticle = _OverlayPainterSpy()
    after_objects = _OverlayPainterSpy()
    view._draw_reticle(after_reticle, view.rendered_rect(), result)
    view._draw_objects(after_objects, view.rendered_rect(), result)

    before_lines = [
        (line.x1(), line.y1(), line.x2(), line.y2())
        for line, _pen in before_reticle.lines
    ]
    after_lines = [
        (line.x1(), line.y1(), line.x2(), line.y2())
        for line, _pen in after_reticle.lines
    ]
    assert after_lines == before_lines
    assert {pen.width() for _line, pen in before_reticle.lines} == {3, 5}
    assert {pen.width() for _line, pen in after_reticle.lines} == {3, 5}

    before_bbox, before_pen = before_objects.rects[0]
    after_bbox, after_pen = after_objects.rects[0]
    assert after_bbox.width() == pytest.approx(before_bbox.width() * 2.0)
    assert after_bbox.height() == pytest.approx(before_bbox.height() * 2.0)
    assert before_pen.width() == 2
    assert after_pen.width() == 2
    view.close()


def test_zoomed_main_click_maps_to_original_frame_coordinates(
    qt_application: QApplication,
) -> None:
    result = _result(CameraRole.OVERVIEW, 1)
    calls: list[tuple[VisionResult, float, float]] = []
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
        on_main_click=lambda item, x, y: calls.append((item, x, y)),
    )
    view.resize(200, 200)
    view.set_prepared_frame(prepare_vision_frame(result))
    view.set_aim_point((74.5, 14.5))
    view.show()
    qt_application.processEvents()

    for _ in range(2):
        event = QWheelEvent(
            QPointF(100.0, 100.0),
            QPointF(100.0, 100.0),
            QPoint(),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate,
            False,
        )
        QApplication.sendEvent(view, event)

    assert view._zoom_factor == 2.0
    assert (
        view.rendered_rect().left(),
        view.rendered_rect().top(),
        view.rendered_rect().width(),
        view.rendered_rect().height(),
    ) == pytest.approx((-150.0, 20.0, 400.0, 200.0))

    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(100, 100))
    assert len(calls) == 1
    assert calls[0][0] is result
    assert calls[0][1:] == pytest.approx((62.5, 20.0))
    view.close()


def test_main_reticle_uses_aiming_fallback_and_clears_on_generation_boundary(
    qt_application: QApplication,
) -> None:
    fallback = AimPointsConfig(
        overview=AimPointConfig(None, None),
        stereo_left=AimPointConfig(None, None),
        stereo_right=AimPointConfig(None, None),
    )
    window, _mediator_value, _turret, bindings, _states = _window(
        qt_application, aim_points=fallback
    )
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))

    assert window.main_view.aim_point == (49.5, 24.5)
    assert window.preview_view.aim_point is None

    bindings[CameraRole.OVERVIEW].session_barriers.publish(
        _session(CameraRole.OVERVIEW, 2)
    )
    window.state_pump.pump_once()
    assert window.main_view.displayed_result is None
    assert window.main_view.aim_point is None
    window.close()


def test_main_reticle_follows_camera_swap_and_dynamic_aiming_config(
    qt_application: QApplication,
) -> None:
    initial = AimPointsConfig(
        overview=AimPointConfig(20, 10),
        stereo_left=AimPointConfig(80, 40),
        stereo_right=AimPointConfig(50, 25),
    )
    window, mediator, _turret, bindings, _states = _window(
        qt_application, aim_points=initial
    )
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))
    _publish_camera(window, bindings, _result(CameraRole.STEREO_LEFT, 1))
    assert window.main_view.camera is CameraRole.OVERVIEW
    assert window.main_view.aim_point == (20.0, 10.0)
    assert window.preview_view.aim_point is None

    window.swap_main_preview()
    assert window.main_view.camera is CameraRole.STEREO_LEFT
    assert window.main_view.aim_point == (80.0, 40.0)
    assert window.preview_view.aim_point is None

    mediator.aiming.replace_config(
        AimingConfig(
            target_lost_timeout_ms=500,
            aim_points=AimPointsConfig(
                overview=AimPointConfig(25, 15),
                stereo_left=AimPointConfig(70, 30),
                stereo_right=AimPointConfig(50, 25),
            ),
        )
    )
    window.refresh_presentation()
    assert window.main_view.aim_point == (70.0, 30.0)
    window.close()


def test_freshness_boundary_is_deterministic() -> None:
    status = _status(CameraRole.OVERVIEW, 1, timestamp_ns=1_000_000_000)
    assert not is_camera_stale(
        status,
        1_499_999_999,
        threshold_ns=500_000_000,
    )
    assert is_camera_stale(
        status,
        1_500_000_000,
        threshold_ns=500_000_000,
    )


def test_relative_click_uses_displayed_result_not_newer_unpumped_latest(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, turret, bindings, _states = _window(qt_application)
    first = _result(CameraRole.OVERVIEW, 1, frame_id=1)
    _publish_camera(window, bindings, first)
    newer = _result(CameraRole.OVERVIEW, 1, frame_id=2)
    bindings[CameraRole.OVERVIEW].latest_result.publish(newer)

    window._handle_main_click(first, 60.0, 25.0)

    assert window.main_view.displayed_result is first
    assert len(turret.relative_commands) == 1
    assert _mediator_value.selected_target is None
    window.close()


def test_tracking_click_sends_exact_displayed_frame_to_mediator(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, bindings, _states = _window(
        qt_application, mode=TurretControlMode.TRACKING
    )
    objects = (
        TrackedObject(9, BBox(30, 10, 40, 30), 0.0, 0.0, 1),
        TrackedObject(3, BBox(30, 10, 40, 30), 0.0, 0.0, 1),
    )
    displayed = _result(CameraRole.OVERVIEW, 1, objects=objects)
    _publish_camera(window, bindings, displayed)
    bindings[CameraRole.OVERVIEW].latest_result.publish(
        _result(CameraRole.OVERVIEW, 1, frame_id=2, objects=())
    )

    window._handle_main_click(displayed, 50.0, 25.0)
    request = mediator.pending_selection
    assert request is not None
    assert request.camera is CameraRole.OVERVIEW
    assert request.generation == 1
    assert request.frame_id == displayed.frame.frame_id
    assert (request.x_px, request.y_px) == (50.0, 25.0)
    assert request.candidate_selection_enabled is True
    assert request.auto_select_candidate_on_first_click is False
    assert request.candidate_click_tolerance_px == 15
    assert mediator.selected_target is None

    selected = _publish_acquired(window, mediator, bindings, track_id=3)
    assert mediator.selected_target == selected
    window.close()


def test_tracking_second_click_selects_current_candidate_without_new_target_intent(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, bindings, _states = _window(
        qt_application, mode=TurretControlMode.TRACKING
    )
    first = _result(CameraRole.OVERVIEW, 1, frame_id=1, objects=())
    _publish_camera(window, bindings, first)
    window._handle_main_click(first, 50.0, 25.0)
    pending = mediator.pending_selection
    assert pending is not None
    first_command = mediator._target_controls[CameraRole.OVERVIEW].consume_latest(
        generation=1
    )
    assert first_command == pending

    current = _result(CameraRole.OVERVIEW, 1, frame_id=2, objects=())
    proposals = TargetCandidateSet(
        selection_id=pending.selection_id,
        camera=CameraRole.OVERVIEW,
        generation=1,
        frame_id=2,
        candidates=(
            TargetCandidateProposal(7, BBox(45, 20, 12, 12), 0.9, 1),
        ),
    )
    bindings[CameraRole.OVERVIEW].acquisition_candidates.publish(proposals)
    bindings[CameraRole.OVERVIEW].latest_result.publish(current)
    window.state_pump.pump_once()

    window._handle_main_click(current, 50.0, 25.0)

    command = mediator._target_controls[CameraRole.OVERVIEW].consume_latest(
        generation=1
    )
    assert isinstance(command, TargetCandidateSelectionRequest)
    assert command.selection_id == pending.selection_id
    assert command.candidate_id == 7
    assert command.frame_id == 2
    assert mediator.pending_selection == pending
    window.close()


def test_tracking_click_far_from_candidates_starts_new_selection(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, bindings, _states = _window(
        qt_application, mode=TurretControlMode.TRACKING
    )
    first = _result(CameraRole.OVERVIEW, 1, frame_id=1, objects=())
    _publish_camera(window, bindings, first)
    window._handle_main_click(first, 50.0, 25.0)
    previous = mediator.pending_selection
    assert previous is not None
    mediator._target_controls[CameraRole.OVERVIEW].consume_latest(generation=1)

    current = _result(CameraRole.OVERVIEW, 1, frame_id=2, objects=())
    proposals = TargetCandidateSet(
        selection_id=previous.selection_id,
        camera=CameraRole.OVERVIEW,
        generation=1,
        frame_id=2,
        candidates=(
            TargetCandidateProposal(7, BBox(45, 20, 12, 12), 0.9, 1),
        ),
    )
    bindings[CameraRole.OVERVIEW].acquisition_candidates.publish(proposals)
    bindings[CameraRole.OVERVIEW].latest_result.publish(current)
    window.state_pump.pump_once()

    window._handle_main_click(current, 5.0, 5.0)

    replacement = mediator.pending_selection
    assert replacement is not None
    assert replacement.selection_id == previous.selection_id + 1
    assert replacement.frame_id == 2
    window.close()


def test_tracking_empty_point_is_forwarded_without_ui_hit_test(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, bindings, _states = _window(
        qt_application, mode=TurretControlMode.TRACKING
    )
    displayed = _result(CameraRole.OVERVIEW, 1, objects=())
    _publish_camera(window, bindings, displayed)

    window._handle_main_click(displayed, 5.0, 5.0)

    request = mediator.pending_selection
    assert request is not None
    assert request.frame_id == displayed.frame.frame_id
    assert (request.x_px, request.y_px) == (5.0, 5.0)
    window.close()


def test_right_click_and_letterbox_do_nothing(qt_application: QApplication) -> None:
    window, _mediator_value, turret, bindings, _states = _window(qt_application)
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))
    window.main_view.resize(200, 200)

    QTest.mouseClick(window.main_view, Qt.MouseButton.RightButton, pos=QPoint(100, 100))
    QTest.mouseClick(window.main_view, Qt.MouseButton.LeftButton, pos=QPoint(100, 20))

    assert turret.relative_commands == []
    window.close()


def test_preview_click_and_action_swap_exactly_once_without_aiming(
    qt_application: QApplication,
) -> None:
    window, mediator, turret, bindings, _states = _window(qt_application)
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))
    _publish_camera(window, bindings, _result(CameraRole.STEREO_LEFT, 1))

    QTest.mouseClick(window.preview_view, Qt.MouseButton.LeftButton, pos=QPoint(50, 50))
    assert mediator.main_camera is CameraRole.STEREO_LEFT
    assert window.main_view.displayed_result is mediator.latest_vision_result(
        CameraRole.STEREO_LEFT
    )
    assert turret.relative_commands == []

    button = window.preview_view.swap_button
    assert button is not None
    assert button.width() < 42
    assert button.height() < 34

    QApplication.sendEvent(window.preview_view, QEvent(QEvent.Type.Leave))
    qt_application.processEvents()
    inactive_style = button.styleSheet()

    QApplication.sendEvent(window.preview_view, QEvent(QEvent.Type.Enter))
    qt_application.processEvents()
    active_style = button.styleSheet()
    assert active_style != inactive_style

    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert mediator.main_camera is CameraRole.OVERVIEW
    assert turret.relative_commands == []

    QApplication.sendEvent(window.preview_view, QEvent(QEvent.Type.Leave))
    qt_application.processEvents()
    assert button.styleSheet() == inactive_style
    window.close()


def test_operational_bar_is_compact_and_emergency_remains_largest(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application
    )

    assert window.operational_bar.height() < 84
    ordinary_controls = (
        window.mode_button,
        window.motor_button,
        window.connection_label,
        window.now_label,
        window.distance_mode_combo,
        window.distance_slider,
        window.distance_value_label,
    )
    assert all(control.height() <= 42 for control in ordinary_controls)
    assert window.emergency_button.height() > max(
        control.height() for control in ordinary_controls
    )
    assert window.emergency_button.width() > max(
        control.width() for control in ordinary_controls
    )
    window.close()


def test_distance_controls_follow_main_camera_and_preserve_runtime_mode(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, _bindings, _states = _window(qt_application)

    assert [
        window.distance_mode_combo.itemText(index)
        for index in range(window.distance_mode_combo.count())
    ] == [
        "Константа",
        "Стерео — точная пара",
        "Стерео — по времени",
        "Два детектора",
    ]
    assert mediator.distance_mode is DistanceMeasurementMode.CONSTANT
    assert not window.distance_mode_combo.isEnabled()
    assert window.distance_slider.isHidden()
    assert not window.distance_slider.isEnabled()
    assert window.distance_value_label.text() == "—"

    window.swap_main_preview()
    assert mediator.main_camera is CameraRole.STEREO_LEFT
    assert window.distance_mode_combo.isEnabled()
    assert window.distance_slider.isVisible()
    assert window.distance_slider.isEnabled()
    assert window.distance_slider.minimum() == 10
    assert window.distance_slider.maximum() == 500
    assert window.distance_slider.singleStep() == 10
    assert window.distance_slider.pageStep() == 10
    assert window.distance_slider.value() == 100
    assert window.distance_value_label.text() == "100 м"

    window.distance_slider.setValue(247)
    assert mediator.manual_distance_m == 250
    assert window.distance_slider.value() == 250
    assert window.distance_value_label.text() == "250 м"

    window.distance_mode_combo.setCurrentIndex(1)
    assert mediator.distance_mode is DistanceMeasurementMode.STEREO_EXACT
    assert window.distance_slider.isHidden()
    assert not window.distance_slider.isEnabled()
    assert window.distance_value_label.text() == "—"

    window.distance_mode_combo.setCurrentIndex(2)
    assert mediator.distance_mode is DistanceMeasurementMode.STEREO_TIMESTAMP
    assert window.distance_value_label.text() == "—"

    window.swap_main_preview()
    assert mediator.main_camera is CameraRole.OVERVIEW
    assert not window.distance_mode_combo.isEnabled()
    assert window.distance_value_label.text() == "—"

    window.swap_main_preview()
    assert mediator.main_camera is CameraRole.STEREO_LEFT
    assert mediator.distance_mode is DistanceMeasurementMode.STEREO_TIMESTAMP
    assert window.distance_mode_combo.currentIndex() == 2
    assert window.distance_slider.isHidden()
    assert window.distance_value_label.text() == "—"
    window.close()


def test_dual_detector_mode_runs_legacy_on_both_and_restores_selection(
    qt_application: QApplication,
) -> None:
    selections = {
        CameraRole.STEREO_LEFT: VisionProcessorSelection("Vt11VisionProcessor", "day"),
        CameraRole.STEREO_RIGHT: VisionProcessorSelection("Vt11VisionProcessor", "day"),
    }
    applied: list[tuple[CameraRole, VisionProcessorSelection]] = []
    scopes: list[ProcessingScope] = []
    window, mediator, _turret, _bindings, _states = _window(
        qt_application,
        include_right=True,
        vision_processor_selections=selections,
        apply_vision_processor_selection=lambda camera, selection: applied.append((camera, selection)),
        vision_processing_scope=ProcessingScope.MAIN_ONLY,
        apply_vision_processing_scope=lambda scope, _main: scopes.append(scope),
    )
    window.swap_main_preview()
    window.distance_mode_combo.setCurrentIndex(3)
    assert mediator.distance_mode is DistanceMeasurementMode.STEREO_DUAL_DETECTOR
    assert [camera for camera, _selection in applied] == [
        CameraRole.STEREO_LEFT, CameraRole.STEREO_RIGHT,
    ]
    assert all(selection.class_name == "Legacy14VisionProcessor" for _camera, selection in applied)
    assert scopes[-1] is ProcessingScope.MAIN_AND_PREVIEW
    window.distance_mode_combo.setCurrentIndex(0)
    assert applied[-2:] == list(selections.items())
    assert scopes[-1] is ProcessingScope.MAIN_ONLY
    window.close()


def test_stereo_settings_page_selects_and_tracks_distance_mode(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, _bindings, _states = _window(
        qt_application, include_right=True
    )
    operator = window.operator_window
    stereo_row = next(
        index for index in range(operator.navigation.count())
        if operator.navigation.item(index).text() == "Стерео"
    )
    operator.navigation.setCurrentRow(stereo_row)
    assert operator.pages.currentIndex() == stereo_row
    combo = operator.stereo_distance_mode_combo
    combo.setCurrentIndex(combo.findData(DistanceMeasurementMode.STEREO_DUAL_DETECTOR))
    assert mediator.distance_mode is DistanceMeasurementMode.STEREO_DUAL_DETECTOR
    assert window.distance_mode_combo.currentIndex() == 3
    window.distance_mode_combo.setCurrentIndex(0)
    assert combo.currentData() is DistanceMeasurementMode.CONSTANT
    window.close()


def test_timestamp_distance_is_shown_without_approximation_marker(
    qt_application: QApplication,
) -> None:
    joiner = StereoTargetJoiner()
    results: LatestValue[StereoDistanceCandidate] = LatestValue()
    window, mediator, _turret, bindings, _states = _window(
        qt_application,
        mode=TurretControlMode.TRACKING,
        stereo_target_joiner=joiner,
        stereo_distance_results=results,
    )
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))
    stereo_result = _result(
        CameraRole.STEREO_LEFT,
        1,
        timestamp_ns=monotonic_ns(),
    )
    _publish_camera(window, bindings, stereo_result)

    window.swap_main_preview()
    window._handle_main_click(stereo_result, 50.0, 25.0)
    selected = _publish_acquired(window, mediator, bindings)
    window.distance_mode_combo.setCurrentIndex(2)
    assert mediator.distance_mode is DistanceMeasurementMode.STEREO_TIMESTAMP
    assert window.distance_value_label.text() == "—"

    results.publish(
        StereoDistanceCandidate(
            target=selected,
            intent_revision=joiner.state.intent_revision,
            distance_m=12.44,
            source_frame_id=stereo_result.frame.frame_id,
            capture_id=None,
            measured_timestamp_ns=stereo_result.frame.receive_timestamp_ns,
            pairing_kind=StereoPairingKind.TIMESTAMP,
        )
    )
    window.refresh_presentation()

    assert window.distance_value_label.text() == "12.4 м"
    assert "~" not in window.distance_value_label.text()
    assert window.main_view.distance_annotation_text == "12.4 м"
    assert window.preview_view.distance_annotation_text is None
    window.close()

def test_distance_slider_standard_wheel_step_is_ten_metres(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, _bindings, _states = _window(qt_application)
    window.swap_main_preview()
    assert window.distance_slider.value() == 100

    up = QWheelEvent(
        QPointF(20.0, 16.0),
        QPointF(20.0, 16.0),
        QPoint(),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    QApplication.sendEvent(window.distance_slider, up)
    assert mediator.manual_distance_m == 110
    assert window.distance_slider.value() == 110

    down = QWheelEvent(
        QPointF(20.0, 16.0),
        QPointF(20.0, 16.0),
        QPoint(),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    QApplication.sendEvent(window.distance_slider, down)
    assert mediator.manual_distance_m == 100
    assert window.distance_slider.value() == 100
    window.close()


def test_target_distance_annotation_is_main_stereo_target_bound(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, bindings, _states = _window(
        qt_application, mode=TurretControlMode.TRACKING
    )
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))
    stereo_result = _result(CameraRole.STEREO_LEFT, 1)
    _publish_camera(window, bindings, stereo_result)

    window.swap_main_preview()
    window._handle_main_click(stereo_result, 50.0, 25.0)
    selected = _publish_acquired(window, mediator, bindings)

    distance = mediator.current_distance
    assert distance is not None
    assert distance.target == selected
    assert distance.source is DistanceSource.MANUAL
    assert window.main_view.target_distance == distance
    assert window.main_view.distance_annotation_text == "100 м"
    assert window.preview_view.target_distance is None
    assert window.preview_view.distance_annotation_text is None

    window.main_view.set_target_distance(
        DistanceResult(
            target=selected,
            distance_m=12.44,
            source=DistanceSource.STEREO,
            source_frame_id=stereo_result.frame.frame_id,
            capture_id=7,
            measured_timestamp_ns=stereo_result.frame.receive_timestamp_ns,
        )
    )
    assert window.main_view.distance_annotation_text == "12.4 м"

    window.swap_main_preview()
    assert mediator.main_camera is CameraRole.OVERVIEW
    assert window.main_view.target_distance is None
    assert window.main_view.distance_annotation_text is None
    assert window.preview_view.target_distance is None
    window.close()


def test_now_clock_is_diagnostic_only_and_updates_in_operational_bar(
    qt_application: QApplication,
) -> None:
    normal, *_normal_dependencies = _window(qt_application)
    assert normal.now_label.isHidden()
    normal.close()

    wall_clock = _WallClock(
        datetime(2026, 9, 22, 14, 58, 21, 515_000, tzinfo=UTC)
    )
    diagnostic, *_diagnostic_dependencies = _window(
        qt_application,
        wall_clock=wall_clock,
        show_diagnostic_clock=True,
    )
    assert diagnostic.now_label.isVisible()
    assert diagnostic.now_label.text() == "NOW 14:58:21.515"
    assert diagnostic.now_label.parent() is diagnostic.operational_bar
    assert diagnostic.emergency_button.isVisible()

    wall_clock.value = datetime(
        2026,
        9,
        22,
        14,
        58,
        22,
        7_000,
        tzinfo=UTC,
    )
    diagnostic.refresh_presentation()
    assert diagnostic.now_label.text() == "NOW 14:58:22.007"
    diagnostic.close()


def test_mode_motor_connection_and_emergency_use_authoritative_state(
    qt_application: QApplication,
) -> None:
    window, mediator, turret, _bindings_value, states = _window(qt_application)
    assert "RELATIVE" in window.mode_button.text()
    assert "READY" in window.connection_label.text()

    QTest.mouseClick(window.mode_button, Qt.MouseButton.LeftButton)
    assert mediator.turret_state.control_mode is TurretControlMode.RELATIVE
    assert "RELATIVE" in window.mode_button.text()
    assert "TRACKING" in window.mode_button.text()
    assert not window.mode_button.isEnabled()
    QTest.mouseClick(window.emergency_button, Qt.MouseButton.LeftButton)
    assert turret.emergency_requests == 1

    states.publish(_turret_state(mode=TurretControlMode.TRACKING))
    window.state_pump.pump_once()
    assert window.mode_button.text() == "РЕЖИМ: TRACKING"
    assert window.mode_button.isEnabled()

    QTest.mouseClick(window.motor_button, Qt.MouseButton.LeftButton)
    assert turret.motor_off_requests == 1
    states.publish(
        _turret_state(
            mode=TurretControlMode.TRACKING,
            connection=TurretConnectionState.CONNECTING,
        )
    )
    window.state_pump.pump_once()
    assert "CONNECTING" in window.connection_label.text()
    window.close()


def test_motor_unknown_is_disabled_and_sends_nothing(qt_application: QApplication) -> None:
    window, _mediator_value, turret, _bindings_value, _states = _window(
        qt_application, motor=MotorState.UNKNOWN
    )
    assert not window.motor_button.isEnabled()
    window.motor_button.click()
    assert turret.motor_on_requests == 0
    assert turret.motor_off_requests == 0
    window.close()


def test_motor_off_click_requests_motor_on(qt_application: QApplication) -> None:
    window, _mediator_value, turret, _bindings_value, _states = _window(
        qt_application, motor=MotorState.OFF
    )
    QTest.mouseClick(window.motor_button, Qt.MouseButton.LeftButton)
    assert turret.motor_on_requests == 1
    assert turret.motor_off_requests == 0
    window.close()


def test_pump_drains_all_barriers_before_freshest_payloads_and_coalesces() -> None:
    mediator, _turret = _mediator(counting=True)
    assert isinstance(mediator, _CountingMediator)
    bindings = _bindings()
    states: LatestValue[TurretState] = LatestValue()
    accepted_sessions: list[tuple[CameraRole, int]] = []
    accepted_results: list[int] = []
    pump = UiStatePump(
        mediator=mediator,
        camera_bindings=bindings,
        turret_states=states,
        on_camera_session=lambda item: accepted_sessions.append((item.camera, item.generation)),
        on_vision_result=lambda item: accepted_results.append(item.frame.frame_id),
        on_camera_status=lambda _item: None,
        on_turret_state=lambda _item: None,
        on_presentation_tick=lambda: None,
    )
    overview = bindings[CameraRole.OVERVIEW]
    left = bindings[CameraRole.STEREO_LEFT]
    overview.session_barriers.publish(_session(CameraRole.OVERVIEW, 1))
    overview.session_barriers.publish(_session(CameraRole.OVERVIEW, 2))
    left.session_barriers.publish(_session(CameraRole.STEREO_LEFT, 4))
    overview.latest_result.publish(_result(CameraRole.OVERVIEW, 2, frame_id=1))
    overview.latest_result.publish(_result(CameraRole.OVERVIEW, 2, frame_id=2))
    left.latest_result.publish(_result(CameraRole.STEREO_LEFT, 4, frame_id=3))

    pump.pump_once()
    pump.pump_once()

    assert accepted_sessions == [
        (CameraRole.OVERVIEW, 1),
        (CameraRole.OVERVIEW, 2),
        (CameraRole.STEREO_LEFT, 4),
    ]
    assert accepted_results == [2, 3]
    assert mediator.vision_accept_calls == 2


def test_pump_orders_generation_barrier_then_lifecycle_then_latest_result() -> None:
    mediator, _turret = _mediator(
        mode=TurretControlMode.TRACKING,
        counting=True,
    )
    assert isinstance(mediator, _CountingMediator)
    bindings = _bindings()
    first = _result(CameraRole.OVERVIEW, 1)
    assert mediator.accept_camera_session(_session(CameraRole.OVERVIEW, 1))
    assert mediator.accept_vision_result(first)
    assert mediator.request_target_selection(first, 50.0, 25.0)
    pending = mediator.pending_selection
    assert pending is not None
    mediator.accept_order.clear()

    overview = bindings[CameraRole.OVERVIEW]
    overview.session_barriers.publish(_session(CameraRole.OVERVIEW, 2))
    overview.target_events.publish(
        TargetAcquired(
            selection_id=pending.selection_id,
            target=TargetRef(CameraRole.OVERVIEW, 1, 7),
            request_frame_id=pending.frame_id,
            decision_frame_id=pending.frame_id,
            decision_frame_timestamp_ns=1_000_000_000,
        )
    )
    overview.latest_result.publish(
        _result(CameraRole.OVERVIEW, 2, frame_id=1)
    )
    pump = UiStatePump(
        mediator=mediator,
        camera_bindings=bindings,
        turret_states=LatestValue(),
        on_camera_session=lambda _item: None,
        on_vision_result=lambda _item: None,
        on_camera_status=lambda _item: None,
        on_turret_state=lambda _item: None,
        on_presentation_tick=lambda: None,
    )

    pump.pump_once()

    assert mediator.accept_order == ["session", "target_event", "vision_result"]
    assert mediator.pending_selection is None
    assert mediator.selected_target is None
    assert mediator.latest_vision_result(CameraRole.OVERVIEW).frame.generation == 2


def test_rejected_new_generation_revision_is_retried_after_barrier() -> None:
    mediator, _turret = _mediator(counting=True)
    assert isinstance(mediator, _CountingMediator)
    bindings = _bindings()
    overview = bindings[CameraRole.OVERVIEW]
    overview.latest_result.publish(_result(CameraRole.OVERVIEW, 1))
    accepted: list[VisionResult] = []
    pump = UiStatePump(
        mediator=mediator,
        camera_bindings=bindings,
        turret_states=LatestValue(),
        on_camera_session=lambda _item: None,
        on_vision_result=accepted.append,
        on_camera_status=lambda _item: None,
        on_turret_state=lambda _item: None,
        on_presentation_tick=lambda: None,
    )

    pump.pump_once()
    assert accepted == []
    overview.session_barriers.publish(_session(CameraRole.OVERVIEW, 1))
    pump.pump_once()

    assert len(accepted) == 1
    assert mediator.vision_accept_calls == 2


def test_same_turret_revision_is_forwarded_once() -> None:
    mediator, _turret = _mediator(counting=True)
    assert isinstance(mediator, _CountingMediator)
    states: LatestValue[TurretState] = LatestValue()
    states.publish(_turret_state(connection=TurretConnectionState.CONNECTING))
    pump = UiStatePump(
        mediator=mediator,
        camera_bindings=_bindings(),
        turret_states=states,
        on_camera_session=lambda _item: None,
        on_vision_result=lambda _item: None,
        on_camera_status=lambda _item: None,
        on_turret_state=lambda _item: None,
        on_presentation_tick=lambda: None,
    )
    pump.pump_once()
    pump.pump_once()
    assert mediator.turret_accept_calls == 1


def test_new_generation_clears_display_and_old_result_cannot_return(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, bindings, _states = _window(qt_application)
    old = _result(CameraRole.OVERVIEW, 1)
    _publish_camera(window, bindings, old)
    assert window.main_view.displayed_result is old

    bindings[CameraRole.OVERVIEW].session_barriers.publish(
        _session(CameraRole.OVERVIEW, 2)
    )
    window.state_pump.pump_once()
    assert window.main_view.displayed_result is None

    bindings[CameraRole.OVERVIEW].latest_result.publish(old)
    window.state_pump.pump_once()
    assert window.main_view.displayed_result is None
    window.close()


def test_temporary_target_miss_keeps_authoritative_selection_without_old_bbox(
    qt_application: QApplication,
) -> None:
    window, mediator, turret, bindings, _states = _window(
        qt_application, mode=TurretControlMode.TRACKING
    )
    initial = _result(CameraRole.OVERVIEW, 1)
    _publish_camera(window, bindings, initial)
    window._handle_main_click(initial, 50.0, 25.0)
    selected = _publish_acquired(window, mediator, bindings)

    missing = _result(CameraRole.OVERVIEW, 1, frame_id=2, objects=())
    bindings[CameraRole.OVERVIEW].latest_result.publish(missing)
    window.state_pump.pump_once()

    assert mediator.selected_target == selected
    assert turret.continue_tracking_requests == 1
    assert window.main_view.displayed_result is missing
    assert missing.tracked_objects == ()
    window.close()


def test_same_revision_does_not_repeat_frame_conversion(
    qt_application: QApplication,
) -> None:
    conversions: list[int] = []

    def prepare(result: VisionResult) -> PreparedVisionFrame:
        conversions.append(result.frame.frame_id)
        return PreparedVisionFrame(result, QPixmap(1, 1))

    window, _mediator_value, _turret, bindings, _states = _window(
        qt_application, frame_preparer=prepare
    )
    binding = bindings[CameraRole.OVERVIEW]
    binding.session_barriers.publish(_session(CameraRole.OVERVIEW, 1))
    binding.latest_result.publish(_result(CameraRole.OVERVIEW, 1, frame_id=1))
    window.state_pump.pump_once()
    window.state_pump.pump_once()
    window.state_pump.pump_once()
    binding.latest_result.publish(_result(CameraRole.OVERVIEW, 1, frame_id=2))
    binding.latest_result.publish(_result(CameraRole.OVERVIEW, 1, frame_id=3))
    window.state_pump.pump_once()

    assert conversions == [1, 3]
    window.close()


def test_configured_stale_timeout_controls_presentation_and_interaction(
    qt_application: QApplication,
) -> None:
    clock = _Clock()
    window, mediator, turret, bindings, _states = _window(
        qt_application,
        clock=clock,
        camera_stale_timeout_ms=1_000,
    )
    main_result = _result(CameraRole.OVERVIEW, 1)
    _publish_camera(window, bindings, main_result)
    _publish_camera(window, bindings, _result(CameraRole.STEREO_LEFT, 1))
    displayed = window.main_view.displayed_result

    clock.now_ns = 1_999_999_999
    window.refresh_presentation()
    assert not window.main_view.is_stale
    window._handle_main_click(main_result, 50.0, 25.0)
    assert len(turret.relative_commands) == 1

    clock.now_ns = 2_000_000_000
    window.refresh_presentation()
    assert window.main_view.is_stale
    assert window.main_view.stale_overlay_text == "НЕТ НОВЫХ КАДРОВ"
    assert window.main_view.displayed_result is displayed
    window._handle_main_click(main_result, 50.0, 25.0)
    assert len(turret.relative_commands) == 1

    window.swap_main_preview()
    assert mediator.main_camera is CameraRole.STEREO_LEFT
    window.close()


def test_stale_tracking_does_not_select_or_deselect(qt_application: QApplication) -> None:
    clock = _Clock(1_000_000_000)
    window, mediator, _turret, bindings, _states = _window(
        qt_application, mode=TurretControlMode.TRACKING, clock=clock
    )
    result = _result(CameraRole.OVERVIEW, 1)
    _publish_camera(
        window,
        bindings,
        result,
        status=_status(CameraRole.OVERVIEW, 1, timestamp_ns=1_000_000_000),
    )
    window._handle_main_click(result, 50.0, 25.0)
    selected = _publish_acquired(window, mediator, bindings)
    clock.now_ns = 1_500_000_000
    window.refresh_presentation()
    window._handle_main_click(result, 5.0, 5.0)
    assert mediator.selected_target == selected
    window.close()


def test_fresh_result_clears_stale_and_error_keeps_frozen_frame(
    qt_application: QApplication,
) -> None:
    clock = _Clock(1_500_000_000)
    window, _mediator_value, _turret, bindings, _states = _window(
        qt_application, clock=clock
    )
    first = _result(CameraRole.OVERVIEW, 1)
    _publish_camera(
        window,
        bindings,
        first,
        status=_status(CameraRole.OVERVIEW, 1, timestamp_ns=1_000_000_000),
    )
    assert window.main_view.is_stale

    fresh = _result(CameraRole.OVERVIEW, 1, frame_id=2, timestamp_ns=1_500_000_000)
    bindings[CameraRole.OVERVIEW].latest_result.publish(fresh)
    bindings[CameraRole.OVERVIEW].status.publish(
        _status(CameraRole.OVERVIEW, 1, timestamp_ns=1_500_000_000)
    )
    window.state_pump.pump_once()
    assert not window.main_view.is_stale

    bindings[CameraRole.OVERVIEW].status.publish(
        _status(
            CameraRole.OVERVIEW,
            1,
            timestamp_ns=1_500_000_000,
            state=CameraState.ERROR,
            message="decoder failed",
        )
    )
    window.state_pump.pump_once()
    assert window.main_view.displayed_result is fresh
    assert window.main_view.camera_status is not None
    assert window.main_view.camera_status.state is CameraState.ERROR
    window._handle_main_click(fresh, 50.0, 25.0)
    assert _turret.relative_commands == []
    window.close()


def test_no_frame_uses_placeholder_state(qt_application: QApplication) -> None:
    view = VideoView(
        camera=CameraRole.OVERVIEW,
        preview=False,
        stale_timeout_ns=500_000_000,
    )
    view.resize(320, 200)
    view.show()
    qt_application.processEvents()
    assert view.displayed_result is None
    assert view.aim_point is None
    assert view.rendered_rect().isEmpty()
    status = _status(CameraRole.OVERVIEW, 1, state=CameraState.STARTING)
    view.set_camera_status(status)
    assert view.camera_status is status
    view.close()


def test_f11_toggles_fullscreen_repeatedly(qt_application: QApplication) -> None:
    window, _mediator_value, _turret, _bindings_value, _states = _window(qt_application)
    window.showFullScreen()
    qt_application.processEvents()
    assert window.isFullScreen()

    QTest.keyClick(window, Qt.Key.Key_F11)
    qt_application.processEvents()
    assert not window.isFullScreen()
    assert window.isVisible()

    QTest.keyClick(window, Qt.Key.Key_F11)
    qt_application.processEvents()
    assert window.isFullScreen()
    window.close()


def test_escape_toggles_single_modeless_operator_window(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application
    )
    operator = window.operator_window
    assert operator.parentWidget() is window
    assert operator.windowModality() is Qt.WindowModality.NonModal
    assert operator.windowFlags() & Qt.WindowType.Tool
    assert not operator.windowFlags() & Qt.WindowType.WindowStaysOnTopHint

    QTest.keyClick(window, Qt.Key.Key_Escape)
    qt_application.processEvents()
    assert operator.isVisible()
    assert window.operator_window is operator

    QTest.keyClick(window, Qt.Key.Key_Escape)
    qt_application.processEvents()
    assert not operator.isVisible()
    assert window.isVisible()

    QTest.keyClick(window, Qt.Key.Key_Escape)
    qt_application.processEvents()
    assert operator.isVisible()
    operator.close()
    qt_application.processEvents()
    assert not operator.isVisible()
    assert window.isVisible()
    window.close()



class _ImuControlRecorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, int | None]] = []

    def request_gyro_bias_calibration(self) -> bool:
        self.events.append(("gyro", None))
        return True

    def request_accelerometer_face(self, face: int) -> bool:
        self.events.append(("accel", face))
        return True

    def request_magnetometer_start(self) -> bool:
        self.events.append(("mag-start", None))
        return True

    def request_magnetometer_finish(self) -> bool:
        self.events.append(("mag-finish", None))
        return True

    def request_relative_zero(self) -> bool:
        self.events.append(("zero", None))
        return True


def test_imu_calibration_controls_use_only_passive_imu_ingress(
    qt_application: QApplication,
) -> None:
    controls = _ImuControlRecorder()
    imu_states: LatestValue[ImuRuntimeState] = LatestValue()
    imu_states.publish(_imu_state())
    window, _mediator_value, turret, _bindings_value, _states = _window(
        qt_application,
        imu_states=imu_states,
        imu_controls=controls,
    )
    imu = window.imu_window
    imu.show()
    qt_application.processEvents()
    before = (
        len(turret.relative_commands),
        len(turret.tracking_controls),
        turret.invalidations,
        len(turret.mode_requests),
        turret.stop_requests,
        turret.motor_on_requests,
        turret.motor_off_requests,
        turret.emergency_requests,
    )

    QTest.mouseClick(imu.gyro_calibration_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(imu.accel_face_buttons[1], Qt.MouseButton.LeftButton)
    QTest.mouseClick(imu.relative_zero_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(imu.mag_start_button, Qt.MouseButton.LeftButton)

    imu_states.publish(
        _imu_state(
            accel_faces_captured=(1,),
            mag_calibration_active=True,
            mag_calibration_sample_count=321,
            mag_calibration_octants=6,
            calibration_message="Магнитометр: идёт сбор.",
        )
    )
    imu.refresh_once()
    assert not imu.gyro_calibration_button.isEnabled()
    assert not imu.accel_face_buttons[1].isEnabled()
    assert not imu.mag_start_button.isEnabled()
    assert imu.mag_finish_button.isEnabled()
    assert "X+ ✓" == imu.accel_face_buttons[1].text()
    assert "сбор MAG=321" in imu.quality_label.text()
    assert "охват≈6/8" in imu.quality_label.text()
    QTest.mouseClick(imu.mag_finish_button, Qt.MouseButton.LeftButton)

    assert controls.events == [
        ("gyro", None),
        ("accel", 1),
        ("zero", None),
        ("mag-start", None),
        ("mag-finish", None),
    ]
    after = (
        len(turret.relative_commands),
        len(turret.tracking_controls),
        turret.invalidations,
        len(turret.mode_requests),
        turret.stop_requests,
        turret.motor_on_requests,
        turret.motor_off_requests,
        turret.emergency_requests,
    )
    assert after == before

    imu_states.publish(_imu_state(fresh=False, orientation_valid=False))
    imu.refresh_once()
    assert not imu.gyro_calibration_button.isEnabled()
    assert not imu.accel_face_buttons[1].isEnabled()
    assert not imu.mag_start_button.isEnabled()
    assert not imu.relative_zero_button.isEnabled()
    window.close()


def test_position_button_reuses_one_modeless_imu_window_and_esc_does_not_hide_it(
    qt_application: QApplication,
) -> None:
    imu_states: LatestValue[ImuRuntimeState] = LatestValue()
    imu_states.publish(_imu_state())
    window, _mediator_value, turret, _bindings_value, _states = _window(
        qt_application,
        imu_states=imu_states,
    )
    operator = window.operator_window
    imu = window.imu_window
    before = (
        len(turret.relative_commands),
        len(turret.tracking_controls),
        turret.invalidations,
        len(turret.mode_requests),
        turret.stop_requests,
        turret.motor_on_requests,
        turret.motor_off_requests,
        turret.emergency_requests,
    )

    operator.show()
    QTest.mouseClick(operator.position_button, Qt.MouseButton.LeftButton)
    qt_application.processEvents()

    assert imu.isVisible()
    assert imu.parentWidget() is window
    assert imu.windowModality() is Qt.WindowModality.NonModal
    assert imu.windowFlags() & Qt.WindowType.Tool
    assert window.imu_window is imu
    assert imu.states is imu_states
    assert imu.status_label.text().startswith("LIVE")

    imu.close()
    qt_application.processEvents()
    assert not imu.isVisible()
    imu_states.publish(_imu_state(euler=(4.0, 5.0, 6.0)))

    QTest.mouseClick(operator.position_button, Qt.MouseButton.LeftButton)
    qt_application.processEvents()
    assert window.imu_window is imu
    assert imu.isVisible()
    assert "Крен: +4.0°" in imu.angles_label.text()

    QTest.keyClick(imu, Qt.Key.Key_Escape)
    qt_application.processEvents()
    assert not operator.isVisible()
    assert imu.isVisible()
    QTest.keyClick(imu, Qt.Key.Key_Escape)
    qt_application.processEvents()
    assert operator.isVisible()
    assert imu.isVisible()

    after = (
        len(turret.relative_commands),
        len(turret.tracking_controls),
        turret.invalidations,
        len(turret.mode_requests),
        turret.stop_requests,
        turret.motor_on_requests,
        turret.motor_off_requests,
        turret.emergency_requests,
    )
    assert after == before
    window.close()


def test_imu_window_distinguishes_calibrating_stale_error_and_disabled(
    qt_application: QApplication,
) -> None:
    imu_states: LatestValue[ImuRuntimeState] = LatestValue()
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        imu_states=imu_states,
    )
    imu = window.imu_window

    imu_states.publish(
        _imu_state(
            gyro_bias_state=GyroBiasState.ACQUIRING,
            orientation_valid=False,
        )
    )
    imu.refresh_once()
    assert imu.status_label.text().startswith("CALIBRATING")
    assert not imu.attitude_view.fresh

    imu_states.publish(_imu_state(fresh=False, orientation_valid=False))
    imu.refresh_once()
    assert imu.status_label.text().startswith("STALE")
    assert not imu.attitude_view.fresh

    imu_states.publish(_imu_state(running=False, fresh=False, orientation_valid=False))
    imu.refresh_once()
    assert imu.status_label.text().startswith("ERROR")
    assert not imu.attitude_view.fresh
    window.close()

    disabled_window, *_ = _window(qt_application, imu_states=None)
    disabled_window.imu_window.refresh_once()
    assert disabled_window.imu_window.status_label.text() == (
        "ERROR — IMU отключён в конфигурации"
    )
    disabled_window.close()

def test_operator_window_statuses_follow_existing_ui_update_path(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, bindings, states = _window(qt_application)
    operator = window.operator_window
    overview = _status(CameraRole.OVERVIEW, 1, state=CameraState.ONLINE)
    left = _status(CameraRole.STEREO_LEFT, 3, state=CameraState.RECONNECTING)
    bindings[CameraRole.OVERVIEW].status.publish(overview)
    bindings[CameraRole.STEREO_LEFT].status.publish(left)
    states.publish(
        _turret_state(
            mode=TurretControlMode.TRACKING,
            motor=MotorState.OFF,
            connection=TurretConnectionState.CONNECTING,
        )
    )

    window.state_pump.pump_once()

    assert operator.camera_labels[CameraRole.OVERVIEW].text() == "Обзорная: ONLINE"
    assert (
        operator.camera_labels[CameraRole.STEREO_LEFT].text()
        == "Левая: RECONNECTING"
    )
    assert operator.camera_labels[CameraRole.STEREO_RIGHT].text() == "Правая: ОТКЛЮЧЕНА"
    assert operator.controller_label.text() == "Контроллер: CONNECTING"
    assert operator.mode_label.text() == "Режим: TRACKING"
    assert operator.motor_label.text() == "Мотор: OFF"
    window.close()


def test_operator_pid_panel_uses_initial_values_and_queues_full_typed_update(
    qt_application: QApplication,
) -> None:
    initial = _pid_config()
    queued: list[PidControllerConfig] = []
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        pid_controller_config=initial,
        apply_pid_tuning=queued.append,
    )
    operator = window.operator_window

    assert operator.pid_inputs["pid_kp_x"].value() == pytest.approx(0.25)
    assert operator.pid_inputs["pid_ki_x"].value() == pytest.approx(0.01)
    assert operator.pid_inputs["pid_kd_x"].value() == pytest.approx(0.04)
    assert operator.pid_inputs["pid_kp_y"].value() == pytest.approx(0.30)
    assert operator.pid_inputs["pid_ki_y"].value() == pytest.approx(0.02)
    assert operator.pid_inputs["pid_kd_y"].value() == pytest.approx(0.05)
    assert operator.pid_inputs["pid_i_max_x"].value() == pytest.approx(12.0)
    assert operator.pid_inputs["pid_i_max_y"].value() == pytest.approx(13.0)

    values = {
        "pid_kp_x": "1.25",
        "pid_ki_x": "0.11",
        "pid_kd_x": "0.14",
        "pid_kp_y": "1.30",
        "pid_ki_y": "0.12",
        "pid_kd_y": "0.15",
        "pid_i_max_x": "7.5",
        "pid_i_max_y": "8.5",
    }
    for field, text in values.items():
        operator.pid_inputs[field].setValue(float(text))
    QTest.mouseClick(operator.pid_apply_button, Qt.MouseButton.LeftButton)

    assert queued == [
        PidControllerConfig(
            pid_kp_x=1.25,
            pid_ki_x=0.11,
            pid_kd_x=0.14,
            pid_kp_y=1.30,
            pid_ki_y=0.12,
            pid_kd_y=0.15,
            pid_integral_limit_x_deg_s=7.5,
            pid_integral_limit_y_deg_s=8.5,
        )
    ]
    assert operator.pid_status_label.text().startswith("Отправлено:")
    assert "Применено" not in operator.pid_status_label.text()
    assert operator.pid_error_label.text() == ""

    operator.hide()
    operator.show()
    qt_application.processEvents()
    assert operator.pid_inputs["pid_kp_x"].value() == pytest.approx(1.25)
    assert operator.pid_inputs["pid_i_max_x"].value() == pytest.approx(7.5)
    assert operator.pid_inputs["pid_i_max_y"].value() == pytest.approx(8.5)
    window.close()


def test_operator_pid_panel_uses_numeric_spinboxes_with_non_negative_range(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application
    )
    operator = window.operator_window

    editor = operator.pid_inputs["pid_kp_x"]
    assert editor.minimum() == 0.0
    assert editor.singleStep() == pytest.approx(0.01)
    editor.setValue(-1.0)
    assert editor.value() == 0.0
    integral_editor = operator.pid_inputs["pid_i_max_x"]
    assert integral_editor.minimum() == 0.0
    integral_editor.setValue(0.0)
    assert integral_editor.value() == 0.0
    window.close()


def test_operator_additional_camera_time_checkbox_is_opt_in_runtime_setting(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, _bindings_value, _states = _window(qt_application)
    operator = window.operator_window

    assert not mediator.use_camera_time_for_tracking
    assert not operator.use_camera_time_for_tracking_checkbox.isChecked()
    assert "диагностики" in operator.camera_time_status_label.text()

    operator.use_camera_time_for_tracking_checkbox.setChecked(True)
    qt_application.processEvents()
    assert mediator.use_camera_time_for_tracking
    assert "включено" in operator.camera_time_status_label.text()

    operator.use_camera_time_for_tracking_checkbox.setChecked(False)
    qt_application.processEvents()
    assert not mediator.use_camera_time_for_tracking
    assert "диагностики" in operator.camera_time_status_label.text()
    window.close()


def test_operator_tracking_panel_queues_only_exposed_typed_runtime_fields(
    qt_application: QApplication,
) -> None:
    queued: list[TrackingControlConfig] = []
    window, mediator, _turret, _bindings_value, _states = _window(
        qt_application,
        apply_tracking_control_tuning=queued.append,
    )
    operator = window.operator_window
    initial = mediator.tracking_estimator.config

    assert not operator.ff_enabled_checkbox.isChecked()
    assert operator.ff_gain_x.value() == 0.0
    assert operator.ff_gain_y.value() == 0.0
    assert operator.ff_gain_x.minimum() == 0.0
    assert operator.ff_gain_x.maximum() == 1.5
    assert operator.ff_gain_x.singleStep() == 0.05
    assert not operator.prediction_enabled_checkbox.isChecked()
    assert "horizon_ms" not in operator.tracking_inputs
    assert operator.tracking_inputs["window_ms"].value() == 300

    operator.prediction_enabled_checkbox.setChecked(True)
    operator.tracking_inputs["window_ms"].setValue(250)
    QTest.mouseClick(operator.tracking_apply_button, Qt.MouseButton.LeftButton)

    assert len(queued) == 1
    update = queued[0]
    assert update.feed_forward == initial.feed_forward
    assert update.prediction == replace(
        initial.prediction,
        enabled=True,
    )
    assert update.velocity_estimator == replace(
        initial.velocity_estimator,
        window_ms=250,
    )
    assert update.platform_motion == initial.platform_motion
    assert operator.tracking_status_label.text().startswith("Отправлено:")
    assert operator.tracking_error_label.text() == ""
    window.close()


def test_operator_tracking_panel_applies_and_retains_target_loss_timeout(
    qt_application: QApplication,
) -> None:
    aiming_updates: list[AimingConfig] = []
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        apply_aiming_tuning=aiming_updates.append,
    )
    operator = window.operator_window

    assert operator.target_lost_timeout_input.minimum() == 0
    assert operator.target_lost_timeout_input.maximum() == 5_000
    assert operator.target_lost_timeout_input.singleStep() == 50
    assert operator.target_lost_timeout_input.suffix() == " мс"
    assert operator.target_lost_timeout_input.value() == 500

    operator.target_lost_timeout_input.setValue(0)
    QTest.mouseClick(operator.tracking_apply_button, Qt.MouseButton.LeftButton)

    assert len(aiming_updates) == 1
    assert aiming_updates[-1].target_lost_timeout_ms == 0
    assert "потеря цели=0 мс" in operator.tracking_status_label.text()

    window.reset_aim_point(CameraRole.OVERVIEW)
    assert len(aiming_updates) == 2
    assert aiming_updates[-1].target_lost_timeout_ms == 0
    assert operator.target_lost_timeout_input.value() == 0
    window.close()


def test_control_hfov_ui_describes_immediate_relative_and_tracking_geometry(
    qt_application: QApplication,
) -> None:
    window, _mediator, _turret, _bindings_value, _states = _window(qt_application)
    operator = window.operator_window

    assert operator.control_hfov_group.title() == "Поправка HFOV наведения"
    tooltip = operator.tracking_hfov_input.toolTip()
    assert "MOVE_RELATIVE" in tooltip
    assert "TRACKING" in tooltip
    assert "сразу после применения" in tooltip
    assert "stereo distance" in tooltip
    assert "калибровку движения" in tooltip
    assert "Калибровочный HFOV: 6.300°" in operator.tracking_hfov_status_label.text()
    assert "HFOV наведения: 6.300°" in operator.tracking_hfov_status_label.text()
    window.close()


def test_hfov_apply_does_not_modify_motion_calibration_file(
    qt_application: QApplication,
    tmp_path: Path,
) -> None:
    axis = AxisMechanicsConfig(False, 200, 16, 45.0)
    path = tmp_path / "motion.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "extrapolation_percent": 20.0,
                "profiles": {},
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    runtime = MotionCalibrationRuntime.load(
        path=path,
        axes=AxesConfig(axis, axis),
        camera_identities={
            CameraRole.OVERVIEW: "sha256:overview",
            CameraRole.STEREO_LEFT: "sha256:stereo",
        },
    )
    before = path.read_bytes()
    window, mediator, _turret, _bindings_value, _states = _window(
        qt_application,
        motion_calibration_runtime=runtime,
    )
    operator = window.operator_window

    operator.tracking_hfov_input.setValue(10.0)
    QTest.mouseClick(operator.tracking_hfov_apply_button, Qt.MouseButton.LeftButton)

    assert mediator.tracking_stereo_left_hfov_deg == pytest.approx(10.0)
    assert path.read_bytes() == before
    assert runtime.document.profiles == {}
    window.close()


def test_motion_calibration_preflight_and_measurement_keep_nominal_camera_model_after_hfov(
    qt_application: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    axis = AxisMechanicsConfig(False, 200, 16, 45.0)
    runtime = MotionCalibrationRuntime(
        path=tmp_path / "motion.json",
        axes=AxesConfig(axis, axis),
        camera_identities={
            CameraRole.OVERVIEW: "sha256:overview",
            CameraRole.STEREO_LEFT: "sha256:stereo",
        },
    )
    begun: list[MotionProfile] = []
    window, mediator, _turret, _bindings_value, _states = _window(
        qt_application,
        motion_calibration_runtime=runtime,
        begin_motion_calibration_profile=begun.append,
        restore_motion_calibration_profile=lambda: None,
    )
    assert mediator.accept_camera_session(_session(CameraRole.STEREO_LEFT, 1))
    mediator.swap_main_preview()
    nominal_model = mediator.session_gate.camera_model(CameraRole.STEREO_LEFT, 1)
    assert nominal_model is not None
    mediator.set_tracking_stereo_left_hfov_deg(12.6)
    assert mediator.control_camera_model(CameraRole.STEREO_LEFT, 1) is not nominal_model

    calibration = window.motion_calibration_window
    assert calibration is not None
    calibration.camera_combo.setCurrentIndex(1)
    result = _result(CameraRole.STEREO_LEFT, 1)
    calibration.accept_vision_result(result)

    preflight_models: list[object] = []
    original_assess = motion_calibration_window_module.assess_calibration_plan

    def capture_assessment(*, camera_model, **kwargs):
        preflight_models.append(camera_model)
        return original_assess(camera_model=camera_model, **kwargs)

    monkeypatch.setattr(
        motion_calibration_window_module,
        "assess_calibration_plan",
        capture_assessment,
    )
    calibration._start()

    assert begun
    assert preflight_models == [nominal_model]
    measurement_models: list[object] = []

    def capture_click(
        self,
        *,
        frame,
        camera_model,
        x_px,
        y_px,
    ):
        del self, frame, x_px, y_px
        measurement_models.append(camera_model)
        return False

    monkeypatch.setattr(MotionCalibrationWizard, "handle_click", capture_click)
    assert calibration.handle_click(result, 50.0, 40.0)
    assert measurement_models == [nominal_model]

    calibration.abort("test complete")
    window.close()
    qt_application.processEvents()


def test_operator_tracking_hfov_uses_numeric_degrees_and_applies_runtime_override(
    qt_application: QApplication,
) -> None:
    window, mediator, turret, _bindings_value, _states = _window(qt_application)
    operator = window.operator_window

    assert operator.tracking_hfov_input.isEnabled()
    assert operator.tracking_hfov_input.value() == pytest.approx(6.3)
    assert operator.tracking_hfov_input.suffix() == " °"
    assert operator.tracking_hfov_input.singleStep() == pytest.approx(0.1)
    invalidations = turret.invalidations
    stops = turret.stop_requests

    operator.tracking_hfov_input.setValue(10.0)
    QTest.mouseClick(operator.tracking_hfov_apply_button, Qt.MouseButton.LeftButton)

    assert mediator.tracking_stereo_left_hfov_deg == pytest.approx(10.0)
    assert turret.invalidations == invalidations
    assert turret.stop_requests == stops
    assert "Калибровочный HFOV: 6.300°" in operator.tracking_hfov_status_label.text()
    assert "HFOV наведения: 10.000°" in operator.tracking_hfov_status_label.text()
    assert operator.hfov_error_label.text() == ""

    QTest.mouseClick(operator.tracking_hfov_reset_button, Qt.MouseButton.LeftButton)

    assert mediator.tracking_stereo_left_hfov_deg == pytest.approx(6.3)
    assert operator.tracking_hfov_input.value() == pytest.approx(6.3)
    assert "Калибровочный HFOV: 6.300°" in operator.tracking_hfov_status_label.text()
    assert "HFOV наведения: 6.300°" in operator.tracking_hfov_status_label.text()
    window.close()



def test_operator_tracking_hfov_right_is_independent_from_left(
    qt_application: QApplication,
) -> None:
    window, mediator, turret, _bindings_value, _states = _window(
        qt_application, include_right=True
    )
    operator = window.operator_window
    right_input = operator.tracking_hfov_inputs[CameraRole.STEREO_RIGHT]
    right_button = operator.tracking_hfov_apply_buttons[CameraRole.STEREO_RIGHT]
    right_status = operator.tracking_hfov_status_labels[CameraRole.STEREO_RIGHT]

    assert right_input.isEnabled()
    assert right_input.value() == pytest.approx(6.5)
    left_before = mediator.tracking_stereo_left_hfov_deg
    invalidations = turret.invalidations
    stops = turret.stop_requests

    right_input.setValue(11.0)
    QTest.mouseClick(right_button, Qt.MouseButton.LeftButton)

    assert mediator.tracking_stereo_right_hfov_deg == pytest.approx(11.0)
    assert mediator.tracking_stereo_left_hfov_deg == left_before
    assert turret.invalidations == invalidations
    assert turret.stop_requests == stops
    assert "11.000°" in right_status.text()
    assert operator.hfov_error_label.text() == ""
    window.close()

def test_operator_ff_apply_is_independent_from_tracking_apply(
    qt_application: QApplication,
) -> None:
    queued: list[TrackingControlConfig] = []
    window, mediator, _turret, _bindings_value, _states = _window(
        qt_application,
        apply_tracking_control_tuning=queued.append,
    )
    operator = window.operator_window
    initial = mediator.tracking_estimator.config

    operator.ff_enabled_checkbox.setChecked(True)
    operator.ff_gain_x.setValue(0.4)
    operator.ff_gain_y.setValue(0.5)
    QTest.mouseClick(operator.ff_apply_button, Qt.MouseButton.LeftButton)

    assert len(queued) == 1
    ff_update = queued[-1]
    assert ff_update.feed_forward == replace(
        initial.feed_forward,
        enabled=True,
        gain_x=0.4,
        gain_y=0.5,
    )
    assert ff_update.prediction == initial.prediction
    assert ff_update.velocity_estimator == initial.velocity_estimator

    operator.prediction_enabled_checkbox.setChecked(True)
    operator.tracking_inputs["window_ms"].setValue(250)
    QTest.mouseClick(operator.tracking_apply_button, Qt.MouseButton.LeftButton)

    tracking_update = queued[-1]
    assert tracking_update.feed_forward == ff_update.feed_forward
    assert tracking_update.prediction == replace(initial.prediction, enabled=True)
    assert tracking_update.velocity_estimator == replace(
        initial.velocity_estimator, window_ms=250
    )
    window.close()


def test_operator_motion_limits_use_spinboxes_and_separate_apply(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    queued: list[Stm32Config] = []
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        stm32_config=defaults.turret.stm32,
        apply_motion_limits_tuning=queued.append,
    )
    operator = window.operator_window

    assert all(
        isinstance(editor, QDoubleSpinBox)
        for editor in operator.motion_limit_inputs.values()
    )
    operator.motion_limit_inputs["max_speed_x_deg_s"].setValue(12.5)
    operator.motion_limit_inputs["max_speed_y_deg_s"].setValue(13.5)
    operator.motion_limit_inputs["acceleration_x_deg_s2"].setValue(20.0)
    operator.motion_limit_inputs["acceleration_y_deg_s2"].setValue(21.0)
    QTest.mouseClick(
        operator.motion_limits_apply_button, Qt.MouseButton.LeftButton
    )

    assert len(queued) == 1
    assert queued[0] == replace(
        defaults.turret.stm32,
        max_speed_x_deg_s=12.5,
        max_speed_y_deg_s=13.5,
        acceleration_x_deg_s2=20.0,
        acceleration_y_deg_s2=21.0,
    )
    assert operator.motion_limits_status_label.text().startswith("Отправлено:")
    window.close()


def test_operator_uses_horizontal_left_navigation_and_runtime_detector_selection(
    qt_application: QApplication,
) -> None:
    selections: list[tuple[CameraRole, VisionProcessorSelection]] = []
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        apply_vision_processor_selection=lambda camera, selection: selections.append(
            (camera, selection)
        ),
    )
    operator = window.operator_window

    assert [
        operator.navigation.item(index).text()
        for index in range(operator.navigation.count())
    ] == [
        "Камеры",
        "Raspberry Pi",
        "Стерео",
        "Турель",
        "Отслеживание",
        "Калибровка",
        "Настройки ввода",
        "Дополнительно",
    ]
    assert all(
        isinstance(operator.pages.widget(index), QScrollArea)
        for index in range(operator.pages.count())
    )
    operator.navigation.setCurrentRow(4)
    assert operator.pages.currentIndex() == 4

    controls = operator.detector_controls[CameraRole.OVERVIEW]
    detector = controls["detector"]
    profile = controls["profile"]
    apply_button = controls["apply"]
    detector.setCurrentIndex(detector.findData(VT11_VISION_PROCESSOR_CLASS))
    profile.setCurrentIndex(profile.findData("thermal"))
    QTest.mouseClick(apply_button, Qt.MouseButton.LeftButton)

    assert selections == [
        (
            CameraRole.OVERVIEW,
            VisionProcessorSelection(VT11_VISION_PROCESSOR_CLASS, "thermal"),
        )
    ]
    window.close()


def test_operator_can_apply_detector_selection_for_right_camera(
    qt_application: QApplication,
) -> None:
    selections: list[tuple[CameraRole, VisionProcessorSelection]] = []
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        include_right=True,
        apply_vision_processor_selection=lambda camera, selection: selections.append(
            (camera, selection)
        ),
    )
    controls = window.operator_window.detector_controls[CameraRole.STEREO_RIGHT]
    detector = controls["detector"]
    profile = controls["profile"]
    apply_button = controls["apply"]
    detector.setCurrentIndex(detector.findData(VT11_VISION_PROCESSOR_CLASS))
    profile.setCurrentIndex(profile.findData("thermal"))
    QTest.mouseClick(apply_button, Qt.MouseButton.LeftButton)

    assert selections == [
        (
            CameraRole.STEREO_RIGHT,
            VisionProcessorSelection(VT11_VISION_PROCESSOR_CLASS, "thermal"),
        )
    ]
    window.close()


def test_right_control_main_accepts_relative_click_through_main_view(
    qt_application: QApplication,
) -> None:
    window, mediator, turret, bindings, _states = _window(
        qt_application,
        include_right=True,
        camera_motion_control_roles=frozenset(
            {
                CameraRole.OVERVIEW,
                CameraRole.STEREO_LEFT,
                CameraRole.STEREO_RIGHT,
            }
        ),
    )
    right = _result(CameraRole.STEREO_RIGHT, 1)
    _publish_camera(window, bindings, right)
    mediator.select_main_camera(CameraRole.STEREO_RIGHT)
    window.refresh_presentation()

    assert window.main_view.camera is CameraRole.STEREO_RIGHT
    displayed = window.main_view.displayed_result
    assert displayed is not None
    window._handle_main_click(displayed, 60.0, 25.0)

    assert len(turret.relative_commands) == 1
    window.close()


def test_right_control_main_accepts_tracking_click_and_acquired_target(
    qt_application: QApplication,
) -> None:
    window, mediator, turret, bindings, _states = _window(
        qt_application,
        mode=TurretControlMode.TRACKING,
        include_right=True,
        camera_motion_control_roles=frozenset(
            {
                CameraRole.OVERVIEW,
                CameraRole.STEREO_LEFT,
                CameraRole.STEREO_RIGHT,
            }
        ),
    )
    right = _result(CameraRole.STEREO_RIGHT, 1)
    _publish_camera(window, bindings, right)
    mediator.select_main_camera(CameraRole.STEREO_RIGHT)
    window.refresh_presentation()

    displayed = window.main_view.displayed_result
    assert displayed is not None
    window._handle_main_click(displayed, 50.0, 25.0)
    request = mediator.pending_selection
    assert request is not None
    assert request.camera is CameraRole.STEREO_RIGHT

    target = _publish_acquired(window, mediator, bindings)
    assert target.camera is CameraRole.STEREO_RIGHT
    assert mediator.selected_target == target
    assert turret.tracking_controls[-1].target == target
    assert window.main_view._selected_target == target
    window.close()


def test_right_preview_selection_promotes_right_to_control_main_and_keeps_status(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, bindings, _states = _window(
        qt_application, include_right=True
    )
    assert window.preview_view_2.camera is CameraRole.STEREO_RIGHT
    bindings[CameraRole.STEREO_RIGHT].status.publish(
        _status(CameraRole.STEREO_RIGHT, 1, state=CameraState.ONLINE)
    )
    window.state_pump.pump_once()
    assert (
        window.operator_window.camera_labels[CameraRole.STEREO_RIGHT].text()
        == "Правая: ONLINE"
    )

    window._select_second_preview()
    assert window.main_view.camera is CameraRole.STEREO_RIGHT
    assert mediator.main_camera is CameraRole.STEREO_RIGHT
    window.close()


def test_hidden_right_default_camera_falls_back_to_overview_on_ui_start(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    window, mediator, _turret, _bindings_value, _states = _window(
        qt_application,
        include_right=True,
        ui_config=replace(
            defaults.ui,
            default_camera=CameraRole.STEREO_RIGHT,
            show_stereo_right_camera=False,
        ),
    )

    assert mediator.main_camera is CameraRole.OVERVIEW
    assert window.main_view.camera is CameraRole.OVERVIEW
    assert not window.operator_window.show_right_camera_checkbox.isChecked()
    window.close()


def test_right_camera_display_checkbox_persists_and_hides_preview(
    qt_application: QApplication,
) -> None:
    persisted: list[UiConfig] = []
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    window, mediator, _turret, _bindings_value, _states = _window(
        qt_application,
        include_right=True,
        ui_config=replace(defaults.ui, show_stereo_right_camera=True),
        persist_ui_config=persisted.append,
    )
    operator = window.operator_window
    assert operator.show_right_camera_checkbox.isChecked()
    assert window.preview_view_2.isVisible()

    window._select_second_preview()
    assert window.main_view.camera is CameraRole.STEREO_RIGHT
    assert mediator.main_camera is CameraRole.STEREO_RIGHT
    operator.show_right_camera_checkbox.setChecked(False)
    qt_application.processEvents()

    assert persisted[-1].show_stereo_right_camera is False
    assert mediator.main_camera is CameraRole.OVERVIEW
    assert window.main_view.camera is CameraRole.OVERVIEW
    assert not window.preview_view_2.isVisible()
    window.close()


def test_hiding_active_right_tracking_main_safely_falls_back_to_overview(
    qt_application: QApplication,
) -> None:
    window, mediator, turret, bindings, _states = _window(
        qt_application,
        mode=TurretControlMode.TRACKING,
        include_right=True,
    )
    right = _result(CameraRole.STEREO_RIGHT, 1)
    _publish_camera(window, bindings, right)
    window._select_second_preview()
    assert mediator.main_camera is CameraRole.STEREO_RIGHT

    displayed = window.main_view.displayed_result
    assert displayed is not None
    window._handle_main_click(displayed, 50.0, 25.0)
    selected = _publish_acquired(window, mediator, bindings)
    assert selected.camera is CameraRole.STEREO_RIGHT
    assert mediator.selected_target == selected
    stop_before = turret.stop_requests

    window.operator_window.show_right_camera_checkbox.setChecked(False)
    qt_application.processEvents()

    assert mediator.main_camera is CameraRole.OVERVIEW
    assert window.main_view.camera is CameraRole.OVERVIEW
    assert mediator.selected_target is None
    assert turret.stop_requests == stop_before + 1
    assert not window.preview_view_2.isVisible()
    window.close()


def test_right_control_main_receives_tracking_diagnostics_and_candidates(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, bindings, _states = _window(
        qt_application,
        mode=TurretControlMode.TRACKING,
        include_right=True,
        tracking_visualization_config=TrackingVisualizationConfig(True, True, True),
    )
    right = _result(CameraRole.STEREO_RIGHT, 1, frame_id=3, objects=())
    window._select_second_preview()
    assert mediator.main_camera is CameraRole.STEREO_RIGHT

    candidates = TargetCandidateSet(
        selection_id=11,
        camera=CameraRole.STEREO_RIGHT,
        generation=1,
        frame_id=3,
        candidates=(TargetCandidateProposal(4, BBox(44, 18, 12, 12), 0.9, 1),),
    )
    diagnostics = _tracking_diagnostics(CameraRole.STEREO_RIGHT, 1, 3)
    binding = bindings[CameraRole.STEREO_RIGHT]
    binding.session_barriers.publish(_session(CameraRole.STEREO_RIGHT, 1))
    binding.tracking_diagnostics.publish(diagnostics)
    binding.acquisition_candidates.publish(candidates)
    binding.latest_result.publish(right)
    binding.status.publish(_status(CameraRole.STEREO_RIGHT, 1))
    window.state_pump.pump_once()

    assert window.main_view.camera is CameraRole.STEREO_RIGHT
    assert window.main_view.tracking_diagnostics == diagnostics
    assert window.main_view.acquisition_candidates == candidates
    assert window.main_view._show_search_region
    assert window.main_view._show_best_candidate
    assert window.main_view._show_control_prediction
    assert window.preview_view.tracking_diagnostics is None
    assert window.preview_view.acquisition_candidates is None
    window.close()


def test_operator_pid_precision_and_motion_limit_steps(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, _bindings_value, _states = _window(qt_application)
    operator = window.operator_window

    assert all(editor.decimals() == 2 for editor in operator.pid_inputs.values())
    assert operator.motion_limit_inputs["max_speed_x_deg_s"].singleStep() == pytest.approx(5.0)
    assert operator.motion_limit_inputs["max_speed_y_deg_s"].singleStep() == pytest.approx(5.0)
    assert operator.motion_limit_inputs["acceleration_x_deg_s2"].singleStep() == pytest.approx(5.0)
    assert operator.motion_limit_inputs["acceleration_y_deg_s2"].singleStep() == pytest.approx(5.0)
    window.close()


def test_legacy_detector_profile_is_explicit_default(
    qt_application: QApplication,
) -> None:
    selections: list[tuple[CameraRole, VisionProcessorSelection]] = []
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        apply_vision_processor_selection=lambda camera, selection: selections.append(
            (camera, selection)
        ),
    )
    controls = window.operator_window.detector_controls[CameraRole.OVERVIEW]
    detector = controls["detector"]
    profile = controls["profile"]
    apply_button = controls["apply"]

    detector.setCurrentIndex(detector.findData(DEFAULT_VISION_PROCESSOR_CLASS))
    assert profile.count() == 1
    assert profile.currentData() == "default"
    assert profile.isEnabled()
    QTest.mouseClick(apply_button, Qt.MouseButton.LeftButton)

    assert selections[-1] == (
        CameraRole.OVERVIEW,
        VisionProcessorSelection(DEFAULT_VISION_PROCESSOR_CLASS, "default"),
    )
    window.close()


def test_vt11_detector_profiles_are_day_thermal_and_rev6_is_separate_checkbox(
    qt_application: QApplication,
) -> None:
    selections: list[tuple[CameraRole, VisionProcessorSelection]] = []
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        apply_vision_processor_selection=lambda camera, selection: selections.append(
            (camera, selection)
        ),
    )
    operator = window.operator_window
    controls = operator.detector_controls[CameraRole.OVERVIEW]
    detector = controls["detector"]
    profile = controls["profile"]
    apply_button = controls["apply"]

    detector.setCurrentIndex(detector.findData(VT11_VISION_PROCESSOR_CLASS))
    assert [profile.itemData(index) for index in range(profile.count())] == [
        "day",
        "thermal",
    ]
    profile.setCurrentIndex(profile.findData("day"))
    assert operator.vt11_rev6_checkbox.isChecked()
    QTest.mouseClick(apply_button, Qt.MouseButton.LeftButton)

    assert selections[-1] == (
        CameraRole.OVERVIEW,
        VisionProcessorSelection(
            VT11_VISION_PROCESSOR_CLASS,
            "day",
            experimental_rev6=True,
        ),
    )
    window.close()


def test_vt11_candidate_selection_controls_persist_for_day_and_thermal(
    qt_application: QApplication,
) -> None:
    persisted: list[UiConfig] = []
    selections = {
        CameraRole.OVERVIEW: VisionProcessorSelection(
            VT11_VISION_PROCESSOR_CLASS, "day"
        ),
        CameraRole.STEREO_LEFT: VisionProcessorSelection(
            VT11_VISION_PROCESSOR_CLASS, "thermal"
        ),
    }
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        vision_processor_selections=selections,
        persist_ui_config=persisted.append,
    )
    operator = window.operator_window

    assert not operator.vt11_auto_select_checkbox.isChecked()
    assert operator.vt11_candidate_tolerance_input.minimum() == 0
    assert operator.vt11_candidate_tolerance_input.maximum() == 50
    assert operator.vt11_candidate_tolerance_input.value() == 15

    operator.vt11_auto_select_checkbox.setChecked(True)
    operator.vt11_candidate_tolerance_input.setValue(23)

    assert persisted[-1].vt11.auto_select_candidate_on_first_click
    assert persisted[-1].vt11.candidate_click_tolerance_px == 23
    assert window._ui_config.vt11 == persisted[-1].vt11
    window.close()


def test_vt11_rev6_checkbox_defaults_on_and_persists_as_day_feature(
    qt_application: QApplication,
) -> None:
    applied: list[Vt11UiConfig] = []
    persisted: list[UiConfig] = []
    selections = {
        CameraRole.OVERVIEW: VisionProcessorSelection(
            VT11_VISION_PROCESSOR_CLASS,
            "day",
            experimental_rev6=True,
        ),
        CameraRole.STEREO_LEFT: VisionProcessorSelection(
            VT11_VISION_PROCESSOR_CLASS,
            "thermal",
        ),
    }
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        vision_processor_selections=selections,
        apply_vt11_ui_config=applied.append,
        persist_ui_config=persisted.append,
    )
    operator = window.operator_window

    assert operator.vt11_rev6_checkbox.isEnabled()
    assert operator.vt11_rev6_checkbox.isChecked()
    operator.vt11_rev6_checkbox.setChecked(False)

    assert applied[-1].experimental_rev6 is False
    assert persisted[-1].vt11.experimental_rev6 is False
    assert (
        operator._vision_processor_selections[CameraRole.OVERVIEW].experimental_rev6
        is False
    )
    assert (
        operator._vision_processor_selections[CameraRole.STEREO_LEFT].experimental_rev6
        is False
    )
    window.close()


def test_vt11_low_light_control_is_day_only_and_applies_without_ui_reset(
    qt_application: QApplication,
) -> None:
    applied: list[Vt11UiConfig] = []
    persisted: list[UiConfig] = []
    thermal_only = {
        CameraRole.OVERVIEW: VisionProcessorSelection(
            VT11_VISION_PROCESSOR_CLASS, "thermal"
        ),
        CameraRole.STEREO_LEFT: VisionProcessorSelection(
            DEFAULT_VISION_PROCESSOR_CLASS, "default"
        ),
    }
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        vision_processor_selections=thermal_only,
        apply_vt11_ui_config=applied.append,
        persist_ui_config=persisted.append,
    )
    operator = window.operator_window

    assert not operator.vt11_rev6_checkbox.isEnabled()
    assert not operator.vt11_rev6_checkbox.isChecked()
    assert not operator.vt11_low_light_blur_checkbox.isEnabled()
    assert "THERMAL" in operator.vt11_rev6_note_label.text()
    assert "THERMAL" in operator.vt11_low_light_note_label.text()

    controls = operator.detector_controls[CameraRole.OVERVIEW]
    detector = controls["detector"]
    profile = controls["profile"]
    apply_button = controls["apply"]
    detector.setCurrentIndex(detector.findData(VT11_VISION_PROCESSOR_CLASS))
    profile.setCurrentIndex(profile.findData("day"))
    QTest.mouseClick(apply_button, Qt.MouseButton.LeftButton)

    assert operator.vt11_rev6_checkbox.isEnabled()
    assert operator.vt11_rev6_checkbox.isChecked()
    assert operator.vt11_low_light_blur_checkbox.isEnabled()
    operator.vt11_low_light_blur_checkbox.setChecked(True)

    assert applied[-1].low_light_blur_mode
    assert persisted[-1].vt11.low_light_blur_mode
    assert window._ui_config.vt11.low_light_blur_mode
    window.close()


def test_aim_point_button_updates_authoritative_aiming_config(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, bindings, _states = _window(qt_application)
    result = _result(CameraRole.OVERVIEW, 1)
    _publish_camera(window, bindings, result)

    QTest.mouseClick(window.aim_point_button, Qt.MouseButton.LeftButton)
    assert window._aim_point_selection_active
    displayed = window.main_view.displayed_result
    assert displayed is not None
    window._handle_main_click(displayed, 73.2, 31.6)

    point = mediator.aiming.config.aim_points.overview
    assert point == AimPointConfig(73, 32)
    assert not window._aim_point_selection_active
    window.close()



def test_both_aim_point_buttons_toggle_the_same_existing_mode(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application
    )
    try:
        assert not window._aim_point_selection_active
        QTest.mouseClick(window.aim_point_button, Qt.MouseButton.LeftButton)
        assert window._aim_point_selection_active
        assert window.aim_point_button.text() == "ПРИЦЕЛ: НАСТРОЙКА"
        assert (
            window.operator_window.aim_point_button.text()
            == "ПРИЦЕЛЬНАЯ ТОЧКА — НАСТРОЙКА"
        )

        QTest.mouseClick(
            window.operator_window.aim_point_button, Qt.MouseButton.LeftButton
        )
        assert not window._aim_point_selection_active

        QTest.mouseClick(
            window.operator_window.aim_point_button, Qt.MouseButton.LeftButton
        )
        assert window._aim_point_selection_active
        QTest.mouseClick(window.aim_point_button, Qt.MouseButton.LeftButton)
        assert not window._aim_point_selection_active
    finally:
        window.close()


def test_aim_point_nudge_uses_configured_step_and_keeps_mode_active(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    initial = AimPointsConfig(
        overview=AimPointConfig(20, 10),
        stereo_left=AimPointConfig(None, None),
        stereo_right=AimPointConfig(None, None),
    )
    window, mediator, _turret, bindings, _states = _window(
        qt_application,
        aim_points=initial,
        ui_config=replace(
            defaults.ui,
            aim_point_step_px=7,
            input=replace(defaults.ui.input, enabled=True),
        ),
    )
    result = _result(CameraRole.OVERVIEW, 1)
    _publish_camera(window, bindings, result)
    try:
        window.toggle_aim_point_selection()
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_100_000_000,
                enabled=True,
                aim_point_right_activated=True,
            )
        )
        assert mediator.aiming.config.aim_points.overview == AimPointConfig(27, 10)
        assert window._aim_point_selection_active

        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_120_000_000,
                enabled=True,
                aim_point_up_activated=True,
            )
        )
        assert mediator.aiming.config.aim_points.overview == AimPointConfig(27, 3)
        assert window._aim_point_selection_active
    finally:
        window.close()


def test_aim_point_nudge_clamps_and_materializes_only_moved_axis_from_center(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    window, mediator, _turret, bindings, _states = _window(
        qt_application,
        aim_points=AimPointsConfig(
            AimPointConfig(None, None),
            AimPointConfig(None, None),
            AimPointConfig(None, None),
        ),
        ui_config=replace(defaults.ui, aim_point_step_px=500),
    )
    result = _result(CameraRole.OVERVIEW, 1)
    _publish_camera(window, bindings, result)
    try:
        window.toggle_aim_point_selection()
        assert window._nudge_aim_point(1, 0)
        assert mediator.aiming.config.aim_points.overview == AimPointConfig(99, None)
        assert window._nudge_aim_point(0, -1)
        assert mediator.aiming.config.aim_points.overview == AimPointConfig(99, 0)
        assert window._nudge_aim_point(-1, 0)
        assert mediator.aiming.config.aim_points.overview == AimPointConfig(0, 0)
        assert window._nudge_aim_point(0, 1)
        assert mediator.aiming.config.aim_points.overview == AimPointConfig(0, 49)
    finally:
        window.close()



def test_keyboard_aim_nudge_still_works_when_extended_input_is_disabled(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    window, mediator, _turret, bindings, _states = _window(
        qt_application,
        aim_points=AimPointsConfig(
            AimPointConfig(20, 10),
            AimPointConfig(None, None),
            AimPointConfig(None, None),
        ),
        ui_config=replace(
            defaults.ui,
            aim_point_step_px=5,
            input=replace(defaults.ui.input, enabled=False),
        ),
    )
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))
    try:
        window.toggle_aim_point_selection()
        assert window._aim_point_selection_active
        QTest.keyPress(window, Qt.Key.Key_Right)
        snapshot = window.operator_input_runtime.poll_once()
        assert snapshot.enabled is False
        assert snapshot.aim_point_right_activated is True
        assert mediator.aiming.config.aim_points.overview == AimPointConfig(25, 10)
        QTest.keyRelease(window, Qt.Key.Key_Right)
        window.operator_input_runtime.poll_once()
    finally:
        window.close()

def test_aim_point_mode_neutralizes_manual_motion_and_is_operator_input_modal(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    clock = _Clock(1_000_000_000)
    window, _mediator_value, turret, bindings, _states = _window(
        qt_application,
        clock=clock,
        ui_config=replace(
            defaults.ui,
            input=replace(defaults.ui.input, enabled=True),
        ),
    )
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))
    crosshair_calls: list[bool] = []
    window._activate_crosshair_action = lambda: crosshair_calls.append(True)
    try:
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_010_000_000,
                enabled=True,
                right=1.0,
            )
        )
        assert turret.operator_motions[-1].velocity_x_deg_s > 0.0

        clock.now_ns = 1_020_000_000
        window.toggle_aim_point_selection()
        assert turret.operator_motions[-1] == OperatorMotionSample(
            True,
            OperatorControlMode.TRIM,
            0.0,
            0.0,
            1_020_000_000,
        )

        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_030_000_000,
                enabled=True,
                right=1.0,
                toggle_control_mode_activated=True,
                crosshair_action_activated=True,
            )
        )
        assert window._operator_control_mode is OperatorControlMode.TRIM
        assert crosshair_calls == []
        assert turret.operator_motions[-1].velocity_x_deg_s == 0.0
        assert turret.operator_motions[-1].velocity_y_deg_s == 0.0

        window.toggle_aim_point_selection()
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_080_000_000,
                enabled=True,
                right=1.0,
            )
        )
        assert turret.operator_motions[-1].velocity_x_deg_s == 0.0
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_140_000_000,
                enabled=True,
            )
        )
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_200_000_000,
                enabled=True,
                right=1.0,
            )
        )
        assert turret.operator_motions[-1].velocity_x_deg_s > 0.0
    finally:
        window.close()


def test_aim_point_nudge_failure_keeps_mode_active(
    qt_application: QApplication,
) -> None:
    def fail_apply(_config: AimingConfig) -> None:
        raise OSError("save failed")

    window, _mediator_value, _turret, bindings, _states = _window(
        qt_application, apply_aiming_tuning=fail_apply
    )
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))
    try:
        window.toggle_aim_point_selection()
        assert window._aim_point_selection_active
        assert not window._nudge_aim_point(1, 0)
        assert window._aim_point_selection_active
    finally:
        window.close()

def test_right_aim_point_can_be_set_and_reset_to_unconfigured_center(
    qt_application: QApplication,
) -> None:
    window, mediator, _turret, bindings, _states = _window(
        qt_application, include_right=True
    )
    result = _result(CameraRole.STEREO_RIGHT, 1)
    _publish_camera(window, bindings, result)
    window._select_second_preview()
    assert window.main_view.camera is CameraRole.STEREO_RIGHT

    QTest.mouseClick(window.aim_point_button, Qt.MouseButton.LeftButton)
    displayed = window.main_view.displayed_result
    assert displayed is not None
    window._handle_main_click(displayed, 61.2, 22.8)

    assert mediator.aiming.config.aim_points.stereo_right == AimPointConfig(61, 23)
    assert window.main_view._aim_point_configured

    window.reset_aim_point(CameraRole.STEREO_RIGHT)
    assert mediator.aiming.config.aim_points.stereo_right == AimPointConfig(None, None)
    assert not window.main_view._aim_point_configured
    window.close()


def test_tracking_visualization_checkboxes_are_independent_display_settings(
    qt_application: QApplication,
) -> None:
    persisted: list[TrackingVisualizationConfig] = []
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application,
        persist_tracking_visualization=persisted.append,
    )
    operator = window.operator_window

    assert not operator.show_search_region_checkbox.isChecked()
    assert not operator.show_best_candidate_checkbox.isChecked()
    assert not operator.show_control_prediction_checkbox.isChecked()
    assert not window.main_view._show_search_region
    assert not window.main_view._show_best_candidate
    assert not window.main_view._show_control_prediction

    operator.show_search_region_checkbox.setChecked(True)
    operator.show_best_candidate_checkbox.setChecked(True)
    operator.show_control_prediction_checkbox.setChecked(True)

    assert persisted[-1] == TrackingVisualizationConfig(True, True, True)
    assert window.main_view._show_search_region
    assert window.main_view._show_best_candidate
    assert window.main_view._show_control_prediction
    assert not window.preview_view._show_search_region
    assert not window.preview_view._show_best_candidate
    assert not window.preview_view._show_control_prediction
    window.close()


def test_prediction_horizon_slider_maps_seconds_to_authoritative_ms(
    qt_application: QApplication,
) -> None:
    queued: list[TrackingControlConfig] = []
    window, mediator, _turret, _bindings_value, _states = _window(
        qt_application,
        apply_tracking_control_tuning=queued.append,
    )
    initial = mediator.tracking_estimator.config

    assert window.horizon_slider.minimum() == 0
    assert window.horizon_slider.maximum() == 20
    assert window.horizon_slider.singleStep() == 1
    assert window.horizon_value_label.text() == "0.00 с"

    window.horizon_slider.setValue(1)
    assert queued[-1] == replace(
        initial,
        prediction=replace(initial.prediction, horizon_ms=50),
    )
    assert window.horizon_value_label.text() == "0.05 с"

    window.horizon_slider.setValue(20)
    assert queued[-1].prediction.horizon_ms == 1000
    assert window.horizon_value_label.text() == "1.00 с"

    window.horizon_slider.setValue(0)
    assert queued[-1].prediction.horizon_ms == 0
    assert window.horizon_value_label.text() == "0.00 с"
    window.close()


def test_prediction_horizon_bindings_step_slider_but_aim_mode_owns_arrows(
    qt_application: QApplication,
) -> None:
    queued: list[TrackingControlConfig] = []
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    window, mediator, _turret, bindings, _states = _window(
        qt_application,
        aim_points=AimPointsConfig(
            AimPointConfig(20, 10),
            AimPointConfig(None, None),
            AimPointConfig(None, None),
        ),
        ui_config=replace(
            defaults.ui,
            aim_point_step_px=5,
            input=replace(defaults.ui.input, enabled=True),
        ),
        apply_tracking_control_tuning=queued.append,
    )
    _publish_camera(window, bindings, _result(CameraRole.OVERVIEW, 1))
    try:
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_000_000_000,
                enabled=True,
                prediction_horizon_increase_activated=True,
            )
        )
        assert queued[-1].prediction.horizon_ms == 50
        assert window.horizon_slider.value() == 1

        window.toggle_aim_point_selection()
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_050_000_000,
                enabled=True,
                aim_point_right_activated=True,
                prediction_horizon_increase_activated=True,
            )
        )
        assert mediator.aiming.config.aim_points.overview == AimPointConfig(25, 10)
        assert window.horizon_slider.value() == 1
        assert queued[-1].prediction.horizon_ms == 50
    finally:
        window.close()


def test_extended_operator_actions_reuse_existing_main_window_handlers(
    qt_application: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    window, _mediator_value, _turret, _bindings, _states = _window(
        qt_application,
        ui_config=replace(
            defaults.ui,
            input=replace(defaults.ui.input, enabled=True),
        ),
    )
    calls: list[str] = []
    monkeypatch.setattr(window, "_toggle_recording", lambda: calls.append("recording"))
    monkeypatch.setattr(window, "_toggle_motor", lambda: calls.append("motor"))
    monkeypatch.setattr(window, "_request_other_mode", lambda: calls.append("mode"))
    monkeypatch.setattr(window, "_emergency_stop", lambda: calls.append("emergency"))
    try:
        for field, expected in (
            ("toggle_recording_activated", "recording"),
            ("toggle_motor_activated", "motor"),
            ("toggle_turret_mode_activated", "mode"),
        ):
            window._handle_operator_input_snapshot(
                OperatorInputSnapshot(
                    timestamp_ns=1_000_000_000 + len(calls),
                    enabled=True,
                    **{field: True},
                )
            )
            assert calls[-1] == expected

        window.toggle_aim_point_selection()
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_100_000_000,
                enabled=True,
                emergency_stop_activated=True,
            )
        )
        assert calls[-1] == "emergency"

        before = list(calls)
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_150_000_000,
                enabled=False,
                toggle_recording_activated=True,
                toggle_motor_activated=True,
                toggle_turret_mode_activated=True,
                emergency_stop_activated=True,
            )
        )
        assert calls == before
    finally:
        window.close()


def test_cycle_camera_binding_uses_visible_camera_cycle_and_exits_aim_mode(
    qt_application: QApplication,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    window, mediator, _turret, _bindings, _states = _window(
        qt_application,
        include_right=True,
        ui_config=replace(
            defaults.ui,
            show_stereo_right_camera=True,
            input=replace(defaults.ui.input, enabled=True),
        ),
    )

    def cycle(timestamp_ns: int) -> None:
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=timestamp_ns,
                enabled=True,
                cycle_camera_activated=True,
            )
        )

    try:
        window.toggle_aim_point_selection()
        assert window._aim_point_selection_active
        cycle(1_000_000_000)
        assert mediator.main_camera is CameraRole.STEREO_LEFT
        assert not window._aim_point_selection_active

        cycle(1_050_000_000)
        assert mediator.main_camera is CameraRole.STEREO_RIGHT
        cycle(1_100_000_000)
        assert mediator.main_camera is CameraRole.OVERVIEW

        window._set_show_stereo_right_camera(False)
        cycle(1_150_000_000)
        assert mediator.main_camera is CameraRole.STEREO_LEFT
        cycle(1_200_000_000)
        assert mediator.main_camera is CameraRole.OVERVIEW
    finally:
        window.close()


def test_operator_tracking_diagnostics_render_typed_axis_state(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application
    )
    operator = window.operator_window
    diagnostics = TrackingEstimatorDiagnostics(
        target=None,
        observation_timestamp_ns=123,
        platform_source=PlatformMotionSource.COMMAND_MODEL,
        x=AxisTrackingEstimate(
            relative_rate_deg_s=1.5,
            platform_rate_deg_s=2.0,
            target_rate_deg_s=3.5,
            fit_rms_deg=0.125,
            sample_count=5,
            actual_span_ms=160.0,
            valid=True,
            invalid_reason=None,
            prediction_offset_deg=0.25,
        ),
        y=AxisTrackingEstimate(
            relative_rate_deg_s=-1.0,
            platform_rate_deg_s=None,
            target_rate_deg_s=None,
            fit_rms_deg=0.5,
            sample_count=5,
            actual_span_ms=160.0,
            valid=False,
            invalid_reason=TrackingEstimateInvalidReason.PLATFORM_UNAVAILABLE,
            prediction_offset_deg=0.0,
        ),
    )

    operator.set_tracking_diagnostics(diagnostics)

    assert operator.platform_source_label.text() == "Platform source: COMMAND_MODEL"
    assert operator.tracking_diagnostic_labels["relative_rate_x"].text() == "1.5 deg/s"
    assert operator.tracking_diagnostic_labels["platform_rate_y"].text() == "—"
    assert operator.tracking_diagnostic_labels["sample_count_x"].text() == "5"
    assert operator.tracking_diagnostic_labels["actual_span_y"].text() == "160 ms"
    assert operator.tracking_diagnostic_labels["validity_x"].text() == "VALID"
    assert (
        operator.tracking_diagnostic_labels["validity_y"].text()
        == "INVALID (platform_unavailable)"
    )
    assert operator.tracking_diagnostic_labels["prediction_offset_x"].text() == "0.25 deg"
    window.close()


def test_operator_fullscreen_button_and_f11_keep_text_synchronized(
    qt_application: QApplication,
) -> None:
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application
    )
    button = window.operator_window.fullscreen_button
    assert button.text() == "Полноэкранный режим: ВЫКЛ"

    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    qt_application.processEvents()
    assert window.isFullScreen()
    assert button.text() == "Полноэкранный режим: ВКЛ"

    QTest.keyClick(window, Qt.Key.Key_F11)
    qt_application.processEvents()
    assert not window.isFullScreen()
    assert button.text() == "Полноэкранный режим: ВЫКЛ"
    window.close()


def test_operator_exit_confirmation_controls_main_window_close(
    qt_application: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, _mediator_value, _turret, _bindings_value, _states = _window(
        qt_application
    )
    operator = window.operator_window
    operator.show()
    monkeypatch.setattr(
        QMessageBox,
        "exec",
        lambda _dialog: QMessageBox.StandardButton.Cancel,
    )
    QTest.mouseClick(operator.exit_button, Qt.MouseButton.LeftButton)
    assert window.isVisible()

    monkeypatch.setattr(
        QMessageBox,
        "exec",
        lambda _dialog: QMessageBox.StandardButton.Yes,
    )
    QTest.mouseClick(operator.exit_button, Qt.MouseButton.LeftButton)
    qt_application.processEvents()
    assert not window.isVisible()


def test_main_window_can_request_fullscreen_at_startup(qt_application: QApplication) -> None:
    mediator, _turret = _mediator()
    window = MainWindow(
        mediator=mediator,
        camera_bindings=_bindings(),
        turret_states=LatestValue(),
        camera_stale_timeout_ms=500,
        aiming_config=mediator.aiming.config,
        apply_aiming_tuning=mediator.aiming.replace_config,
        pid_controller_config=_pid_config(),
        apply_pid_tuning=lambda _config: None,
        stm32_config=load_config(
            Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
        ).turret.stm32,
        apply_motion_limits_tuning=lambda _config: None,
        tracking_control_config=mediator.tracking_estimator.config,
        apply_tracking_control_tuning=lambda _config: None,
        start_timer=False,
        start_fullscreen=True,
    )
    qt_application.processEvents()
    assert window.isFullScreen()
    assert window.state_pump.timer.interval() == 16
    window.close()


def test_recording_button_writes_exact_frame_jsonl_and_selection(
    qt_application: QApplication,
    tmp_path: Path,
) -> None:
    clock = _Clock()
    wall_clock = _WallClock(datetime(2026, 10, 27, 15, 5, 12, tzinfo=UTC))
    runtime = RecordingRuntime(
        tmp_path,
        monotonic_clock_ns=clock,
        wall_clock=wall_clock,
        video_writer_factory=_FakeRecordingWriter,
    )

    def start_recording(
        camera: CameraRole, width: int, height: int
    ) -> RecordingSessionInfo:
        return runtime.start(
            camera=camera,
            width=width,
            height=height,
            nominal_fps=20.0,
            vision_backend="Vt11VisionProcessor",
        )

    window, mediator, _turret, bindings, _turret_states = _window(
        qt_application,
        mode=TurretControlMode.TRACKING,
        clock=clock,
        wall_clock=wall_clock,
        recording_runtime=runtime,
        start_recording=start_recording,
    )
    mediator.accept_camera_session(_session(CameraRole.OVERVIEW, 1))
    first = _result(CameraRole.OVERVIEW, 1, frame_id=1, timestamp_ns=1_000_000_000)
    window._vision_result_accepted(first)

    window.recording_button.click()
    assert runtime.session is not None
    session_dir = runtime.session.paths.session_dir
    assert window.recording_button.text() == "STOP"

    second = _result(CameraRole.OVERVIEW, 1, frame_id=2, timestamp_ns=1_050_000_000)
    diagnostics = _tracking_diagnostics(CameraRole.OVERVIEW, 1, 2)
    bindings[CameraRole.OVERVIEW].tracking_diagnostics.publish(diagnostics)
    window._vision_result_accepted(second)
    window._record_selection_for_pending(second, 51.0, 24.0)

    third = _result(CameraRole.OVERVIEW, 1, frame_id=3, timestamp_ns=1_100_000_000)
    window._vision_result_accepted(third)
    window.recording_button.click()

    lines = [
        json.loads(line)
        for line in (session_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [line["frame"]["frame_id"] for line in lines] == [2, 3]
    assert lines[0]["selection"] == {"point": [51.0, 24.0]}
    assert lines[0]["overlay"]["search_region"] == {
        "kind": "circle",
        "center": [50.0, 25.0],
        "radius_px": 10.0,
    }
    assert lines[1]["selection"] is None
    assert window.recording_button.text() == "REC"
    assert window.recording_time_label.text() == "00:00:00"
    window.close()


def test_operator_input_events_preserve_recording_session_and_frame_correlation(
    qt_application: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[dict[str, object]] = []

    def capture_event(_logger, event_name: str, **fields: object) -> None:
        if event_name == "OPERATOR_INPUT_EVENT":
            events.append(fields)

    monkeypatch.setattr("navmin.ui.main_window.emit_event", capture_event)
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    clock = _Clock()
    runtime = RecordingRuntime(
        tmp_path,
        monotonic_clock_ns=clock,
        video_writer_factory=_FakeRecordingWriter,
    )

    def start_recording(
        camera: CameraRole, width: int, height: int
    ) -> RecordingSessionInfo:
        return runtime.start(
            camera=camera,
            width=width,
            height=height,
            nominal_fps=20.0,
            vision_backend="Vt11VisionProcessor",
        )

    window, mediator, _turret, _bindings_value, _turret_states = _window(
        qt_application,
        mode=TurretControlMode.TRACKING,
        clock=clock,
        ui_config=replace(
            defaults.ui,
            input=replace(defaults.ui.input, enabled=True),
        ),
        recording_runtime=runtime,
        start_recording=start_recording,
    )
    try:
        assert mediator.accept_camera_session(_session(CameraRole.OVERVIEW, 1))
        first = _result(CameraRole.OVERVIEW, 1, frame_id=1)
        assert mediator.accept_vision_result(first)
        window._vision_result_accepted(first)
        window.main_view.set_aim_point((50.0, 25.0), configured=False)
        window.recording_button.click()
        session = runtime.session
        assert session is not None
        session_id = session.paths.session_id

        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_100_000_000,
                enabled=True,
                toggle_control_mode_activated=True,
                connected_joysticks=(("guid-1", "Test stick"),),
            )
        )
        assert runtime.session is session
        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_120_000_000,
                enabled=True,
                connected_joysticks=(),
            )
        )
        assert runtime.session is session

        window._start_input_binding_capture("left", 2)
        assert runtime.session is session
        window.operator_input_runtime.cancel_capture()
        assert runtime.session is session

        window._set_operator_input_config(
            replace(window._ui_config.input, deadzone=0.15)
        )
        assert runtime.session is session

        window._handle_operator_input_snapshot(
            OperatorInputSnapshot(
                timestamp_ns=1_140_000_000,
                enabled=True,
                crosshair_action_activated=True,
            )
        )
        assert runtime.session is session

        mediator._selected_target = TargetRef(CameraRole.OVERVIEW, 1, 7)
        missing = _result(CameraRole.OVERVIEW, 1, frame_id=2, objects=())
        assert mediator.accept_vision_result(missing)
        window._vision_result_accepted(missing)
        assert runtime.session is session
        reacquired = _result(CameraRole.OVERVIEW, 1, frame_id=3)
        assert mediator.accept_vision_result(reacquired)
        window._vision_result_accepted(reacquired)
        assert runtime.session is session

        event_types = [event["event_type"] for event in events]
        assert "joystick_connected" in event_types
        assert "joystick_disconnected" in event_types
        assert "control_mode_changed" in event_types
        assert "binding_capture_started" in event_types
        assert "binding_capture_cancelled" in event_types
        assert "config_changed" in event_types
        assert "crosshair_action" in event_types
        assert all(event["recording_session_id"] == session_id for event in events)
        correlated = next(
            event for event in events if event["event_type"] == "control_mode_changed"
        )
        assert correlated["camera"] == CameraRole.OVERVIEW.value
        assert correlated["generation"] == 1
        assert correlated["frame_id"] == 1
    finally:
        if runtime.state is RecordingState.RECORDING:
            window.recording_button.click()
        window.close()


def test_recording_control_prediction_uses_control_camera_model(
    qt_application: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RecordingRuntime(
        tmp_path,
        video_writer_factory=_FakeRecordingWriter,
    )
    window, mediator, _turret, _bindings_value, _turret_states = _window(
        qt_application,
        mode=TurretControlMode.TRACKING,
        recording_runtime=runtime,
    )
    camera = CameraRole.STEREO_LEFT
    generation = 1
    result = _result(camera, generation, frame_id=9)
    target = TargetRef(camera, generation, 7)
    control = _control_visualization(camera, generation, result.frame.frame_id)
    mediator._selected_target = target
    mediator._tracking_control_visualization = control
    runtime.start(
        camera=camera,
        width=result.frame.image.shape[1],
        height=result.frame.image.shape[0],
        nominal_fps=20.0,
        vision_backend="Vt11VisionProcessor",
    )
    window._recording_camera = camera

    control_model = object()
    seen_models: list[object] = []

    monkeypatch.setattr(
        mediator,
        "control_camera_model",
        lambda requested_camera, requested_generation: (
            control_model
            if (requested_camera, requested_generation) == (camera, generation)
            else None
        ),
    )

    class _Projected:
        observed_px = (50.0, 25.0)
        predicted_px = (55.0, 27.0)

    def _project(_control, model):
        seen_models.append(model)
        return _Projected()

    monkeypatch.setattr("navmin.ui.main_window.project_control_prediction", _project)

    window._recording_accept_result(result, None)

    assert seen_models == [control_model]
    assert window._recording_pending is not None
    assert window._recording_pending.control_prediction is not None
    window._stop_recording()
    window.close()


def test_backlash_calibration_ui_starts_and_cancels_backend(
    qt_application: QApplication,
    tmp_path: Path,
) -> None:
    defaults = load_config(
        Path(__file__).resolve().parents[1] / "config" / "defaults" / "navmin.json"
    )
    runtime = BacklashCalibrationRuntime.load(
        path=tmp_path / "backlash.json",
        axes=defaults.turret.axes,
    )
    states: LatestValue[BacklashCalibrationState] = LatestValue()
    states.publish(
        BacklashCalibrationState(
            phase=BacklashCalibrationPhase.IDLE,
            active=False,
            message="Калибровка люфта не запущена.",
        )
    )
    starts: list[float] = []
    cancels: list[str] = []

    def start(angle: float) -> bool:
        starts.append(angle)
        states.publish(
            BacklashCalibrationState(
                phase=BacklashCalibrationPhase.GYRO_BIAS,
                active=True,
                message="GY-85 bias",
            )
        )
        return True

    def cancel(reason: str) -> None:
        cancels.append(reason)
        states.publish(
            BacklashCalibrationState(
                phase=BacklashCalibrationPhase.CANCELLED,
                active=False,
                message=reason,
                failure_reason=reason,
            )
        )

    window, *_ = _window(
        qt_application,
        backlash_calibration_runtime=runtime,
        backlash_calibration_states=states,
        start_backlash_calibration=start,
        cancel_backlash_calibration=cancel,
        backlash_max_test_angle_deg=10.0,
    )
    assert window.backlash_calibration_window is not None
    assert window.operator_window.backlash_calibration_button.isEnabled()

    window.show_backlash_calibration_window()
    calibration = window.backlash_calibration_window
    calibration.start_button.click()
    calibration.refresh_state()
    assert starts == [pytest.approx(5.0)]
    assert calibration.calibration_active
    assert not calibration.start_button.isEnabled()
    assert calibration.cancel_button.isEnabled()

    calibration.cancel_button.click()
    calibration.refresh_state()
    assert cancels == ["остановлено оператором"]
    assert not calibration.calibration_active
