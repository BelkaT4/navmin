"""Reusable launch boundary for externally composed NavMin dependencies."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from PyQt6.QtWidgets import QApplication

from navmin.backlash_calibration import BacklashCalibrationRuntime
from navmin.backlash_runtime import BacklashCalibrationState
from navmin.concurrency import LatestValue
from navmin.config.models import (
    AimingConfig,
    PidControllerConfig,
    ProcessingScope,
    Stm32Config,
    TrackingControlConfig,
    TrackingVisualizationConfig,
    UiConfig,
    Vt11UiConfig,
)
from navmin.contracts import CameraRole, TurretState
from navmin.core import Mediator
from navmin.diagnostics.live_video_latency_calibration import (
    LiveVideoLatencyCalibrationState,
)
from navmin.imu import ImuCalibrationControls, ImuRuntimeState
from navmin.motion_calibration import MotionCalibrationRuntime, MotionProfile
from navmin.recording import RecordingRuntime, RecordingSessionInfo
from navmin.vision.focus_feedback import (
    FocusFeedbackMode,
    FocusFeedbackState,
)
from navmin.vision.processor import VisionProcessorSelection

from .bridge import CameraUiBinding
from .main_window import MainWindow


def run_ui(
    *,
    mediator: Mediator,
    camera_bindings: Mapping[CameraRole, CameraUiBinding],
    turret_states: LatestValue[TurretState],
    camera_stale_timeout_ms: int,
    aiming_config: AimingConfig,
    apply_aiming_tuning: Callable[[AimingConfig], None],
    pid_controller_config: PidControllerConfig,
    apply_pid_tuning: Callable[[PidControllerConfig], None],
    stm32_config: Stm32Config,
    apply_motion_limits_tuning: Callable[[Stm32Config], None],
    tracking_control_config: TrackingControlConfig,
    apply_tracking_control_tuning: Callable[[TrackingControlConfig], None],
    tracking_visualization_config: TrackingVisualizationConfig,
    ui_config: UiConfig,
    tracking_stereo_left_nominal_hfov_deg: float | None = None,
    tracking_stereo_left_hfov_deg: float | None = None,
    apply_tracking_stereo_left_hfov_deg: Callable[[float], None] | None = None,
    tracking_stereo_right_nominal_hfov_deg: float | None = None,
    tracking_stereo_right_hfov_deg: float | None = None,
    apply_tracking_stereo_right_hfov_deg: Callable[[float], None] | None = None,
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
    vision_processor_selections: Mapping[CameraRole, VisionProcessorSelection] | None = None,
    apply_vision_processor_selection: (
        Callable[[CameraRole, VisionProcessorSelection], None] | None
    ) = None,
    apply_temporary_vision_processor_selection: (
        Callable[[CameraRole, VisionProcessorSelection], None] | None
    ) = None,
    apply_temporary_vision_processing_scope: (
        Callable[[ProcessingScope, CameraRole], None] | None
    ) = None,
    recording_runtime: RecordingRuntime | None = None,
    start_recording: Callable[[CameraRole, int, int], RecordingSessionInfo] | None = None,
    motion_calibration_runtime: MotionCalibrationRuntime | None = None,
    begin_motion_calibration_profile: Callable[[MotionProfile], None] | None = None,
    restore_motion_calibration_profile: Callable[[], None] | None = None,
    video_latency_calibration_states: (
        LatestValue[LiveVideoLatencyCalibrationState] | None
    ) = None,
    start_video_latency_calibration: Callable[[], bool] | None = None,
    cancel_video_latency_calibration: Callable[[], None] | None = None,
    backlash_calibration_runtime: BacklashCalibrationRuntime | None = None,
    backlash_calibration_states: LatestValue[BacklashCalibrationState] | None = None,
    start_backlash_calibration: Callable[[float], bool] | None = None,
    cancel_backlash_calibration: Callable[[str], None] | None = None,
    backlash_max_test_angle_deg: float | None = None,
    persist_tracking_visualization: (
        Callable[[TrackingVisualizationConfig], None] | None
    ) = None,
    imu_states: LatestValue[ImuRuntimeState] | None = None,
    imu_controls: ImuCalibrationControls | None = None,
    show_diagnostic_clock: bool = False,
    pi_camera_settings_controller=None,
    argv: Sequence[str] = (),
) -> int:
    """Run only the Qt UI; application composition owns all workers."""
    application = QApplication.instance()
    if application is None:
        application = QApplication(list(argv))
    window = MainWindow(
        mediator=mediator,
        camera_bindings=camera_bindings,
        turret_states=turret_states,
        camera_stale_timeout_ms=camera_stale_timeout_ms,
        aiming_config=aiming_config,
        apply_aiming_tuning=apply_aiming_tuning,
        pid_controller_config=pid_controller_config,
        apply_pid_tuning=apply_pid_tuning,
        stm32_config=stm32_config,
        apply_motion_limits_tuning=apply_motion_limits_tuning,
        tracking_control_config=tracking_control_config,
        apply_tracking_control_tuning=apply_tracking_control_tuning,
        tracking_stereo_left_nominal_hfov_deg=tracking_stereo_left_nominal_hfov_deg,
        tracking_stereo_left_hfov_deg=tracking_stereo_left_hfov_deg,
        apply_tracking_stereo_left_hfov_deg=apply_tracking_stereo_left_hfov_deg,
        tracking_stereo_right_nominal_hfov_deg=tracking_stereo_right_nominal_hfov_deg,
        tracking_stereo_right_hfov_deg=tracking_stereo_right_hfov_deg,
        apply_tracking_stereo_right_hfov_deg=apply_tracking_stereo_right_hfov_deg,
        tracking_visualization_config=tracking_visualization_config,
        ui_config=ui_config,
        persist_ui_config=persist_ui_config,
        apply_vt11_ui_config=apply_vt11_ui_config,
        vision_processing_scope=vision_processing_scope,
        apply_vision_processing_scope=apply_vision_processing_scope,
        focus_feedback_state_provider=focus_feedback_state_provider,
        set_focus_feedback_mode=set_focus_feedback_mode,
        vision_processor_selections=vision_processor_selections,
        apply_vision_processor_selection=apply_vision_processor_selection,
        apply_temporary_vision_processor_selection=apply_temporary_vision_processor_selection,
        apply_temporary_vision_processing_scope=apply_temporary_vision_processing_scope,
        recording_runtime=recording_runtime,
        start_recording=start_recording,
        motion_calibration_runtime=motion_calibration_runtime,
        begin_motion_calibration_profile=begin_motion_calibration_profile,
        restore_motion_calibration_profile=restore_motion_calibration_profile,
        video_latency_calibration_states=video_latency_calibration_states,
        start_video_latency_calibration=start_video_latency_calibration,
        cancel_video_latency_calibration=cancel_video_latency_calibration,
        backlash_calibration_runtime=backlash_calibration_runtime,
        backlash_calibration_states=backlash_calibration_states,
        start_backlash_calibration=start_backlash_calibration,
        cancel_backlash_calibration=cancel_backlash_calibration,
        backlash_max_test_angle_deg=backlash_max_test_angle_deg,
        persist_tracking_visualization=persist_tracking_visualization,
        imu_states=imu_states,
        imu_controls=imu_controls,
        show_diagnostic_clock=show_diagnostic_clock,
        pi_camera_settings_controller=pi_camera_settings_controller,
    )
    window.showFullScreen()
    return application.exec()


__all__ = ["run_ui"]
