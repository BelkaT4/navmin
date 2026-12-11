"""Shared production application composition and owned worker lifecycle."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from navmin.backlash_calibration import (
    BacklashCalibrationRuntime,
    recommended_max_test_angle_deg,
)
from navmin.backlash_runtime import (
    BacklashCalibrationController,
    BacklashCalibrationState,
)
from navmin.calibration import (
    OverviewCalibration,
    StereoCalibration,
    stereo_left_horizontal_fov_deg,
    stereo_right_horizontal_fov_deg,
)
from navmin.concurrency import LatestValue
from navmin.config.models import (
    AimingConfig,
    AppConfig,
    PidControllerConfig,
    ProcessingScope,
    RtpJpegSourceConfig,
    StereoDistanceMethod,
    Stm32Config,
    TrackingControlConfig,
    TrackingVisualizationConfig,
    TurretConfig,
    UiConfig,
    Vt11UiConfig,
)
from navmin.contracts import (
    CameraRole,
    CameraSessionStarted,
    ConfigUpdate,
    FramePacket,
    TurretState,
)
from navmin.core import DistanceMeasurementMode, Mediator
from navmin.diagnostic_logging import emit_event
from navmin.diagnostics.live_video_latency_calibration import (
    InRuntimeVideoLatencyCalibration,
    LiveVideoLatencyCalibrationResult,
    LiveVideoLatencyCalibrationState,
)
from navmin.diagnostics.stereo_runtime import (
    StereoDiagnosticsReporter,
    StereoRuntimeDiagnostics,
)
from navmin.imu import (
    ImuCalibration,
    ImuCalibrationControls,
    ImuRuntime,
    ImuRuntimeState,
)
from navmin.motion_calibration import (
    MotionCalibrationRuntime,
    MotionProfile,
    calibration_identity,
)
from navmin.recording import (
    RecordingRuntime,
    RecordingSessionInfo,
    RecordingSessionStatus,
    RecordingState,
)
from navmin.turret.worker import TransportFactory, TurretWorker
from navmin.ui.bridge import CameraUiBinding
from navmin.vision.camera_source import create_camera_source
from navmin.vision.camera_worker import CameraWorker, SourceFactory, build_camera_worker
from navmin.vision.focus_buzzer import (
    FocusBuzzerFeedbackSink,
    FocusBuzzerTransport,
)
from navmin.vision.focus_feedback import (
    FocusFeedbackMode,
    FocusFeedbackRuntime,
    FocusFeedbackState,
)
from navmin.vision.gstreamer_source import (
    GStreamerRtpJpegSource,
    GStreamerRtspSource,
    initialize_gstreamer_runtime,
)
from navmin.vision.opencv_runtime import configure_opencv_threads
from navmin.vision.pipeline import (
    CorrectedFrameSink,
    build_precorrected_working_frame_corrector,
    overview_corrector,
    stereo_left_corrector,
    stereo_right_corrector,
)
from navmin.vision.processor import VisionProcessorSelection, VisionRuntimeSettings
from navmin.vision.stereo_distance_worker import StereoDistanceWorker
from navmin.vision.stereo_pairing import StereoPairer
from navmin.vision.stereo_target_join import (
    StereoPairingKind,
    StereoPairingTargetJoinSink,
    StereoTargetJoiner,
)
from navmin.vision.stereo_timestamp_pairing import TimestampStereoPairer

LOGGER = logging.getLogger(__name__)

_DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 2.0
_OVERVIEW_COMPONENT = "Overview CameraWorker"
_STEREO_LEFT_COMPONENT = "Stereo Left CameraWorker"
_STEREO_RIGHT_COMPONENT = "Stereo Right CameraWorker"
_STEREO_DISTANCE_COMPONENT = "Stereo Distance Worker"
_STEREO_DIAGNOSTICS_COMPONENT = "Stereo Diagnostics Reporter"
_TURRET_COMPONENT = "TurretWorker"
_IMU_COMPONENT = "IMU Runtime"
_BACKLASH_CALIBRATION_COMPONENT = "Backlash Calibration Controller"


def _runtime_camera_corrector(
    *,
    camera: CameraRole,
    camera_config,
    source_factory: SourceFactory,
    overview_calibration: OverviewCalibration | None = None,
    stereo_calibration: StereoCalibration | None = None,
):
    """Select the working-frame boundary for one application camera.

    The standard production RTP/JPEG source is the Raspberry contract: pixels are
    already distortion-corrected (and stereo pixels are already rectified).  Test,
    synthetic, playback, and other injected sources keep the established PC-side
    OpenCV correction path.  RTSP also remains PC-corrected.
    """
    if (
        source_factory is create_camera_source
        and isinstance(camera_config.source, RtpJpegSourceConfig)
    ):
        return build_precorrected_working_frame_corrector(
            camera,
            overview_calibration=overview_calibration,
            stereo_calibration=stereo_calibration,
        )
    if camera is CameraRole.OVERVIEW:
        if overview_calibration is None:
            raise ValueError("Overview calibration is required")
        return overview_corrector(overview_calibration)
    if camera is CameraRole.STEREO_LEFT:
        if stereo_calibration is None:
            raise ValueError("Stereo calibration is required")
        return stereo_left_corrector(stereo_calibration)
    if camera is CameraRole.STEREO_RIGHT:
        if stereo_calibration is None:
            raise ValueError("Stereo calibration is required")
        return stereo_right_corrector(stereo_calibration)
    raise ValueError(f"unsupported camera role: {camera.value}")


class _CorrectedFrameSinkFanout:
    """Forward corrected-frame boundaries to multiple cheap synchronous sinks."""

    def __init__(self, *sinks: CorrectedFrameSink | None) -> None:
        self._sinks = tuple(sink for sink in sinks if sink is not None)

    def on_camera_session_started(self, session: CameraSessionStarted) -> None:
        for sink in self._sinks:
            sink.on_camera_session_started(session)

    def on_corrected_frame(self, frame: FramePacket) -> None:
        for sink in self._sinks:
            sink.on_corrected_frame(frame)


@dataclass(frozen=True)
class ApplicationFactories:
    """Narrow hardware-boundary seams; defaults retain production transports."""

    overview_source_factory: SourceFactory = create_camera_source
    stereo_left_source_factory: SourceFactory = create_camera_source
    stereo_right_source_factory: SourceFactory = create_camera_source
    turret_transport_factory: TransportFactory | None = None
    imu_runtime_factory: Callable[..., ImuRuntime] = ImuRuntime
    recording_runtime_factory: Callable[[Path], RecordingRuntime] = RecordingRuntime
    focus_buzzer_transport_factory: Callable[[], FocusBuzzerTransport] = (
        FocusBuzzerTransport
    )


@dataclass(frozen=True)
class UiRuntimeDependencies:
    """Complete dependency surface consumed by :func:`navmin.ui.run_ui`."""

    mediator: Mediator
    camera_bindings: Mapping[CameraRole, CameraUiBinding]
    turret_states: LatestValue[TurretState]
    imu_states: LatestValue[ImuRuntimeState] | None
    imu_controls: ImuCalibrationControls | None
    camera_stale_timeout_ms: int
    aiming_config: AimingConfig
    apply_aiming_tuning: Callable[[AimingConfig], None]
    pid_controller_config: PidControllerConfig
    apply_pid_tuning: Callable[[PidControllerConfig], None]
    stm32_config: Stm32Config
    apply_motion_limits_tuning: Callable[[Stm32Config], None]
    tracking_control_config: TrackingControlConfig
    apply_tracking_control_tuning: Callable[[TrackingControlConfig], None]
    tracking_visualization_config: TrackingVisualizationConfig
    ui_config: UiConfig
    apply_vt11_ui_config: Callable[[Vt11UiConfig], None]
    vision_processing_scope: ProcessingScope
    apply_vision_processing_scope: Callable[[ProcessingScope, CameraRole], None]
    focus_feedback_state_provider: Callable[[], FocusFeedbackState] | None = None
    set_focus_feedback_mode: (
        Callable[[FocusFeedbackMode], FocusFeedbackState] | None
    ) = None
    tracking_stereo_left_nominal_hfov_deg: float | None = None
    tracking_stereo_left_hfov_deg: float | None = None
    apply_tracking_stereo_left_hfov_deg: Callable[[float], None] | None = None
    tracking_stereo_right_nominal_hfov_deg: float | None = None
    tracking_stereo_right_hfov_deg: float | None = None
    apply_tracking_stereo_right_hfov_deg: Callable[[float], None] | None = None
    vision_processor_selections: Mapping[CameraRole, VisionProcessorSelection] | None = None
    apply_vision_processor_selection: (
        Callable[[CameraRole, VisionProcessorSelection], None] | None
    ) = None
    recording_runtime: RecordingRuntime | None = None
    start_recording: Callable[[CameraRole, int, int], RecordingSessionInfo] | None = None
    motion_calibration_runtime: MotionCalibrationRuntime | None = None
    begin_motion_calibration_profile: Callable[[MotionProfile], None] | None = None
    restore_motion_calibration_profile: Callable[[], None] | None = None
    video_latency_calibration_states: (
        LatestValue[LiveVideoLatencyCalibrationState] | None
    ) = None
    start_video_latency_calibration: Callable[[], bool] | None = None
    cancel_video_latency_calibration: Callable[[], None] | None = None
    backlash_calibration_runtime: BacklashCalibrationRuntime | None = None
    backlash_calibration_states: LatestValue[BacklashCalibrationState] | None = None
    start_backlash_calibration: Callable[[float], bool] | None = None
    cancel_backlash_calibration: Callable[[str], None] | None = None
    backlash_max_test_angle_deg: float | None = None
    stereo_point_probe: Callable[[float, float], float | None] | None = None


@dataclass(frozen=True)
class ApplicationShutdownFailure:
    component: str
    error: Exception


class ApplicationShutdownError(RuntimeError):
    """One or more owned workers failed their bounded shutdown boundary."""

    def __init__(self, failures: tuple[ApplicationShutdownFailure, ...]) -> None:
        if not failures:
            raise ValueError("failures must not be empty")
        self.failures = failures
        details = "; ".join(
            f"{failure.component}: {failure.error}" for failure in failures
        )
        super().__init__(f"application shutdown failed: {details}")


class ApplicationRuntime:
    """Own cameras, optional IMU/Stereo helpers, Turret, and Mediator."""

    def __init__(
        self,
        *,
        overview_worker: CameraWorker,
        stereo_left_worker: CameraWorker,
        stereo_right_worker: CameraWorker | None,
        stereo_pairer: StereoPairer | None,
        stereo_timestamp_pairer: TimestampStereoPairer | None,
        stereo_target_joiner: StereoTargetJoiner | None,
        stereo_distance_worker: StereoDistanceWorker | None,
        stereo_diagnostics_reporter: StereoDiagnosticsReporter | None,
        focus_feedback_runtime: FocusFeedbackRuntime,
        focus_buzzer_transport: FocusBuzzerTransport,
        imu_runtime: ImuRuntime | None,
        backlash_calibration_runtime: BacklashCalibrationRuntime,
        backlash_calibration_controller: BacklashCalibrationController | None,
        turret_worker: TurretWorker,
        mediator: Mediator,
        camera_stale_timeout_ms: int,
        turret_config: TurretConfig,
        tracking_control_config: TrackingControlConfig,
        tracking_visualization_config: TrackingVisualizationConfig,
        ui_config: UiConfig,
        motion_calibration_runtime: MotionCalibrationRuntime,
        recording_runtime: RecordingRuntime | None = None,
        vision_processor_selections: Mapping[CameraRole, VisionProcessorSelection] | None = None,
        vision_processing_enabled: Mapping[CameraRole, bool] | None = None,
        vision_processing_scope: ProcessingScope = ProcessingScope.MAIN_AND_PREVIEW,
    ) -> None:
        if not isinstance(turret_config, TurretConfig):
            raise TypeError("turret_config must be TurretConfig")
        if not isinstance(tracking_control_config, TrackingControlConfig):
            raise TypeError("tracking_control_config must be TrackingControlConfig")
        if not isinstance(tracking_visualization_config, TrackingVisualizationConfig):
            raise TypeError(
                "tracking_visualization_config must be TrackingVisualizationConfig"
            )
        if not isinstance(ui_config, UiConfig):
            raise TypeError("ui_config must be UiConfig")
        if recording_runtime is not None and not isinstance(recording_runtime, RecordingRuntime):
            raise TypeError("recording_runtime must be RecordingRuntime")
        if not isinstance(vision_processing_scope, ProcessingScope):
            raise TypeError("vision_processing_scope must be ProcessingScope")
        self.overview_worker = overview_worker
        self.stereo_left_worker = stereo_left_worker
        self.stereo_right_worker = stereo_right_worker
        self.stereo_pairer = stereo_pairer
        self.stereo_timestamp_pairer = stereo_timestamp_pairer
        self.stereo_target_joiner = stereo_target_joiner
        self.stereo_distance_worker = stereo_distance_worker
        self.stereo_diagnostics_reporter = stereo_diagnostics_reporter
        if not isinstance(focus_feedback_runtime, FocusFeedbackRuntime):
            raise TypeError("focus_feedback_runtime must be FocusFeedbackRuntime")
        self.focus_feedback_runtime = focus_feedback_runtime
        if not isinstance(focus_buzzer_transport, FocusBuzzerTransport):
            raise TypeError("focus_buzzer_transport must be FocusBuzzerTransport")
        self.focus_buzzer_transport = focus_buzzer_transport
        self.imu_runtime = imu_runtime
        self.backlash_calibration_runtime = backlash_calibration_runtime
        self.backlash_calibration_controller = backlash_calibration_controller
        self.turret_worker = turret_worker
        self.mediator = mediator
        self.recording_runtime = recording_runtime or RecordingRuntime(Path("recordings"))
        self.motion_calibration_runtime = motion_calibration_runtime
        self._runtime_vision_processor_selections = (
            {}
            if vision_processor_selections is None
            else dict(vision_processor_selections)
        )
        self._vision_processor_selections = MappingProxyType(
            self._runtime_vision_processor_selections
        )
        self.camera_stale_timeout_ms = camera_stale_timeout_ms
        self._runtime_turret_config = turret_config
        self._turret_config_revision = 0
        self._pre_calibration_turret_config: TurretConfig | None = None
        self._runtime_tracking_control_config = tracking_control_config
        self._tracking_tuning_revision = 0
        self._aiming_tuning_revision = 0
        self._vision_processor_revision = 0
        self._runtime_vt11_ui_config = ui_config.vt11
        self._vision_runtime_revision = 0

        camera_workers = {
            CameraRole.OVERVIEW: overview_worker,
            CameraRole.STEREO_LEFT: stereo_left_worker,
        }
        if stereo_right_worker is not None:
            camera_workers[CameraRole.STEREO_RIGHT] = stereo_right_worker
        self._camera_workers = MappingProxyType(camera_workers)
        base_processing = (
            {camera: True for camera in camera_workers}
            if vision_processing_enabled is None
            else dict(vision_processing_enabled)
        )
        if set(base_processing) != set(camera_workers):
            raise ValueError(
                "vision_processing_enabled must match available camera workers"
            )
        self._base_vision_processing_enabled = MappingProxyType(base_processing)
        self._vision_processing_scope = vision_processing_scope
        self.apply_vision_processing_scope(
            vision_processing_scope,
            mediator.main_camera,
        )
        camera_bindings = {
            CameraRole.OVERVIEW: self._binding(overview_worker),
            CameraRole.STEREO_LEFT: self._binding(stereo_left_worker),
        }
        if stereo_right_worker is not None:
            camera_bindings[CameraRole.STEREO_RIGHT] = self._binding(stereo_right_worker)
        self._camera_bindings = MappingProxyType(camera_bindings)
        self.video_latency_calibration_runtime = InRuntimeVideoLatencyCalibration(
            overview_results=overview_worker.pipeline.latest_result,
            camera_model_provider=lambda generation: mediator.session_gate.camera_model(
                CameraRole.OVERVIEW, generation
            ),
            turret=turret_worker,
            configured_video_latency_ms=(
                tracking_control_config.platform_motion.video_latency_ms
            ),
        )
        calibration_available = (
            not turret_config.emulate_stm32
            and mediator.camera_motion_control_allowed(CameraRole.OVERVIEW)
        )
        self._video_latency_calibration_available = calibration_available
        self._ui_dependencies = UiRuntimeDependencies(
            mediator=mediator,
            camera_bindings=self._camera_bindings,
            turret_states=turret_worker.state_updates,
            imu_states=self.imu_states,
            imu_controls=self.imu_runtime,
            camera_stale_timeout_ms=camera_stale_timeout_ms,
            aiming_config=mediator.aiming.config,
            apply_aiming_tuning=self.apply_aiming_tuning,
            pid_controller_config=turret_config.controller,
            apply_pid_tuning=self.apply_pid_tuning,
            stm32_config=turret_config.stm32,
            apply_motion_limits_tuning=self.apply_motion_limits_tuning,
            tracking_control_config=tracking_control_config,
            apply_tracking_control_tuning=self.apply_tracking_control_tuning,
            tracking_stereo_left_nominal_hfov_deg=(
                mediator.tracking_stereo_left_nominal_hfov_deg
            ),
            tracking_stereo_left_hfov_deg=(
                mediator.tracking_stereo_left_hfov_deg
            ),
            apply_tracking_stereo_left_hfov_deg=(
                mediator.set_tracking_stereo_left_hfov_deg
            ),
            tracking_stereo_right_nominal_hfov_deg=(
                mediator.tracking_stereo_right_nominal_hfov_deg
            ),
            tracking_stereo_right_hfov_deg=(
                mediator.tracking_stereo_right_hfov_deg
            ),
            apply_tracking_stereo_right_hfov_deg=(
                mediator.set_tracking_stereo_right_hfov_deg
            ),
            tracking_visualization_config=tracking_visualization_config,
            ui_config=ui_config,
            apply_vt11_ui_config=self.apply_vt11_ui_config,
            vision_processing_scope=vision_processing_scope,
            apply_vision_processing_scope=self.apply_vision_processing_scope,
            focus_feedback_state_provider=self.focus_feedback_state,
            set_focus_feedback_mode=self.set_focus_feedback_mode,
            vision_processor_selections=self._vision_processor_selections,
            apply_vision_processor_selection=self.apply_vision_processor_selection,
            recording_runtime=self.recording_runtime,
            start_recording=self.start_recording,
            motion_calibration_runtime=self.motion_calibration_runtime,
            begin_motion_calibration_profile=self.begin_motion_calibration_profile,
            restore_motion_calibration_profile=self.restore_motion_calibration_profile,
            video_latency_calibration_states=(
                self.video_latency_calibration_runtime.state_updates
                if calibration_available
                else None
            ),
            start_video_latency_calibration=(
                self.start_video_latency_calibration
                if calibration_available
                else None
            ),
            cancel_video_latency_calibration=(
                self.cancel_video_latency_calibration
                if calibration_available
                else None
            ),
            backlash_calibration_runtime=self.backlash_calibration_runtime,
            backlash_calibration_states=(
                None
                if self.backlash_calibration_controller is None
                else self.backlash_calibration_controller.state_updates
            ),
            start_backlash_calibration=(
                None
                if self.backlash_calibration_controller is None
                else self.backlash_calibration_controller.begin
            ),
            cancel_backlash_calibration=(
                None
                if self.backlash_calibration_controller is None
                else self.backlash_calibration_controller.cancel
            ),
            backlash_max_test_angle_deg=recommended_max_test_angle_deg(
                turret_config.axes
            ),
            stereo_point_probe=self.diagnose_stereo_point,
        )
        self._active_components: set[str] = set()
        self._start_attempted = False
        self._shutdown_complete = False

    @property
    def camera_workers(self) -> Mapping[CameraRole, CameraWorker]:
        return self._camera_workers

    @property
    def camera_bindings(self) -> Mapping[CameraRole, CameraUiBinding]:
        return self._camera_bindings

    @property
    def turret_states(self) -> LatestValue[TurretState]:
        return self.turret_worker.state_updates

    @property
    def imu_states(self) -> LatestValue[ImuRuntimeState] | None:
        return None if self.imu_runtime is None else self.imu_runtime.state_updates

    @property
    def ui_dependencies(self) -> UiRuntimeDependencies:
        return self._ui_dependencies

    def diagnose_stereo_point(self, x_px: float, y_px: float) -> float | None:
        """Measure one clicked Stereo Left point using the latest stereo pair."""
        pair = None
        if self.stereo_pairer is not None:
            pair = self.stereo_pairer.latest_pair
        if pair is None and self.stereo_timestamp_pairer is not None:
            pair = self.stereo_timestamp_pairer.latest_pair
        if pair is None:
            return None
        from navmin.vision.stereo_distance import (
            StereoDistanceFailure,
            StereoSgbmSettings,
            compute_sgbm_disparity,
            reproject_disparity_point,
        )
        disparity = compute_sgbm_disparity(
            pair.left.image, pair.right.image, StereoSgbmSettings()
        )
        xi, yi = int(round(x_px)), int(round(y_px))
        if yi < 0 or xi < 0 or yi >= disparity.shape[0] or xi >= disparity.shape[1]:
            return None
        samples = [
            float(disparity[y, x])
            for y in range(max(0, yi - 4), min(disparity.shape[0], yi + 5))
            for x in range(max(0, xi - 4), min(disparity.shape[1], xi + 5))
            if math.isfinite(float(disparity[y, x])) and float(disparity[y, x]) > 0.0
        ]
        if not samples:
            return None
        point = reproject_disparity_point(
            self.stereo_calibration,
            x_px=x_px,
            y_px=y_px,
            disparity_px=sorted(samples)[len(samples) // 2],
            length_scale_to_m=self.stereo_calibration.length_scale_to_m,
        )
        return None if isinstance(point, StereoDistanceFailure) else point.distance_m

    def focus_feedback_state(self) -> FocusFeedbackState:
        """Return the current optical-focus feedback state for UI presentation."""
        return self.focus_feedback_runtime.state

    def set_focus_feedback_mode(
        self, mode: FocusFeedbackMode
    ) -> FocusFeedbackState:
        """Apply one mutually-exclusive manual focus feedback mode."""
        return self.focus_feedback_runtime.set_mode(mode)

    def start_recording(
        self,
        camera: CameraRole,
        width: int,
        height: int,
    ) -> RecordingSessionInfo:
        """Start one recording bound to the selected displayed camera."""
        if camera not in self._camera_bindings:
            raise ValueError(f"camera is not recordable from the operator UI: {camera.value}")
        if width <= 0 or height <= 0:
            raise ValueError("recording dimensions must be positive")
        diagnostics = self._camera_workers[camera].pipeline.diagnostics
        nominal_fps = diagnostics.received_fps
        if nominal_fps is None or not math.isfinite(nominal_fps) or nominal_fps <= 0.0:
            nominal_fps = 20.0
        selection = self._runtime_vision_processor_selections.get(camera)
        vision_backend = "unknown" if selection is None else selection.class_name
        return self.recording_runtime.start(
            camera=camera,
            width=width,
            height=height,
            nominal_fps=float(nominal_fps),
            vision_backend=vision_backend,
        )

    def apply_aiming_tuning(self, config: AimingConfig) -> None:
        """Apply one dynamic aiming snapshot without restarting camera workers."""
        if not isinstance(config, AimingConfig):
            raise TypeError("config must be AimingConfig")
        old_config = self.mediator.aiming.config
        self.mediator.aiming.replace_config(config)
        self._aiming_tuning_revision += 1
        LOGGER.info("Aiming runtime update applied")
        emit_event(
            LOGGER,
            "CONFIG_CHANGE",
            source_instance="application:runtime_config",
            revision=self._aiming_tuning_revision,
            owner="core.aiming",
            parameter="aiming",
            old_value=old_config,
            new_value=config,
            apply_result="applied",
            reason=None,
        )

    def apply_motion_limits_tuning(self, config: Stm32Config) -> None:
        """Queue a temporary speed/acceleration-only Turret config update."""
        if self.video_latency_calibration_runtime.active:
            raise RuntimeError(
                "motion limits are unavailable during video latency calibration"
            )
        if self._pre_calibration_turret_config is not None:
            raise RuntimeError("motion limits are unavailable during motion calibration")
        if not isinstance(config, Stm32Config):
            raise TypeError("config must be Stm32Config")
        current = self._runtime_turret_config.stm32
        if config.velocity_watchdog_timeout_ms != current.velocity_watchdog_timeout_ms:
            raise ValueError("velocity watchdog is not editable from the operator UI")
        for name in (
            "max_speed_x_deg_s",
            "max_speed_y_deg_s",
            "acceleration_x_deg_s2",
            "acceleration_y_deg_s2",
        ):
            value = getattr(config, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{name} must be a number")
            numeric = float(value)
            if not math.isfinite(numeric) or numeric <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")
        next_revision = self._turret_config_revision + 1
        old_config = self._runtime_turret_config.stm32
        next_turret_config = replace(self._runtime_turret_config, stm32=config)
        self.turret_worker.submit_config_update(
            ConfigUpdate(revision=next_revision, config=next_turret_config)
        )
        self._runtime_turret_config = next_turret_config
        self._turret_config_revision = next_revision
        LOGGER.info(
            "Motion limits update queued revision=%d speed=(%g,%g) acceleration=(%g,%g)",
            next_revision,
            config.max_speed_x_deg_s,
            config.max_speed_y_deg_s,
            config.acceleration_x_deg_s2,
            config.acceleration_y_deg_s2,
        )
        emit_event(
            LOGGER,
            "CONFIG_CHANGE",
            source_instance="application:runtime_config",
            revision=next_revision,
            owner="turret.stm32",
            parameter="turret.stm32.motion_limits",
            old_value=old_config,
            new_value=config,
            apply_result="queued",
            reason=None,
        )

    def apply_vision_processor_selection(
        self,
        camera: CameraRole,
        selection: VisionProcessorSelection,
    ) -> None:
        """Queue one camera-owner processor/profile switch for a new generation."""
        if not isinstance(camera, CameraRole):
            raise TypeError("camera must be CameraRole")
        if not isinstance(selection, VisionProcessorSelection):
            raise TypeError("selection must be VisionProcessorSelection")
        worker = self._camera_workers.get(camera)
        if worker is None:
            raise ValueError(f"camera is not enabled: {camera.value}")
        old_selection = self._runtime_vision_processor_selections.get(camera)
        worker.submit_processor_selection(selection)
        self._runtime_vision_processor_selections[camera] = selection
        self._vision_processor_revision += 1
        LOGGER.info(
            "Vision processor update queued camera=%s class=%s profile=%s "
            "experimental_rev6=%s",
            camera.value,
            selection.class_name,
            selection.profile_name,
            selection.experimental_rev6,
        )
        emit_event(
            LOGGER,
            "CONFIG_CHANGE",
            source_instance="application:runtime_config",
            revision=self._vision_processor_revision,
            owner=f"vision.{camera.value}",
            parameter="vision.processor_selection",
            old_value=old_selection,
            new_value=selection,
            apply_result="queued",
            reason=None,
        )

    def apply_vision_processing_scope(
        self,
        scope: ProcessingScope,
        main_camera: CameraRole,
    ) -> None:
        """Apply the existing Vision processing scope without restarting streams."""
        if not isinstance(scope, ProcessingScope):
            raise TypeError("scope must be ProcessingScope")
        if not isinstance(main_camera, CameraRole):
            raise TypeError("main_camera must be CameraRole")
        if main_camera not in self._camera_workers:
            raise ValueError("main_camera must be an available camera worker")
        self._vision_processing_scope = scope
        for camera, worker in self._camera_workers.items():
            worker.pipeline.set_processing_enabled(
                self._base_vision_processing_enabled[camera]
                and (
                    scope is ProcessingScope.MAIN_AND_PREVIEW
                    or camera is main_camera
                )
            )
        LOGGER.info(
            "Vision processing scope applied scope=%s main_camera=%s",
            scope.value,
            main_camera.value,
        )

    def apply_vt11_ui_config(self, config: Vt11UiConfig) -> None:
        """Apply persisted VT11 observation settings at their proper lifecycle boundary."""
        if not isinstance(config, Vt11UiConfig):
            raise TypeError("config must be Vt11UiConfig")
        previous = self._runtime_vt11_ui_config
        self._runtime_vt11_ui_config = config

        if config.experimental_rev6 != previous.experimental_rev6:
            for camera, selection in tuple(
                self._runtime_vision_processor_selections.items()
            ):
                if (
                    selection.class_name == "Vt11VisionProcessor"
                    and selection.profile_name == "day"
                ):
                    self.apply_vision_processor_selection(
                        camera,
                        replace(
                            selection,
                            experimental_rev6=config.experimental_rev6,
                        ),
                    )
            LOGGER.info(
                "VT11 REV6 update queued enabled=%s; active DAY sessions restart",
                config.experimental_rev6,
            )

        if config.low_light_blur_mode == previous.low_light_blur_mode:
            return
        self._vision_runtime_revision += 1
        update = ConfigUpdate(
            revision=self._vision_runtime_revision,
            config=VisionRuntimeSettings(
                low_light_blur_mode=config.low_light_blur_mode
            ),
        )
        for worker in self._camera_workers.values():
            worker.submit_runtime_settings(update)
        LOGGER.info(
            "VT11 low-light/blur update queued revision=%d enabled=%s",
            self._vision_runtime_revision,
            config.low_light_blur_mode,
        )

    def apply_pid_tuning(self, config: PidControllerConfig) -> None:
        """Queue a temporary PID-only runtime config update for Turret."""
        if self.video_latency_calibration_runtime.active:
            raise RuntimeError(
                "PID tuning is unavailable during video latency calibration"
            )
        if self._pre_calibration_turret_config is not None:
            raise RuntimeError("PID tuning is unavailable during motion calibration")
        self._validate_pid_tuning(config)
        next_revision = self._turret_config_revision + 1
        old_config = self._runtime_turret_config.controller
        next_turret_config = replace(self._runtime_turret_config, controller=config)
        self.turret_worker.submit_config_update(
            ConfigUpdate(revision=next_revision, config=next_turret_config)
        )
        self._runtime_turret_config = next_turret_config
        self._turret_config_revision = next_revision
        LOGGER.info(
            "PID tuning update queued revision=%d "
            "x=(kp=%g, ki=%g, kd=%g, i_max=%s) "
            "y=(kp=%g, ki=%g, kd=%g, i_max=%s)",
            next_revision,
            config.pid_kp_x,
            config.pid_ki_x,
            config.pid_kd_x,
            config.pid_integral_limit_x_deg_s,
            config.pid_kp_y,
            config.pid_ki_y,
            config.pid_kd_y,
            config.pid_integral_limit_y_deg_s,
        )
        emit_event(
            LOGGER,
            "CONFIG_CHANGE",
            source_instance="application:runtime_config",
            revision=next_revision,
            owner="turret.controller",
            parameter="turret.controller.pid",
            old_value=old_config,
            new_value=config,
            apply_result="queued",
            reason=None,
        )

    def begin_motion_calibration_profile(self, profile: MotionProfile) -> None:
        """Queue a bounded temporary STM32 profile for one calibration session."""
        if not isinstance(profile, MotionProfile):
            raise TypeError("profile must be MotionProfile")
        if self.video_latency_calibration_runtime.active:
            raise RuntimeError(
                "motion calibration is unavailable during video latency calibration"
            )
        if self._pre_calibration_turret_config is not None:
            raise RuntimeError("motion calibration profile is already active")
        current = self._runtime_turret_config
        stm32 = current.stm32
        if profile.max_speed_deg_s > min(
            stm32.max_speed_x_deg_s, stm32.max_speed_y_deg_s
        ):
            raise ValueError("calibration speed exceeds the current hardware limit")
        if profile.acceleration_deg_s2 > min(
            stm32.acceleration_x_deg_s2, stm32.acceleration_y_deg_s2
        ):
            raise ValueError(
                "calibration acceleration exceeds the current hardware limit"
            )
        temporary = replace(
            current,
            stm32=replace(
                stm32,
                max_speed_x_deg_s=profile.max_speed_deg_s,
                max_speed_y_deg_s=profile.max_speed_deg_s,
                acceleration_x_deg_s2=profile.acceleration_deg_s2,
                acceleration_y_deg_s2=profile.acceleration_deg_s2,
            ),
        )
        next_revision = self._turret_config_revision + 1
        self.turret_worker.submit_config_update(
            ConfigUpdate(revision=next_revision, config=temporary)
        )
        self._pre_calibration_turret_config = current
        self._runtime_turret_config = temporary
        self._turret_config_revision = next_revision

    def restore_motion_calibration_profile(self) -> None:
        """Restore the exact pre-session runtime turret snapshot once."""
        original = self._pre_calibration_turret_config
        if original is None:
            return
        next_revision = self._turret_config_revision + 1
        self.turret_worker.submit_config_update(
            ConfigUpdate(revision=next_revision, config=original)
        )
        self._runtime_turret_config = original
        self._pre_calibration_turret_config = None
        self._turret_config_revision = next_revision

    def start_video_latency_calibration(self) -> bool:
        """Start in-runtime Overview latency calibration without restarting workers."""
        if not self._video_latency_calibration_available:
            return False
        if self._pre_calibration_turret_config is not None:
            raise RuntimeError(
                "video latency calibration is unavailable during motion calibration"
            )
        if self.video_latency_calibration_runtime.active:
            return False
        if (
            self.mediator.pending_selection is not None
            or self.mediator.selected_target is not None
        ):
            self.mediator.deselect_target()
        return self.video_latency_calibration_runtime.start()

    def cancel_video_latency_calibration(self) -> None:
        self.video_latency_calibration_runtime.cancel()

    def set_video_latency_calibration_result_writer(
        self,
        writer: Callable[[LiveVideoLatencyCalibrationResult], None] | None,
    ) -> None:
        self.video_latency_calibration_runtime.set_result_writer(writer)

    def apply_tracking_control_tuning(
        self,
        config: TrackingControlConfig,
    ) -> None:
        """Apply one temporary tracking-control snapshot to both runtime owners."""
        if self.video_latency_calibration_runtime.active:
            raise RuntimeError(
                "tracking tuning is unavailable during video latency calibration"
            )
        self._validate_tracking_control_tuning(config)
        old_config = self._runtime_tracking_control_config
        next_revision = self._tracking_tuning_revision + 1
        update = ConfigUpdate(revision=next_revision, config=config)
        self.mediator.apply_tracking_control_config_update(update)
        self.turret_worker.submit_tracking_control_config_update(update)
        self._runtime_tracking_control_config = config
        self._tracking_tuning_revision = next_revision
        LOGGER.info(
            "Tracking tuning update queued revision=%d "
            "FF enabled=%s gain=(%g,%g) Prediction enabled=%s "
            "horizon=%d window=%d",
            next_revision,
            config.feed_forward.enabled,
            config.feed_forward.gain_x,
            config.feed_forward.gain_y,
            config.prediction.enabled,
            config.prediction.horizon_ms,
            config.velocity_estimator.window_ms,
        )
        emit_event(
            LOGGER,
            "CONFIG_CHANGE",
            source_instance="application:runtime_config",
            revision=next_revision,
            owner="tracking_control",
            parameter="tracking_control",
            old_value=old_config,
            new_value=config,
            apply_result="queued",
            reason=None,
        )

    @staticmethod
    def _validate_tracking_control_tuning(config: TrackingControlConfig) -> None:
        if not isinstance(config, TrackingControlConfig):
            raise TypeError("config must be TrackingControlConfig")
        estimator = config.velocity_estimator
        prediction = config.prediction
        feed_forward = config.feed_forward
        integer_minima = (
            ("window_ms", estimator.window_ms, 1),
            ("min_span_ms", estimator.min_span_ms, 1),
            ("min_samples", estimator.min_samples, 2),
            ("max_samples", estimator.max_samples, 2),
            ("horizon_ms", prediction.horizon_ms, 0),
        )
        for name, value, minimum in integer_minima:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
        if estimator.min_span_ms > estimator.window_ms:
            raise ValueError("min_span_ms must be <= window_ms")
        if estimator.max_samples < estimator.min_samples:
            raise ValueError("max_samples must be >= min_samples")
        for name, value, strictly_positive in (
            ("max_fit_rms_deg", estimator.max_fit_rms_deg, True),
            ("max_target_rate_x_deg_s", estimator.max_target_rate_x_deg_s, True),
            ("max_target_rate_y_deg_s", estimator.max_target_rate_y_deg_s, True),
            ("gain_x", feed_forward.gain_x, False),
            ("gain_y", feed_forward.gain_y, False),
            ("max_angle_x_deg", prediction.max_angle_x_deg, True),
            ("max_angle_y_deg", prediction.max_angle_y_deg, True),
        ):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{name} must be a number")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"{name} must be finite")
            if strictly_positive and numeric <= 0:
                raise ValueError(f"{name} must be > 0")
            if not strictly_positive and numeric < 0:
                raise ValueError(f"{name} must be >= 0")
        if type(feed_forward.enabled) is not bool:
            raise TypeError("feed_forward.enabled must be bool")
        if type(prediction.enabled) is not bool:
            raise TypeError("prediction.enabled must be bool")

    @staticmethod
    def _validate_pid_tuning(config: PidControllerConfig) -> None:
        if not isinstance(config, PidControllerConfig):
            raise TypeError("config must be PidControllerConfig")
        for name in (
            "pid_kp_x",
            "pid_ki_x",
            "pid_kd_x",
            "pid_kp_y",
            "pid_ki_y",
            "pid_kd_y",
            "pid_integral_limit_x_deg_s",
            "pid_integral_limit_y_deg_s",
        ):
            value = getattr(config, name)
            if value is None and name.startswith("pid_integral_limit_"):
                continue
            if type(value) not in (int, float):
                raise TypeError(f"{name} must be a number")
            try:
                numeric = float(value)
            except OverflowError as exc:
                raise ValueError(f"{name} must be finite") from exc
            if not math.isfinite(numeric):
                raise ValueError(f"{name} must be finite")
            if numeric < 0:
                raise ValueError(f"{name} must be >= 0")

    def start(self) -> None:
        """Start owned workers in deterministic order with automatic rollback."""
        if self._start_attempted:
            raise RuntimeError("ApplicationRuntime is one-shot and start was attempted")
        if self._shutdown_complete:
            raise RuntimeError("ApplicationRuntime has already been shut down")
        self._start_attempted = True

        try:
            if self._uses_production_gstreamer():
                initialize_gstreamer_runtime()
            self.turret_worker.start()
            self._active_components.add(_TURRET_COMPONENT)
            if self.imu_runtime is not None:
                self.imu_runtime.start()
                self._active_components.add(_IMU_COMPONENT)
            if self.backlash_calibration_controller is not None:
                self.backlash_calibration_controller.start()
                self._active_components.add(_BACKLASH_CALIBRATION_COMPONENT)
            self.overview_worker.start()
            self._active_components.add(_OVERVIEW_COMPONENT)
            self.stereo_left_worker.start()
            self._active_components.add(_STEREO_LEFT_COMPONENT)
            if self.stereo_right_worker is not None:
                self.stereo_right_worker.start()
                self._active_components.add(_STEREO_RIGHT_COMPONENT)
            if self.stereo_distance_worker is not None:
                self.stereo_distance_worker.start()
                self._active_components.add(_STEREO_DISTANCE_COMPONENT)
            if self.stereo_diagnostics_reporter is not None:
                self.stereo_diagnostics_reporter.start()
                self._active_components.add(_STEREO_DIAGNOSTICS_COMPONENT)
        except (OSError, RuntimeError) as startup_error:
            self.focus_feedback_runtime.set_mode(FocusFeedbackMode.OFF)
            self.focus_buzzer_transport.close()
            failures = self._stop_active(_DEFAULT_SHUTDOWN_TIMEOUT_SECONDS)
            if failures:
                startup_error.add_note(
                    "partial-start rollback failures: "
                    + "; ".join(
                        f"{failure.component}: {failure.error}"
                        for failure in failures
                    )
                )
            self._shutdown_complete = not self._active_components
            if self.stereo_pairer is not None:
                self.stereo_pairer.reset()
            if self.stereo_timestamp_pairer is not None:
                self.stereo_timestamp_pairer.reset()
            if self.stereo_target_joiner is not None:
                self.stereo_target_joiner.reset()
            raise

        LOGGER.info("Application runtime workers started")

    def shutdown(self, timeout: float = _DEFAULT_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        """Stop every owned worker, attempting all components before reporting."""
        timeout = self._validate_timeout(timeout)
        if self._shutdown_complete:
            return
        if not self._start_attempted:
            self._start_attempted = True

        if (
            self.backlash_calibration_controller is not None
            and self.backlash_calibration_controller.active
        ):
            self.backlash_calibration_controller.cancel("остановка приложения")

        try:
            self.video_latency_calibration_runtime.shutdown(timeout)
        except RuntimeError as error:
            LOGGER.error("Video latency calibration cleanup failed: %s", error)

        self.restore_motion_calibration_profile()
        self.focus_feedback_runtime.set_mode(FocusFeedbackMode.OFF)
        self.focus_buzzer_transport.close()

        failures: list[ApplicationShutdownFailure] = []
        if self.recording_runtime.state is not RecordingState.IDLE:
            try:
                recording_status = self.recording_runtime.stop()
            except RuntimeError as error:
                LOGGER.error("Recording cleanup failed during shutdown: %s", error)
            else:
                if recording_status is RecordingSessionStatus.FAILED:
                    failure = self.recording_runtime.poll_failure()
                    LOGGER.error(
                        "Recording had failed before/during shutdown: %s",
                        failure or "unknown failure",
                    )
        self.mediator.invalidate_distance_computation()
        failures.extend(self._stop_active(timeout))
        if self.stereo_pairer is not None:
            self.stereo_pairer.reset()
        if self.stereo_timestamp_pairer is not None:
            self.stereo_timestamp_pairer.reset()
        if self.stereo_target_joiner is not None:
            self.stereo_target_joiner.reset()
        self._shutdown_complete = not self._active_components
        if failures:
            raise ApplicationShutdownError(tuple(failures))
        LOGGER.info("Application runtime workers stopped")

    def _stop_active(
        self,
        timeout: float,
    ) -> tuple[ApplicationShutdownFailure, ...]:
        failures: list[ApplicationShutdownFailure] = []
        ordered = (
            (
                _BACKLASH_CALIBRATION_COMPONENT,
                self.backlash_calibration_controller,
            ),
            (_STEREO_DIAGNOSTICS_COMPONENT, self.stereo_diagnostics_reporter),
            (_STEREO_RIGHT_COMPONENT, self.stereo_right_worker),
            (_STEREO_LEFT_COMPONENT, self.stereo_left_worker),
            (_OVERVIEW_COMPONENT, self.overview_worker),
            (_STEREO_DISTANCE_COMPONENT, self.stereo_distance_worker),
            (_IMU_COMPONENT, self.imu_runtime),
            (_TURRET_COMPONENT, self.turret_worker),
        )
        for component, worker in ordered:
            if worker is None or component not in self._active_components:
                continue
            try:
                if isinstance(worker, CameraWorker):
                    if not worker.stop(timeout=timeout):
                        raise RuntimeError(
                            f"worker did not stop within {timeout:.3f} seconds"
                        )
                else:
                    worker.shutdown(timeout=timeout)
            except RuntimeError as error:
                failures.append(ApplicationShutdownFailure(component, error))
            else:
                self._active_components.remove(component)
        return tuple(failures)

    def _uses_production_gstreamer(self) -> bool:
        return any(
            isinstance(worker.source, (GStreamerRtpJpegSource, GStreamerRtspSource))
            for worker in self._camera_workers.values()
        )

    @staticmethod
    def _binding(worker: CameraWorker) -> CameraUiBinding:
        pipeline = worker.pipeline
        return CameraUiBinding(
            camera=pipeline.camera,
            session_barriers=pipeline.session_barriers,
            target_events=pipeline.target_events,
            latest_result=pipeline.latest_result,
            tracking_diagnostics=pipeline.latest_tracking_diagnostics,
            acquisition_candidates=pipeline.latest_acquisition_candidates,
            status=pipeline.status,
        )

    @staticmethod
    def _validate_timeout(timeout: float) -> float:
        if isinstance(timeout, bool) or not isinstance(timeout, int | float):
            raise TypeError("timeout must be a number")
        value = float(timeout)
        if value <= 0.0 or not math.isfinite(value):
            raise ValueError("timeout must be a positive finite number")
        return value


def build_application_runtime(
    *,
    config: AppConfig,
    overview_calibration: OverviewCalibration,
    stereo_calibration: StereoCalibration,
    imu_calibration: ImuCalibration | None = None,
    factories: ApplicationFactories | None = None,
    motion_calibration_path: Path = Path("config/calibration/motion.json"),
    backlash_calibration_path: Path = Path("config/calibration/backlash.json"),
    camera_motion_control_roles: frozenset[CameraRole] | None = None,
) -> ApplicationRuntime:
    """Compose the production NavMin runtime from already-loaded typed inputs."""
    if not isinstance(config, AppConfig):
        raise TypeError("config must be AppConfig")
    configure_opencv_threads(config.vision.opencv_threads)
    selected_factories = factories or ApplicationFactories()

    imu_runtime = None
    if config.imu.enabled:
        imu_runtime = selected_factories.imu_runtime_factory(
            bind_address=config.imu.bind_address,
            port=config.imu.port,
            expected_source=config.imu.expected_source,
            calibration=imu_calibration,
        )

    stereo_config = config.vision.distance.stereo
    stereo_pairer = None
    stereo_timestamp_pairer = None
    stereo_target_joiner = None
    stereo_distance_worker = None
    focus_feedback_runtime = FocusFeedbackRuntime()
    focus_buzzer_transport = selected_factories.focus_buzzer_transport_factory()
    focus_feedback_sink = FocusBuzzerFeedbackSink(
        focus_feedback_runtime,
        focus_buzzer_transport,
    )
    stereo_pairing_sink = None
    if (
        config.vision.cameras.stereo_left.enabled
        and config.vision.cameras.stereo_right.enabled
        and stereo_config.stereo_enabled
    ):
        stereo_pairer = StereoPairer(
            right_frame_buffer_size=stereo_config.right_frame_buffer_size,
            pair_timeout_ms=stereo_config.pair_timeout_ms,
        )
        stereo_timestamp_pairer = TimestampStereoPairer(
            right_frame_buffer_size=stereo_config.right_frame_buffer_size,
            pair_timeout_ms=stereo_config.pair_timeout_ms,
        )
        stereo_distance_worker = StereoDistanceWorker(
            calibration=stereo_calibration,
            method=stereo_config.method,
        )
        stereo_target_joiner = StereoTargetJoiner(
            stereo_distance_worker.submit_observation,
            require_right_result=stereo_config.method is StereoDistanceMethod.DETECTOR,
        )
        stereo_pairing_sink = StereoPairingTargetJoinSink(
            stereo_pairer,
            stereo_target_joiner,
            timestamp_pairer=stereo_timestamp_pairer,
        )
    stereo_frame_sink = _CorrectedFrameSinkFanout(
        stereo_pairing_sink,
        focus_feedback_sink,
    )

    overview_worker = build_camera_worker(
        camera=CameraRole.OVERVIEW,
        config=config.vision.cameras.overview,
        corrector=_runtime_camera_corrector(
            camera=CameraRole.OVERVIEW,
            camera_config=config.vision.cameras.overview,
            source_factory=selected_factories.overview_source_factory,
            overview_calibration=overview_calibration,
        ),
        source_factory=selected_factories.overview_source_factory,
        runtime_settings=VisionRuntimeSettings(
            low_light_blur_mode=config.ui.vt11.low_light_blur_mode
        ),
        experimental_rev6=config.ui.vt11.experimental_rev6,
    )
    stereo_left_worker = build_camera_worker(
        camera=CameraRole.STEREO_LEFT,
        config=config.vision.cameras.stereo_left,
        corrector=_runtime_camera_corrector(
            camera=CameraRole.STEREO_LEFT,
            camera_config=config.vision.cameras.stereo_left,
            source_factory=selected_factories.stereo_left_source_factory,
            stereo_calibration=stereo_calibration,
        ),
        source_factory=selected_factories.stereo_left_source_factory,
        corrected_frame_sink=stereo_frame_sink,
        runtime_settings=VisionRuntimeSettings(
            low_light_blur_mode=config.ui.vt11.low_light_blur_mode
        ),
        experimental_rev6=config.ui.vt11.experimental_rev6,
    )
    stereo_right_worker = None
    if config.vision.cameras.stereo_right.enabled:
        stereo_right_worker = build_camera_worker(
            camera=CameraRole.STEREO_RIGHT,
            config=config.vision.cameras.stereo_right,
            corrector=_runtime_camera_corrector(
                camera=CameraRole.STEREO_RIGHT,
                camera_config=config.vision.cameras.stereo_right,
                source_factory=selected_factories.stereo_right_source_factory,
                stereo_calibration=stereo_calibration,
            ),
            source_factory=selected_factories.stereo_right_source_factory,
            corrected_frame_sink=stereo_frame_sink,
            runtime_settings=VisionRuntimeSettings(
                low_light_blur_mode=config.ui.vt11.low_light_blur_mode
            ),
            experimental_rev6=config.ui.vt11.experimental_rev6,
        )
    backlash_calibration_runtime = BacklashCalibrationRuntime.load(
        path=backlash_calibration_path,
        axes=config.turret.axes,
    )
    tracking_backlash_enabled = (
        imu_runtime is not None and not config.turret.emulate_stm32
    )
    turret_worker = TurretWorker(
        config.turret,
        config.tracking_control,
        transport_factory=selected_factories.turret_transport_factory,
        imu_states=(
            imu_runtime.state_updates if tracking_backlash_enabled else None
        ),
        backlash_calibration=(
            backlash_calibration_runtime if tracking_backlash_enabled else None
        ),
    )
    motion_calibration_runtime = MotionCalibrationRuntime.load(
        path=motion_calibration_path,
        axes=config.turret.axes,
        camera_identities={
            CameraRole.OVERVIEW: calibration_identity(overview_calibration),
            CameraRole.STEREO_LEFT: calibration_identity(stereo_calibration),
            CameraRole.STEREO_RIGHT: calibration_identity(stereo_calibration),
        },
    )
    backlash_calibration_controller = None
    if imu_runtime is not None and not config.turret.emulate_stm32:
        backlash_calibration_controller = BacklashCalibrationController(
            runtime=backlash_calibration_runtime,
            axes=config.turret.axes,
            imu_states=imu_runtime.state_updates,
            imu_controls=imu_runtime,
            turret=turret_worker,
        )
    target_controls = {
        CameraRole.OVERVIEW: overview_worker.pipeline.target_control,
        CameraRole.STEREO_LEFT: stereo_left_worker.pipeline.target_control,
    }
    vision_processing_enabled = {
        CameraRole.OVERVIEW: config.vision.cameras.overview.processing_enabled,
        CameraRole.STEREO_LEFT: config.vision.cameras.stereo_left.processing_enabled,
    }
    if stereo_right_worker is not None:
        target_controls[CameraRole.STEREO_RIGHT] = (
            stereo_right_worker.pipeline.target_control
        )
        vision_processing_enabled[CameraRole.STEREO_RIGHT] = (
            config.vision.cameras.stereo_right.processing_enabled
        )

    mediator = Mediator(
        aiming_config=config.aiming,
        tracking_control_config=config.tracking_control,
        tracking_gap_timeout_ms=config.turret.stm32.velocity_watchdog_timeout_ms,
        initial_manual_distance_m=config.vision.distance.manual_distance_m,
        ui_config=config.ui,
        turret=turret_worker,
        target_controls=target_controls,
        stereo_target_joiner=stereo_target_joiner,
        stereo_distance_results=(
            None if stereo_distance_worker is None else stereo_distance_worker.results
        ),
        distance_stale_timeout_ms=config.vision.distance.distance_stale_timeout_ms,
        vision_processing_enabled=vision_processing_enabled,
        motion_calibration=motion_calibration_runtime,
        tracking_stereo_left_nominal_hfov_deg=(
            stereo_left_horizontal_fov_deg(stereo_calibration)
        ),
        tracking_stereo_right_nominal_hfov_deg=(
            stereo_right_horizontal_fov_deg(stereo_calibration)
            if stereo_right_worker is not None
            else None
        ),
        camera_motion_control_roles=camera_motion_control_roles,
    )
    if stereo_pairing_sink is not None:
        def active_pairing_kind() -> StereoPairingKind | None:
            mode = mediator.distance_mode
            if mode is DistanceMeasurementMode.STEREO_EXACT:
                return StereoPairingKind.EXACT
            if mode is DistanceMeasurementMode.STEREO_TIMESTAMP:
                return StereoPairingKind.TIMESTAMP
            return None

        stereo_pairing_sink.set_active_pairing_kind_provider(active_pairing_kind)
    stereo_diagnostics_reporter = None
    if (
        stereo_right_worker is not None
        and stereo_pairer is not None
        and stereo_timestamp_pairer is not None
    ):
        stereo_diagnostics_reporter = StereoDiagnosticsReporter(
            StereoRuntimeDiagnostics(
                left_pipeline=stereo_left_worker.pipeline,
                right_pipeline=stereo_right_worker.pipeline,
                exact_pairer=stereo_pairer,
                timestamp_pairer=stereo_timestamp_pairer,
                target_joiner=stereo_target_joiner,
                distance_worker=stereo_distance_worker,
                mediator=mediator,
            )
        )
    recording_runtime = selected_factories.recording_runtime_factory(
        Path(config.recording.directory)
    )
    def _selection_for(camera_config):
        return VisionProcessorSelection(
            camera_config.vision_processor_class,
            camera_config.vision_processor_profile,
            experimental_rev6=(
                config.ui.vt11.experimental_rev6
                and camera_config.vision_processor_class == "Vt11VisionProcessor"
                and camera_config.vision_processor_profile == "day"
            ),
        )

    vision_processor_selections = {
        CameraRole.OVERVIEW: _selection_for(config.vision.cameras.overview),
        CameraRole.STEREO_LEFT: _selection_for(config.vision.cameras.stereo_left),
    }
    if stereo_right_worker is not None:
        vision_processor_selections[CameraRole.STEREO_RIGHT] = _selection_for(
            config.vision.cameras.stereo_right
        )
    return ApplicationRuntime(
        overview_worker=overview_worker,
        stereo_left_worker=stereo_left_worker,
        stereo_right_worker=stereo_right_worker,
        stereo_pairer=stereo_pairer,
        stereo_timestamp_pairer=stereo_timestamp_pairer,
        stereo_target_joiner=stereo_target_joiner,
        stereo_distance_worker=stereo_distance_worker,
        stereo_diagnostics_reporter=stereo_diagnostics_reporter,
        focus_feedback_runtime=focus_feedback_runtime,
        focus_buzzer_transport=focus_buzzer_transport,
        imu_runtime=imu_runtime,
        backlash_calibration_runtime=backlash_calibration_runtime,
        backlash_calibration_controller=backlash_calibration_controller,
        turret_worker=turret_worker,
        mediator=mediator,
        camera_stale_timeout_ms=config.vision.camera_stale_timeout_ms,
        turret_config=config.turret,
        tracking_control_config=config.tracking_control,
        tracking_visualization_config=config.tracking_visualization,
        ui_config=config.ui,
        motion_calibration_runtime=motion_calibration_runtime,
        recording_runtime=recording_runtime,
        vision_processor_selections=vision_processor_selections,
        vision_processing_enabled=vision_processing_enabled,
        vision_processing_scope=config.vision.processing_scope,
    )


__all__ = [
    "ApplicationFactories",
    "ApplicationRuntime",
    "ApplicationShutdownError",
    "ApplicationShutdownFailure",
    "UiRuntimeDependencies",
    "build_application_runtime",
]
