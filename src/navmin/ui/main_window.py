"""Prototype-first NavMin main window."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from time import monotonic_ns

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QCloseEvent, QKeyEvent, QResizeEvent, QWheelEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from navmin.backlash_calibration import BacklashCalibrationRuntime
from navmin.backlash_runtime import BacklashCalibrationState
from navmin.concurrency import LatestValue
from navmin.config.models import (
    AimingConfig,
    AimPointConfig,
    InputBindingConfig,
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
    CameraRole,
    CameraSessionStarted,
    CameraStatus,
    DistanceSource,
    MotorState,
    OperatorControlMode,
    OperatorMotionSample,
    TargetCandidateSet,
    TargetRef,
    TurretControlMode,
    TurretState,
    VisionResult,
)
from navmin.core import (
    DistanceMeasurementMode,
    Mediator,
    TrackingControlVisualization,
)
from navmin.diagnostic_logging import emit_event
from navmin.diagnostics.live_video_latency_calibration import (
    LiveVideoLatencyCalibrationState,
)
from navmin.imu import ImuCalibrationControls, ImuRuntimeState
from navmin.motion_calibration import MotionCalibrationRuntime, MotionProfile
from navmin.recording import (
    RecordingControlPrediction,
    RecordingControlState,
    RecordingPoint,
    RecordingRuntime,
    RecordingSelection,
    RecordingSessionInfo,
    RecordingSessionStatus,
    RecordingState,
)
from navmin.recording_adapter import assemble_recording_frame_packet
from navmin.vision.candidate_selection import candidate_at_point
from navmin.vision.focus_feedback import (
    FocusFeedbackMode,
    FocusFeedbackState,
)
from navmin.vision.processor import (
    DEFAULT_VISION_PROCESSOR_CLASS,
    VisionProcessorSelection,
    VisionTrackingDiagnostics,
)

from .backlash_calibration_window import BacklashCalibrationWindow
from .bridge import CameraUiBinding, UiStatePump
from .imu_window import ImuWindow
from .input_runtime import OperatorInputRuntime, OperatorInputSnapshot
from .motion_calibration_window import MotionCalibrationWindow
from .operator_window import OperatorWindow
from .video_latency_calibration_window import VideoLatencyCalibrationWindow
from .video_view import (
    PreparedVisionFrame,
    VideoView,
    prepare_vision_frame,
    project_control_prediction,
)

LOGGER = logging.getLogger(__name__)
_OPERATOR_MOTION_SUBMIT_INTERVAL_NS = 50_000_000

_REQUIRED_CAMERAS = (CameraRole.OVERVIEW, CameraRole.STEREO_LEFT)
_DISPLAY_CAMERA_ORDER = (*_REQUIRED_CAMERAS, CameraRole.STEREO_RIGHT)
_DISTANCE_MODE_OPTIONS = (
    (DistanceMeasurementMode.CONSTANT, "Константа"),
    (DistanceMeasurementMode.STEREO_EXACT, "Стерео — точная пара"),
    (DistanceMeasurementMode.STEREO_TIMESTAMP, "Стерео — по времени"),
    (DistanceMeasurementMode.STEREO_DUAL_DETECTOR, "Два детектора"),
)
_DISTANCE_MODE_INDEX = {
    mode: index for index, (mode, _label) in enumerate(_DISTANCE_MODE_OPTIONS)
}


class _DistanceSlider(QSlider):
    """Keep one standard wheel event equal to one 10 m operator step."""

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        step = self.singleStep() if delta > 0 else -self.singleStep()
        self.setValue(self.value() + step)
        event.accept()


class _VideoArea(QWidget):
    def __init__(
        self,
        main_view: VideoView,
        preview_views: tuple[VideoView, VideoView],
    ) -> None:
        super().__init__()
        self._main_view = main_view
        self._preview_views = preview_views
        main_view.setParent(self)
        for preview in preview_views:
            preview.setParent(self)
            preview.raise_()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def layout_views(self) -> None:
        self._main_view.setGeometry(self.rect())
        preview_width = min(360, max(220, self.width() // 4))
        preview_height = min(240, max(150, int(preview_width * 3 / 4)))
        margin = 18
        visible = [view for view in self._preview_views if view.isVisible()]
        for index, preview in enumerate(reversed(visible)):
            y_offset = index * (preview_height + 10)
            preview.setGeometry(
                max(0, self.width() - preview_width - margin),
                max(0, self.height() - preview_height - margin - y_offset),
                min(preview_width, self.width()),
                min(preview_height, self.height()),
            )
            preview.raise_()

    def resizeEvent(self, event: QResizeEvent) -> None:
        self.layout_views()
        super().resizeEvent(event)


@dataclass
class _PendingRecordingFrame:
    result: VisionResult
    diagnostics: VisionTrackingDiagnostics | None
    selected_target: TargetRef | None
    control_prediction: RecordingControlPrediction | None
    control_state: RecordingControlState | None
    selection: RecordingSelection | None = None


class MainWindow(QMainWindow):
    """Minimal operator UI backed exclusively by Mediator-owned state."""

    def __init__(
        self,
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
        ui_config: UiConfig | None = None,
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
        tracking_visualization_config: TrackingVisualizationConfig | None = None,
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
        clock_ns: Callable[[], int] = monotonic_ns,
        wall_clock: Callable[[], datetime] = datetime.now,
        show_diagnostic_clock: bool = False,
        imu_states: LatestValue[ImuRuntimeState] | None = None,
        imu_controls: ImuCalibrationControls | None = None,
        frame_preparer: Callable[[VisionResult], PreparedVisionFrame] = prepare_vision_frame,
        start_timer: bool = True,
        start_fullscreen: bool = True,
        pi_camera_settings_controller=None,
    ) -> None:
        super().__init__()
        binding_roles = set(camera_bindings)
        if not set(_REQUIRED_CAMERAS).issubset(binding_roles) or not binding_roles.issubset(
            set(_DISPLAY_CAMERA_ORDER)
        ):
            raise ValueError(
                "UI requires Overview and Left bindings with optional Right binding"
            )
        if any(camera is not binding.camera for camera, binding in camera_bindings.items()):
            raise ValueError("camera binding keys must match binding.camera")
        self._mediator = mediator
        self._camera_bindings = dict(camera_bindings)
        self._available_cameras = tuple(
            camera for camera in _DISPLAY_CAMERA_ORDER if camera in self._camera_bindings
        )
        self._display_camera = mediator.main_camera
        if ui_config is None:
            ui_config = UiConfig(
                default_camera=mediator.main_camera,
                show_fps=False,
                show_stereo_right_diagnostics=False,
                show_stereo_right_camera=True,
            )
        self._ui_config = ui_config
        self._operator_control_mode = OperatorControlMode.TRIM
        self._last_operator_motion_submit_ns: int | None = None
        self._last_operator_motion_sample: OperatorMotionSample | None = None
        self._operator_motion_resume_requires_neutral = False
        self._last_operator_joysticks: tuple[tuple[str, str], ...] = ()
        self._last_operator_joystick_backend_ok: bool | None = None
        self._persist_ui_config = persist_ui_config
        self._apply_vt11_ui_config = apply_vt11_ui_config
        self._vision_processing_scope = vision_processing_scope
        self._apply_vision_processing_scope = apply_vision_processing_scope
        self._vision_processor_selections = dict(vision_processor_selections or {})
        self._apply_vision_processor_selection = apply_vision_processor_selection
        self._apply_temporary_vision_processor_selection = apply_temporary_vision_processor_selection
        self._apply_temporary_vision_processing_scope = apply_temporary_vision_processing_scope
        self._dual_detector_previous: tuple[ProcessingScope, dict[CameraRole, VisionProcessorSelection]] | None = None
        self._focus_feedback_state_provider = focus_feedback_state_provider
        self._set_focus_feedback_mode_callback = set_focus_feedback_mode
        self._show_stereo_right_camera = bool(
            ui_config.show_stereo_right_camera
            and CameraRole.STEREO_RIGHT in self._available_cameras
        )
        if (
            not self._show_stereo_right_camera
            and mediator.main_camera is CameraRole.STEREO_RIGHT
        ):
            mediator.select_main_camera(CameraRole.OVERVIEW)
            self._apply_processing_scope()
            self._display_camera = CameraRole.OVERVIEW
        self._aiming_config = aiming_config
        self._on_apply_aiming_tuning = apply_aiming_tuning
        self._aim_point_selection_active = False
        self._clock_ns = clock_ns
        self._wall_clock = wall_clock
        self._show_diagnostic_clock = show_diagnostic_clock
        self._frame_preparer = frame_preparer
        if tracking_visualization_config is None:
            tracking_visualization_config = TrackingVisualizationConfig(
                show_search_region=False,
                show_best_candidate=False,
                show_control_prediction=False,
            )
        self._tracking_control_config = tracking_control_config
        self._on_apply_tracking_control_tuning = apply_tracking_control_tuning
        self._tracking_visualization_config = tracking_visualization_config
        self._persist_tracking_visualization = persist_tracking_visualization
        self._recording_runtime = recording_runtime or RecordingRuntime(Path("recordings"))
        self._start_recording = start_recording or self._unavailable_recording_start
        self._recording_camera: CameraRole | None = None
        self._recording_pending: _PendingRecordingFrame | None = None
        self._recording_ui_started_ns: int | None = None
        self._recording_failure_reported: BaseException | None = None
        self._prepared_frames: dict[CameraRole, PreparedVisionFrame] = {}
        self._camera_statuses: dict[CameraRole, CameraStatus] = {}
        self._tracking_diagnostics: dict[CameraRole, VisionTrackingDiagnostics] = {}
        self._acquisition_candidates: dict[CameraRole, TargetCandidateSet] = {}
        self._shown_main_camera = mediator.main_camera
        self._shown_selection = mediator.selected_target
        stale_timeout_ns = camera_stale_timeout_ms * 1_000_000

        preview_cameras = self._preview_cameras(self._display_camera)
        self.main_view = VideoView(
            camera=self._display_camera,
            preview=False,
            stale_timeout_ns=stale_timeout_ns,
            show_fps=ui_config.show_fps,
            on_main_click=self._handle_main_click,
        )
        first_preview = preview_cameras[0]
        second_preview = preview_cameras[1] if len(preview_cameras) > 1 else first_preview
        self.preview_view = VideoView(
            camera=first_preview,
            preview=True,
            stale_timeout_ns=stale_timeout_ns,
            show_fps=ui_config.show_fps,
            on_swap=self._select_first_preview,
        )
        self.preview_view_2 = VideoView(
            camera=second_preview,
            preview=True,
            stale_timeout_ns=stale_timeout_ns,
            show_fps=ui_config.show_fps,
            on_swap=self._select_second_preview,
        )
        self.preview_view_2.setVisible(len(preview_cameras) > 1)
        self.video_area = _VideoArea(
            self.main_view,
            (self.preview_view, self.preview_view_2),
        )
        self.main_view.set_tracking_visualization(
            show_search_region=tracking_visualization_config.show_search_region,
            show_best_candidate=tracking_visualization_config.show_best_candidate,
            show_control_prediction=(
                tracking_visualization_config.show_control_prediction
            ),
        )
        for preview in (self.preview_view, self.preview_view_2):
            preview.set_tracking_visualization(
                show_search_region=False,
                show_best_candidate=False,
                show_control_prediction=False,
            )

        self.mode_button = QPushButton()
        self.mode_button.setFixedSize(170, 40)
        self.mode_button.clicked.connect(self._request_other_mode)
        self.motor_button = QPushButton()
        self.motor_button.setFixedSize(145, 40)
        self.motor_button.clicked.connect(self._toggle_motor)
        self.connection_label = QLabel()
        self.connection_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.connection_label.setFixedSize(170, 40)
        self.operator_control_label = QLabel()
        self.operator_control_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.operator_control_label.setFixedSize(185, 40)

        self.distance_panel = QWidget()
        self.distance_panel.setFixedSize(325, 48)
        distance_layout = QVBoxLayout(self.distance_panel)
        distance_layout.setContentsMargins(0, 0, 0, 0)
        distance_layout.setSpacing(0)
        self.distance_title_label = QLabel("ДАЛЬНОСТЬ:")
        self.distance_title_label.setFixedHeight(15)
        distance_layout.addWidget(self.distance_title_label)
        distance_row = QHBoxLayout()
        distance_row.setContentsMargins(0, 0, 0, 0)
        distance_row.setSpacing(5)
        self.distance_mode_combo = QComboBox()
        self.distance_mode_combo.setFixedSize(160, 32)
        for _mode, label in _DISTANCE_MODE_OPTIONS:
            self.distance_mode_combo.addItem(label)
        self.distance_mode_combo.currentIndexChanged.connect(
            self._distance_mode_changed
        )
        self.distance_slider = _DistanceSlider(Qt.Orientation.Horizontal)
        self.distance_slider.setRange(10, 500)
        self.distance_slider.setSingleStep(10)
        self.distance_slider.setPageStep(10)
        self.distance_slider.setFixedSize(100, 32)
        self.distance_slider.valueChanged.connect(self._manual_distance_changed)
        self.distance_value_label = QLabel("—")
        self.distance_value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.distance_value_label.setFixedSize(50, 32)
        distance_row.addWidget(self.distance_mode_combo)
        distance_row.addWidget(self.distance_slider)
        distance_row.addWidget(self.distance_value_label)
        distance_layout.addLayout(distance_row)
        self._syncing_distance_controls = False

        self.horizon_panel = QWidget()
        self.horizon_panel.setFixedSize(260, 48)
        horizon_layout = QVBoxLayout(self.horizon_panel)
        horizon_layout.setContentsMargins(0, 0, 0, 0)
        horizon_layout.setSpacing(0)
        self.horizon_title_label = QLabel("Горизонт прогноза")
        self.horizon_title_label.setFixedHeight(15)
        horizon_layout.addWidget(self.horizon_title_label)
        horizon_row = QHBoxLayout()
        horizon_row.setContentsMargins(0, 0, 0, 0)
        horizon_row.setSpacing(5)
        self.horizon_slider = QSlider(Qt.Orientation.Horizontal)
        self.horizon_slider.setRange(0, 20)
        self.horizon_slider.setSingleStep(1)
        self.horizon_slider.setPageStep(1)
        self.horizon_slider.setFixedSize(190, 32)
        initial_horizon_step = min(
            20, max(0, round(tracking_control_config.prediction.horizon_ms / 50))
        )
        self.horizon_slider.setValue(initial_horizon_step)
        self.horizon_value_label = QLabel(
            self._format_horizon_seconds(initial_horizon_step * 50)
        )
        self.horizon_value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.horizon_value_label.setFixedSize(60, 32)
        horizon_row.addWidget(self.horizon_slider)
        horizon_row.addWidget(self.horizon_value_label)
        horizon_layout.addLayout(horizon_row)
        self.horizon_slider.valueChanged.connect(self._horizon_changed)

        self.recording_panel = QWidget()
        self.recording_panel.setFixedSize(145, 48)
        recording_layout = QHBoxLayout(self.recording_panel)
        recording_layout.setContentsMargins(0, 6, 0, 6)
        recording_layout.setSpacing(5)
        self.recording_button = QPushButton("REC")
        self.recording_button.setFixedSize(55, 36)
        self.recording_button.clicked.connect(self._toggle_recording)
        self.recording_time_label = QLabel("00:00:00")
        self.recording_time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.recording_time_label.setFixedSize(82, 36)
        recording_layout.addWidget(self.recording_button)
        recording_layout.addWidget(self.recording_time_label)

        self.aim_point_button = QPushButton("ПРИЦЕЛ")
        self.aim_point_button.setFixedSize(90, 40)
        self.aim_point_button.clicked.connect(self.toggle_aim_point_selection)

        self.now_label = QLabel()
        self.now_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.now_label.setFixedSize(175, 40)
        self.now_label.setVisible(show_diagnostic_clock)
        self.emergency_button = QPushButton("EMERGENCY")
        self.emergency_button.setFixedSize(190, 48)
        self.emergency_button.setStyleSheet(
            "QPushButton { background: #a51616; color: white; font-size: 18px; font-weight: bold; }"
            "QPushButton:pressed { background: #710d0d; }"
        )
        self.emergency_button.clicked.connect(self._emergency_stop)

        self.operational_bar = QWidget()
        self.operational_bar.setFixedHeight(62)
        bar_layout = QHBoxLayout(self.operational_bar)
        bar_layout.setContentsMargins(10, 7, 10, 7)
        bar_layout.setSpacing(9)
        bar_layout.addWidget(self.mode_button)
        bar_layout.addWidget(self.motor_button)
        bar_layout.addWidget(self.connection_label)
        bar_layout.addWidget(self.operator_control_label)
        bar_layout.addWidget(self.now_label)
        bar_layout.addWidget(self.distance_panel)
        bar_layout.addWidget(self.horizon_panel)
        bar_layout.addWidget(self.recording_panel)
        bar_layout.addWidget(self.aim_point_button)
        bar_layout.addStretch(1)
        bar_layout.addWidget(self.emergency_button)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.video_area, 1)
        layout.addWidget(self.operational_bar, 0)
        self.setCentralWidget(central)
        self.setWindowTitle("BelkaT4 / NavMin")
        self.resize(1280, 800)

        self.imu_window = ImuWindow(
            owner=self,
            states=imu_states,
            controls=imu_controls,
            on_toggle_operator=self.toggle_operator_window,
        )
        self.motion_calibration_window: MotionCalibrationWindow | None = None
        if (
            motion_calibration_runtime is not None
            and begin_motion_calibration_profile is not None
            and restore_motion_calibration_profile is not None
        ):
            self.motion_calibration_window = MotionCalibrationWindow(
                owner=self,
                mediator=mediator,
                runtime=motion_calibration_runtime,
                begin_motion_profile=begin_motion_calibration_profile,
                restore_motion_profile=restore_motion_calibration_profile,
                stale_timeout_ms=camera_stale_timeout_ms,
                clock_ns=clock_ns,
            )
        self.video_latency_calibration_window: (
            VideoLatencyCalibrationWindow | None
        ) = None
        if (
            video_latency_calibration_states is not None
            and start_video_latency_calibration is not None
            and cancel_video_latency_calibration is not None
        ):
            self.video_latency_calibration_window = VideoLatencyCalibrationWindow(
                owner=self,
                states=video_latency_calibration_states,
                start_calibration=start_video_latency_calibration,
                cancel_calibration=cancel_video_latency_calibration,
            )
        self.backlash_calibration_window: BacklashCalibrationWindow | None = None
        if (
            backlash_calibration_runtime is not None
            and backlash_calibration_states is not None
            and start_backlash_calibration is not None
            and cancel_backlash_calibration is not None
            and backlash_max_test_angle_deg is not None
        ):
            self.backlash_calibration_window = BacklashCalibrationWindow(
                owner=self,
                runtime=backlash_calibration_runtime,
                states=backlash_calibration_states,
                start_calibration=start_backlash_calibration,
                cancel_calibration=cancel_backlash_calibration,
                max_test_angle_deg=backlash_max_test_angle_deg,
                motion_calibration_active=lambda: (
                    self.motion_calibration_window is not None
                    and self.motion_calibration_window.calibration_active
                ),
                start_timer=start_timer,
            )

        self.operator_window = OperatorWindow(
            owner=self,
            on_toggle_fullscreen=self.toggle_fullscreen,
            on_exit=self.request_exit,
            on_show_imu=self.show_imu_window,
            on_show_aim_point=self.toggle_aim_point_selection,
            on_reset_aim_point=self.reset_aim_point,
            show_stereo_right_camera=self._show_stereo_right_camera,
            on_show_stereo_right_camera_changed=self._set_show_stereo_right_camera,
            pid_controller_config=pid_controller_config,
            on_apply_pid_tuning=apply_pid_tuning,
            stm32_config=stm32_config,
            on_apply_motion_limits_tuning=apply_motion_limits_tuning,
            tracking_control_config=tracking_control_config,
            on_apply_tracking_control_tuning=self._apply_tracking_control_tuning,
            aiming_config=self._aiming_config,
            on_apply_aiming_tuning=self._apply_aiming_config,
            tracking_stereo_left_nominal_hfov_deg=(
                tracking_stereo_left_nominal_hfov_deg
            ),
            tracking_stereo_left_hfov_deg=tracking_stereo_left_hfov_deg,
            on_apply_tracking_stereo_left_hfov_deg=(
                apply_tracking_stereo_left_hfov_deg
            ),
            tracking_stereo_right_nominal_hfov_deg=(
                tracking_stereo_right_nominal_hfov_deg
            ),
            tracking_stereo_right_hfov_deg=tracking_stereo_right_hfov_deg,
            on_apply_tracking_stereo_right_hfov_deg=(
                apply_tracking_stereo_right_hfov_deg
            ),
            tracking_visualization_config=tracking_visualization_config,
            on_tracking_visualization_changed=self._set_tracking_visualization,
            vt11_ui_config=self._ui_config.vt11,
            on_vt11_ui_config_changed=self._set_vt11_ui_config,
            vision_processing_scope=self._vision_processing_scope,
            on_vision_processing_scope_changed=self._set_vision_processing_scope,
            focus_feedback_state=self._current_focus_feedback_state(),
            on_focus_feedback_mode_changed=(
                self._set_focus_feedback_mode
                if self._set_focus_feedback_mode_callback is not None
                else None
            ),
            pi_camera_settings_controller=pi_camera_settings_controller,
            distance_mode=mediator.distance_mode,
            distance_mode_options=_DISTANCE_MODE_OPTIONS,
            on_distance_mode_changed=self._set_distance_mode_from_settings,
            operator_input_config=self._ui_config.input,
            on_operator_input_config_changed=self._set_operator_input_config,
            on_capture_input_binding=self._start_input_binding_capture,
            use_camera_time_for_tracking=mediator.use_camera_time_for_tracking,
            on_use_camera_time_for_tracking_changed=(
                mediator.set_use_camera_time_for_tracking
            ),
            vision_processor_selections=vision_processor_selections,
            on_apply_vision_processor_selection=(
                self._select_vision_processor
                if self._apply_vision_processor_selection is not None
                else None
            ),
            available_cameras=self._available_cameras,
            on_show_motion_calibration=(
                self.show_motion_calibration_window
                if self.motion_calibration_window is not None
                else None
            ),
            on_show_video_latency_calibration=(
                self.show_video_latency_calibration_window
                if self.video_latency_calibration_window is not None
                else None
            ),
            on_show_backlash_calibration=(
                self.show_backlash_calibration_window
                if self.backlash_calibration_window is not None
                else None
            ),
        )

        self.operator_input_runtime = OperatorInputRuntime(
            config=self._ui_config.input,
            on_snapshot=self._handle_operator_input_snapshot,
            parent=self,
            start_timer=start_timer,
        )
        self._refresh_operator_control_label()

        self.state_pump = UiStatePump(
            mediator=mediator,
            camera_bindings=self._camera_bindings,
            turret_states=turret_states,
            on_camera_session=self._camera_session_accepted,
            on_vision_result=self._vision_result_accepted,
            on_camera_status=self._camera_status_changed,
            on_turret_state=self._turret_state_changed,
            on_presentation_tick=self.refresh_presentation,
            parent=self,
        )
        self._refresh_turret_controls()
        self._refresh_view_roles()
        self.refresh_presentation()
        if start_timer:
            self.state_pump.start()
        if start_fullscreen:
            self.showFullScreen()
        self.operator_window.set_fullscreen_state(self.isFullScreen())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.toggle_operator_window()
            event.accept()
            return
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
            event.accept()
            return
        super().keyPressEvent(event)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() is QEvent.Type.WindowStateChange:
            self.operator_window.set_fullscreen_state(self.isFullScreen())

    def closeEvent(self, event: QCloseEvent) -> None:
        self._set_focus_feedback_mode(FocusFeedbackMode.OFF)
        self.operator_input_runtime.close()
        self._stop_recording()
        if self.motion_calibration_window is not None:
            self.motion_calibration_window.close()
        if self.video_latency_calibration_window is not None:
            self.video_latency_calibration_window.close()
        if self.backlash_calibration_window is not None:
            self.backlash_calibration_window.close()
        self.imu_window.close()
        self.operator_window.close()
        super().closeEvent(event)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self.operator_window.set_fullscreen_state(self.isFullScreen())

    def toggle_operator_window(self) -> None:
        if self.operator_window.isVisible():
            self.operator_window.hide()
            return
        self.operator_window.show()
        self.operator_window.raise_()
        self.operator_window.activateWindow()

    def show_imu_window(self) -> None:
        self.imu_window.show()
        self.imu_window.raise_()
        self.imu_window.activateWindow()

    def show_motion_calibration_window(self) -> None:
        window = self.motion_calibration_window
        if window is None:
            return
        window.show()
        window.raise_()
        window.activateWindow()

    def show_video_latency_calibration_window(self) -> None:
        window = self.video_latency_calibration_window
        if window is None:
            return
        window.show()
        window.raise_()
        window.activateWindow()

    def show_backlash_calibration_window(self) -> None:
        window = self.backlash_calibration_window
        if window is None:
            return
        window.show()
        window.raise_()
        window.activateWindow()

    def request_exit(self) -> None:
        if self._confirm_exit():
            self.close()

    def _confirm_exit(self) -> bool:
        dialog = QMessageBox(self.operator_window)
        dialog.setWindowTitle("Выход")
        dialog.setText("Выйти из NavMin?")
        dialog.setIcon(QMessageBox.Icon.Question)
        dialog.setStandardButtons(
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes
        )
        cancel_button = dialog.button(QMessageBox.StandardButton.Cancel)
        exit_button = dialog.button(QMessageBox.StandardButton.Yes)
        cancel_button.setText("Отмена")
        exit_button.setText("Выйти")
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        return dialog.exec() == QMessageBox.StandardButton.Yes

    def _select_first_preview(self) -> None:
        self._select_display_camera(self.preview_view.camera)

    def _select_second_preview(self) -> None:
        self._select_display_camera(self.preview_view_2.camera)

    def swap_main_preview(self) -> None:
        self._select_first_preview()

    def _select_display_camera(self, camera: CameraRole) -> None:
        if camera not in self._display_cameras():
            return
        self._abort_motion_calibration("основная камера изменена")
        self._set_aim_point_selection(False)
        if camera is not self._mediator.main_camera:
            self._mediator.select_main_camera(camera)
            self._apply_processing_scope()
        self._display_camera = camera
        self._shown_main_camera = self._mediator.main_camera
        self._refresh_view_roles()
        self.refresh_presentation()

    def _cycle_display_camera(self) -> None:
        cameras = self._display_cameras()
        if not cameras:
            return
        current = self._display_camera
        try:
            index = cameras.index(current)
        except ValueError:
            index = -1
        self._select_display_camera(cameras[(index + 1) % len(cameras)])

    def toggle_aim_point_selection(self) -> None:
        if self._aim_point_selection_active:
            self._set_aim_point_selection(False)
            return
        self.start_aim_point_selection()

    def start_aim_point_selection(self) -> None:
        self._abort_motion_calibration("настройка прицельной точки")
        self._set_aim_point_selection(True)
        if self.operator_window.isVisible():
            self.operator_window.hide()

    def _set_aim_point_selection(self, active: bool) -> None:
        active = bool(active)
        was_active = self._aim_point_selection_active
        self._aim_point_selection_active = active
        self.aim_point_button.setText(
            "ПРИЦЕЛ: НАСТРОЙКА" if active else "ПРИЦЕЛ"
        )
        if active and not was_active:
            self._operator_motion_resume_requires_neutral = True
            self._submit_aim_point_neutral_motion()
        if hasattr(self, "operator_window"):
            self.operator_window.set_aim_point_selection_state(active)

    def _submit_aim_point_neutral_motion(self) -> None:
        if not self._ui_config.input.enabled:
            return
        timestamp_ns = self._clock_ns()
        sample = OperatorMotionSample(
            enabled=True,
            mode=self._operator_control_mode,
            velocity_x_deg_s=0.0,
            velocity_y_deg_s=0.0,
            timestamp_ns=timestamp_ns,
        )
        self._mediator.submit_operator_motion(sample)
        self._last_operator_motion_sample = sample
        self._last_operator_motion_submit_ns = timestamp_ns

    @staticmethod
    def _disabled_focus_feedback_state() -> FocusFeedbackState:
        return FocusFeedbackState(
            mode=FocusFeedbackMode.OFF,
            session_id=0,
            active_camera=None,
            active_generation=None,
            latest_sample=None,
        )

    def _current_focus_feedback_state(self) -> FocusFeedbackState:
        provider = self._focus_feedback_state_provider
        if provider is None:
            return self._disabled_focus_feedback_state()
        state = provider()
        if not isinstance(state, FocusFeedbackState):
            raise TypeError("focus_feedback_state_provider must return FocusFeedbackState")
        return state

    def _set_focus_feedback_mode(self, mode: FocusFeedbackMode) -> FocusFeedbackState:
        if not isinstance(mode, FocusFeedbackMode):
            raise TypeError("mode must be FocusFeedbackMode")
        callback = self._set_focus_feedback_mode_callback
        if callback is None:
            state = self._disabled_focus_feedback_state()
        else:
            state = callback(mode)
            if not isinstance(state, FocusFeedbackState):
                raise TypeError("set_focus_feedback_mode must return FocusFeedbackState")
        if hasattr(self, "operator_window"):
            self.operator_window.set_focus_feedback_state(state)
        return state

    def _refresh_focus_feedback_presentation(self) -> None:
        if not hasattr(self, "operator_window"):
            return
        self.operator_window.set_focus_feedback_state(
            self._current_focus_feedback_state()
        )

    def _set_vt11_ui_config(self, config: Vt11UiConfig) -> None:
        if not isinstance(config, Vt11UiConfig):
            raise TypeError("config must be Vt11UiConfig")
        next_ui_config = replace(self._ui_config, vt11=config)
        if next_ui_config == self._ui_config:
            return
        if self._apply_vt11_ui_config is not None:
            self._apply_vt11_ui_config(config)
        if self._persist_ui_config is not None:
            self._persist_ui_config(next_ui_config)
        self._ui_config = next_ui_config

    def _set_vision_processing_scope(self, scope: ProcessingScope) -> None:
        if not isinstance(scope, ProcessingScope):
            raise TypeError("scope must be ProcessingScope")
        if scope is self._vision_processing_scope:
            return
        previous = self._vision_processing_scope
        self._vision_processing_scope = scope
        try:
            self._apply_processing_scope()
        except Exception:
            self._vision_processing_scope = previous
            raise

    def _apply_processing_scope(self) -> None:
        if (
            self._dual_detector_previous is not None
            and self._apply_temporary_vision_processing_scope is not None
        ):
            self._apply_temporary_vision_processing_scope(
                self._vision_processing_scope, self._mediator.main_camera
            )
            return
        if self._apply_vision_processing_scope is None:
            return
        self._apply_vision_processing_scope(
            self._vision_processing_scope,
            self._mediator.main_camera,
        )

    def _set_operator_input_config(self, config: OperatorInputConfig) -> None:
        if not isinstance(config, OperatorInputConfig):
            raise TypeError("config must be OperatorInputConfig")
        previous = self._ui_config.input
        next_ui_config = replace(self._ui_config, input=config)
        if next_ui_config != self._ui_config and self._persist_ui_config is not None:
            self._persist_ui_config(next_ui_config)
        self._ui_config = next_ui_config
        if hasattr(self, "operator_input_runtime"):
            self.operator_input_runtime.apply_config(config)
        if hasattr(self, "operator_window"):
            self.operator_window.set_operator_input_config(config)
        self._refresh_operator_control_label()
        if config != previous:
            changed_fields: list[str] = []
            if config.enabled != previous.enabled:
                changed_fields.append("enabled")
            if config.deadzone != previous.deadzone:
                changed_fields.append("deadzone")
            for field_name in (
                "full_max_speed_x_deg_s",
                "full_max_speed_y_deg_s",
                "trim_max_speed_x_deg_s",
                "trim_max_speed_y_deg_s",
            ):
                if getattr(config, field_name) != getattr(previous, field_name):
                    changed_fields.append(field_name)
            if config.bindings != previous.bindings:
                changed_fields.append("bindings")
            self._emit_operator_input_event(
                "config_changed",
                enabled=config.enabled,
                changed_fields=changed_fields,
            )

    def _start_input_binding_capture(self, action: str, slot: int) -> None:
        if slot not in (1, 2):
            raise ValueError("input binding slot must be 1 or 2")
        if not hasattr(self, "operator_input_runtime"):
            raise RuntimeError("operator input runtime is not ready")
        self._emit_operator_input_event(
            "binding_capture_started",
            action=action,
            slot=slot,
        )
        self.operator_input_runtime.begin_capture(
            lambda binding: self._finish_input_binding_capture(
                action, slot, binding
            )
        )

    def _finish_input_binding_capture(
        self,
        action: str,
        slot: int,
        binding: InputBindingConfig | None,
    ) -> None:
        if binding is None:
            self.operator_window.cancel_input_capture()
            self._emit_operator_input_event(
                "binding_capture_cancelled",
                action=action,
                slot=slot,
            )
            return
        self._emit_operator_input_event(
            "binding_captured",
            action=action,
            slot=slot,
            binding=binding,
        )
        action_bindings = getattr(self._ui_config.input.bindings, action)
        next_action = replace(action_bindings, **{f"binding_{slot}": binding})
        bindings = replace(self._ui_config.input.bindings, **{action: next_action})
        self._set_operator_input_config(
            replace(self._ui_config.input, bindings=bindings)
        )

    def _refresh_operator_control_label(self) -> None:
        if not hasattr(self, "operator_control_label"):
            return
        label = (
            "ПОЛНОЕ"
            if self._operator_control_mode is OperatorControlMode.FULL
            else "ДОВОДКА"
        )
        self.operator_control_label.setText(f"УПРАВЛЕНИЕ: {label}")
        enabled = self._ui_config.input.enabled
        self.operator_control_label.setEnabled(enabled)
        self.operator_control_label.setToolTip(
            "Расширенное управление включено"
            if enabled
            else "Расширенное управление выключено в настройках ввода"
        )

    def _set_show_stereo_right_camera(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if CameraRole.STEREO_RIGHT not in self._available_cameras:
            enabled = False
        next_ui_config = replace(
            self._ui_config,
            show_stereo_right_camera=enabled,
        )
        if not enabled and self._mediator.main_camera is CameraRole.STEREO_RIGHT:
            self._abort_motion_calibration("правая камера скрыта")
            self._set_aim_point_selection(False)
            self._mediator.select_main_camera(CameraRole.OVERVIEW)
            self._apply_processing_scope()
            self._display_camera = CameraRole.OVERVIEW
            self._shown_main_camera = CameraRole.OVERVIEW
        if next_ui_config != self._ui_config and self._persist_ui_config is not None:
            self._persist_ui_config(next_ui_config)
        self._ui_config = next_ui_config
        self._show_stereo_right_camera = enabled
        if not enabled and self._display_camera is CameraRole.STEREO_RIGHT:
            self._display_camera = self._mediator.main_camera
        self._refresh_view_roles()
        self.refresh_presentation()

    def reset_aim_point(self, camera: CameraRole) -> None:
        if camera not in _DISPLAY_CAMERA_ORDER:
            raise ValueError(f"unsupported aiming camera: {camera.value}")
        point = AimPointConfig(x_px=None, y_px=None)
        points = self._aiming_config.aim_points
        if camera is CameraRole.OVERVIEW:
            points = replace(points, overview=point)
        elif camera is CameraRole.STEREO_LEFT:
            points = replace(points, stereo_left=point)
        else:
            points = replace(points, stereo_right=point)
        config = replace(self._aiming_config, aim_points=points)
        self._apply_aiming_config(config)
        self._refresh_aim_point()

    def _apply_aiming_config(self, config: AimingConfig) -> None:
        self._on_apply_aiming_tuning(config)
        self._aiming_config = config
        if hasattr(self, "operator_window"):
            self.operator_window.set_aiming_config(config)

    def refresh_presentation(self) -> None:
        self.operator_window.set_tracking_diagnostics(
            self._mediator.tracking_diagnostics
        )
        if self._mediator.main_camera is not self._shown_main_camera:
            previous = self._shown_main_camera
            self._shown_main_camera = self._mediator.main_camera
            self._apply_processing_scope()
            if self._display_camera is previous:
                self._display_camera = self._mediator.main_camera
            self._refresh_view_roles()
        if self._mediator.selected_target != self._shown_selection:
            self._shown_selection = self._mediator.selected_target
            for view in self._all_video_views():
                view.set_selected_target(self._shown_selection)
        self._refresh_distance_presentation()
        self._refresh_aim_point()
        self._refresh_motion_calibration_guide()
        self._refresh_focus_feedback_presentation()
        now_ns = self._clock_ns()
        for view in self._all_video_views():
            if view.isVisible():
                view.refresh_freshness(now_ns)
        self._refresh_recording_presentation(now_ns)
        if self._show_diagnostic_clock:
            now = self._wall_clock()
            milliseconds = now.microsecond // 1000
            self.now_label.setText(f"NOW {now:%H:%M:%S}.{milliseconds:03d}")

    def _refresh_motion_calibration_guide(self) -> None:
        calibration = self.motion_calibration_window
        guide = None
        if (
            calibration is not None
            and calibration.calibration_camera is self.main_view.camera
        ):
            guide = calibration.current_click_guide
        self.main_view.set_calibration_click_guide(guide)
        self.preview_view.set_calibration_click_guide(None)
        self.preview_view_2.set_calibration_click_guide(None)

    @staticmethod
    def _format_horizon_seconds(horizon_ms: int) -> str:
        return f"{horizon_ms / 1000:.2f} с"

    def _apply_tracking_control_tuning(
        self, config: TrackingControlConfig
    ) -> None:
        self._on_apply_tracking_control_tuning(config)
        self._tracking_control_config = config
        if hasattr(self, "operator_window"):
            self.operator_window.set_tracking_control_config(config)
        horizon_step = min(20, max(0, round(config.prediction.horizon_ms / 50)))
        if self.horizon_slider.value() != horizon_step:
            self.horizon_slider.blockSignals(True)
            try:
                self.horizon_slider.setValue(horizon_step)
            finally:
                self.horizon_slider.blockSignals(False)
        self.horizon_value_label.setText(
            self._format_horizon_seconds(config.prediction.horizon_ms)
        )

    def _horizon_changed(self, step: int) -> None:
        horizon_ms = step * 50
        current = self._tracking_control_config
        if current.prediction.horizon_ms == horizon_ms:
            self.horizon_value_label.setText(
                self._format_horizon_seconds(horizon_ms)
            )
            return
        config = replace(
            current,
            prediction=replace(current.prediction, horizon_ms=horizon_ms),
        )

        try:
            self._on_apply_tracking_control_tuning(config)
            self._tracking_control_config = config
            self.operator_window.set_tracking_control_horizon_ms(horizon_ms)
            self.horizon_value_label.setText(
                self._format_horizon_seconds(horizon_ms)
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            old_step = min(
                20, max(0, round(current.prediction.horizon_ms / 50))
            )
            self.horizon_slider.blockSignals(True)
            try:
                self.horizon_slider.setValue(old_step)
            finally:
                self.horizon_slider.blockSignals(False)
            self.horizon_value_label.setText(
                self._format_horizon_seconds(current.prediction.horizon_ms)
            )
            return

    def _step_prediction_horizon(self, delta_steps: int) -> None:
        if delta_steps == 0:
            return
        next_step = min(
            self.horizon_slider.maximum(),
            max(
                self.horizon_slider.minimum(),
                self.horizon_slider.value() + delta_steps,
            ),
        )
        self.horizon_slider.setValue(next_step)

    def _set_tracking_visualization(
        self, config: TrackingVisualizationConfig
    ) -> None:
        if self._persist_tracking_visualization is not None:
            self._persist_tracking_visualization(config)
        self._tracking_visualization_config = config
        self._apply_tracking_visualization_to_views()

    def _apply_tracking_visualization_to_views(self) -> None:
        config = self._tracking_visualization_config
        main_is_control = self._display_camera is self._mediator.main_camera
        self.main_view.set_tracking_visualization(
            show_search_region=config.show_search_region if main_is_control else False,
            show_best_candidate=config.show_best_candidate if main_is_control else False,
            show_control_prediction=(
                config.show_control_prediction if main_is_control else False
            ),
        )
        for preview in (self.preview_view, self.preview_view_2):
            preview.set_tracking_visualization(
                show_search_region=False,
                show_best_candidate=False,
                show_control_prediction=False,
            )

    def _distance_mode_changed(self, index: int) -> None:
        if self._syncing_distance_controls:
            return
        if not 0 <= index < len(_DISTANCE_MODE_OPTIONS):
            return
        mode, _label = _DISTANCE_MODE_OPTIONS[index]
        self._set_dual_detector_mode(mode is DistanceMeasurementMode.STEREO_DUAL_DETECTOR)
        self._mediator.set_distance_mode(mode)
        self.operator_window.set_stereo_distance_mode(mode)
        self._refresh_distance_presentation()

    def _set_distance_mode_from_settings(self, mode: DistanceMeasurementMode) -> None:
        self.distance_mode_combo.setCurrentIndex(_DISTANCE_MODE_INDEX[mode])

    def _select_vision_processor(
        self, camera: CameraRole, selection: VisionProcessorSelection
    ) -> None:
        if self._apply_vision_processor_selection is None:
            return
        self._apply_vision_processor_selection(camera, selection)
        self._vision_processor_selections[camera] = selection

    def _set_dual_detector_mode(self, enabled: bool) -> None:
        if enabled and self._dual_detector_previous is None:
            previous = {
                camera: self._vision_processor_selections[camera]
                for camera in (CameraRole.STEREO_LEFT, CameraRole.STEREO_RIGHT)
                if camera in self._vision_processor_selections
            }
            self._dual_detector_previous = (self._vision_processing_scope, previous)
            legacy = VisionProcessorSelection(DEFAULT_VISION_PROCESSOR_CLASS, "default")
            for camera in previous:
                self._select_temporary_vision_processor(camera, legacy)
            self._set_temporary_processing_scope(ProcessingScope.MAIN_AND_PREVIEW)
        elif not enabled and self._dual_detector_previous is not None:
            scope, selections = self._dual_detector_previous
            self._dual_detector_previous = None
            for camera, selection in selections.items():
                self._select_temporary_vision_processor(camera, selection)
            self._set_temporary_processing_scope(scope)

    def _select_temporary_vision_processor(
        self, camera: CameraRole, selection: VisionProcessorSelection
    ) -> None:
        callback = (
            self._apply_temporary_vision_processor_selection
            or self._apply_vision_processor_selection
        )
        if callback is not None:
            callback(camera, selection)
            self._vision_processor_selections[camera] = selection
            self.operator_window.show_runtime_detector_selection(camera, selection)

    def _set_temporary_processing_scope(self, scope: ProcessingScope) -> None:
        callback = self._apply_temporary_vision_processing_scope
        if callback is None:
            self._set_vision_processing_scope(scope)
            self.operator_window.show_runtime_processing_scope(scope)
            return
        callback(scope, self._mediator.main_camera)
        self._vision_processing_scope = scope
        self.operator_window.show_runtime_processing_scope(scope)

    def _manual_distance_changed(self, value_m: int) -> None:
        if self._syncing_distance_controls:
            return
        self._mediator.set_manual_distance_m(value_m)
        self._refresh_distance_presentation()

    def _refresh_distance_presentation(self) -> None:
        mode = self._mediator.distance_mode
        manual_distance_m = self._mediator.manual_distance_m
        stereo_left_main = (
            self._display_camera is CameraRole.STEREO_LEFT
            and self._mediator.main_camera is CameraRole.STEREO_LEFT
        )

        distance = self._mediator.current_distance
        expected_source = (
            DistanceSource.MANUAL
            if mode is DistanceMeasurementMode.CONSTANT
            else DistanceSource.STEREO
        )
        display_distance = (
            distance
            if stereo_left_main
            and distance is not None
            and distance.source is expected_source
            else None
        )

        self._syncing_distance_controls = True
        try:
            self.distance_mode_combo.setCurrentIndex(_DISTANCE_MODE_INDEX[mode])
            self.distance_mode_combo.setEnabled(stereo_left_main)
            self.distance_slider.setValue(manual_distance_m)
            show_slider = stereo_left_main and mode is DistanceMeasurementMode.CONSTANT
            self.distance_slider.setVisible(show_slider)
            self.distance_slider.setEnabled(show_slider)

            if not stereo_left_main:
                self.distance_value_label.setText("—")
            elif mode is DistanceMeasurementMode.CONSTANT:
                self.distance_value_label.setText(f"{manual_distance_m} м")
            else:
                self.distance_value_label.setText(
                    "—"
                    if display_distance is None
                    else f"{display_distance.distance_m:.1f} м"
                )
        finally:
            self._syncing_distance_controls = False

        self.main_view.set_target_distance(display_distance)
        self.preview_view.set_target_distance(None)
        self.preview_view_2.set_target_distance(None)

    def _refresh_aim_point(self) -> None:
        result = self.main_view.displayed_result
        point = None
        configured = False
        if result is not None and result.frame.camera in _DISPLAY_CAMERA_ORDER:
            camera = result.frame.camera
            point = self._mediator.aiming.aim_point(camera, result.frame)
            config = self._aim_point_config(camera)
            configured = config.x_px is not None or config.y_px is not None
        self.main_view.set_aim_point(point, configured=configured)
        self.preview_view.set_aim_point(None, configured=False)
        self.preview_view_2.set_aim_point(None, configured=False)

    def _aim_point_config(self, camera: CameraRole) -> AimPointConfig:
        points = self._aiming_config.aim_points
        if camera is CameraRole.OVERVIEW:
            return points.overview
        if camera is CameraRole.STEREO_LEFT:
            return points.stereo_left
        if camera is CameraRole.STEREO_RIGHT:
            return points.stereo_right
        raise ValueError(f"unsupported aiming camera: {camera.value}")

    def _camera_session_accepted(self, session: CameraSessionStarted) -> None:
        if self.motion_calibration_window is not None:
            self.motion_calibration_window.accept_camera_session(session)
        self._prepared_frames.pop(session.camera, None)
        self._tracking_diagnostics.pop(session.camera, None)
        self._acquisition_candidates.pop(session.camera, None)
        self._apply_camera_to_views(session.camera)
        self.refresh_presentation()

    def _vision_result_accepted(self, result: VisionResult) -> None:
        if self.motion_calibration_window is not None:
            self.motion_calibration_window.accept_vision_result(result)
        prepared = self._frame_preparer(result)
        camera = result.frame.camera
        self._prepared_frames[camera] = prepared
        binding = self._camera_bindings[camera]
        diagnostics = binding.tracking_diagnostics.get()
        if self._diagnostics_match_result(diagnostics, result):
            assert diagnostics is not None
            self._tracking_diagnostics[camera] = diagnostics
        else:
            self._tracking_diagnostics.pop(camera, None)
        candidates = binding.acquisition_candidates.get()
        if self._candidate_set_matches_result(candidates, result):
            assert candidates is not None
            self._acquisition_candidates[camera] = candidates
        else:
            self._acquisition_candidates.pop(camera, None)
        self._apply_camera_to_views(camera)
        self._refresh_recording_presentation(self._clock_ns())
        recording_diagnostics = (
            diagnostics if self._diagnostics_match_result(diagnostics, result) else None
        )
        self._recording_accept_result(result, recording_diagnostics)

    @staticmethod
    def _diagnostics_match_result(
        diagnostics: VisionTrackingDiagnostics | None,
        result: VisionResult,
    ) -> bool:
        return bool(
            diagnostics is not None
            and diagnostics.camera is result.frame.camera
            and diagnostics.generation == result.frame.generation
            and diagnostics.frame_id == result.frame.frame_id
        )

    @staticmethod
    def _candidate_set_matches_result(
        candidates: TargetCandidateSet | None,
        result: VisionResult,
    ) -> bool:
        return bool(
            candidates is not None
            and candidates.camera is result.frame.camera
            and candidates.generation == result.frame.generation
            and candidates.frame_id == result.frame.frame_id
        )

    def _camera_status_changed(self, status: CameraStatus) -> None:
        if self.motion_calibration_window is not None:
            self.motion_calibration_window.accept_camera_status(status)
        self._camera_statuses[status.camera] = status
        self._apply_camera_to_views(status.camera)
        self.operator_window.set_camera_status(status.camera, status)

    def _turret_state_changed(self, _state: TurretState) -> None:
        if self.motion_calibration_window is not None:
            self.motion_calibration_window.accept_turret_state(_state)
        self._refresh_turret_controls()
        self.refresh_presentation()

    def _refresh_view_roles(self) -> None:
        previews = self._preview_cameras(self._display_camera)
        self.main_view.set_camera(self._display_camera)
        self.preview_view.set_camera(previews[0])
        if len(previews) > 1:
            self.preview_view_2.set_camera(previews[1])
            self.preview_view_2.show()
        else:
            self.preview_view_2.hide()
        for view in self._all_video_views():
            if not view.isVisible() and view is self.preview_view_2:
                continue
            self._apply_view_state(view)
        self.video_area.layout_views()
        self._apply_tracking_visualization_to_views()

    def _apply_view_state(self, view: VideoView) -> None:
        camera = view.camera
        is_control_main = (
            view is self.main_view and camera is self._mediator.main_camera
        )
        view.set_prepared_frame(self._prepared_frames.get(camera))
        view.set_selected_target(self._mediator.selected_target)
        view.set_tracking_diagnostics(
            self._tracking_diagnostics.get(camera) if is_control_main else None
        )
        view.set_acquisition_candidates(
            self._acquisition_candidates.get(camera) if is_control_main else None
        )
        result = view.displayed_result
        control = self._control_visualization_for_result(result) if is_control_main else None
        model = (
            None
            if result is None or not is_control_main
            else self._mediator.control_camera_model(
                result.frame.camera,
                result.frame.generation,
            )
        )
        view.set_tracking_control_visualization(control, model)
        view.set_camera_status(self._camera_statuses.get(camera))

    def _apply_camera_to_views(self, camera: CameraRole) -> None:
        for view in self._all_video_views():
            if view.camera is camera:
                self._apply_view_state(view)

    def _all_video_views(self) -> tuple[VideoView, VideoView, VideoView]:
        return self.main_view, self.preview_view, self.preview_view_2

    def _display_cameras(self) -> tuple[CameraRole, ...]:
        return tuple(
            camera
            for camera in self._available_cameras
            if camera is not CameraRole.STEREO_RIGHT or self._show_stereo_right_camera
        )

    def _preview_cameras(self, main_camera: CameraRole) -> tuple[CameraRole, ...]:
        return tuple(camera for camera in self._display_cameras() if camera is not main_camera)

    def _control_visualization_for_result(
        self,
        result: VisionResult | None,
    ) -> TrackingControlVisualization | None:
        visualization = self._mediator.tracking_control_visualization
        selected = self._mediator.selected_target
        if (
            result is None
            or visualization is None
            or selected is None
            or visualization.target != selected
            or visualization.camera is not result.frame.camera
            or visualization.generation != result.frame.generation
            or visualization.frame_id != result.frame.frame_id
        ):
            return None
        return visualization

    def _handle_main_click(
        self,
        displayed_result: VisionResult,
        x_px: float,
        y_px: float,
    ) -> None:
        if displayed_result is not self.main_view.displayed_result:
            return
        if not self.main_view.interaction_allowed(
            self._mediator.session_gate,
            self._clock_ns(),
        ):
            return
        if self._aim_point_selection_active:
            self._apply_aim_point_click(displayed_result, x_px, y_px)
            self.refresh_presentation()
            return
        if displayed_result.frame.camera is not self._mediator.main_camera:
            return
        if (
            self.motion_calibration_window is not None
            and self.motion_calibration_window.handle_click(
                displayed_result, x_px, y_px
            )
        ):
            self.refresh_presentation()
            return
        mode = self._mediator.turret_state.control_mode
        if mode is TurretControlMode.RELATIVE:
            self._mediator.handle_relative_click(displayed_result, x_px, y_px)
        elif mode is TurretControlMode.TRACKING:
            candidates = self._acquisition_candidates.get(
                displayed_result.frame.camera
            )
            pending = self._mediator.pending_selection
            if (
                pending is not None
                and self._candidate_set_matches_result(candidates, displayed_result)
                and candidates is not None
                and candidates.selection_id == pending.selection_id
            ):
                selected = candidate_at_point(
                    candidates.candidates,
                    x_px,
                    y_px,
                    tolerance_px=self._ui_config.vt11.candidate_click_tolerance_px,
                )
                if selected is not None:
                    self._mediator.request_target_candidate_selection(
                        candidates,
                        selected.candidate_id,
                        x_px,
                        y_px,
                    )
                    self.refresh_presentation()
                    return
            self._record_selection_for_pending(displayed_result, x_px, y_px)
            self._mediator.request_target_selection(
                displayed_result,
                x_px,
                y_px,
                auto_select_candidate_on_first_click=(
                    self._ui_config.vt11.auto_select_candidate_on_first_click
                ),
                candidate_click_tolerance_px=(
                    self._ui_config.vt11.candidate_click_tolerance_px
                ),
            )
        self.refresh_presentation()

    def _nudge_aim_point(self, dx_steps: int, dy_steps: int) -> bool:
        if not self._aim_point_selection_active:
            return False
        if isinstance(dx_steps, bool) or not isinstance(dx_steps, int):
            raise TypeError("dx_steps must be an integer")
        if isinstance(dy_steps, bool) or not isinstance(dy_steps, int):
            raise TypeError("dy_steps must be an integer")
        if dx_steps == 0 and dy_steps == 0:
            return False
        displayed_result = self.main_view.displayed_result
        if displayed_result is None:
            return False
        camera = displayed_result.frame.camera
        if camera is not self._mediator.main_camera or camera not in _DISPLAY_CAMERA_ORDER:
            return False
        height, width = displayed_result.frame.image.shape[:2]
        current = self._aim_point_config(camera)
        displayed_x, displayed_y = self._mediator.aiming.aim_point(
            camera, displayed_result.frame
        )
        step_px = self._ui_config.aim_point_step_px
        x_value = current.x_px
        y_value = current.y_px
        if dx_steps:
            x_value = min(
                max(round(displayed_x + dx_steps * step_px), 0),
                width - 1,
            )
        if dy_steps:
            y_value = min(
                max(round(displayed_y + dy_steps * step_px), 0),
                height - 1,
            )
        point = AimPointConfig(x_px=x_value, y_px=y_value)
        config = self._aiming_config_with_point(camera, point)
        try:
            self._apply_aiming_config(config)
        except (OSError, RuntimeError, TypeError, ValueError):
            LOGGER.exception("Aim-point nudge failed camera=%s", camera.value)
            return False
        self._refresh_aim_point()
        return True

    def _aiming_config_with_point(
        self, camera: CameraRole, point: AimPointConfig
    ) -> AimingConfig:
        points = self._aiming_config.aim_points
        if camera is CameraRole.OVERVIEW:
            points = replace(points, overview=point)
        elif camera is CameraRole.STEREO_LEFT:
            points = replace(points, stereo_left=point)
        elif camera is CameraRole.STEREO_RIGHT:
            points = replace(points, stereo_right=point)
        else:
            raise ValueError(f"unsupported aiming camera: {camera.value}")
        return replace(self._aiming_config, aim_points=points)

    def _apply_aim_point_click(
        self,
        displayed_result: VisionResult,
        x_px: float,
        y_px: float,
    ) -> None:
        camera = displayed_result.frame.camera
        if camera not in _DISPLAY_CAMERA_ORDER:
            return
        height, width = displayed_result.frame.image.shape[:2]
        x_value = min(max(round(x_px), 0), width - 1)
        y_value = min(max(round(y_px), 0), height - 1)
        point = AimPointConfig(x_px=x_value, y_px=y_value)
        config = self._aiming_config_with_point(camera, point)
        try:
            self._apply_aiming_config(config)
        except (OSError, RuntimeError, TypeError, ValueError):
            LOGGER.exception("Aim-point update failed camera=%s", camera.value)
            return
        self._set_aim_point_selection(False)

    @staticmethod
    def _unavailable_recording_start(
        _camera: CameraRole,
        _width: int,
        _height: int,
    ) -> RecordingSessionInfo:
        raise RuntimeError("recording is not connected to ApplicationRuntime")

    def _toggle_recording(self) -> None:
        state = self._recording_runtime.state
        if state is RecordingState.RECORDING:
            self._stop_recording()
            return
        if state is RecordingState.FAILED:
            self._stop_recording()
        result = self.main_view.displayed_result
        if result is None:
            LOGGER.warning("Recording start ignored because main camera has no frame")
            return
        camera = result.frame.camera
        height, width = result.frame.image.shape[:2]
        try:
            self._start_recording(camera, width, height)
        except (OSError, RuntimeError, ValueError):
            LOGGER.exception("Recording start failed")
            self._recording_camera = None
            self._recording_pending = None
            self._recording_ui_started_ns = None
            return
        self._recording_camera = camera
        self._recording_pending = None
        self._recording_ui_started_ns = self._clock_ns()
        self._recording_failure_reported = None
        LOGGER.info("Recording started camera=%s", camera.value)
        self._refresh_recording_presentation(self._clock_ns())

    def _stop_recording(self) -> None:
        state = self._recording_runtime.state
        if state is RecordingState.IDLE:
            self._recording_camera = None
            self._recording_pending = None
            self._recording_ui_started_ns = None
            return
        if state is RecordingState.RECORDING:
            self._flush_recording_pending()
        try:
            status = self._recording_runtime.stop()
        except RuntimeError:
            LOGGER.exception("Recording stop failed")
            status = RecordingSessionStatus.FAILED
        if status is RecordingSessionStatus.FAILED:
            failure = self._recording_runtime.poll_failure()
            LOGGER.error("Recording session failed: %s", failure or "unknown failure")
        else:
            LOGGER.info("Recording stopped")
        self._recording_camera = None
        self._recording_pending = None
        self._recording_ui_started_ns = None
        self._refresh_recording_presentation(self._clock_ns())

    def _refresh_recording_presentation(self, now_ns: int) -> None:
        state = self._recording_runtime.state
        if state is RecordingState.FAILED:
            failure = self._recording_runtime.poll_failure()
            if failure is not self._recording_failure_reported:
                self._recording_failure_reported = failure
                LOGGER.error("Recording writer failed: %s", failure or "unknown failure")
            self._stop_recording()
            state = self._recording_runtime.state
        if state is RecordingState.RECORDING:
            self.recording_button.setText("STOP")
            self.recording_button.setEnabled(True)
            started_ns = self._recording_ui_started_ns
            elapsed_ns = 0 if started_ns is None else max(0, now_ns - started_ns)
            total_seconds = elapsed_ns // 1_000_000_000
            hours, remainder = divmod(total_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            self.recording_time_label.setText(f"{hours:02d}:{minutes:02d}:{seconds:02d}")
            return
        self.recording_button.setText("REC")
        self.recording_button.setEnabled(self.main_view.displayed_result is not None)
        self.recording_time_label.setText("00:00:00")

    def _recording_accept_result(
        self,
        result: VisionResult,
        diagnostics: VisionTrackingDiagnostics | None,
    ) -> None:
        if (
            self._recording_runtime.state is not RecordingState.RECORDING
            or self._recording_camera is not result.frame.camera
        ):
            return
        self._flush_recording_pending()
        control = self._control_visualization_for_result(result)
        control_prediction = None
        control_state = None
        if control is not None:
            model = self._mediator.control_camera_model(
                result.frame.camera, result.frame.generation
            )
            projected = (
                None if model is None else project_control_prediction(control, model)
            )
            if projected is not None:
                control_prediction = RecordingControlPrediction(
                    from_point=RecordingPoint(*projected.observed_px),
                    to_point=RecordingPoint(*projected.predicted_px),
                )
            control_state = RecordingControlState(
                prediction_enabled=self._tracking_control_config.prediction.enabled,
                rate_valid_x=control.rate_valid_x,
                rate_valid_y=control.rate_valid_y,
            )
        self._recording_pending = _PendingRecordingFrame(
            result=result,
            diagnostics=diagnostics,
            selected_target=self._mediator.selected_target,
            control_prediction=control_prediction,
            control_state=control_state,
        )

    def _record_selection_for_pending(
        self,
        result: VisionResult,
        x_px: float,
        y_px: float,
    ) -> None:
        pending = self._recording_pending
        if (
            pending is None
            or self._recording_runtime.state is not RecordingState.RECORDING
            or pending.result is not result
        ):
            return
        pending.selection = RecordingSelection(RecordingPoint(float(x_px), float(y_px)))

    def _flush_recording_pending(self) -> None:
        pending = self._recording_pending
        self._recording_pending = None
        session = self._recording_runtime.session
        if pending is None or session is None:
            return
        packet = assemble_recording_frame_packet(
            result=pending.result,
            session_started_monotonic_ns=session.started_monotonic_ns,
            diagnostics=pending.diagnostics,
            selected_target=pending.selected_target,
            selection=pending.selection,
            control_prediction=pending.control_prediction,
            control_state=pending.control_state,
        )
        try:
            self._recording_runtime.submit(packet)
        except (TypeError, ValueError) as error:
            LOGGER.error("Recording packet rejected: %s", error)

    def _activate_crosshair_action(self) -> None:
        result = self.main_view.displayed_result
        point = self.main_view.aim_point
        if result is None or point is None:
            return
        self._handle_main_click(result, point[0], point[1])

    def _emit_operator_input_event(
        self,
        event_type: str,
        *,
        timestamp_ns: int | None = None,
        **fields: object,
    ) -> None:
        result = (
            self.main_view.displayed_result if hasattr(self, "main_view") else None
        )
        session = (
            self._recording_runtime.session
            if hasattr(self, "_recording_runtime")
            and self._recording_runtime.state is RecordingState.RECORDING
            else None
        )
        emit_event(
            LOGGER,
            "OPERATOR_INPUT_EVENT",
            source_instance="ui:operator_input",
            event_monotonic_ns=timestamp_ns,
            event_type=event_type,
            operator_control_mode=self._operator_control_mode.value,
            recording_session_id=(
                None if session is None else session.paths.session_id
            ),
            recording_camera=None if session is None else session.camera.value,
            camera=None if result is None else result.frame.camera.value,
            generation=None if result is None else result.frame.generation,
            frame_id=None if result is None else result.frame.frame_id,
            **fields,
        )

    def _observe_operator_input_devices(self, snapshot: OperatorInputSnapshot) -> None:
        if not snapshot.enabled:
            return
        if snapshot.joystick_backend_ok != self._last_operator_joystick_backend_ok:
            if self._last_operator_joystick_backend_ok is not None:
                self._emit_operator_input_event(
                    (
                        "joystick_backend_recovered"
                        if snapshot.joystick_backend_ok
                        else "joystick_backend_unavailable"
                    ),
                    timestamp_ns=snapshot.timestamp_ns,
                )
            elif not snapshot.joystick_backend_ok:
                self._emit_operator_input_event(
                    "joystick_backend_unavailable",
                    timestamp_ns=snapshot.timestamp_ns,
                )
            self._last_operator_joystick_backend_ok = snapshot.joystick_backend_ok

        previous = set(self._last_operator_joysticks)
        current = set(snapshot.connected_joysticks)
        for guid, name in sorted(current - previous):
            self._emit_operator_input_event(
                "joystick_connected",
                timestamp_ns=snapshot.timestamp_ns,
                joystick_guid=guid,
                joystick_name=name,
            )
        for guid, name in sorted(previous - current):
            self._emit_operator_input_event(
                "joystick_disconnected",
                timestamp_ns=snapshot.timestamp_ns,
                joystick_guid=guid,
                joystick_name=name,
            )
        self._last_operator_joysticks = snapshot.connected_joysticks

    def _handle_operator_input_snapshot(
        self, snapshot: OperatorInputSnapshot
    ) -> None:
        self._observe_operator_input_devices(snapshot)

        if snapshot.enabled and snapshot.emergency_stop_activated:
            self._operator_motion_resume_requires_neutral = True
            self._emergency_stop()
            return
        if snapshot.enabled and snapshot.toggle_motor_activated:
            self._toggle_motor()
        if snapshot.enabled and snapshot.toggle_recording_activated:
            self._toggle_recording()
        if snapshot.enabled and snapshot.toggle_turret_mode_activated:
            self._request_other_mode()
        if snapshot.enabled and snapshot.cycle_camera_activated:
            self._cycle_display_camera()

        if snapshot.aim_point_toggle_activated:
            self.toggle_aim_point_selection()
            if not self._aim_point_selection_active:
                # Do not let a held manual input resume motion in the same poll that
                # exits the modal aim-point mode. A later neutral sample re-arms it.
                self._submit_operator_motion_snapshot(snapshot, force_neutral=True)
                return

        if self._aim_point_selection_active:
            dx_steps = int(snapshot.aim_point_right_activated) - int(
                snapshot.aim_point_left_activated
            )
            dy_steps = int(snapshot.aim_point_down_activated) - int(
                snapshot.aim_point_up_activated
            )
            if dx_steps or dy_steps:
                self._nudge_aim_point(dx_steps, dy_steps)
            self._submit_operator_motion_snapshot(snapshot, force_neutral=True)
            return

        if self._operator_motion_resume_requires_neutral:
            if snapshot.horizontal != 0.0 or snapshot.vertical != 0.0:
                self._submit_operator_motion_snapshot(snapshot, force_neutral=True)
                return
            self._operator_motion_resume_requires_neutral = False

        if snapshot.enabled and snapshot.toggle_control_mode_activated:
            previous_mode = self._operator_control_mode
            self._operator_control_mode = (
                OperatorControlMode.FULL
                if self._operator_control_mode is OperatorControlMode.TRIM
                else OperatorControlMode.TRIM
            )
            self._refresh_operator_control_label()
            self._emit_operator_input_event(
                "control_mode_changed",
                timestamp_ns=snapshot.timestamp_ns,
                previous_mode=previous_mode.value,
                new_mode=self._operator_control_mode.value,
                reason="operator_binding",
            )
        if snapshot.enabled:
            horizon_delta = int(snapshot.prediction_horizon_increase_activated) - int(
                snapshot.prediction_horizon_decrease_activated
            )
            self._step_prediction_horizon(horizon_delta)
        if snapshot.enabled and snapshot.crosshair_action_activated:
            point = self.main_view.aim_point
            self._emit_operator_input_event(
                "crosshair_action",
                timestamp_ns=snapshot.timestamp_ns,
                aim_x_px=None if point is None else point[0],
                aim_y_px=None if point is None else point[1],
            )
            self._activate_crosshair_action()
        self._submit_operator_motion_snapshot(snapshot)

    def _submit_operator_motion_snapshot(
        self,
        snapshot: OperatorInputSnapshot,
        *,
        force_neutral: bool = False,
    ) -> None:
        config = self._ui_config.input
        if self._operator_control_mode is OperatorControlMode.FULL:
            max_x = config.full_max_speed_x_deg_s
            max_y = config.full_max_speed_y_deg_s
        else:
            max_x = config.trim_max_speed_x_deg_s
            max_y = config.trim_max_speed_y_deg_s
        horizontal = 0.0 if force_neutral else snapshot.horizontal
        vertical = 0.0 if force_neutral else snapshot.vertical
        sample = OperatorMotionSample(
            enabled=snapshot.enabled,
            mode=self._operator_control_mode,
            velocity_x_deg_s=horizontal * max_x,
            velocity_y_deg_s=vertical * max_y,
            timestamp_ns=snapshot.timestamp_ns,
        )
        if self._operator_motion_submit_due(sample):
            self._mediator.submit_operator_motion(sample)
            self._last_operator_motion_sample = sample
            self._last_operator_motion_submit_ns = sample.timestamp_ns

    def _operator_motion_submit_due(self, sample: OperatorMotionSample) -> bool:
        previous = self._last_operator_motion_sample
        last_submit_ns = self._last_operator_motion_submit_ns
        if previous is None or last_submit_ns is None:
            return True
        if sample.enabled != previous.enabled or sample.mode is not previous.mode:
            return True
        if (
            self._velocity_sign(sample.velocity_x_deg_s)
            != self._velocity_sign(previous.velocity_x_deg_s)
            or self._velocity_sign(sample.velocity_y_deg_s)
            != self._velocity_sign(previous.velocity_y_deg_s)
        ):
            return True
        return (
            sample.timestamp_ns - last_submit_ns
            >= _OPERATOR_MOTION_SUBMIT_INTERVAL_NS
        )

    @staticmethod
    def _velocity_sign(value: float) -> int:
        if value > 0.0:
            return 1
        if value < 0.0:
            return -1
        return 0

    def _request_other_mode(self) -> None:
        if self._mediator.pending_control_mode is not None:
            return
        self._abort_motion_calibration("запрошена смена режима")
        current = self._mediator.turret_state.control_mode
        requested = (
            TurretControlMode.TRACKING
            if current is TurretControlMode.RELATIVE
            else TurretControlMode.RELATIVE
        )
        self._mediator.request_control_mode(requested)
        self._refresh_turret_controls()
        self.refresh_presentation()

    def _toggle_motor(self) -> None:
        motor = self._mediator.turret_state.motor_state
        if motor is MotorState.ON:
            self._abort_motion_calibration("запрошен MOTOR OFF")
            self._mediator.motor_off()
        elif motor is MotorState.OFF:
            self._mediator.motor_on()

    def _emergency_stop(self) -> None:
        self._abort_motion_calibration("Emergency")
        self._mediator.emergency_stop()

    def _abort_motion_calibration(self, reason: str) -> None:
        window = self.motion_calibration_window
        if window is not None and window.calibration_active:
            window.abort(reason)

    def _refresh_turret_controls(self) -> None:
        state = self._mediator.turret_state
        pending = self._mediator.pending_control_mode
        text = f"РЕЖИМ: {state.control_mode.value.upper()}"
        if pending is not None:
            text += f" → {pending.value.upper()}"
        self.mode_button.setText(text)
        self.mode_button.setEnabled(pending is None)
        self.motor_button.setText(f"МОТОР: {state.motor_state.value.upper()}")
        self.motor_button.setEnabled(state.motor_state is not MotorState.UNKNOWN)
        self.connection_label.setText(
            f"СВЯЗЬ: {state.connection_state.value.upper()}"
        )
        self.operator_window.set_turret_state(state, pending)

__all__ = ["MainWindow"]
