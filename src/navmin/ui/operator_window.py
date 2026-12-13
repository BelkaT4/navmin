"""Modeless runtime settings/status window owned by the NavMin main window."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QHideEvent, QKeyEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from navmin.config.models import (
    AimingConfig,
    AxisDirection,
    HatDirection,
    InputBindingConfig,
    InputBindingsConfig,
    JoystickAxisBindingConfig,
    JoystickButtonBindingConfig,
    JoystickHatBindingConfig,
    KeyboardKeyBindingConfig,
    MouseButtonBindingConfig,
    OperatorInputConfig,
    PidControllerConfig,
    ProcessingScope,
    Stm32Config,
    TrackingControlConfig,
    TrackingVisualizationConfig,
    Vt11UiConfig,
)
from navmin.contracts import CameraRole, CameraStatus, TurretControlMode, TurretState
from navmin.core import (
    AxisTrackingEstimate,
    DistanceMeasurementMode,
    TrackingEstimatorDiagnostics,
)
from navmin.vision.focus_feedback import (
    FocusFeedbackMode,
    FocusFeedbackState,
)
from navmin.vision.processor import (
    DEFAULT_VISION_PROCESSOR_CLASS,
    VT11_VISION_PROCESSOR_CLASS,
    VisionProcessorSelection,
    vision_processor_profiles,
)

from .pi_camera_settings_page import PiCameraSettingsPage

_CAMERA_NAMES = {
    CameraRole.OVERVIEW: "Обзорная",
    CameraRole.STEREO_LEFT: "Левая",
    CameraRole.STEREO_RIGHT: "Правая",
}
_CAMERA_ORDER = (
    CameraRole.OVERVIEW,
    CameraRole.STEREO_LEFT,
    CameraRole.STEREO_RIGHT,
)
_INPUT_ACTIONS = (
    ("left", "Влево"),
    ("right", "Вправо"),
    ("up", "Вверх"),
    ("down", "Вниз"),
    ("toggle_control_mode", "Переключить Полное / Доводка"),
    ("crosshair_action", "Действие в перекрестии"),
    ("toggle_recording", "Запись — REC / STOP"),
    ("toggle_motor", "Мотор — ON / OFF"),
    ("toggle_turret_mode", "Режим турели — RELATIVE / TRACKING"),
    ("emergency_stop", "Аварийная остановка"),
    ("prediction_horizon_decrease", "Горизонт прогноза — уменьшить"),
    ("prediction_horizon_increase", "Горизонт прогноза — увеличить"),
    ("cycle_camera", "Следующая камера"),
    ("aim_point_toggle", "Пристрелка — вкл./выкл."),
    ("aim_point_left", "Пристрелка — влево"),
    ("aim_point_right", "Пристрелка — вправо"),
    ("aim_point_up", "Пристрелка — вверх"),
    ("aim_point_down", "Пристрелка — вниз"),
)

_INTENTIONAL_INPUT_OVERLAPS = {
    frozenset({"aim_point_left", "prediction_horizon_decrease"}),
    frozenset({"aim_point_right", "prediction_horizon_increase"}),
}

_PROCESSOR_LABELS = {
    DEFAULT_VISION_PROCESSOR_CLASS: "Legacy14",
    VT11_VISION_PROCESSOR_CLASS: "VT11",
}


class OperatorWindow(QWidget):
    """Modeless settings/status window with MainWindow as transient owner."""

    def __init__(
        self,
        *,
        owner: QWidget,
        on_toggle_fullscreen: Callable[[], None],
        on_exit: Callable[[], None],
        on_show_imu: Callable[[], None],
        on_show_aim_point: Callable[[], None],
        on_reset_aim_point: Callable[[CameraRole], None],
        show_stereo_right_camera: bool,
        on_show_stereo_right_camera_changed: Callable[[bool], None],
        pid_controller_config: PidControllerConfig,
        on_apply_pid_tuning: Callable[[PidControllerConfig], None],
        stm32_config: Stm32Config,
        on_apply_motion_limits_tuning: Callable[[Stm32Config], None],
        tracking_control_config: TrackingControlConfig,
        on_apply_tracking_control_tuning: Callable[[TrackingControlConfig], None],
        aiming_config: AimingConfig,
        on_apply_aiming_tuning: Callable[[AimingConfig], None],
        tracking_visualization_config: TrackingVisualizationConfig,
        on_tracking_visualization_changed: Callable[[TrackingVisualizationConfig], None],
        vt11_ui_config: Vt11UiConfig,
        on_vt11_ui_config_changed: Callable[[Vt11UiConfig], None],
        vision_processing_scope: ProcessingScope,
        on_vision_processing_scope_changed: Callable[[ProcessingScope], None],
        focus_feedback_state: FocusFeedbackState,
        on_focus_feedback_mode_changed: (
            Callable[[FocusFeedbackMode], FocusFeedbackState] | None
        ),
        operator_input_config: OperatorInputConfig,
        on_operator_input_config_changed: Callable[[OperatorInputConfig], None],
        on_capture_input_binding: Callable[[str, int], None],
        use_camera_time_for_tracking: bool,
        on_use_camera_time_for_tracking_changed: Callable[[bool], None],
        tracking_stereo_left_nominal_hfov_deg: float | None = None,
        tracking_stereo_left_hfov_deg: float | None = None,
        on_apply_tracking_stereo_left_hfov_deg: Callable[[float], None] | None = None,
        tracking_stereo_right_nominal_hfov_deg: float | None = None,
        tracking_stereo_right_hfov_deg: float | None = None,
        on_apply_tracking_stereo_right_hfov_deg: Callable[[float], None] | None = None,
        vision_processor_selections: Mapping[CameraRole, VisionProcessorSelection] | None = None,
        on_apply_vision_processor_selection: (
            Callable[[CameraRole, VisionProcessorSelection], None] | None
        ) = None,
        available_cameras: tuple[CameraRole, ...] = (
            CameraRole.OVERVIEW,
            CameraRole.STEREO_LEFT,
        ),
        on_show_motion_calibration: Callable[[], None] | None = None,
        on_show_video_latency_calibration: Callable[[], None] | None = None,
        on_show_backlash_calibration: Callable[[], None] | None = None,
        pi_camera_settings_controller=None,
        distance_mode: DistanceMeasurementMode = DistanceMeasurementMode.CONSTANT,
        distance_mode_options: tuple[tuple[DistanceMeasurementMode, str], ...] = (),
        on_distance_mode_changed: Callable[[DistanceMeasurementMode], None] | None = None,
    ) -> None:
        super().__init__(owner, Qt.WindowType.Tool)
        self._on_toggle_fullscreen = on_toggle_fullscreen
        self._on_exit = on_exit
        self._on_show_imu = on_show_imu
        self._on_show_aim_point = on_show_aim_point
        self._on_reset_aim_point = on_reset_aim_point
        self._on_show_stereo_right_camera_changed = on_show_stereo_right_camera_changed
        self._syncing_show_right_camera = False
        self._on_apply_pid_tuning = on_apply_pid_tuning
        self._stm32_config = stm32_config
        self._on_apply_motion_limits_tuning = on_apply_motion_limits_tuning
        self._tracking_control_config = tracking_control_config
        self._on_apply_tracking_control_tuning = on_apply_tracking_control_tuning
        self._aiming_config = aiming_config
        self._on_apply_aiming_tuning = on_apply_aiming_tuning
        self._tracking_stereo_left_hfov_deg = tracking_stereo_left_hfov_deg
        self._tracking_stereo_left_nominal_hfov_deg = (
            tracking_stereo_left_hfov_deg
            if tracking_stereo_left_nominal_hfov_deg is None
            else tracking_stereo_left_nominal_hfov_deg
        )
        self._on_apply_tracking_stereo_left_hfov_deg = (
            on_apply_tracking_stereo_left_hfov_deg
        )
        self._tracking_stereo_right_hfov_deg = tracking_stereo_right_hfov_deg
        self._tracking_stereo_right_nominal_hfov_deg = (
            tracking_stereo_right_hfov_deg
            if tracking_stereo_right_nominal_hfov_deg is None
            else tracking_stereo_right_nominal_hfov_deg
        )
        self._on_apply_tracking_stereo_right_hfov_deg = (
            on_apply_tracking_stereo_right_hfov_deg
        )
        if not isinstance(focus_feedback_state, FocusFeedbackState):
            raise TypeError("focus_feedback_state must be FocusFeedbackState")
        self._focus_feedback_state = focus_feedback_state
        self._on_focus_feedback_mode_changed = on_focus_feedback_mode_changed
        self._tracking_visualization_config = tracking_visualization_config
        self._on_tracking_visualization_changed = on_tracking_visualization_changed
        self._vt11_ui_config = vt11_ui_config
        self._on_vt11_ui_config_changed = on_vt11_ui_config_changed
        self._syncing_vt11_ui = False
        self._on_vision_processing_scope_changed = on_vision_processing_scope_changed
        self._operator_input_config = operator_input_config
        self._on_operator_input_config_changed = on_operator_input_config_changed
        self._on_capture_input_binding = on_capture_input_binding
        self._syncing_operator_input = False
        self._on_use_camera_time_for_tracking_changed = (
            on_use_camera_time_for_tracking_changed
        )
        self._vision_processor_selections = dict(vision_processor_selections or {})
        self._on_apply_vision_processor_selection = on_apply_vision_processor_selection
        self._available_cameras = set(available_cameras)
        self._on_show_motion_calibration = on_show_motion_calibration
        self._on_show_video_latency_calibration = on_show_video_latency_calibration
        self._on_show_backlash_calibration = on_show_backlash_calibration
        self._syncing_tracking_visualization = False
        self._on_distance_mode_changed = on_distance_mode_changed
        self._distance_mode_options = distance_mode_options
        self._initial_distance_mode = distance_mode

        self.setWindowTitle("NavMin — настройки")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)

        self.camera_labels = {
            camera: QLabel(
                f"{_CAMERA_NAMES[camera]}: "
                f"{'NO STATUS' if camera in self._available_cameras else 'ОТКЛЮЧЕНА'}"
            )
            for camera in _CAMERA_ORDER
        }
        self.controller_label = QLabel("Контроллер: DISCONNECTED")
        self.mode_label = QLabel("Режим: RELATIVE")
        self.motor_label = QLabel("Мотор: UNKNOWN")
        self.show_right_camera_checkbox = QCheckBox("Показывать правую камеру")
        self.show_right_camera_checkbox.setChecked(show_stereo_right_camera)
        self.show_right_camera_checkbox.setEnabled(
            CameraRole.STEREO_RIGHT in self._available_cameras
        )
        self.show_right_camera_checkbox.stateChanged.connect(
            self._apply_show_right_camera
        )
        self.camera_error_label = QLabel("")
        self.camera_error_label.setWordWrap(True)
        self.use_camera_time_for_tracking_checkbox = QCheckBox(
            "Использовать время камеры в управлении сопровождением"
        )
        self.use_camera_time_for_tracking_checkbox.setChecked(
            use_camera_time_for_tracking
        )
        self.use_camera_time_for_tracking_checkbox.setToolTip(
            "OFF: управление использует прежнее PC receive time. "
            "ON: после прогрева ClockMapper управление использует временную шкалу "
            "камеры, привязанную к receive time; абсолютная задержка камеры пока "
            "не компенсируется."
        )
        self.use_camera_time_for_tracking_checkbox.stateChanged.connect(
            self._apply_camera_time_for_tracking
        )
        self.camera_time_status_label = QLabel(
            "Время камеры: используется только для диагностики"
        )
        self.camera_time_status_label.setWordWrap(True)

        self._build_pid_controls(pid_controller_config)
        self._build_feed_forward_controls(tracking_control_config)
        self._build_motion_limits_controls(stm32_config)
        self._build_tracking_controls(tracking_control_config, aiming_config)
        self._build_visualization_controls(tracking_visualization_config)
        self._build_detector_controls(vision_processing_scope)
        self._build_focus_feedback_controls()
        self._build_vt11_controls(vt11_ui_config)
        self._build_input_controls(operator_input_config)
        self._build_diagnostics_controls()
        self._build_action_controls()
        self.pi_camera_settings_page = PiCameraSettingsPage(
            pi_camera_settings_controller,
            available_cameras=self._available_cameras.intersection(
                {CameraRole.STEREO_LEFT, CameraRole.STEREO_RIGHT}
            ).intersection(
                pi_camera_settings_controller.available_cameras
                if pi_camera_settings_controller is not None
                else set()
            ),
            parent=self,
        )
        self._build_layout()

        self.setMinimumSize(720, 560)
        self.resize(880, 720)

    def _build_focus_feedback_controls(self) -> None:
        self.focus_left_button = QPushButton("Фокус: левая")
        self.focus_left_button.setCheckable(True)
        self.focus_left_button.clicked.connect(
            lambda _checked=False: self._toggle_focus_feedback(FocusFeedbackMode.LEFT)
        )
        self.focus_right_button = QPushButton("Фокус: правая")
        self.focus_right_button.setCheckable(True)
        self.focus_right_button.clicked.connect(
            lambda _checked=False: self._toggle_focus_feedback(FocusFeedbackMode.RIGHT)
        )
        self.focus_right_button.setEnabled(
            CameraRole.STEREO_RIGHT in self._available_cameras
        )
        self.focus_status_label = QLabel()
        self.focus_status_label.setWordWrap(True)
        self.set_focus_feedback_state(self._focus_feedback_state)

    def _build_pid_controls(self, config: PidControllerConfig) -> None:
        self.pid_inputs = {
            "pid_kp_x": self._non_negative_spinbox(config.pid_kp_x, step=0.01),
            "pid_ki_x": self._non_negative_spinbox(config.pid_ki_x, step=0.01),
            "pid_kd_x": self._non_negative_spinbox(config.pid_kd_x, step=0.01),
            "pid_i_max_x": self._non_negative_spinbox(
                self._stm32_config.max_speed_x_deg_s
                if config.pid_integral_limit_x_deg_s is None
                else config.pid_integral_limit_x_deg_s,
                step=1.0,
            ),
            "pid_kp_y": self._non_negative_spinbox(config.pid_kp_y, step=0.01),
            "pid_ki_y": self._non_negative_spinbox(config.pid_ki_y, step=0.01),
            "pid_kd_y": self._non_negative_spinbox(config.pid_kd_y, step=0.01),
            "pid_i_max_y": self._non_negative_spinbox(
                self._stm32_config.max_speed_y_deg_s
                if config.pid_integral_limit_y_deg_s is None
                else config.pid_integral_limit_y_deg_s,
                step=1.0,
            ),
        }
        self.pid_apply_button = QPushButton("Применить PID")
        self.pid_apply_button.clicked.connect(self._apply_pid_tuning)
        self.pid_status_label = QLabel("Статус PID: —")
        self.pid_status_label.setWordWrap(True)
        self.pid_error_label = QLabel("")
        self.pid_error_label.setWordWrap(True)

    def _build_feed_forward_controls(self, config: TrackingControlConfig) -> None:
        self.ff_enabled_checkbox = QCheckBox("Использовать Feed Forward")
        self.ff_gain_x = self._tracking_gain_spinbox(config.feed_forward.gain_x)
        self.ff_gain_y = self._tracking_gain_spinbox(config.feed_forward.gain_y)
        self.ff_apply_button = QPushButton("Применить FF")
        self.ff_apply_button.clicked.connect(self._apply_feed_forward_tuning)
        self.ff_status_label = QLabel("Статус FF: —")
        self.ff_status_label.setWordWrap(True)
        self.ff_error_label = QLabel("")
        self.ff_error_label.setWordWrap(True)

    def _build_motion_limits_controls(self, config: Stm32Config) -> None:
        self.motion_limit_inputs = {
            "max_speed_x_deg_s": self._positive_spinbox(
                config.max_speed_x_deg_s, step=5.0, suffix=" °/с"
            ),
            "max_speed_y_deg_s": self._positive_spinbox(
                config.max_speed_y_deg_s, step=5.0, suffix=" °/с"
            ),
            "acceleration_x_deg_s2": self._positive_spinbox(
                config.acceleration_x_deg_s2, step=5.0, suffix=" °/с²"
            ),
            "acceleration_y_deg_s2": self._positive_spinbox(
                config.acceleration_y_deg_s2, step=5.0, suffix=" °/с²"
            ),
        }
        self.motion_limits_apply_button = QPushButton("Применить ограничения")
        self.motion_limits_apply_button.clicked.connect(self._apply_motion_limits_tuning)
        self.motion_limits_status_label = QLabel("Статус ограничений: —")
        self.motion_limits_status_label.setWordWrap(True)
        self.motion_limits_error_label = QLabel("")
        self.motion_limits_error_label.setWordWrap(True)

    def _build_tracking_controls(
        self,
        config: TrackingControlConfig,
        aiming_config: AimingConfig,
    ) -> None:
        self.prediction_enabled_checkbox = QCheckBox(
            "Использовать прогноз для управления"
        )
        self.tracking_inputs = {
            "window_ms": QSpinBox(),
        }
        window = self.tracking_inputs["window_ms"]
        window.setRange(1, 10_000)
        window.setSingleStep(10)
        window.setSuffix(" мс")
        window.setValue(config.velocity_estimator.window_ms)
        window.setMaximumWidth(150)
        window.setToolTip(
            "Интервал истории наблюдений для оценки скорости цели. "
            "Меньшее значение быстрее реагирует, большее лучше сглаживает шум."
        )
        self.target_lost_timeout_input = QSpinBox()
        self.target_lost_timeout_input.setRange(0, 5_000)
        self.target_lost_timeout_input.setSingleStep(50)
        self.target_lost_timeout_input.setSuffix(" мс")
        self.target_lost_timeout_input.setValue(aiming_config.target_lost_timeout_ms)
        self.target_lost_timeout_input.setMaximumWidth(150)
        self.target_lost_timeout_input.setToolTip(
            "Время, в течение которого турель продолжает последнюю успешно "
            "применённую скорость после временной потери выбранной цели. "
            "0 мс отключает удержание скорости и сохраняет прежнее поведение."
        )
        self.tracking_apply_button = QPushButton("Применить настройки отслеживания")
        self.tracking_apply_button.clicked.connect(self._apply_tracking_tuning)
        self.tracking_status_label = QLabel("Статус отслеживания: —")
        self.tracking_status_label.setWordWrap(True)
        self.tracking_error_label = QLabel("")
        self.tracking_error_label.setWordWrap(True)
        self.tracking_hfov_inputs: dict[CameraRole, QDoubleSpinBox] = {}
        self.tracking_hfov_apply_buttons: dict[CameraRole, QPushButton] = {}
        self.tracking_hfov_reset_buttons: dict[CameraRole, QPushButton] = {}
        self.tracking_hfov_status_labels: dict[CameraRole, QLabel] = {}
        self._tracking_hfov_nominal_deg = {
            CameraRole.STEREO_LEFT: self._tracking_stereo_left_nominal_hfov_deg,
            CameraRole.STEREO_RIGHT: self._tracking_stereo_right_nominal_hfov_deg,
        }
        hfov_specs = (
            (
                CameraRole.STEREO_LEFT,
                self._tracking_stereo_left_hfov_deg,
                self._on_apply_tracking_stereo_left_hfov_deg,
                "Stereo Left",
            ),
            (
                CameraRole.STEREO_RIGHT,
                self._tracking_stereo_right_hfov_deg,
                self._on_apply_tracking_stereo_right_hfov_deg,
                "Stereo Right",
            ),
        )
        for camera, value, callback, label in hfov_specs:
            field = QDoubleSpinBox()
            field.setRange(0.1, 178.99)
            field.setSingleStep(0.1)
            field.setDecimals(3)
            field.setSuffix(" °")
            field.setMaximumWidth(150)
            if value is not None:
                field.setValue(value)
            field.setToolTip(
                f"Временный HFOV наведения {label}. Меняет перевод пикселей в углы "
                "для MOVE_RELATIVE и TRACKING сразу после применения. Не меняет "
                "rectification, стереогеометрию, stereo distance и сохранённую "
                "калибровку движения."
            )
            button = QPushButton("Применить HFOV")
            button.clicked.connect(
                lambda _checked=False, role=camera: self._apply_tracking_hfov_tuning(role)
            )
            reset_button = QPushButton("Сбросить к калибровочному")
            reset_button.clicked.connect(
                lambda _checked=False, role=camera: self._reset_tracking_hfov_tuning(role)
            )
            available = value is not None and callback is not None
            field.setEnabled(available)
            button.setEnabled(available)
            reset_button.setEnabled(available)
            status = QLabel(self._tracking_hfov_status_text(camera, value))
            status.setWordWrap(True)
            self.tracking_hfov_inputs[camera] = field
            self.tracking_hfov_apply_buttons[camera] = button
            self.tracking_hfov_reset_buttons[camera] = reset_button
            self.tracking_hfov_status_labels[camera] = status
        # Compatibility aliases retained for existing Left-side tests/callers.
        self.tracking_hfov_input = self.tracking_hfov_inputs[CameraRole.STEREO_LEFT]
        self.tracking_hfov_apply_button = self.tracking_hfov_apply_buttons[
            CameraRole.STEREO_LEFT
        ]
        self.tracking_hfov_reset_button = self.tracking_hfov_reset_buttons[
            CameraRole.STEREO_LEFT
        ]
        self.tracking_hfov_status_label = self.tracking_hfov_status_labels[
            CameraRole.STEREO_LEFT
        ]
        self._sync_tracking_controls(config)

    def _build_visualization_controls(
        self, config: TrackingVisualizationConfig
    ) -> None:
        self.show_search_region_checkbox = QCheckBox("Показывать область поиска")
        self.show_best_candidate_checkbox = QCheckBox("Показывать лучший кандидат")
        self.show_control_prediction_checkbox = QCheckBox("Показывать прогноз")
        self._sync_tracking_visualization_controls(config)
        self.show_search_region_checkbox.stateChanged.connect(
            self._apply_tracking_visualization
        )
        self.show_best_candidate_checkbox.stateChanged.connect(
            self._apply_tracking_visualization
        )
        self.show_control_prediction_checkbox.stateChanged.connect(
            self._apply_tracking_visualization
        )

    def _build_detector_controls(self, processing_scope: ProcessingScope) -> None:
        self.detector_main_camera_only_checkbox = QCheckBox(
            "Запускать детектор только на большой камере"
        )
        self.detector_main_camera_only_checkbox.setChecked(
            processing_scope is ProcessingScope.MAIN_ONLY
        )
        self.detector_main_camera_only_checkbox.setToolTip(
            "При включении тяжёлая обработка Vision работает только для "
            "камеры, которая показана в большом окне. Видео на остальных "
            "камерах продолжает обновляться."
        )
        self.detector_main_camera_only_checkbox.stateChanged.connect(
            self._apply_vision_processing_scope
        )
        self.detector_controls: dict[CameraRole, dict[str, object]] = {}
        for camera in _CAMERA_ORDER:
            selection = self._vision_processor_selections.get(camera)
            detector = QComboBox()
            detector.addItem("Legacy14", DEFAULT_VISION_PROCESSOR_CLASS)
            detector.addItem("VT11", VT11_VISION_PROCESSOR_CLASS)
            if selection is not None:
                index = detector.findData(selection.class_name)
                if index >= 0:
                    detector.setCurrentIndex(index)

            profile = QComboBox()
            self._populate_profile_combo(
                profile,
                str(detector.currentData()),
                None if selection is None else selection.profile_name,
            )
            apply_button = QPushButton("Применить")
            status = QLabel("—")
            status.setWordWrap(True)
            available = (
                camera in self._available_cameras
                and self._on_apply_vision_processor_selection is not None
                and selection is not None
            )
            detector.setEnabled(available)
            profile.setEnabled(available)
            apply_button.setEnabled(available)
            detector.currentIndexChanged.connect(
                lambda _index, cam=camera: self._detector_changed(cam)
            )
            profile.currentIndexChanged.connect(
                lambda _index: self._sync_vt11_low_light_availability()
            )
            apply_button.clicked.connect(
                lambda _checked=False, cam=camera: self._apply_detector_selection(cam)
            )
            if not available:
                status.setText(
                    "Камера отключена"
                    if camera not in self._available_cameras
                    else "Недоступно"
                )
            self.detector_controls[camera] = {
                "detector": detector,
                "profile": profile,
                "apply": apply_button,
                "status": status,
            }

    def _apply_vision_processing_scope(self, _state: int = 0) -> None:
        scope = (
            ProcessingScope.MAIN_ONLY
            if self.detector_main_camera_only_checkbox.isChecked()
            else ProcessingScope.MAIN_AND_PREVIEW
        )
        self._on_vision_processing_scope_changed(scope)

    def show_runtime_detector_selection(
        self, camera: CameraRole, selection: VisionProcessorSelection
    ) -> None:
        controls = self.detector_controls.get(camera)
        if controls is None:
            return
        detector = controls["detector"]
        profile = controls["profile"]
        assert isinstance(detector, QComboBox)
        assert isinstance(profile, QComboBox)
        detector.blockSignals(True)
        try:
            index = detector.findData(selection.class_name)
            if index >= 0:
                detector.setCurrentIndex(index)
        finally:
            detector.blockSignals(False)
        self._populate_profile_combo(profile, selection.class_name, selection.profile_name)

    def show_runtime_processing_scope(self, scope: ProcessingScope) -> None:
        checkbox = self.detector_main_camera_only_checkbox
        checkbox.blockSignals(True)
        try:
            checkbox.setChecked(scope is ProcessingScope.MAIN_ONLY)
        finally:
            checkbox.blockSignals(False)

    @staticmethod
    def _populate_profile_combo(
        profile: QComboBox,
        class_name: str,
        preferred: str | None,
    ) -> None:
        profile.blockSignals(True)
        try:
            profile.clear()
            profiles = vision_processor_profiles(class_name)
            for profile_name in profiles:
                profile.addItem(profile_name, profile_name)
            if preferred is not None:
                index = profile.findData(preferred)
                if index >= 0:
                    profile.setCurrentIndex(index)
        finally:
            profile.blockSignals(False)

    def _build_vt11_controls(self, config: Vt11UiConfig) -> None:
        self.vt11_auto_select_checkbox = QCheckBox(
            "Автовыбор кандидата по первому клику"
        )
        self.vt11_auto_select_checkbox.setToolTip(
            "Первый клик автоматически выбирает кандидата только при однозначной "
            "геометрической связи. При неоднозначности VT11 ждёт второй клик."
        )
        self.vt11_candidate_tolerance_input = QSpinBox()
        self.vt11_candidate_tolerance_input.setRange(0, 50)
        self.vt11_candidate_tolerance_input.setSuffix(" px")
        self.vt11_candidate_tolerance_input.setMaximumWidth(120)
        self.vt11_candidate_tolerance_input.setToolTip(
            "Максимальное расстояние от клика до рамки кандидата при выборе цели."
        )
        self.vt11_rev6_checkbox = QCheckBox("Улучшенное сопровождение REV6")
        self.vt11_rev6_checkbox.setToolTip(
            "Только VT11 DAY. Изменение REV6 закрывает текущую target session и "
            "создаёт новую camera generation; цель после этого выбирается заново."
        )
        self.vt11_rev6_note_label = QLabel("")
        self.vt11_rev6_note_label.setWordWrap(True)
        self.vt11_low_light_blur_checkbox = QCheckBox("Слабое освещение / смаз")
        self.vt11_low_light_blur_checkbox.setToolTip(
            "Только VT11 DAY: на лету одновременно включает blur-aware identity, "
            "maneuver relock и LINE_RECOVERY. Цель и generation не сбрасываются."
        )
        self.vt11_low_light_note_label = QLabel("")
        self.vt11_low_light_note_label.setWordWrap(True)
        self._sync_vt11_controls(config)
        self.vt11_auto_select_checkbox.stateChanged.connect(
            self._apply_vt11_ui_config
        )
        self.vt11_candidate_tolerance_input.valueChanged.connect(
            self._apply_vt11_ui_config
        )
        self.vt11_rev6_checkbox.stateChanged.connect(self._apply_vt11_ui_config)
        self.vt11_low_light_blur_checkbox.stateChanged.connect(
            self._apply_vt11_ui_config
        )
        self._sync_vt11_low_light_availability()

    def _sync_vt11_controls(self, config: Vt11UiConfig) -> None:
        self._syncing_vt11_ui = True
        try:
            self.vt11_auto_select_checkbox.setChecked(
                config.auto_select_candidate_on_first_click
            )
            self.vt11_candidate_tolerance_input.setValue(
                config.candidate_click_tolerance_px
            )
            self.vt11_rev6_checkbox.setChecked(config.experimental_rev6)
            self.vt11_low_light_blur_checkbox.setChecked(
                config.low_light_blur_mode
            )
        finally:
            self._syncing_vt11_ui = False

    def _sync_vt11_low_light_availability(self) -> None:
        vt11_profiles: list[str] = []
        for camera in self._available_cameras:
            controls = self.detector_controls.get(camera)
            if controls is None:
                continue
            detector = controls["detector"]
            profile = controls["profile"]
            assert isinstance(detector, QComboBox)
            assert isinstance(profile, QComboBox)
            if str(detector.currentData()) == VT11_VISION_PROCESSOR_CLASS:
                vt11_profiles.append(str(profile.currentData()))
        has_day = "day" in vt11_profiles
        has_thermal = "thermal" in vt11_profiles
        self.vt11_rev6_checkbox.blockSignals(True)
        try:
            self.vt11_rev6_checkbox.setChecked(
                self._vt11_ui_config.experimental_rev6 if has_day else False
            )
        finally:
            self.vt11_rev6_checkbox.blockSignals(False)
        self.vt11_rev6_checkbox.setEnabled(has_day)
        self.vt11_low_light_blur_checkbox.setEnabled(has_day)
        if has_day:
            self.vt11_rev6_note_label.setText(
                "REV6 применяется только к VT11 DAY. Изменение перезапускает "
                "DAY processor/session; THERMAL всегда использует REV6 OFF."
            )
            self.vt11_low_light_note_label.setText(
                "Настройка применяется только к VT11 DAY; THERMAL её игнорирует."
            )
        elif has_thermal:
            self.vt11_rev6_note_label.setText(
                "Недоступно: настроенные VT11 используют профиль THERMAL; REV6 OFF."
            )
            self.vt11_low_light_note_label.setText(
                "Недоступно: настроенные VT11 используют профиль THERMAL."
            )
        else:
            self.vt11_rev6_note_label.setText(
                "Недоступно: профиль VT11 DAY сейчас не выбран."
            )
            self.vt11_low_light_note_label.setText(
                "Недоступно: профиль VT11 DAY сейчас не выбран."
            )

    def _apply_vt11_ui_config(self, _value: int = 0) -> None:
        if self._syncing_vt11_ui:
            return
        config = Vt11UiConfig(
            experimental_rev6=self.vt11_rev6_checkbox.isChecked(),
            low_light_blur_mode=self.vt11_low_light_blur_checkbox.isChecked(),
            auto_select_candidate_on_first_click=(
                self.vt11_auto_select_checkbox.isChecked()
            ),
            candidate_click_tolerance_px=(
                self.vt11_candidate_tolerance_input.value()
            ),
        )
        previous = self._vt11_ui_config
        try:
            self._on_vt11_ui_config_changed(config)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self._sync_vt11_controls(previous)
            message = f"Ошибка применения VT11: {exc}"
            self.vt11_rev6_note_label.setText(message)
            self.vt11_low_light_note_label.setText(message)
            return
        self._vt11_ui_config = config
        self._vision_processor_selections = {
            camera: (
                replace(
                    selection,
                    experimental_rev6=config.experimental_rev6,
                )
                if selection.class_name == VT11_VISION_PROCESSOR_CLASS
                and selection.profile_name == "day"
                else selection
            )
            for camera, selection in self._vision_processor_selections.items()
        }
        self._sync_vt11_low_light_availability()

    def _build_diagnostics_controls(self) -> None:
        self.platform_source_label = QLabel("Platform source: —")
        self.tracking_diagnostic_labels = {
            "relative_rate_x": QLabel("—"),
            "relative_rate_y": QLabel("—"),
            "platform_rate_x": QLabel("—"),
            "platform_rate_y": QLabel("—"),
            "target_rate_x": QLabel("—"),
            "target_rate_y": QLabel("—"),
            "fit_rms_x": QLabel("—"),
            "fit_rms_y": QLabel("—"),
            "sample_count_x": QLabel("0"),
            "sample_count_y": QLabel("0"),
            "actual_span_x": QLabel("0 ms"),
            "actual_span_y": QLabel("0 ms"),
            "validity_x": QLabel("INVALID"),
            "validity_y": QLabel("INVALID"),
            "prediction_offset_x": QLabel("0 deg"),
            "prediction_offset_y": QLabel("0 deg"),
        }

    def _build_input_controls(self, config: OperatorInputConfig) -> None:
        self.input_enabled_checkbox = QCheckBox("Расширенное управление")
        self.input_enabled_checkbox.setChecked(config.enabled)
        self.input_enabled_checkbox.stateChanged.connect(self._apply_input_enabled)

        self.input_deadzone = QDoubleSpinBox()
        self.input_deadzone.setRange(0.0, 0.50)
        self.input_deadzone.setSingleStep(0.01)
        self.input_deadzone.setDecimals(2)

        self.input_speed_fields = {
            "full_max_speed_x_deg_s": self._input_speed_spinbox(),
            "full_max_speed_y_deg_s": self._input_speed_spinbox(),
            "trim_max_speed_x_deg_s": self._input_speed_spinbox(),
            "trim_max_speed_y_deg_s": self._input_speed_spinbox(),
        }
        self.input_apply_button = QPushButton("Применить параметры управления")
        self.input_apply_button.clicked.connect(self._apply_input_parameters)
        self.input_status_label = QLabel("")
        self.input_status_label.setWordWrap(True)

        self.input_binding_buttons: dict[tuple[str, int], QPushButton] = {}
        self.input_binding_clear_buttons: dict[tuple[str, int], QPushButton] = {}
        self.input_action_reset_buttons: dict[str, QPushButton] = {}
        for action, _title in _INPUT_ACTIONS:
            for slot in (1, 2):
                button = QPushButton()
                button.clicked.connect(
                    lambda _checked=False, name=action, index=slot: (
                        self._begin_input_capture(name, index)
                    )
                )
                self.input_binding_buttons[(action, slot)] = button
                clear = QPushButton("×")
                clear.setFixedWidth(28)
                clear.setToolTip("Очистить это назначение")
                clear.clicked.connect(
                    lambda _checked=False, name=action, index=slot: (
                        self._clear_input_binding(name, index)
                    )
                )
                self.input_binding_clear_buttons[(action, slot)] = clear
            reset = QPushButton("По умолчанию")
            reset.clicked.connect(
                lambda _checked=False, name=action: self._reset_input_action(name)
            )
            self.input_action_reset_buttons[action] = reset
        self.input_reset_all_button = QPushButton("Вернуть все назначения по умолчанию")
        self.input_reset_all_button.clicked.connect(self._reset_all_input_bindings)
        self.input_conflict_label = QLabel("")
        self.input_conflict_label.setWordWrap(True)
        self._sync_input_controls(config)

    @staticmethod
    def _input_speed_spinbox() -> QDoubleSpinBox:
        editor = QDoubleSpinBox()
        editor.setRange(0.1, 1_000.0)
        editor.setSingleStep(1.0)
        editor.setDecimals(1)
        editor.setSuffix(" °/с")
        return editor

    def _build_action_controls(self) -> None:
        self.aim_point_button = QPushButton("ПРИЦЕЛЬНАЯ ТОЧКА")
        self.aim_point_button.clicked.connect(self._on_show_aim_point)
        self.aim_point_reset_buttons = {
            CameraRole.OVERVIEW: QPushButton("Сброс обзорной"),
            CameraRole.STEREO_LEFT: QPushButton("Сброс левой"),
            CameraRole.STEREO_RIGHT: QPushButton("Сброс правой"),
        }
        for camera, button in self.aim_point_reset_buttons.items():
            button.clicked.connect(
                lambda _checked=False, cam=camera: self._on_reset_aim_point(cam)
            )
        self.position_button = QPushButton("GY-85 — ПОЛОЖЕНИЕ И КАЛИБРОВКА")
        self.position_button.clicked.connect(self._on_show_imu)
        self.motion_calibration_button = QPushButton("КАЛИБРОВКА ДВИЖЕНИЯ")
        self.motion_calibration_button.setEnabled(
            self._on_show_motion_calibration is not None
        )
        if self._on_show_motion_calibration is not None:
            self.motion_calibration_button.clicked.connect(
                self._on_show_motion_calibration
            )
        self.video_latency_calibration_button = QPushButton(
            "КАЛИБРОВКА ЗАДЕРЖКИ ВИДЕО"
        )
        self.video_latency_calibration_button.setEnabled(
            self._on_show_video_latency_calibration is not None
        )
        if self._on_show_video_latency_calibration is not None:
            self.video_latency_calibration_button.clicked.connect(
                self._on_show_video_latency_calibration
            )
        self.backlash_calibration_button = QPushButton(
            "АВТОМАТИЧЕСКАЯ КАЛИБРОВКА ЛЮФТА"
        )
        self.backlash_calibration_button.setEnabled(
            self._on_show_backlash_calibration is not None
        )
        if self._on_show_backlash_calibration is not None:
            self.backlash_calibration_button.clicked.connect(
                self._on_show_backlash_calibration
            )
        self.fullscreen_button = QPushButton()
        self.fullscreen_button.clicked.connect(self._on_toggle_fullscreen)
        self.exit_button = QPushButton("Выход")
        self.exit_button.clicked.connect(self._on_exit)

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        status_group = QGroupBox("Состояние системы")
        status_layout = QGridLayout(status_group)
        for column, camera in enumerate(_CAMERA_ORDER):
            status_layout.addWidget(self.camera_labels[camera], 0, column)
        status_layout.addWidget(self.controller_label, 1, 0)
        status_layout.addWidget(self.mode_label, 1, 1)
        status_layout.addWidget(self.motor_label, 1, 2)
        root.addWidget(status_group)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)
        self.navigation = QListWidget()
        self.navigation.setFixedWidth(210)
        self.navigation.setWordWrap(False)
        self.navigation.addItems(
            [
                "Камеры",
                "Raspberry Pi",
                "Стерео",
                "Турель",
                "Отслеживание",
                "Калибровка",
                "Настройки ввода",
                "Дополнительно",
            ]
        )
        self.pages = QStackedWidget()
        for page in (
            self._camera_page(),
            self.pi_camera_settings_page,
            self._stereo_page(),
            self._turret_page(),
            self._observation_page(),
            self._calibration_page(),
            self._input_page(),
            self._additional_page(),
        ):
            self.pages.addWidget(self._scroll_page(page))
        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.navigation.setCurrentRow(0)
        body.addWidget(self.navigation, 0)
        body.addWidget(self.pages, 1)
        root.addLayout(body, 1)

    def _stereo_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("Режим измерения расстояния"))
        self.stereo_distance_mode_combo = QComboBox()
        for mode, label in self._distance_mode_options:
            self.stereo_distance_mode_combo.addItem(label, mode)
        self.stereo_distance_mode_combo.setEnabled(bool(self._distance_mode_options))
        self.set_stereo_distance_mode(self._initial_distance_mode)
        self.stereo_distance_mode_combo.currentIndexChanged.connect(
            self._stereo_distance_mode_changed
        )
        layout.addWidget(self.stereo_distance_mode_combo)
        note = QLabel(
            "«Два детектора»: Legacy14 работает на обеих стереокамерах; "
            "кадры сопоставляются по времени начала съёмки. "
            "Для измерения расстояния нужны обе камеры и левая как основная."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    def set_stereo_distance_mode(self, mode: DistanceMeasurementMode) -> None:
        if not hasattr(self, "stereo_distance_mode_combo"):
            self._initial_distance_mode = mode
            return
        combo = self.stereo_distance_mode_combo
        index = combo.findData(mode)
        if index >= 0:
            blocked = combo.blockSignals(True)
            try:
                combo.setCurrentIndex(index)
            finally:
                combo.blockSignals(blocked)

    def _stereo_distance_mode_changed(self, index: int) -> None:
        if index >= 0 and self._on_distance_mode_changed is not None:
            self._on_distance_mode_changed(self.stereo_distance_mode_combo.itemData(index))

    @staticmethod
    def _scroll_page(content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(content)
        return scroll

    def _camera_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.show_right_camera_checkbox)
        if CameraRole.STEREO_RIGHT not in self._available_cameras:
            disabled_note = QLabel(
                "Правая камера отключена в конфигурации запуска; настройка отображения "
                "станет доступна после её включения."
            )
            disabled_note.setWordWrap(True)
            layout.addWidget(disabled_note)
        layout.addWidget(self.camera_error_label)
        display_note = QLabel(
            "Основная отображаемая камера выбирается кликом по одному из превью. "
            "Отдельный переключатель здесь не дублируется."
        )
        display_note.setWordWrap(True)
        layout.addWidget(display_note)
        right_note = QLabel(
            "Правая камера может отображаться и иметь собственную прицельную точку, "
            "но пока не является управляющей камерой для выбора цели и наведения."
        )
        right_note.setWordWrap(True)
        layout.addWidget(right_note)

        focus_group = QGroupBox("Оптический фокус")
        focus_layout = QGridLayout(focus_group)
        focus_layout.addWidget(self.focus_left_button, 0, 0)
        focus_layout.addWidget(self.focus_right_button, 0, 1)
        focus_layout.addWidget(self.focus_status_label, 1, 0, 1, 2)
        focus_note = QLabel(
            "Повторное нажатие активной кнопки выключает фокус. "
            "При скрытии окна настроек фокус автоматически отключается."
        )
        focus_note.setWordWrap(True)
        focus_layout.addWidget(focus_note, 2, 0, 1, 2)
        layout.addWidget(focus_group)

        layout.addStretch(1)
        return page

    def _turret_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        pid_group = QGroupBox("PID")
        pid_layout = QGridLayout(pid_group)
        pid_layout.addWidget(QLabel(""), 0, 0)
        pid_layout.addWidget(QLabel("Kp"), 0, 1)
        pid_layout.addWidget(QLabel("Ki"), 0, 2)
        pid_layout.addWidget(QLabel("Kd"), 0, 3)
        pid_layout.addWidget(QLabel("I max, °/s"), 0, 4)
        pid_layout.addWidget(QLabel("Ось X"), 1, 0)
        pid_layout.addWidget(self.pid_inputs["pid_kp_x"], 1, 1)
        pid_layout.addWidget(self.pid_inputs["pid_ki_x"], 1, 2)
        pid_layout.addWidget(self.pid_inputs["pid_kd_x"], 1, 3)
        pid_layout.addWidget(self.pid_inputs["pid_i_max_x"], 1, 4)
        pid_layout.addWidget(QLabel("Ось Y"), 2, 0)
        pid_layout.addWidget(self.pid_inputs["pid_kp_y"], 2, 1)
        pid_layout.addWidget(self.pid_inputs["pid_ki_y"], 2, 2)
        pid_layout.addWidget(self.pid_inputs["pid_kd_y"], 2, 3)
        pid_layout.addWidget(self.pid_inputs["pid_i_max_y"], 2, 4)
        pid_layout.addWidget(self.pid_apply_button, 3, 0, 1, 5)
        pid_layout.addWidget(self.pid_status_label, 4, 0, 1, 5)
        pid_layout.addWidget(self.pid_error_label, 5, 0, 1, 5)
        layout.addWidget(pid_group)

        ff_group = QGroupBox("Feed Forward")
        ff_layout = QGridLayout(ff_group)
        ff_layout.addWidget(self.ff_enabled_checkbox, 0, 0, 1, 2)
        ff_layout.addWidget(QLabel("Gain X"), 1, 0)
        ff_layout.addWidget(self.ff_gain_x, 1, 1)
        ff_layout.addWidget(QLabel("Gain Y"), 2, 0)
        ff_layout.addWidget(self.ff_gain_y, 2, 1)
        ff_layout.addWidget(self.ff_apply_button, 3, 0, 1, 2)
        ff_layout.addWidget(self.ff_status_label, 4, 0, 1, 2)
        ff_layout.addWidget(self.ff_error_label, 5, 0, 1, 2)
        layout.addWidget(ff_group)

        limits_group = QGroupBox("Ограничения движения")
        limits_layout = QGridLayout(limits_group)
        rows = (
            ("Макс. скорость X", "max_speed_x_deg_s"),
            ("Макс. скорость Y", "max_speed_y_deg_s"),
            ("Ускорение X", "acceleration_x_deg_s2"),
            ("Ускорение Y", "acceleration_y_deg_s2"),
        )
        for row, (title, key) in enumerate(rows):
            limits_layout.addWidget(QLabel(title), row, 0)
            limits_layout.addWidget(self.motion_limit_inputs[key], row, 1)
        limits_layout.addWidget(self.motion_limits_apply_button, len(rows), 0, 1, 2)
        limits_layout.addWidget(
            self.motion_limits_status_label, len(rows) + 1, 0, 1, 2
        )
        limits_layout.addWidget(
            self.motion_limits_error_label, len(rows) + 2, 0, 1, 2
        )
        layout.addWidget(limits_group)
        layout.addStretch(1)
        return page

    def _observation_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        detector_group = QGroupBox("Детектор и профиль")
        detector_layout = QGridLayout(detector_group)
        detector_layout.addWidget(QLabel("Камера"), 0, 0)
        detector_layout.addWidget(QLabel("Детектор"), 0, 1)
        detector_layout.addWidget(QLabel("Профиль"), 0, 2)
        detector_layout.addWidget(QLabel("Статус"), 0, 4)
        for row, camera in enumerate(_CAMERA_ORDER, start=1):
            controls = self.detector_controls[camera]
            detector_layout.addWidget(QLabel(_CAMERA_NAMES[camera]), row, 0)
            detector_layout.addWidget(controls["detector"], row, 1)
            detector_layout.addWidget(controls["profile"], row, 2)
            detector_layout.addWidget(controls["apply"], row, 3)
            detector_layout.addWidget(controls["status"], row, 4)
        detector_layout.addWidget(
            self.detector_main_camera_only_checkbox,
            len(_CAMERA_ORDER) + 1,
            0,
            1,
            5,
        )
        layout.addWidget(detector_group)

        vt11_selection_group = QGroupBox("VT11 — выбор цели")
        vt11_selection_layout = QGridLayout(vt11_selection_group)
        vt11_selection_layout.addWidget(self.vt11_auto_select_checkbox, 0, 0, 1, 2)
        vt11_selection_layout.addWidget(QLabel("Допуск клика к рамке кандидата"), 1, 0)
        vt11_selection_layout.addWidget(self.vt11_candidate_tolerance_input, 1, 1)
        layout.addWidget(vt11_selection_group)

        vt11_conditions_group = QGroupBox("VT11 — условия наблюдения")
        vt11_conditions_layout = QVBoxLayout(vt11_conditions_group)
        vt11_conditions_layout.addWidget(self.vt11_rev6_checkbox)
        vt11_conditions_layout.addWidget(self.vt11_rev6_note_label)
        vt11_conditions_layout.addWidget(self.vt11_low_light_blur_checkbox)
        vt11_conditions_layout.addWidget(self.vt11_low_light_note_label)
        layout.addWidget(vt11_conditions_group)

        visualization_group = QGroupBox("Визуализация")
        visualization_layout = QVBoxLayout(visualization_group)
        visualization_layout.addWidget(self.show_search_region_checkbox)
        visualization_layout.addWidget(self.show_best_candidate_checkbox)
        visualization_layout.addWidget(self.show_control_prediction_checkbox)
        layout.addWidget(visualization_group)

        tracking_group = QGroupBox("Сопровождение")
        tracking_layout = QGridLayout(tracking_group)
        tracking_layout.addWidget(self.prediction_enabled_checkbox, 0, 0, 1, 2)
        tracking_layout.addWidget(QLabel("Окно оценки скорости цели"), 1, 0)
        tracking_layout.addWidget(self.tracking_inputs["window_ms"], 1, 1)
        tracking_layout.addWidget(QLabel("Продолжать движение после потери цели"), 2, 0)
        tracking_layout.addWidget(self.target_lost_timeout_input, 2, 1)
        tracking_layout.addWidget(self.tracking_apply_button, 3, 0, 1, 2)
        tracking_layout.addWidget(self.tracking_status_label, 4, 0, 1, 2)
        tracking_layout.addWidget(self.tracking_error_label, 5, 0, 1, 2)
        layout.addWidget(tracking_group)
        layout.addStretch(1)
        return page

    def _calibration_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.aim_point_button)
        reset_row = QWidget()
        reset_layout = QHBoxLayout(reset_row)
        reset_layout.setContentsMargins(0, 0, 0, 0)
        reset_layout.setSpacing(6)
        for camera in _CAMERA_ORDER:
            reset_layout.addWidget(self.aim_point_reset_buttons[camera])
        layout.addWidget(reset_row)

        self.control_hfov_group = QGroupBox("Поправка HFOV наведения")
        hfov_layout = QGridLayout(self.control_hfov_group)
        for row, (camera, label) in enumerate(
            (
                (CameraRole.STEREO_LEFT, "Stereo Left"),
                (CameraRole.STEREO_RIGHT, "Stereo Right"),
            )
        ):
            base_row = row * 4
            hfov_layout.addWidget(QLabel(f"HFOV {label}"), base_row, 0)
            hfov_layout.addWidget(self.tracking_hfov_inputs[camera], base_row, 1)
            hfov_layout.addWidget(
                self.tracking_hfov_apply_buttons[camera], base_row + 1, 0, 1, 2
            )
            hfov_layout.addWidget(
                self.tracking_hfov_reset_buttons[camera], base_row + 2, 0, 1, 2
            )
            hfov_layout.addWidget(
                self.tracking_hfov_status_labels[camera], base_row + 3, 0, 1, 2
            )
        self.hfov_error_label = QLabel("")
        self.hfov_error_label.setWordWrap(True)
        hfov_layout.addWidget(self.hfov_error_label, 8, 0, 1, 2)
        layout.addWidget(self.control_hfov_group)

        layout.addWidget(self.motion_calibration_button)
        layout.addWidget(self.backlash_calibration_button)
        layout.addWidget(self.video_latency_calibration_button)
        if self._on_show_backlash_calibration is None:
            note = QLabel(
                "Автоматическая калибровка люфта доступна только при включённом "
                "GY-85 и реальном STM32."
            )
            note.setWordWrap(True)
            layout.addWidget(note)
        if self._on_show_video_latency_calibration is None:
            note = QLabel(
                "Калибровка задержки видео доступна только с "
                "реальным STM32; software/synthetic coverage "
                "выполняется без движения железа."
            )
            note.setWordWrap(True)
            layout.addWidget(note)
        layout.addWidget(self.position_button)
        layout.addStretch(1)
        return page

    def _input_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        enable_group = QGroupBox("Ручное управление")
        enable_layout = QVBoxLayout(enable_group)
        enable_layout.addWidget(self.input_enabled_checkbox)
        note = QLabel(
            "При выключении расширенного управления ручное управление турелью "
            "и ввод с джойстика отключены. Клавиатурные назначения пристрелки "
            "продолжают работать."
        )
        note.setWordWrap(True)
        enable_layout.addWidget(note)
        layout.addWidget(enable_group)

        parameters_group = QGroupBox("Параметры")
        parameters = QGridLayout(parameters_group)
        parameters.addWidget(QLabel("Мёртвая зона осей"), 0, 0)
        parameters.addWidget(self.input_deadzone, 0, 1)
        rows = (
            ("Полное — скорость X", "full_max_speed_x_deg_s"),
            ("Полное — скорость Y", "full_max_speed_y_deg_s"),
            ("Доводка — скорость X", "trim_max_speed_x_deg_s"),
            ("Доводка — скорость Y", "trim_max_speed_y_deg_s"),
        )
        for row, (title, field) in enumerate(rows, start=1):
            parameters.addWidget(QLabel(title), row, 0)
            parameters.addWidget(self.input_speed_fields[field], row, 1)
        parameters.addWidget(self.input_apply_button, len(rows) + 1, 0, 1, 2)
        parameters.addWidget(self.input_status_label, len(rows) + 2, 0, 1, 2)
        layout.addWidget(parameters_group)

        bindings_group = QGroupBox("Назначения")
        bindings = QGridLayout(bindings_group)
        bindings.addWidget(QLabel("Действие"), 0, 0)
        bindings.addWidget(QLabel("Назначение 1"), 0, 1, 1, 2)
        bindings.addWidget(QLabel("Назначение 2"), 0, 3, 1, 2)
        for row, (action, title) in enumerate(_INPUT_ACTIONS, start=1):
            bindings.addWidget(QLabel(title), row, 0)
            bindings.addWidget(self.input_binding_buttons[(action, 1)], row, 1)
            bindings.addWidget(self.input_binding_clear_buttons[(action, 1)], row, 2)
            bindings.addWidget(self.input_binding_buttons[(action, 2)], row, 3)
            bindings.addWidget(self.input_binding_clear_buttons[(action, 2)], row, 4)
            bindings.addWidget(self.input_action_reset_buttons[action], row, 5)
        final_row = len(_INPUT_ACTIONS) + 1
        bindings.addWidget(self.input_reset_all_button, final_row, 0, 1, 6)
        bindings.addWidget(self.input_conflict_label, final_row + 1, 0, 1, 6)
        capture_note = QLabel(
            "Для назначения нажмите соответствующее поле и затем клавишу, кнопку, "
            "D-pad или отклоните ось джойстика. Esc отменяет назначение."
        )
        capture_note.setWordWrap(True)
        bindings.addWidget(capture_note, final_row + 2, 0, 1, 6)
        layout.addWidget(bindings_group)
        layout.addStretch(1)
        return page

    def _additional_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        diagnostics_group = QGroupBox("Оценка движения цели — диагностика")
        diagnostics_layout = QGridLayout(diagnostics_group)
        diagnostics_layout.addWidget(self.platform_source_label, 0, 0, 1, 3)
        diagnostics_layout.addWidget(QLabel(""), 1, 0)
        diagnostics_layout.addWidget(QLabel("X"), 1, 1)
        diagnostics_layout.addWidget(QLabel("Y"), 1, 2)
        rows = (
            ("Relative rate, deg/s", "relative_rate"),
            ("Platform rate, deg/s", "platform_rate"),
            ("Target rate, deg/s", "target_rate"),
            ("Fit RMS, deg", "fit_rms"),
            ("Samples", "sample_count"),
            ("Span", "actual_span"),
            ("Validity / reason", "validity"),
            ("Prediction offset", "prediction_offset"),
        )
        for row, (title, key) in enumerate(rows, start=2):
            diagnostics_layout.addWidget(QLabel(title), row, 0)
            diagnostics_layout.addWidget(
                self.tracking_diagnostic_labels[f"{key}_x"], row, 1
            )
            diagnostics_layout.addWidget(
                self.tracking_diagnostic_labels[f"{key}_y"], row, 2
            )
        layout.addWidget(diagnostics_group)
        camera_time_group = QGroupBox("Временные метки камеры")
        camera_time_layout = QVBoxLayout(camera_time_group)
        camera_time_layout.addWidget(self.use_camera_time_for_tracking_checkbox)
        camera_time_layout.addWidget(self.camera_time_status_label)
        layout.addWidget(camera_time_group)
        layout.addWidget(self.fullscreen_button)
        layout.addWidget(self.exit_button)
        layout.addStretch(1)
        return page

    @staticmethod
    def _non_negative_spinbox(value: float, *, step: float) -> QDoubleSpinBox:
        editor = QDoubleSpinBox()
        editor.setRange(0.0, 1_000_000.0)
        editor.setSingleStep(step)
        editor.setDecimals(2)
        editor.setMaximumWidth(150)
        editor.setValue(float(value))
        return editor

    @staticmethod
    def _positive_spinbox(value: float, *, step: float, suffix: str) -> QDoubleSpinBox:
        editor = QDoubleSpinBox()
        editor.setRange(0.01, 1_000_000.0)
        editor.setSingleStep(step)
        editor.setDecimals(2)
        editor.setMaximumWidth(170)
        editor.setSuffix(suffix)
        editor.setValue(float(value))
        return editor

    @staticmethod
    def _tracking_gain_spinbox(value: float) -> QDoubleSpinBox:
        editor = QDoubleSpinBox()
        editor.setRange(0.0, 1.5)
        editor.setSingleStep(0.05)
        editor.setDecimals(2)
        editor.setMaximumWidth(150)
        editor.setValue(value)
        return editor

    def _apply_pid_tuning(self) -> None:
        config = PidControllerConfig(
            pid_kp_x=self.pid_inputs["pid_kp_x"].value(),
            pid_ki_x=self.pid_inputs["pid_ki_x"].value(),
            pid_kd_x=self.pid_inputs["pid_kd_x"].value(),
            pid_kp_y=self.pid_inputs["pid_kp_y"].value(),
            pid_ki_y=self.pid_inputs["pid_ki_y"].value(),
            pid_kd_y=self.pid_inputs["pid_kd_y"].value(),
            pid_integral_limit_x_deg_s=self.pid_inputs["pid_i_max_x"].value(),
            pid_integral_limit_y_deg_s=self.pid_inputs["pid_i_max_y"].value(),
        )
        try:
            self._on_apply_pid_tuning(config)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.pid_error_label.setText(f"Ошибка PID: {exc}")
            return
        self.pid_error_label.clear()
        self.pid_status_label.setText(
            "Отправлено: "
            f"X P={config.pid_kp_x:g} I={config.pid_ki_x:g} "
            f"D={config.pid_kd_x:g} Imax={config.pid_integral_limit_x_deg_s:g}; "
            f"Y P={config.pid_kp_y:g} I={config.pid_ki_y:g} "
            f"D={config.pid_kd_y:g} Imax={config.pid_integral_limit_y_deg_s:g}"
        )

    def _apply_feed_forward_tuning(self) -> None:
        config = replace(
            self._tracking_control_config,
            feed_forward=replace(
                self._tracking_control_config.feed_forward,
                enabled=self.ff_enabled_checkbox.isChecked(),
                gain_x=self.ff_gain_x.value(),
                gain_y=self.ff_gain_y.value(),
            ),
        )
        try:
            self._on_apply_tracking_control_tuning(config)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.ff_error_label.setText(f"Ошибка FF: {exc}")
            return
        self._tracking_control_config = config
        self.ff_error_label.clear()
        self.ff_status_label.setText(
            "Отправлено: "
            f"{'ON' if config.feed_forward.enabled else 'OFF'}, "
            f"gain=({config.feed_forward.gain_x:g}, {config.feed_forward.gain_y:g})"
        )

    def _apply_motion_limits_tuning(self) -> None:
        config = replace(
            self._stm32_config,
            max_speed_x_deg_s=self.motion_limit_inputs["max_speed_x_deg_s"].value(),
            max_speed_y_deg_s=self.motion_limit_inputs["max_speed_y_deg_s"].value(),
            acceleration_x_deg_s2=self.motion_limit_inputs[
                "acceleration_x_deg_s2"
            ].value(),
            acceleration_y_deg_s2=self.motion_limit_inputs[
                "acceleration_y_deg_s2"
            ].value(),
        )
        try:
            self._on_apply_motion_limits_tuning(config)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.motion_limits_error_label.setText(f"Ошибка ограничений: {exc}")
            return
        self._stm32_config = config
        self.motion_limits_error_label.clear()
        self.motion_limits_status_label.setText(
            "Отправлено: "
            f"скорость=({config.max_speed_x_deg_s:g}, {config.max_speed_y_deg_s:g}) °/с; "
            f"ускорение=({config.acceleration_x_deg_s2:g}, "
            f"{config.acceleration_y_deg_s2:g}) °/с²"
        )

    def _sync_tracking_controls(self, config: TrackingControlConfig) -> None:
        self._tracking_control_config = config
        self.ff_enabled_checkbox.setChecked(config.feed_forward.enabled)
        self.prediction_enabled_checkbox.setChecked(config.prediction.enabled)
        self.ff_gain_x.setValue(config.feed_forward.gain_x)
        self.ff_gain_y.setValue(config.feed_forward.gain_y)
        self.tracking_inputs["window_ms"].setValue(config.velocity_estimator.window_ms)

    def set_tracking_control_config(self, config: TrackingControlConfig) -> None:
        self._sync_tracking_controls(config)

    def set_aiming_config(self, config: AimingConfig) -> None:
        self._aiming_config = config
        self.target_lost_timeout_input.setValue(config.target_lost_timeout_ms)

    def set_tracking_control_horizon_ms(self, horizon_ms: int) -> None:
        self._tracking_control_config = replace(
            self._tracking_control_config,
            prediction=replace(
                self._tracking_control_config.prediction,
                horizon_ms=horizon_ms,
            ),
        )

    def _sync_tracking_visualization_controls(
        self, config: TrackingVisualizationConfig
    ) -> None:
        self._syncing_tracking_visualization = True
        try:
            self._tracking_visualization_config = config
            self.show_search_region_checkbox.setChecked(config.show_search_region)
            self.show_best_candidate_checkbox.setChecked(config.show_best_candidate)
            self.show_control_prediction_checkbox.setChecked(
                config.show_control_prediction
            )
        finally:
            self._syncing_tracking_visualization = False

    def _apply_tracking_visualization(self, _state: int = 0) -> None:
        if self._syncing_tracking_visualization:
            return
        config = TrackingVisualizationConfig(
            show_search_region=self.show_search_region_checkbox.isChecked(),
            show_best_candidate=self.show_best_candidate_checkbox.isChecked(),
            show_control_prediction=self.show_control_prediction_checkbox.isChecked(),
        )
        try:
            self._on_tracking_visualization_changed(config)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.tracking_error_label.setText(f"Ошибка визуализации: {exc}")
            self._sync_tracking_visualization_controls(
                self._tracking_visualization_config
            )
            return
        self._tracking_visualization_config = config
        self.tracking_error_label.clear()

    def _apply_tracking_tuning(self) -> None:
        config = replace(
            self._tracking_control_config,
            prediction=replace(
                self._tracking_control_config.prediction,
                enabled=self.prediction_enabled_checkbox.isChecked(),
            ),
            velocity_estimator=replace(
                self._tracking_control_config.velocity_estimator,
                window_ms=self.tracking_inputs["window_ms"].value(),
            ),
        )
        aiming_config = replace(
            self._aiming_config,
            target_lost_timeout_ms=self.target_lost_timeout_input.value(),
        )
        try:
            self._on_apply_tracking_control_tuning(config)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.tracking_error_label.setText(f"Ошибка отслеживания: {exc}")
            return
        self._tracking_control_config = config
        try:
            self._on_apply_aiming_tuning(aiming_config)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.target_lost_timeout_input.setValue(
                self._aiming_config.target_lost_timeout_ms
            )
            self.tracking_error_label.setText(f"Ошибка таймера потери цели: {exc}")
            return
        self._aiming_config = aiming_config
        self.tracking_error_label.clear()
        self.tracking_status_label.setText(
            "Отправлено: "
            f"Prediction={'ON' if config.prediction.enabled else 'OFF'}; "
            f"окно={config.velocity_estimator.window_ms} мс; "
            f"потеря цели={aiming_config.target_lost_timeout_ms} мс"
        )

    def _apply_tracking_hfov_tuning(self, camera: CameraRole) -> None:
        callbacks = {
            CameraRole.STEREO_LEFT: self._on_apply_tracking_stereo_left_hfov_deg,
            CameraRole.STEREO_RIGHT: self._on_apply_tracking_stereo_right_hfov_deg,
        }
        callback = callbacks[camera]
        if callback is None:
            return
        value = self.tracking_hfov_inputs[camera].value()
        try:
            callback(value)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.hfov_error_label.setText(f"Ошибка HFOV наведения: {exc}")
            return
        if camera is CameraRole.STEREO_LEFT:
            self._tracking_stereo_left_hfov_deg = value
        else:
            self._tracking_stereo_right_hfov_deg = value
        self.hfov_error_label.clear()
        self.tracking_hfov_status_labels[camera].setText(
            self._tracking_hfov_status_text(camera, value)
        )

    def _reset_tracking_hfov_tuning(self, camera: CameraRole) -> None:
        nominal = self._tracking_hfov_nominal_deg[camera]
        if nominal is None:
            return
        self.tracking_hfov_inputs[camera].setValue(nominal)
        self._apply_tracking_hfov_tuning(camera)

    def _tracking_hfov_status_text(
        self, camera: CameraRole, effective_hfov_deg: float | None
    ) -> str:
        nominal = self._tracking_hfov_nominal_deg[camera]
        if nominal is None or effective_hfov_deg is None:
            return "Калибровочный HFOV: —\nHFOV наведения: —"
        return (
            f"Калибровочный HFOV: {nominal:.3f}°\n"
            f"HFOV наведения: {effective_hfov_deg:.3f}°"
        )

    def _detector_changed(self, camera: CameraRole) -> None:
        controls = self.detector_controls[camera]
        detector = controls["detector"]
        profile = controls["profile"]
        assert isinstance(detector, QComboBox)
        assert isinstance(profile, QComboBox)
        self._populate_profile_combo(
            profile,
            str(detector.currentData()),
            None,
        )
        profile.setEnabled(detector.isEnabled())
        self._sync_vt11_low_light_availability()

    def _apply_detector_selection(self, camera: CameraRole) -> None:
        controls = self.detector_controls[camera]
        detector = controls["detector"]
        profile = controls["profile"]
        status = controls["status"]
        assert isinstance(detector, QComboBox)
        assert isinstance(profile, QComboBox)
        assert isinstance(status, QLabel)
        callback = self._on_apply_vision_processor_selection
        if callback is None:
            return
        class_name = str(detector.currentData())
        profile_name = str(profile.currentData())
        try:
            selection = VisionProcessorSelection(
                class_name,
                profile_name,
                experimental_rev6=(
                    self._vt11_ui_config.experimental_rev6
                    if class_name == VT11_VISION_PROCESSOR_CLASS
                    and profile_name == "day"
                    else False
                ),
            )
            callback(camera, selection)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            status.setText(f"Ошибка: {exc}")
            return
        self._vision_processor_selections[camera] = selection
        self._sync_vt11_low_light_availability()
        rev6_suffix = " / REV6" if selection.experimental_rev6 else ""
        status.setText(
            "Отправлено: "
            f"{_PROCESSOR_LABELS[selection.class_name]} / "
            f"{selection.profile_name}{rev6_suffix}"
        )

    def _apply_camera_time_for_tracking(self, _state: int = 0) -> None:
        enabled = self.use_camera_time_for_tracking_checkbox.isChecked()
        try:
            self._on_use_camera_time_for_tracking_changed(enabled)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.use_camera_time_for_tracking_checkbox.blockSignals(True)
            try:
                self.use_camera_time_for_tracking_checkbox.setChecked(not enabled)
            finally:
                self.use_camera_time_for_tracking_checkbox.blockSignals(False)
            self.camera_time_status_label.setText(
                f"Ошибка переключения временной шкалы: {exc}"
            )
            return
        self.camera_time_status_label.setText(
            "Время камеры: включено для управления после готовности ClockMapper"
            if enabled
            else "Время камеры: используется только для диагностики"
        )

    def _apply_show_right_camera(self, _state: int = 0) -> None:
        if self._syncing_show_right_camera:
            return
        enabled = self.show_right_camera_checkbox.isChecked()
        try:
            self._on_show_stereo_right_camera_changed(enabled)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.camera_error_label.setText(f"Ошибка отображения Правой камеры: {exc}")
            self.set_show_stereo_right_camera(not enabled)
            return
        self.camera_error_label.clear()

    def set_show_stereo_right_camera(self, enabled: bool) -> None:
        self._syncing_show_right_camera = True
        try:
            self.show_right_camera_checkbox.setChecked(bool(enabled))
        finally:
            self._syncing_show_right_camera = False

    def set_operator_input_config(self, config: OperatorInputConfig) -> None:
        self._sync_input_controls(config)

    def cancel_input_capture(self) -> None:
        self._sync_input_binding_buttons(self._operator_input_config)
        self.input_status_label.setText("Назначение отменено.")

    def _sync_input_controls(self, config: OperatorInputConfig) -> None:
        self._syncing_operator_input = True
        try:
            self._operator_input_config = config
            self.input_enabled_checkbox.setChecked(config.enabled)
            self.input_deadzone.setValue(config.deadzone)
            for field, editor in self.input_speed_fields.items():
                editor.setValue(float(getattr(config, field)))
            self._sync_input_binding_buttons(config)
            self._refresh_input_conflicts(config)
        finally:
            self._syncing_operator_input = False

    def _sync_input_binding_buttons(self, config: OperatorInputConfig) -> None:
        for action, _title in _INPUT_ACTIONS:
            action_bindings = getattr(config.bindings, action)
            for slot in (1, 2):
                binding = getattr(action_bindings, f"binding_{slot}")
                button = self.input_binding_buttons[(action, slot)]
                text = self._format_input_binding(binding)
                button.setText(text)
                button.setToolTip(text)

    def _apply_input_enabled(self, _state: int = 0) -> None:
        if self._syncing_operator_input:
            return
        config = replace(
            self._operator_input_config,
            enabled=self.input_enabled_checkbox.isChecked(),
        )
        self._on_operator_input_config_changed(config)

    def _apply_input_parameters(self) -> None:
        config = replace(
            self._operator_input_config,
            deadzone=self.input_deadzone.value(),
            **{
                field: editor.value()
                for field, editor in self.input_speed_fields.items()
            },
        )
        self._on_operator_input_config_changed(config)
        self.input_status_label.setText("Параметры управления применены.")

    def _begin_input_capture(self, action: str, slot: int) -> None:
        button = self.input_binding_buttons[(action, slot)]
        button.setText("Ожидание ввода…")
        self.input_status_label.setText("Нажмите/отклоните орган управления; Esc — отмена.")
        self._on_capture_input_binding(action, slot)

    def _clear_input_binding(self, action: str, slot: int) -> None:
        self._replace_input_binding(action, slot, None)

    def _replace_input_binding(
        self, action: str, slot: int, binding: InputBindingConfig | None
    ) -> None:
        current_action = getattr(self._operator_input_config.bindings, action)
        next_action = replace(current_action, **{f"binding_{slot}": binding})
        bindings = replace(self._operator_input_config.bindings, **{action: next_action})
        self._on_operator_input_config_changed(
            replace(self._operator_input_config, bindings=bindings)
        )

    def _reset_input_action(self, action: str) -> None:
        defaults = InputBindingsConfig()
        bindings = replace(
            self._operator_input_config.bindings,
            **{action: getattr(defaults, action)},
        )
        self._on_operator_input_config_changed(
            replace(self._operator_input_config, bindings=bindings)
        )

    def _reset_all_input_bindings(self) -> None:
        self._on_operator_input_config_changed(
            replace(self._operator_input_config, bindings=InputBindingsConfig())
        )

    def _refresh_input_conflicts(self, config: OperatorInputConfig) -> None:
        uses: dict[object, list[tuple[str, str]]] = {}
        for action, title in _INPUT_ACTIONS:
            action_bindings = getattr(config.bindings, action)
            for slot in (1, 2):
                binding = getattr(action_bindings, f"binding_{slot}")
                if binding is not None:
                    key = self._input_binding_conflict_key(binding)
                    uses.setdefault(key, []).append((action, f"{title} [{slot}]"))
        conflicts: list[list[str]] = []
        for entries in uses.values():
            if len(entries) <= 1:
                continue
            actions = frozenset(action for action, _name in entries)
            if len(entries) == 2 and actions in _INTENTIONAL_INPUT_OVERLAPS:
                continue
            conflicts.append([name for _action, name in entries])
        if not conflicts:
            self.input_conflict_label.setText("Конфликты назначений: нет")
            return
        details = "; ".join(" = ".join(names) for names in conflicts)
        self.input_conflict_label.setText(f"Конфликт назначений: {details}")

    @staticmethod
    def _input_binding_conflict_key(binding: InputBindingConfig) -> object:
        if isinstance(binding, KeyboardKeyBindingConfig):
            key = binding.key.strip()
            normalized = key.upper() if len(key) == 1 else key.casefold()
            return (KeyboardKeyBindingConfig, normalized)
        return binding

    @staticmethod
    def _format_input_binding(binding: InputBindingConfig | None) -> str:
        if binding is None:
            return "Не назначено"
        if isinstance(binding, KeyboardKeyBindingConfig):
            return f"Клавиша {binding.key}"
        if isinstance(binding, MouseButtonBindingConfig):
            names = {
                "left": "левая",
                "right": "правая",
                "middle": "средняя",
                "back": "назад",
                "forward": "вперёд",
            }
            return f"Мышь: {names.get(binding.button, binding.button)}"
        if isinstance(binding, JoystickButtonBindingConfig):
            return f"{binding.device_name}: кнопка {binding.button + 1}"
        if isinstance(binding, JoystickAxisBindingConfig):
            sign = "−" if binding.direction is AxisDirection.NEGATIVE else "+"
            return f"{binding.device_name}: ось {binding.axis + 1}{sign}"
        if isinstance(binding, JoystickHatBindingConfig):
            direction = {
                HatDirection.LEFT: "влево",
                HatDirection.RIGHT: "вправо",
                HatDirection.UP: "вверх",
                HatDirection.DOWN: "вниз",
            }[binding.direction]
            return f"{binding.device_name}: D-pad {direction}"
        raise TypeError(f"unsupported input binding: {type(binding).__name__}")

    def set_tracking_diagnostics(
        self,
        diagnostics: TrackingEstimatorDiagnostics,
    ) -> None:
        self.platform_source_label.setText(
            f"Platform source: {diagnostics.platform_source.name}"
        )
        self._set_axis_diagnostics("x", diagnostics.x)
        self._set_axis_diagnostics("y", diagnostics.y)

    def _set_axis_diagnostics(
        self,
        axis: str,
        diagnostics: AxisTrackingEstimate,
    ) -> None:
        labels = self.tracking_diagnostic_labels
        labels[f"relative_rate_{axis}"].setText(
            self._format_optional(diagnostics.relative_rate_deg_s, "deg/s")
        )
        labels[f"platform_rate_{axis}"].setText(
            self._format_optional(diagnostics.platform_rate_deg_s, "deg/s")
        )
        labels[f"target_rate_{axis}"].setText(
            self._format_optional(diagnostics.target_rate_deg_s, "deg/s")
        )
        labels[f"fit_rms_{axis}"].setText(
            self._format_optional(diagnostics.fit_rms_deg, "deg")
        )
        labels[f"sample_count_{axis}"].setText(str(diagnostics.sample_count))
        labels[f"actual_span_{axis}"].setText(f"{diagnostics.actual_span_ms:g} ms")
        validity = "VALID"
        if not diagnostics.valid:
            reason = diagnostics.invalid_reason
            validity = f"INVALID ({'—' if reason is None else reason.value})"
        labels[f"validity_{axis}"].setText(validity)
        labels[f"prediction_offset_{axis}"].setText(
            f"{diagnostics.prediction_offset_deg:g} deg"
        )

    @staticmethod
    def _format_optional(value: float | None, unit: str) -> str:
        return "—" if value is None else f"{value:g} {unit}"

    def set_camera_status(
        self,
        camera: CameraRole,
        status: CameraStatus | None,
    ) -> None:
        label = self.camera_labels.get(camera)
        if label is None:
            return
        if camera not in self._available_cameras:
            label.setText(f"{_CAMERA_NAMES[camera]}: ОТКЛЮЧЕНА")
            return
        state = "NO STATUS" if status is None else status.state.value.upper()
        label.setText(f"{_CAMERA_NAMES[camera]}: {state}")

    def set_turret_state(
        self,
        state: TurretState,
        pending_mode: TurretControlMode | None,
    ) -> None:
        self.controller_label.setText(
            f"Контроллер: {state.connection_state.value.upper()}"
        )
        mode = state.control_mode.value.upper()
        if pending_mode is not None:
            mode += f" → {pending_mode.value.upper()}"
        self.mode_label.setText(f"Режим: {mode}")
        self.motor_label.setText(f"Мотор: {state.motor_state.value.upper()}")

    def _toggle_focus_feedback(self, requested_mode: FocusFeedbackMode) -> None:
        callback = self._on_focus_feedback_mode_changed
        if callback is None:
            return
        current = self._focus_feedback_state.mode
        next_mode = (
            FocusFeedbackMode.OFF if current is requested_mode else requested_mode
        )
        self.set_focus_feedback_state(callback(next_mode))

    def set_focus_feedback_state(self, state: FocusFeedbackState) -> None:
        if not isinstance(state, FocusFeedbackState):
            raise TypeError("state must be FocusFeedbackState")
        self._focus_feedback_state = state
        if hasattr(self, "focus_left_button"):
            self.focus_left_button.setChecked(state.mode is FocusFeedbackMode.LEFT)
            self.focus_left_button.setEnabled(
                self._on_focus_feedback_mode_changed is not None
            )
        if hasattr(self, "focus_right_button"):
            right_available = CameraRole.STEREO_RIGHT in self._available_cameras
            self.focus_right_button.setChecked(state.mode is FocusFeedbackMode.RIGHT)
            self.focus_right_button.setEnabled(
                right_available
                and self._on_focus_feedback_mode_changed is not None
            )
        if not hasattr(self, "focus_status_label"):
            return
        sample = state.latest_sample
        if state.mode is FocusFeedbackMode.OFF:
            self.focus_status_label.setText(
                "Фокус: ВЫКЛ | текущий: — | лучший: — | — %"
            )
            return
        camera_label = (
            "левая"
            if state.mode is FocusFeedbackMode.LEFT
            else "правая"
        )
        if sample is None:
            self.focus_status_label.setText(
                f"Фокус: {camera_label} | ожидание кадра"
            )
            return
        self.focus_status_label.setText(
            "Фокус: "
            f"{camera_label} | текущий: {sample.smoothed_score:.1f} | "
            f"лучший: {sample.best_score:.1f} | "
            f"{sample.relative_score * 100.0:.1f} %"
        )

    def _stop_focus_feedback(self) -> None:
        callback = self._on_focus_feedback_mode_changed
        if callback is None or self._focus_feedback_state.mode is FocusFeedbackMode.OFF:
            return
        self.set_focus_feedback_state(callback(FocusFeedbackMode.OFF))

    def set_aim_point_selection_state(self, active: bool) -> None:
        self.aim_point_button.setText(
            "ПРИЦЕЛЬНАЯ ТОЧКА — НАСТРОЙКА" if active else "ПРИЦЕЛЬНАЯ ТОЧКА"
        )

    def set_fullscreen_state(self, fullscreen: bool) -> None:
        state = "ВКЛ" if fullscreen else "ВЫКЛ"
        self.fullscreen_button.setText(f"Полноэкранный режим: {state}")

    def hideEvent(self, event: QHideEvent) -> None:
        self._stop_focus_feedback()
        super().hideEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            event.accept()
            return
        if event.key() == Qt.Key.Key_F11:
            self._on_toggle_fullscreen()
            event.accept()
            return
        super().keyPressEvent(event)


__all__ = ["OperatorWindow"]
