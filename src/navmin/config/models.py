"""Immutable configuration models and owner-facing comparison metadata."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from navmin.contracts import CameraRole, DistanceSource, PlatformMotionSource


class ProcessingScope(Enum):
    MAIN_ONLY = "main-only"
    MAIN_AND_PREVIEW = "main-and-preview"


class ConfigApplyPolicy(Enum):
    """Architecturally fixed apply classifications, without owner actions."""

    DYNAMIC = "dynamic"
    CAMERA_PIPELINE_RESTART = "camera-pipeline-restart"
    TURRET_RECONNECT = "turret-reconnect"
    CONTROLLED_SERIAL_TRANSITION = "controlled-serial-transition"
    APPLICATION_RESTART = "application-restart"


class RtspProtocol(Enum):
    TCP = "tcp"
    UDP = "udp"


class RtspDecoderMode(Enum):
    SOFTWARE = "software"


class RtpJpegTimestampMode(Enum):
    RECEIVE_TIME = "receive-time"
    SENSOR_RTP_PTS = "sensor-rtp-pts"


@dataclass(frozen=True)
class RtpJpegSourceConfig:
    bind_address: str
    port: int
    buffer_size: int
    timestamp_mode: RtpJpegTimestampMode = RtpJpegTimestampMode.RECEIVE_TIME
    frames_already_corrected: bool = False


@dataclass(frozen=True)
class RtspSourceConfig:
    uri: str
    protocol: RtspProtocol
    decoder_mode: RtspDecoderMode
    latency_ms: int
    drop_on_latency: bool
    buffer_size: int


type CameraSourceConfig = RtpJpegSourceConfig | RtspSourceConfig


@dataclass(frozen=True)
class CameraConfig:
    enabled: bool
    source: CameraSourceConfig
    processing_enabled: bool
    vision_processor_class: str
    vision_processor_profile: str


@dataclass(frozen=True)
class OverviewCameraConfig(CameraConfig):
    calibration_file: str


@dataclass(frozen=True)
class CamerasConfig:
    overview: OverviewCameraConfig
    stereo_left: CameraConfig
    stereo_right: CameraConfig


class StereoDistanceMethod(Enum):
    SGBM = "sgbm"
    DETECTOR = "detector"


@dataclass(frozen=True)
class StereoDistanceConfig:
    stereo_enabled: bool
    right_frame_buffer_size: int
    pair_timeout_ms: int
    calibration_file: str
    method: StereoDistanceMethod = StereoDistanceMethod.SGBM


@dataclass(frozen=True)
class VisionDistanceConfig:
    source: DistanceSource
    manual_distance_m: float
    distance_stale_timeout_ms: int
    stereo: StereoDistanceConfig


@dataclass(frozen=True)
class VisionConfig:
    processing_scope: ProcessingScope
    cameras: CamerasConfig
    distance: VisionDistanceConfig
    camera_stale_timeout_ms: int
    simulation_mode: bool
    opencv_threads: int = 4


@dataclass(frozen=True)
class AimPointConfig:
    x_px: int | None
    y_px: int | None


@dataclass(frozen=True)
class AimPointsConfig:
    overview: AimPointConfig
    stereo_left: AimPointConfig
    stereo_right: AimPointConfig


@dataclass(frozen=True)
class AimingConfig:
    target_lost_timeout_ms: int
    aim_points: AimPointsConfig


@dataclass(frozen=True)
class VelocityEstimatorConfig:
    window_ms: int
    min_span_ms: int
    min_samples: int
    max_samples: int
    max_fit_rms_deg: float
    max_target_rate_x_deg_s: float
    max_target_rate_y_deg_s: float


@dataclass(frozen=True)
class FeedForwardConfig:
    enabled: bool
    gain_x: float
    gain_y: float


@dataclass(frozen=True)
class PredictionConfig:
    enabled: bool
    horizon_ms: int
    max_angle_x_deg: float
    max_angle_y_deg: float


@dataclass(frozen=True)
class PlatformMotionConfig:
    source: PlatformMotionSource
    video_latency_ms: int = 0


@dataclass(frozen=True)
class TrackingControlConfig:
    velocity_estimator: VelocityEstimatorConfig
    feed_forward: FeedForwardConfig
    prediction: PredictionConfig
    platform_motion: PlatformMotionConfig


@dataclass(frozen=True)
class TrackingVisualizationConfig:
    show_search_region: bool
    show_best_candidate: bool
    show_control_prediction: bool


@dataclass(frozen=True)
class RecordingConfig:
    directory: str


@dataclass(frozen=True)
class ImuConfig:
    enabled: bool
    bind_address: str
    port: int
    expected_source: str | None
    calibration_file: str


@dataclass(frozen=True)
class SerialConfig:
    port: str
    baudrate: int
    response_timeout_ms: int
    max_retries: int
    inter_request_delay_ms: int


@dataclass(frozen=True)
class AxisMechanicsConfig:
    invert: bool
    full_steps_per_revolution: int
    microstep_divider: int
    max_relative_move_deg: float


@dataclass(frozen=True)
class AxesConfig:
    x: AxisMechanicsConfig
    y: AxisMechanicsConfig


@dataclass(frozen=True)
class PidControllerConfig:
    pid_kp_x: float
    pid_ki_x: float
    pid_kd_x: float
    pid_kp_y: float
    pid_ki_y: float
    pid_kd_y: float
    pid_integral_limit_x_deg_s: float | None = None
    pid_integral_limit_y_deg_s: float | None = None


@dataclass(frozen=True)
class Stm32Config:
    max_speed_x_deg_s: float
    max_speed_y_deg_s: float
    acceleration_x_deg_s2: float
    acceleration_y_deg_s2: float
    velocity_watchdog_timeout_ms: int


@dataclass(frozen=True)
class TurretConfig:
    serial: SerialConfig
    axes: AxesConfig
    controller: PidControllerConfig
    stm32: Stm32Config
    emulate_stm32: bool


class InputBindingKind(Enum):
    KEYBOARD_KEY = "keyboard-key"
    MOUSE_BUTTON = "mouse-button"
    JOYSTICK_BUTTON = "joystick-button"
    JOYSTICK_AXIS = "joystick-axis"
    JOYSTICK_HAT = "joystick-hat"


class AxisDirection(Enum):
    NEGATIVE = "negative"
    POSITIVE = "positive"


class HatDirection(Enum):
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"


@dataclass(frozen=True)
class KeyboardKeyBindingConfig:
    key: str
    kind: InputBindingKind = InputBindingKind.KEYBOARD_KEY


@dataclass(frozen=True)
class MouseButtonBindingConfig:
    button: str
    kind: InputBindingKind = InputBindingKind.MOUSE_BUTTON


@dataclass(frozen=True)
class JoystickButtonBindingConfig:
    device_guid: str
    device_name: str
    button: int
    kind: InputBindingKind = InputBindingKind.JOYSTICK_BUTTON


@dataclass(frozen=True)
class JoystickAxisBindingConfig:
    device_guid: str
    device_name: str
    axis: int
    direction: AxisDirection
    kind: InputBindingKind = InputBindingKind.JOYSTICK_AXIS


@dataclass(frozen=True)
class JoystickHatBindingConfig:
    device_guid: str
    device_name: str
    hat: int
    direction: HatDirection
    kind: InputBindingKind = InputBindingKind.JOYSTICK_HAT


type InputBindingConfig = (
    KeyboardKeyBindingConfig
    | MouseButtonBindingConfig
    | JoystickButtonBindingConfig
    | JoystickAxisBindingConfig
    | JoystickHatBindingConfig
)


@dataclass(frozen=True)
class InputActionBindingsConfig:
    binding_1: InputBindingConfig | None = None
    binding_2: InputBindingConfig | None = None


@dataclass(frozen=True)
class InputBindingsConfig:
    left: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("A")
    )
    right: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("D")
    )
    up: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("W")
    )
    down: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("S")
    )
    toggle_control_mode: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("M")
    )
    crosshair_action: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("Space")
    )
    aim_point_toggle: InputActionBindingsConfig = InputActionBindingsConfig()
    aim_point_left: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("Left")
    )
    aim_point_right: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("Right")
    )
    aim_point_up: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("Up")
    )
    aim_point_down: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("Down")
    )
    toggle_recording: InputActionBindingsConfig = InputActionBindingsConfig()
    toggle_motor: InputActionBindingsConfig = InputActionBindingsConfig()
    toggle_turret_mode: InputActionBindingsConfig = InputActionBindingsConfig()
    emergency_stop: InputActionBindingsConfig = InputActionBindingsConfig()
    prediction_horizon_decrease: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("Left")
    )
    prediction_horizon_increase: InputActionBindingsConfig = InputActionBindingsConfig(
        binding_1=KeyboardKeyBindingConfig("Right")
    )
    cycle_camera: InputActionBindingsConfig = InputActionBindingsConfig()


@dataclass(frozen=True)
class OperatorInputConfig:
    enabled: bool = False
    deadzone: float = 0.10
    full_max_speed_x_deg_s: float = 50.0
    full_max_speed_y_deg_s: float = 50.0
    trim_max_speed_x_deg_s: float = 10.0
    trim_max_speed_y_deg_s: float = 10.0
    bindings: InputBindingsConfig = InputBindingsConfig()


@dataclass(frozen=True)
class Vt11UiConfig:
    experimental_rev6: bool = True
    low_light_blur_mode: bool = False
    auto_select_candidate_on_first_click: bool = False
    candidate_click_tolerance_px: int = 15


@dataclass(frozen=True)
class UiConfig:
    default_camera: CameraRole
    show_fps: bool
    show_stereo_right_diagnostics: bool
    show_stereo_right_camera: bool
    aim_point_step_px: int = 5
    vt11: Vt11UiConfig = Vt11UiConfig()
    input: OperatorInputConfig = OperatorInputConfig()


@dataclass(frozen=True)
class AppConfig:
    schema_version: int
    vision: VisionConfig
    aiming: AimingConfig
    tracking_control: TrackingControlConfig
    tracking_visualization: TrackingVisualizationConfig
    imu: ImuConfig
    turret: TurretConfig
    ui: UiConfig
    recording: RecordingConfig = RecordingConfig(directory="recordings")


_DYNAMIC_EXACT_PATHS = frozenset(
    {
        "vision.processing-scope",
        "aiming.target-lost-timeout-ms",
        "tracking-control.velocity-estimator.window-ms",
        "tracking-control.velocity-estimator.min-span-ms",
        "tracking-control.velocity-estimator.min-samples",
        "tracking-control.velocity-estimator.max-samples",
        "tracking-control.velocity-estimator.max-fit-rms-deg",
        "tracking-control.velocity-estimator.max-target-rate-x-deg-s",
        "tracking-control.velocity-estimator.max-target-rate-y-deg-s",
        "tracking-control.feed-forward.enabled",
        "tracking-control.feed-forward.gain-x",
        "tracking-control.feed-forward.gain-y",
        "tracking-control.prediction.enabled",
        "tracking-control.prediction.horizon-ms",
        "tracking-control.prediction.max-angle-x-deg",
        "tracking-control.prediction.max-angle-y-deg",
        "tracking-visualization.show-search-region",
        "tracking-visualization.show-best-candidate",
        "tracking-visualization.show-control-prediction",
        "ui.show-fps",
        "ui.show-stereo-right-diagnostics",
        "ui.show-stereo-right-camera",
        "ui.aim-point-step-px",
        "ui.vt11.low-light-blur-mode",
        "ui.vt11.auto-select-candidate-on-first-click",
        "ui.vt11.candidate-click-tolerance-px",
    }
)


def config_apply_policy(path: str) -> ConfigApplyPolicy | None:
    """Return only classifications already fixed by configuration.md.

    ``None`` deliberately means that Stage 2 does not invent a policy for that
    field. Owners may only act on policy once the architecture defines it.
    """
    if path in _DYNAMIC_EXACT_PATHS or path.startswith("ui.input."):
        return ConfigApplyPolicy.DYNAMIC

    parts = path.split(".")
    if path in {
        "tracking-control.platform-motion.source",
        "tracking-control.platform-motion.video-latency-ms",
        "vision.opencv-threads",
    }:
        return ConfigApplyPolicy.APPLICATION_RESTART

    if path == "recording.directory":
        return ConfigApplyPolicy.APPLICATION_RESTART

    if path.startswith("imu."):
        return ConfigApplyPolicy.APPLICATION_RESTART

    if path in {
        "vision.cameras.overview.calibration-file",
        "vision.distance.stereo.calibration-file",
    }:
        return ConfigApplyPolicy.APPLICATION_RESTART

    if (
        parts[:2] == ["turret", "controller"]
        and len(parts) == 3
        and parts[2].startswith("pid-")
    ):
        return ConfigApplyPolicy.DYNAMIC

    if parts[:2] == ["turret", "stm32"] and len(parts) == 3:
        return ConfigApplyPolicy.DYNAMIC

    if len(parts) >= 4 and parts[:2] == ["vision", "cameras"]:
        if parts[3] == "processing-enabled" and len(parts) == 4:
            return ConfigApplyPolicy.DYNAMIC
        if parts[3] in {"vision-processor-class", "vision-processor-profile"} and len(parts) == 4:
            return ConfigApplyPolicy.CAMERA_PIPELINE_RESTART
        if parts[3] == "source" and len(parts) == 5:
            return ConfigApplyPolicy.CAMERA_PIPELINE_RESTART

    if path in {
        "turret.serial.port",
        "turret.serial.response-timeout-ms",
        "turret.serial.max-retries",
        "turret.serial.inter-request-delay-ms",
    }:
        return ConfigApplyPolicy.TURRET_RECONNECT
    if path == "turret.serial.baudrate":
        return ConfigApplyPolicy.CONTROLLED_SERIAL_TRANSITION
    if path == "turret.emulate-stm32":
        return ConfigApplyPolicy.APPLICATION_RESTART

    if (
        len(parts) == 4
        and parts[:2] == ["turret", "axes"]
        and parts[3]
        in {
            "invert",
            "full-steps-per-revolution",
            "microstep-divider",
            "max-relative-move-deg",
        }
    ):
        return ConfigApplyPolicy.APPLICATION_RESTART

    # Aim-point paths have four components, e.g.
    # aiming.aim-points.overview.x-px.
    if (
        len(parts) == 4
        and parts[:2] == ["aiming", "aim-points"]
        and parts[3] in {"x-px", "y-px"}
    ):
        return ConfigApplyPolicy.DYNAMIC

    return None


def _changed_leaf_paths(old: Any, new: Any, prefix: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        paths: list[str] = []
        for key in sorted(old.keys() | new.keys()):
            child = f"{prefix}.{key}" if prefix else key
            if key not in old or key not in new:
                paths.append(child)
            else:
                paths.extend(_changed_leaf_paths(old[key], new[key], child))
        return paths
    return [] if old == new else [prefix]


def changed_config_paths(old: AppConfig, new: AppConfig) -> tuple[str, ...]:
    """Return changed persisted leaf paths without deciding owner actions."""
    from .parser import config_to_mapping

    return tuple(_changed_leaf_paths(config_to_mapping(old), config_to_mapping(new)))


__all__ = [
    "AimPointConfig",
    "AimPointsConfig",
    "AimingConfig",
    "AppConfig",
    "AxesConfig",
    "AxisDirection",
    "AxisMechanicsConfig",
    "CameraConfig",
    "CameraSourceConfig",
    "CamerasConfig",
    "ConfigApplyPolicy",
    "FeedForwardConfig",
    "HatDirection",
    "ImuConfig",
    "InputActionBindingsConfig",
    "InputBindingConfig",
    "InputBindingKind",
    "InputBindingsConfig",
    "JoystickAxisBindingConfig",
    "JoystickButtonBindingConfig",
    "JoystickHatBindingConfig",
    "KeyboardKeyBindingConfig",
    "MouseButtonBindingConfig",
    "OperatorInputConfig",
    "PidControllerConfig",
    "PlatformMotionConfig",
    "PredictionConfig",
    "ProcessingScope",
    "RecordingConfig",
    "RtpJpegSourceConfig",
    "RtpJpegTimestampMode",
    "RtspDecoderMode",
    "RtspProtocol",
    "RtspSourceConfig",
    "SerialConfig",
    "StereoDistanceConfig",
    "StereoDistanceMethod",
    "Stm32Config",
    "TrackingControlConfig",
    "TrackingVisualizationConfig",
    "TurretConfig",
    "UiConfig",
    "VelocityEstimatorConfig",
    "VisionConfig",
    "VisionDistanceConfig",
    "Vt11UiConfig",
    "changed_config_paths",
    "config_apply_policy",
]
