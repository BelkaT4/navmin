"""Strict parser and serializer for NavMin config schema v10."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import urlsplit

from navmin.contracts import CameraRole, DistanceSource, PlatformMotionSource

from .models import (
    AimingConfig,
    AimPointConfig,
    AimPointsConfig,
    AppConfig,
    AxesConfig,
    AxisDirection,
    AxisMechanicsConfig,
    CameraConfig,
    CamerasConfig,
    FeedForwardConfig,
    HatDirection,
    ImuConfig,
    InputActionBindingsConfig,
    InputBindingConfig,
    InputBindingsConfig,
    JoystickAxisBindingConfig,
    JoystickButtonBindingConfig,
    JoystickHatBindingConfig,
    KeyboardKeyBindingConfig,
    MouseButtonBindingConfig,
    OperatorInputConfig,
    OverviewCameraConfig,
    PidControllerConfig,
    PlatformMotionConfig,
    PredictionConfig,
    ProcessingScope,
    RecordingConfig,
    RtpJpegSourceConfig,
    RtpJpegTimestampMode,
    RtspDecoderMode,
    RtspProtocol,
    RtspSourceConfig,
    SerialConfig,
    StereoDistanceConfig,
    StereoDistanceMethod,
    Stm32Config,
    TrackingControlConfig,
    TrackingVisualizationConfig,
    TurretConfig,
    UiConfig,
    VelocityEstimatorConfig,
    VisionConfig,
    VisionDistanceConfig,
    Vt11UiConfig,
)

SUPPORTED_SCHEMA_VERSION = 11
SCHEMA_V10 = 10
SCHEMA_V9 = 9
SCHEMA_V8 = 8
SCHEMA_V7 = 7
SCHEMA_V6 = 6
SCHEMA_V5 = 5
EARLIEST_MIGRATABLE_SCHEMA_VERSION = 4
SUPPORTED_BAUDRATES = frozenset({9600, 19200, 38400, 57600, 115200})


class ConfigError(ValueError):
    """Base class for configuration loading, validation, and persistence errors."""


class ConfigFileNotFoundError(ConfigError):
    pass


class ConfigJsonError(ConfigError):
    def __init__(self, message: str) -> None:
        self.path = "$"
        self.reason = message
        super().__init__(f"$: {message}")


class ConfigValidationError(ConfigError):
    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"{path}: {reason}")


class UnsupportedConfigSchemaError(ConfigValidationError):
    def __init__(self, actual: int) -> None:
        self.actual = actual
        super().__init__(
            "schema-version",
            f"unsupported schema version {actual}; expected {SUPPORTED_SCHEMA_VERSION}",
        )


class ConfigPersistenceError(ConfigError):
    pass


def _validation(path: str, reason: str) -> NoReturn:
    raise ConfigValidationError(path, reason)


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        _validation(path, "expected object")
    return value


def _fields(
    value: Any,
    path: str,
    *,
    required: set[str],
    optional: set[str] | None = None,
) -> Mapping[str, Any]:
    obj = _object(value, path)
    optional = optional or set()
    allowed = required | optional
    unknown = [key for key in obj if key not in allowed]
    if unknown:
        key = str(unknown[0])
        child = f"{path}.{key}" if path else key
        _validation(child, "unknown field")
    missing = sorted(required - set(obj))
    if missing:
        child = f"{path}.{missing[0]}" if path else missing[0]
        _validation(child, "missing required field")
    return obj


def _bool(value: Any, path: str) -> bool:
    if type(value) is not bool:
        _validation(path, "expected boolean")
    return value


def _int(value: Any, path: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        _validation(path, "expected integer")
    if minimum is not None and value < minimum:
        _validation(path, f"must be >= {minimum}")
    return value


def _number(
    value: Any,
    path: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if type(value) not in (int, float):
        _validation(path, "expected number")
    try:
        result = float(value)
    except OverflowError:
        _validation(path, "number must be finite")
    if not math.isfinite(result):
        _validation(path, "number must be finite")
    if strictly_positive and result <= 0:
        _validation(path, "must be > 0")
    if minimum is not None and result < minimum:
        _validation(path, f"must be >= {minimum:g}")
    return result


def _nonempty_string(value: Any, path: str) -> str:
    if type(value) is not str:
        _validation(path, "expected string")
    if value == "":
        _validation(path, "must be non-empty")
    return value


def _enum_string(value: Any, path: str, allowed: set[str]) -> str:
    if type(value) is not str:
        _validation(path, "expected string")
    if value not in allowed:
        _validation(path, f"expected one of {', '.join(sorted(allowed))}")
    return value


def _parse_camera_source(
    value: Any, path: str
) -> RtpJpegSourceConfig | RtspSourceConfig:
    obj = _object(value, path)
    if "type" not in obj:
        _validation(f"{path}.type", "missing required field")
    source_type = _enum_string(obj["type"], f"{path}.type", {"rtp-jpeg", "rtsp"})

    if source_type == "rtp-jpeg":
        obj = _fields(
            obj,
            path,
            required={"type", "bind-address", "port", "buffer-size"},
            optional={"timestamp-mode", "frames-already-corrected"},
        )
        port = _int(obj["port"], f"{path}.port", minimum=1)
        if port > 65535:
            _validation(f"{path}.port", "must be <= 65535")
        timestamp_mode = _enum_string(
            obj.get("timestamp-mode", RtpJpegTimestampMode.RECEIVE_TIME.value),
            f"{path}.timestamp-mode",
            {item.value for item in RtpJpegTimestampMode},
        )
        return RtpJpegSourceConfig(
            bind_address=_nonempty_string(obj["bind-address"], f"{path}.bind-address"),
            port=port,
            buffer_size=_int(obj["buffer-size"], f"{path}.buffer-size", minimum=1),
            timestamp_mode=RtpJpegTimestampMode(timestamp_mode),
            frames_already_corrected=_bool(
                obj.get("frames-already-corrected", False),
                f"{path}.frames-already-corrected",
            ),
        )

    obj = _fields(
        obj,
        path,
        required={
            "type",
            "uri",
            "protocol",
            "decoder-mode",
            "latency-ms",
            "drop-on-latency",
            "buffer-size",
        },
    )
    uri = _nonempty_string(obj["uri"], f"{path}.uri")
    try:
        parsed_uri = urlsplit(uri)
        port = parsed_uri.port
    except ValueError as exc:
        _validation(f"{path}.uri", f"invalid RTSP URI: {exc}")
    if parsed_uri.scheme.lower() != "rtsp" or parsed_uri.hostname is None:
        _validation(f"{path}.uri", "expected rtsp://host[:port]/path URI")
    if port is not None and not 1 <= port <= 65535:
        _validation(f"{path}.uri", "RTSP URI port must be in range 1..65535")
    protocol = _enum_string(
        obj["protocol"],
        f"{path}.protocol",
        {item.value for item in RtspProtocol},
    )
    decoder_mode = _enum_string(
        obj["decoder-mode"],
        f"{path}.decoder-mode",
        {item.value for item in RtspDecoderMode},
    )
    return RtspSourceConfig(
        uri=uri,
        protocol=RtspProtocol(protocol),
        decoder_mode=RtspDecoderMode(decoder_mode),
        latency_ms=_int(obj["latency-ms"], f"{path}.latency-ms", minimum=0),
        drop_on_latency=_bool(obj["drop-on-latency"], f"{path}.drop-on-latency"),
        buffer_size=_int(obj["buffer-size"], f"{path}.buffer-size", minimum=1),
    )


def _legacy_processor_profile(class_name: str) -> str:
    return "day" if class_name == "Vt11VisionProcessor" else "default"


def _parse_camera(
    value: Any,
    path: str,
    *,
    allow_missing_profile: bool = False,
) -> CameraConfig:
    required = {
        "enabled",
        "source",
        "processing-enabled",
        "vision-processor-class",
    }
    optional: set[str] = set()
    if allow_missing_profile:
        optional.add("vision-processor-profile")
    else:
        required.add("vision-processor-profile")
    obj = _fields(value, path, required=required, optional=optional)
    class_name = _nonempty_string(
        obj["vision-processor-class"], f"{path}.vision-processor-class"
    )
    profile = (
        _legacy_processor_profile(class_name)
        if "vision-processor-profile" not in obj
        else _nonempty_string(
            obj["vision-processor-profile"], f"{path}.vision-processor-profile"
        )
    )
    return CameraConfig(
        enabled=_bool(obj["enabled"], f"{path}.enabled"),
        source=_parse_camera_source(obj["source"], f"{path}.source"),
        processing_enabled=_bool(
            obj["processing-enabled"], f"{path}.processing-enabled"
        ),
        vision_processor_class=class_name,
        vision_processor_profile=profile,
    )


def _parse_overview_camera(
    value: Any,
    path: str,
    *,
    allow_missing_profile: bool = False,
) -> OverviewCameraConfig:
    required = {
        "enabled",
        "source",
        "processing-enabled",
        "vision-processor-class",
        "calibration-file",
    }
    optional: set[str] = set()
    if allow_missing_profile:
        optional.add("vision-processor-profile")
    else:
        required.add("vision-processor-profile")
    obj = _fields(value, path, required=required, optional=optional)
    class_name = _nonempty_string(
        obj["vision-processor-class"], f"{path}.vision-processor-class"
    )
    profile = (
        _legacy_processor_profile(class_name)
        if "vision-processor-profile" not in obj
        else _nonempty_string(
            obj["vision-processor-profile"], f"{path}.vision-processor-profile"
        )
    )
    return OverviewCameraConfig(
        enabled=_bool(obj["enabled"], f"{path}.enabled"),
        source=_parse_camera_source(obj["source"], f"{path}.source"),
        processing_enabled=_bool(
            obj["processing-enabled"], f"{path}.processing-enabled"
        ),
        vision_processor_class=class_name,
        vision_processor_profile=profile,
        calibration_file=_nonempty_string(
            obj["calibration-file"], f"{path}.calibration-file"
        ),
    )


def _parse_vision(value: Any, *, allow_missing_profile: bool = False) -> VisionConfig:
    path = "vision"
    obj = _fields(
        value,
        path,
        required={
            "processing-scope",
            "cameras",
            "distance",
            "camera-stale-timeout-ms",
            "simulation-mode",
        },
        optional={"opencv-threads"},
    )
    scope = _enum_string(
        obj["processing-scope"],
        f"{path}.processing-scope",
        {item.value for item in ProcessingScope},
    )

    cameras_obj = _fields(
        obj["cameras"],
        f"{path}.cameras",
        required={"overview", "stereo-left", "stereo-right"},
    )
    cameras = CamerasConfig(
        overview=_parse_overview_camera(
            cameras_obj["overview"],
            f"{path}.cameras.overview",
            allow_missing_profile=allow_missing_profile,
        ),
        stereo_left=_parse_camera(
            cameras_obj["stereo-left"],
            f"{path}.cameras.stereo-left",
            allow_missing_profile=allow_missing_profile,
        ),
        stereo_right=_parse_camera(
            cameras_obj["stereo-right"],
            f"{path}.cameras.stereo-right",
            allow_missing_profile=allow_missing_profile,
        ),
    )

    distance_obj = _fields(
        obj["distance"],
        f"{path}.distance",
        required={
            "source",
            "manual-distance-m",
            "distance-stale-timeout-ms",
            "stereo",
        },
    )
    source = _enum_string(
        distance_obj["source"],
        f"{path}.distance.source",
        {item.value for item in DistanceSource},
    )
    stereo_obj = _fields(
        distance_obj["stereo"],
        f"{path}.distance.stereo",
        required={
            "stereo-enabled",
            "right-frame-buffer-size",
            "pair-timeout-ms",
            "calibration-file",
        },
        optional={"method"},
    )
    distance = VisionDistanceConfig(
        source=DistanceSource(source),
        manual_distance_m=_number(
            distance_obj["manual-distance-m"],
            f"{path}.distance.manual-distance-m",
            strictly_positive=True,
        ),
        distance_stale_timeout_ms=_int(
            distance_obj["distance-stale-timeout-ms"],
            f"{path}.distance.distance-stale-timeout-ms",
            minimum=1,
        ),
        stereo=StereoDistanceConfig(
            stereo_enabled=_bool(
                stereo_obj["stereo-enabled"],
                f"{path}.distance.stereo.stereo-enabled",
            ),
            right_frame_buffer_size=_int(
                stereo_obj["right-frame-buffer-size"],
                f"{path}.distance.stereo.right-frame-buffer-size",
                minimum=1,
            ),
            pair_timeout_ms=_int(
                stereo_obj["pair-timeout-ms"],
                f"{path}.distance.stereo.pair-timeout-ms",
                minimum=1,
            ),
            calibration_file=_nonempty_string(
                stereo_obj["calibration-file"],
                f"{path}.distance.stereo.calibration-file",
            ),
            method=StereoDistanceMethod(
                _enum_string(
                    stereo_obj.get("method", StereoDistanceMethod.SGBM.value),
                    f"{path}.distance.stereo.method",
                    {item.value for item in StereoDistanceMethod},
                )
            ),
        ),
    )

    return VisionConfig(
        processing_scope=ProcessingScope(scope),
        cameras=cameras,
        distance=distance,
        camera_stale_timeout_ms=_int(
            obj["camera-stale-timeout-ms"],
            f"{path}.camera-stale-timeout-ms",
            minimum=1,
        ),
        simulation_mode=_bool(obj["simulation-mode"], f"{path}.simulation-mode"),
        opencv_threads=(
            4
            if "opencv-threads" not in obj
            else _int(
                obj["opencv-threads"],
                f"{path}.opencv-threads",
                minimum=1,
            )
        ),
    )


def _parse_aim_point(value: Any, path: str) -> AimPointConfig:
    obj = _fields(value, path, required=set(), optional={"x-px", "y-px"})

    def coordinate(name: str) -> int | None:
        if name not in obj or obj[name] is None:
            return None
        return _int(obj[name], f"{path}.{name}", minimum=0)

    return AimPointConfig(x_px=coordinate("x-px"), y_px=coordinate("y-px"))


def _parse_aiming(value: Any, *, allow_missing_right: bool = False) -> AimingConfig:
    path = "aiming"
    obj = _fields(
        value,
        path,
        required={"target-lost-timeout-ms", "aim-points"},
    )
    required = {"overview", "stereo-left"}
    optional: set[str] = set()
    if allow_missing_right:
        optional.add("stereo-right")
    else:
        required.add("stereo-right")
    aim_points_obj = _fields(
        obj["aim-points"],
        f"{path}.aim-points",
        required=required,
        optional=optional,
    )
    right = (
        AimPointConfig(x_px=None, y_px=None)
        if "stereo-right" not in aim_points_obj
        else _parse_aim_point(
            aim_points_obj["stereo-right"], f"{path}.aim-points.stereo-right"
        )
    )
    return AimingConfig(
        target_lost_timeout_ms=_int(
            obj["target-lost-timeout-ms"],
            f"{path}.target-lost-timeout-ms",
            minimum=0,
        ),
        aim_points=AimPointsConfig(
            overview=_parse_aim_point(
                aim_points_obj["overview"], f"{path}.aim-points.overview"
            ),
            stereo_left=_parse_aim_point(
                aim_points_obj["stereo-left"], f"{path}.aim-points.stereo-left"
            ),
            stereo_right=right,
        ),
    )


def _parse_tracking_control(value: Any) -> TrackingControlConfig:
    path = "tracking-control"
    obj = _fields(
        value,
        path,
        required={
            "velocity-estimator",
            "feed-forward",
            "prediction",
            "platform-motion",
        },
    )

    estimator_path = f"{path}.velocity-estimator"
    estimator_obj = _fields(
        obj["velocity-estimator"],
        estimator_path,
        required={
            "window-ms",
            "min-span-ms",
            "min-samples",
            "max-samples",
            "max-fit-rms-deg",
            "max-target-rate-x-deg-s",
            "max-target-rate-y-deg-s",
        },
    )
    window_ms = _int(
        estimator_obj["window-ms"], f"{estimator_path}.window-ms", minimum=1
    )
    min_span_ms = _int(
        estimator_obj["min-span-ms"],
        f"{estimator_path}.min-span-ms",
        minimum=1,
    )
    if min_span_ms > window_ms:
        _validation(f"{estimator_path}.min-span-ms", "must be <= window-ms")
    min_samples = _int(
        estimator_obj["min-samples"],
        f"{estimator_path}.min-samples",
        minimum=2,
    )
    max_samples = _int(
        estimator_obj["max-samples"],
        f"{estimator_path}.max-samples",
        minimum=2,
    )
    if max_samples < min_samples:
        _validation(f"{estimator_path}.max-samples", "must be >= min-samples")
    velocity_estimator = VelocityEstimatorConfig(
        window_ms=window_ms,
        min_span_ms=min_span_ms,
        min_samples=min_samples,
        max_samples=max_samples,
        max_fit_rms_deg=_number(
            estimator_obj["max-fit-rms-deg"],
            f"{estimator_path}.max-fit-rms-deg",
            strictly_positive=True,
        ),
        max_target_rate_x_deg_s=_number(
            estimator_obj["max-target-rate-x-deg-s"],
            f"{estimator_path}.max-target-rate-x-deg-s",
            strictly_positive=True,
        ),
        max_target_rate_y_deg_s=_number(
            estimator_obj["max-target-rate-y-deg-s"],
            f"{estimator_path}.max-target-rate-y-deg-s",
            strictly_positive=True,
        ),
    )

    feed_forward_path = f"{path}.feed-forward"
    feed_forward_obj = _fields(
        obj["feed-forward"],
        feed_forward_path,
        required={"enabled", "gain-x", "gain-y"},
    )
    feed_forward = FeedForwardConfig(
        enabled=_bool(feed_forward_obj["enabled"], f"{feed_forward_path}.enabled"),
        gain_x=_number(
            feed_forward_obj["gain-x"],
            f"{feed_forward_path}.gain-x",
            minimum=0,
        ),
        gain_y=_number(
            feed_forward_obj["gain-y"],
            f"{feed_forward_path}.gain-y",
            minimum=0,
        ),
    )

    prediction_path = f"{path}.prediction"
    prediction_obj = _fields(
        obj["prediction"],
        prediction_path,
        required={
            "enabled",
            "horizon-ms",
            "max-angle-x-deg",
            "max-angle-y-deg",
        },
    )
    prediction = PredictionConfig(
        enabled=_bool(prediction_obj["enabled"], f"{prediction_path}.enabled"),
        horizon_ms=_int(
            prediction_obj["horizon-ms"],
            f"{prediction_path}.horizon-ms",
            minimum=0,
        ),
        max_angle_x_deg=_number(
            prediction_obj["max-angle-x-deg"],
            f"{prediction_path}.max-angle-x-deg",
            strictly_positive=True,
        ),
        max_angle_y_deg=_number(
            prediction_obj["max-angle-y-deg"],
            f"{prediction_path}.max-angle-y-deg",
            strictly_positive=True,
        ),
    )

    platform_path = f"{path}.platform-motion"
    platform_obj = _fields(
        obj["platform-motion"],
        platform_path,
        required={"source"},
        optional={"video-latency-ms"},
    )
    source = _enum_string(
        platform_obj["source"],
        f"{platform_path}.source",
        {PlatformMotionSource.COMMAND_MODEL.value},
    )

    return TrackingControlConfig(
        velocity_estimator=velocity_estimator,
        feed_forward=feed_forward,
        prediction=prediction,
        platform_motion=PlatformMotionConfig(
            source=PlatformMotionSource(source),
            video_latency_ms=(
                0
                if "video-latency-ms" not in platform_obj
                else _int(
                    platform_obj["video-latency-ms"],
                    f"{platform_path}.video-latency-ms",
                    minimum=0,
                )
            ),
        ),
    )


def _parse_tracking_visualization(value: Any) -> TrackingVisualizationConfig:
    path = "tracking-visualization"
    obj = _fields(
        value,
        path,
        required={
            "show-search-region",
            "show-best-candidate",
            "show-control-prediction",
        },
    )
    return TrackingVisualizationConfig(
        show_search_region=_bool(
            obj["show-search-region"], f"{path}.show-search-region"
        ),
        show_best_candidate=_bool(
            obj["show-best-candidate"], f"{path}.show-best-candidate"
        ),
        show_control_prediction=_bool(
            obj["show-control-prediction"], f"{path}.show-control-prediction"
        ),
    )


def _nullable_nonempty_string(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _nonempty_string(value, path)


def _parse_imu(value: Any) -> ImuConfig:
    path = "imu"
    obj = _fields(
        value,
        path,
        required={
            "enabled",
            "bind-address",
            "port",
            "expected-source",
            "calibration-file",
        },
    )
    port = _int(obj["port"], f"{path}.port", minimum=1)
    if port > 65535:
        _validation(f"{path}.port", "must be <= 65535")
    return ImuConfig(
        enabled=_bool(obj["enabled"], f"{path}.enabled"),
        bind_address=_nonempty_string(obj["bind-address"], f"{path}.bind-address"),
        port=port,
        expected_source=_nullable_nonempty_string(
            obj["expected-source"], f"{path}.expected-source"
        ),
        calibration_file=_nonempty_string(
            obj["calibration-file"], f"{path}.calibration-file"
        ),
    )


def _parse_axis(value: Any, path: str) -> AxisMechanicsConfig:
    obj = _fields(
        value,
        path,
        required={
            "invert",
            "full-steps-per-revolution",
            "microstep-divider",
            "max-relative-move-deg",
        },
    )
    return AxisMechanicsConfig(
        invert=_bool(obj["invert"], f"{path}.invert"),
        full_steps_per_revolution=_int(
            obj["full-steps-per-revolution"],
            f"{path}.full-steps-per-revolution",
            minimum=1,
        ),
        microstep_divider=_int(
            obj["microstep-divider"], f"{path}.microstep-divider", minimum=1
        ),
        max_relative_move_deg=_number(
            obj["max-relative-move-deg"],
            f"{path}.max-relative-move-deg",
            strictly_positive=True,
        ),
    )


def _parse_turret(value: Any) -> TurretConfig:
    path = "turret"
    obj = _fields(
        value,
        path,
        required={"serial", "axes", "controller", "stm32", "emulate-stm32"},
    )
    serial_obj = _fields(
        obj["serial"],
        f"{path}.serial",
        required={
            "port",
            "baudrate",
            "response-timeout-ms",
            "max-retries",
            "inter-request-delay-ms",
        },
    )
    baudrate = _int(serial_obj["baudrate"], f"{path}.serial.baudrate")
    if baudrate not in SUPPORTED_BAUDRATES:
        _validation(
            f"{path}.serial.baudrate",
            f"expected one of {', '.join(str(x) for x in sorted(SUPPORTED_BAUDRATES))}",
        )
    serial = SerialConfig(
        port=_nonempty_string(serial_obj["port"], f"{path}.serial.port"),
        baudrate=baudrate,
        response_timeout_ms=_int(
            serial_obj["response-timeout-ms"],
            f"{path}.serial.response-timeout-ms",
            minimum=1,
        ),
        max_retries=_int(
            serial_obj["max-retries"], f"{path}.serial.max-retries", minimum=0
        ),
        inter_request_delay_ms=_int(
            serial_obj["inter-request-delay-ms"],
            f"{path}.serial.inter-request-delay-ms",
            minimum=1,
        ),
    )

    axes_obj = _fields(obj["axes"], f"{path}.axes", required={"x", "y"})
    axes = AxesConfig(
        x=_parse_axis(axes_obj["x"], f"{path}.axes.x"),
        y=_parse_axis(axes_obj["y"], f"{path}.axes.y"),
    )

    controller_obj = _fields(
        obj["controller"],
        f"{path}.controller",
        required={
            "pid-kp-x",
            "pid-ki-x",
            "pid-kd-x",
            "pid-kp-y",
            "pid-ki-y",
            "pid-kd-y",
        },
        optional={
            "pid-integral-limit-x-deg-s",
            "pid-integral-limit-y-deg-s",
        },
    )
    controller = PidControllerConfig(
        pid_kp_x=_number(
            controller_obj["pid-kp-x"], f"{path}.controller.pid-kp-x", minimum=0
        ),
        pid_ki_x=_number(
            controller_obj["pid-ki-x"], f"{path}.controller.pid-ki-x", minimum=0
        ),
        pid_kd_x=_number(
            controller_obj["pid-kd-x"], f"{path}.controller.pid-kd-x", minimum=0
        ),
        pid_kp_y=_number(
            controller_obj["pid-kp-y"], f"{path}.controller.pid-kp-y", minimum=0
        ),
        pid_ki_y=_number(
            controller_obj["pid-ki-y"], f"{path}.controller.pid-ki-y", minimum=0
        ),
        pid_kd_y=_number(
            controller_obj["pid-kd-y"], f"{path}.controller.pid-kd-y", minimum=0
        ),
        pid_integral_limit_x_deg_s=(
            None
            if "pid-integral-limit-x-deg-s" not in controller_obj
            else _number(
                controller_obj["pid-integral-limit-x-deg-s"],
                f"{path}.controller.pid-integral-limit-x-deg-s",
                minimum=0,
            )
        ),
        pid_integral_limit_y_deg_s=(
            None
            if "pid-integral-limit-y-deg-s" not in controller_obj
            else _number(
                controller_obj["pid-integral-limit-y-deg-s"],
                f"{path}.controller.pid-integral-limit-y-deg-s",
                minimum=0,
            )
        ),
    )

    stm32_obj = _fields(
        obj["stm32"],
        f"{path}.stm32",
        required={
            "max-speed-x-deg-s",
            "max-speed-y-deg-s",
            "acceleration-x-deg-s2",
            "acceleration-y-deg-s2",
            "velocity-watchdog-timeout-ms",
        },
    )
    stm32 = Stm32Config(
        max_speed_x_deg_s=_number(
            stm32_obj["max-speed-x-deg-s"],
            f"{path}.stm32.max-speed-x-deg-s",
            strictly_positive=True,
        ),
        max_speed_y_deg_s=_number(
            stm32_obj["max-speed-y-deg-s"],
            f"{path}.stm32.max-speed-y-deg-s",
            strictly_positive=True,
        ),
        acceleration_x_deg_s2=_number(
            stm32_obj["acceleration-x-deg-s2"],
            f"{path}.stm32.acceleration-x-deg-s2",
            strictly_positive=True,
        ),
        acceleration_y_deg_s2=_number(
            stm32_obj["acceleration-y-deg-s2"],
            f"{path}.stm32.acceleration-y-deg-s2",
            strictly_positive=True,
        ),
        velocity_watchdog_timeout_ms=_int(
            stm32_obj["velocity-watchdog-timeout-ms"],
            f"{path}.stm32.velocity-watchdog-timeout-ms",
            minimum=1,
        ),
    )

    return TurretConfig(
        serial=serial,
        axes=axes,
        controller=controller,
        stm32=stm32,
        emulate_stm32=_bool(obj["emulate-stm32"], f"{path}.emulate-stm32"),
    )



def _parse_recording(value: Any) -> RecordingConfig:
    path = "recording"
    obj = _fields(value, path, required={"directory"})
    return RecordingConfig(
        directory=_nonempty_string(obj["directory"], f"{path}.directory")
    )

_MOUSE_BUTTONS = {"left", "right", "middle", "back", "forward"}


def _parse_input_binding(value: Any, path: str) -> InputBindingConfig | None:
    if value is None:
        return None
    obj = _object(value, path)
    if "type" not in obj:
        _validation(f"{path}.type", "missing required field")
    binding_type = _enum_string(
        obj["type"],
        f"{path}.type",
        {
            "keyboard-key",
            "mouse-button",
            "joystick-button",
            "joystick-axis",
            "joystick-hat",
        },
    )
    if binding_type == "keyboard-key":
        typed = _fields(obj, path, required={"type", "key"})
        return KeyboardKeyBindingConfig(
            key=_nonempty_string(typed["key"], f"{path}.key")
        )
    if binding_type == "mouse-button":
        typed = _fields(obj, path, required={"type", "button"})
        button = _enum_string(
            typed["button"], f"{path}.button", _MOUSE_BUTTONS
        )
        return MouseButtonBindingConfig(button=button)

    common = {"type", "device-guid", "device-name"}
    if binding_type == "joystick-button":
        typed = _fields(obj, path, required=common | {"button"})
        return JoystickButtonBindingConfig(
            device_guid=_nonempty_string(
                typed["device-guid"], f"{path}.device-guid"
            ),
            device_name=_nonempty_string(
                typed["device-name"], f"{path}.device-name"
            ),
            button=_int(typed["button"], f"{path}.button", minimum=0),
        )
    if binding_type == "joystick-axis":
        typed = _fields(obj, path, required=common | {"axis", "direction"})
        direction = AxisDirection(
            _enum_string(
                typed["direction"],
                f"{path}.direction",
                {item.value for item in AxisDirection},
            )
        )
        return JoystickAxisBindingConfig(
            device_guid=_nonempty_string(
                typed["device-guid"], f"{path}.device-guid"
            ),
            device_name=_nonempty_string(
                typed["device-name"], f"{path}.device-name"
            ),
            axis=_int(typed["axis"], f"{path}.axis", minimum=0),
            direction=direction,
        )

    typed = _fields(obj, path, required=common | {"hat", "direction"})
    direction = HatDirection(
        _enum_string(
            typed["direction"],
            f"{path}.direction",
            {item.value for item in HatDirection},
        )
    )
    return JoystickHatBindingConfig(
        device_guid=_nonempty_string(typed["device-guid"], f"{path}.device-guid"),
        device_name=_nonempty_string(typed["device-name"], f"{path}.device-name"),
        hat=_int(typed["hat"], f"{path}.hat", minimum=0),
        direction=direction,
    )


def _parse_action_bindings(value: Any, path: str) -> InputActionBindingsConfig:
    obj = _fields(value, path, required={"binding-1", "binding-2"})
    return InputActionBindingsConfig(
        binding_1=_parse_input_binding(obj["binding-1"], f"{path}.binding-1"),
        binding_2=_parse_input_binding(obj["binding-2"], f"{path}.binding-2"),
    )


def _parse_input_config(
    value: Any,
    *,
    allow_missing_aim_point_bindings: bool = False,
    allow_missing_extended_bindings: bool = False,
) -> OperatorInputConfig:
    path = "ui.input"
    obj = _fields(
        value,
        path,
        required={
            "enabled",
            "deadzone",
            "full-max-speed-x-deg-s",
            "full-max-speed-y-deg-s",
            "trim-max-speed-x-deg-s",
            "trim-max-speed-y-deg-s",
            "bindings",
        },
    )
    deadzone = _number(obj["deadzone"], f"{path}.deadzone", minimum=0)
    if deadzone >= 1:
        _validation(f"{path}.deadzone", "must be < 1")
    bindings_path = f"{path}.bindings"
    base_binding_names = {
        "left",
        "right",
        "up",
        "down",
        "toggle-control-mode",
        "crosshair-action",
    }
    aim_point_binding_names = {
        "aim-point-toggle",
        "aim-point-left",
        "aim-point-right",
        "aim-point-up",
        "aim-point-down",
    }
    extended_binding_names = {
        "toggle-recording",
        "toggle-motor",
        "toggle-turret-mode",
        "emergency-stop",
        "prediction-horizon-decrease",
        "prediction-horizon-increase",
        "cycle-camera",
    }
    required_binding_names = base_binding_names
    optional_binding_names: set[str] = set()
    if allow_missing_aim_point_bindings:
        optional_binding_names.update(aim_point_binding_names)
    else:
        required_binding_names |= aim_point_binding_names
    if allow_missing_extended_bindings:
        optional_binding_names.update(extended_binding_names)
    else:
        required_binding_names |= extended_binding_names
    bindings_obj = _fields(
        obj["bindings"],
        bindings_path,
        required=required_binding_names,
        optional=optional_binding_names,
    )
    default_bindings = InputBindingsConfig()

    def action_bindings(
        name: str, default: InputActionBindingsConfig
    ) -> InputActionBindingsConfig:
        if name not in bindings_obj:
            return default
        return _parse_action_bindings(bindings_obj[name], f"{bindings_path}.{name}")

    return OperatorInputConfig(
        enabled=_bool(obj["enabled"], f"{path}.enabled"),
        deadzone=deadzone,
        full_max_speed_x_deg_s=_number(
            obj["full-max-speed-x-deg-s"],
            f"{path}.full-max-speed-x-deg-s",
            strictly_positive=True,
        ),
        full_max_speed_y_deg_s=_number(
            obj["full-max-speed-y-deg-s"],
            f"{path}.full-max-speed-y-deg-s",
            strictly_positive=True,
        ),
        trim_max_speed_x_deg_s=_number(
            obj["trim-max-speed-x-deg-s"],
            f"{path}.trim-max-speed-x-deg-s",
            strictly_positive=True,
        ),
        trim_max_speed_y_deg_s=_number(
            obj["trim-max-speed-y-deg-s"],
            f"{path}.trim-max-speed-y-deg-s",
            strictly_positive=True,
        ),
        bindings=InputBindingsConfig(
            left=_parse_action_bindings(
                bindings_obj["left"], f"{bindings_path}.left"
            ),
            right=_parse_action_bindings(
                bindings_obj["right"], f"{bindings_path}.right"
            ),
            up=_parse_action_bindings(
                bindings_obj["up"], f"{bindings_path}.up"
            ),
            down=_parse_action_bindings(
                bindings_obj["down"], f"{bindings_path}.down"
            ),
            toggle_control_mode=_parse_action_bindings(
                bindings_obj["toggle-control-mode"],
                f"{bindings_path}.toggle-control-mode",
            ),
            crosshair_action=_parse_action_bindings(
                bindings_obj["crosshair-action"],
                f"{bindings_path}.crosshair-action",
            ),
            aim_point_toggle=action_bindings(
                "aim-point-toggle", default_bindings.aim_point_toggle
            ),
            aim_point_left=action_bindings(
                "aim-point-left", default_bindings.aim_point_left
            ),
            aim_point_right=action_bindings(
                "aim-point-right", default_bindings.aim_point_right
            ),
            aim_point_up=action_bindings(
                "aim-point-up", default_bindings.aim_point_up
            ),
            aim_point_down=action_bindings(
                "aim-point-down", default_bindings.aim_point_down
            ),
            toggle_recording=action_bindings(
                "toggle-recording", default_bindings.toggle_recording
            ),
            toggle_motor=action_bindings(
                "toggle-motor", default_bindings.toggle_motor
            ),
            toggle_turret_mode=action_bindings(
                "toggle-turret-mode", default_bindings.toggle_turret_mode
            ),
            emergency_stop=action_bindings(
                "emergency-stop", default_bindings.emergency_stop
            ),
            prediction_horizon_decrease=action_bindings(
                "prediction-horizon-decrease",
                default_bindings.prediction_horizon_decrease,
            ),
            prediction_horizon_increase=action_bindings(
                "prediction-horizon-increase",
                default_bindings.prediction_horizon_increase,
            ),
            cycle_camera=action_bindings(
                "cycle-camera", default_bindings.cycle_camera
            ),
        ),
    )


def _parse_ui(
    value: Any,
    *,
    allow_missing_show_right: bool = False,
    allow_missing_vt11: bool = False,
    allow_missing_input: bool = False,
    allow_missing_aim_point_step: bool = False,
    allow_missing_aim_point_bindings: bool = False,
    allow_missing_extended_bindings: bool = False,
) -> UiConfig:
    path = "ui"
    required = {"default-camera", "show-fps", "show-stereo-right-diagnostics"}
    optional: set[str] = set()
    if allow_missing_show_right:
        optional.add("show-stereo-right-camera")
    else:
        required.add("show-stereo-right-camera")
    if allow_missing_vt11:
        optional.add("vt11")
    else:
        required.add("vt11")
    if allow_missing_input:
        optional.add("input")
    else:
        required.add("input")
    if allow_missing_aim_point_step:
        optional.add("aim-point-step-px")
    else:
        required.add("aim-point-step-px")
    obj = _fields(value, path, required=required, optional=optional)
    default_camera = _enum_string(
        obj["default-camera"],
        f"{path}.default-camera",
        {"overview", "stereo-left", "stereo-right"},
    )
    camera_role = {
        "overview": CameraRole.OVERVIEW,
        "stereo-left": CameraRole.STEREO_LEFT,
        "stereo-right": CameraRole.STEREO_RIGHT,
    }[default_camera]

    vt11 = Vt11UiConfig()
    if "vt11" in obj:
        vt11_path = f"{path}.vt11"
        vt11_obj = _fields(
            obj["vt11"],
            vt11_path,
            required={
                "low-light-blur-mode",
                "auto-select-candidate-on-first-click",
                "candidate-click-tolerance-px",
            },
            optional={"experimental-rev6"},
        )
        tolerance_px = _int(
            vt11_obj["candidate-click-tolerance-px"],
            f"{vt11_path}.candidate-click-tolerance-px",
            minimum=0,
        )
        if tolerance_px > 50:
            _validation(
                f"{vt11_path}.candidate-click-tolerance-px",
                "must be <= 50",
            )
        vt11 = Vt11UiConfig(
            experimental_rev6=(
                _bool(
                    vt11_obj["experimental-rev6"],
                    f"{vt11_path}.experimental-rev6",
                )
                if "experimental-rev6" in vt11_obj
                else True
            ),
            low_light_blur_mode=_bool(
                vt11_obj["low-light-blur-mode"],
                f"{vt11_path}.low-light-blur-mode",
            ),
            auto_select_candidate_on_first_click=_bool(
                vt11_obj["auto-select-candidate-on-first-click"],
                f"{vt11_path}.auto-select-candidate-on-first-click",
            ),
            candidate_click_tolerance_px=tolerance_px,
        )

    return UiConfig(
        default_camera=camera_role,
        show_fps=_bool(obj["show-fps"], f"{path}.show-fps"),
        show_stereo_right_diagnostics=_bool(
            obj["show-stereo-right-diagnostics"],
            f"{path}.show-stereo-right-diagnostics",
        ),
        show_stereo_right_camera=(
            True
            if "show-stereo-right-camera" not in obj
            else _bool(
                obj["show-stereo-right-camera"],
                f"{path}.show-stereo-right-camera",
            )
        ),
        aim_point_step_px=(
            5
            if "aim-point-step-px" not in obj
            else _int(
                obj["aim-point-step-px"],
                f"{path}.aim-point-step-px",
                minimum=1,
            )
        ),
        vt11=vt11,
        input=(
            OperatorInputConfig()
            if "input" not in obj
            else _parse_input_config(
                obj["input"],
                allow_missing_aim_point_bindings=allow_missing_aim_point_bindings,
            allow_missing_extended_bindings=allow_missing_extended_bindings,
            )
        ),
    )


def parse_config(data: Any) -> AppConfig:
    """Validate JSON and return the current schema-v11 snapshot.

    Schemas v4-v10 are migrated in memory. Schema v9 adds persisted operator
    input preferences under ``ui.input``. Schema v10 adds the aim-point nudge
    step and aim-point input bindings. Schema v11 adds operator bindings for
    bottom-bar actions, prediction horizon changes and camera cycling.
    """
    raw = _object(data, "")
    if "schema-version" not in raw:
        _validation("schema-version", "missing required field")
    schema_version = _int(raw["schema-version"], "schema-version")

    if schema_version == EARLIEST_MIGRATABLE_SCHEMA_VERSION:
        obj = _fields(
            raw,
            "",
            required={
                "schema-version",
                "vision",
                "aiming",
                "tracking-control",
                "imu",
                "turret",
                "ui",
            },
        )
        tracking_visualization = TrackingVisualizationConfig(
            show_search_region=False,
            show_best_candidate=False,
            show_control_prediction=False,
        )
        recording = RecordingConfig(directory="recordings")
    elif schema_version == SCHEMA_V5:
        obj = _fields(
            raw,
            "",
            required={
                "schema-version",
                "vision",
                "aiming",
                "tracking-control",
                "tracking-visualization",
                "imu",
                "turret",
                "ui",
            },
        )
        tracking_visualization = _parse_tracking_visualization(
            obj["tracking-visualization"]
        )
        recording = RecordingConfig(directory="recordings")
    elif schema_version in {
        SCHEMA_V6,
        SCHEMA_V7,
        SCHEMA_V8,
        SCHEMA_V9,
        SCHEMA_V10,
        SUPPORTED_SCHEMA_VERSION,
    }:
        obj = _fields(
            raw,
            "",
            required={
                "schema-version",
                "vision",
                "aiming",
                "tracking-control",
                "tracking-visualization",
                "recording",
                "imu",
                "turret",
                "ui",
            },
        )
        tracking_visualization = _parse_tracking_visualization(
            obj["tracking-visualization"]
        )
        recording = _parse_recording(obj["recording"])
    else:
        raise UnsupportedConfigSchemaError(schema_version)

    legacy_v7_fields = schema_version < SCHEMA_V7
    legacy_v8_ui = schema_version < SCHEMA_V8
    legacy_v9_input = schema_version < SCHEMA_V9
    legacy_v10_aim_point = schema_version < SCHEMA_V10
    legacy_v11_extended_input = schema_version < SUPPORTED_SCHEMA_VERSION
    return AppConfig(
        schema_version=SUPPORTED_SCHEMA_VERSION,
        vision=_parse_vision(
            obj["vision"], allow_missing_profile=legacy_v7_fields
        ),
        aiming=_parse_aiming(
            obj["aiming"], allow_missing_right=legacy_v7_fields
        ),
        tracking_control=_parse_tracking_control(obj["tracking-control"]),
        tracking_visualization=tracking_visualization,
        recording=recording,
        imu=_parse_imu(obj["imu"]),
        turret=_parse_turret(obj["turret"]),
        ui=_parse_ui(
            obj["ui"],
            allow_missing_show_right=legacy_v7_fields,
            allow_missing_vt11=legacy_v8_ui,
            allow_missing_input=legacy_v9_input,
            allow_missing_aim_point_step=legacy_v10_aim_point,
            allow_missing_aim_point_bindings=legacy_v10_aim_point,
            allow_missing_extended_bindings=legacy_v11_extended_input,
        ),
    )


def load_config(path: str | Path) -> AppConfig:
    """Load and strictly validate config.json without modifying it."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigFileNotFoundError(f"config file not found: {config_path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigJsonError(f"cannot read config JSON: {exc}") from exc

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigJsonError(
            f"malformed JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    return parse_config(data)


def _camera_source_to_mapping(
    source: RtpJpegSourceConfig | RtspSourceConfig,
) -> dict[str, Any]:
    if isinstance(source, RtpJpegSourceConfig):
        result: dict[str, Any] = {
            "type": "rtp-jpeg",
            "bind-address": source.bind_address,
            "port": source.port,
            "buffer-size": source.buffer_size,
        }
        if source.timestamp_mode is not RtpJpegTimestampMode.RECEIVE_TIME:
            result["timestamp-mode"] = source.timestamp_mode.value
        if source.frames_already_corrected:
            result["frames-already-corrected"] = True
        return result
    if isinstance(source, RtspSourceConfig):
        return {
            "type": "rtsp",
            "uri": source.uri,
            "protocol": source.protocol.value,
            "decoder-mode": source.decoder_mode.value,
            "latency-ms": source.latency_ms,
            "drop-on-latency": source.drop_on_latency,
            "buffer-size": source.buffer_size,
        }
    raise TypeError(f"unsupported camera source config: {type(source).__name__}")


def _camera_to_mapping(config: CameraConfig) -> dict[str, Any]:
    return {
        "enabled": config.enabled,
        "source": _camera_source_to_mapping(config.source),
        "processing-enabled": config.processing_enabled,
        "vision-processor-class": config.vision_processor_class,
        "vision-processor-profile": config.vision_processor_profile,
    }


def _overview_camera_to_mapping(config: OverviewCameraConfig) -> dict[str, Any]:
    result = _camera_to_mapping(config)
    result["calibration-file"] = config.calibration_file
    return result


def _aim_point_to_mapping(config: AimPointConfig) -> dict[str, Any]:
    return {"x-px": config.x_px, "y-px": config.y_px}


def _platform_motion_to_mapping(config: PlatformMotionConfig) -> dict[str, Any]:
    result: dict[str, Any] = {"source": config.source.value}
    if config.video_latency_ms != 0:
        result["video-latency-ms"] = config.video_latency_ms
    return result


def _pid_controller_to_mapping(config: PidControllerConfig) -> dict[str, Any]:
    result: dict[str, Any] = {
        "pid-kp-x": config.pid_kp_x,
        "pid-ki-x": config.pid_ki_x,
        "pid-kd-x": config.pid_kd_x,
        "pid-kp-y": config.pid_kp_y,
        "pid-ki-y": config.pid_ki_y,
        "pid-kd-y": config.pid_kd_y,
    }
    if config.pid_integral_limit_x_deg_s is not None:
        result["pid-integral-limit-x-deg-s"] = config.pid_integral_limit_x_deg_s
    if config.pid_integral_limit_y_deg_s is not None:
        result["pid-integral-limit-y-deg-s"] = config.pid_integral_limit_y_deg_s
    return result


def _input_binding_to_mapping(
    binding: InputBindingConfig | None,
) -> dict[str, Any] | None:
    if binding is None:
        return None
    if isinstance(binding, KeyboardKeyBindingConfig):
        return {"type": binding.kind.value, "key": binding.key}
    if isinstance(binding, MouseButtonBindingConfig):
        return {"type": binding.kind.value, "button": binding.button}
    common = {
        "type": binding.kind.value,
        "device-guid": binding.device_guid,
        "device-name": binding.device_name,
    }
    if isinstance(binding, JoystickButtonBindingConfig):
        return {**common, "button": binding.button}
    if isinstance(binding, JoystickAxisBindingConfig):
        return {
            **common,
            "axis": binding.axis,
            "direction": binding.direction.value,
        }
    if isinstance(binding, JoystickHatBindingConfig):
        return {
            **common,
            "hat": binding.hat,
            "direction": binding.direction.value,
        }
    raise TypeError(f"unsupported input binding type: {type(binding).__name__}")


def _action_bindings_to_mapping(config: InputActionBindingsConfig) -> dict[str, Any]:
    return {
        "binding-1": _input_binding_to_mapping(config.binding_1),
        "binding-2": _input_binding_to_mapping(config.binding_2),
    }


def _input_config_to_mapping(config: OperatorInputConfig) -> dict[str, Any]:
    return {
        "enabled": config.enabled,
        "deadzone": config.deadzone,
        "full-max-speed-x-deg-s": config.full_max_speed_x_deg_s,
        "full-max-speed-y-deg-s": config.full_max_speed_y_deg_s,
        "trim-max-speed-x-deg-s": config.trim_max_speed_x_deg_s,
        "trim-max-speed-y-deg-s": config.trim_max_speed_y_deg_s,
        "bindings": {
            "left": _action_bindings_to_mapping(config.bindings.left),
            "right": _action_bindings_to_mapping(config.bindings.right),
            "up": _action_bindings_to_mapping(config.bindings.up),
            "down": _action_bindings_to_mapping(config.bindings.down),
            "toggle-control-mode": _action_bindings_to_mapping(
                config.bindings.toggle_control_mode
            ),
            "crosshair-action": _action_bindings_to_mapping(
                config.bindings.crosshair_action
            ),
            "aim-point-toggle": _action_bindings_to_mapping(
                config.bindings.aim_point_toggle
            ),
            "aim-point-left": _action_bindings_to_mapping(
                config.bindings.aim_point_left
            ),
            "aim-point-right": _action_bindings_to_mapping(
                config.bindings.aim_point_right
            ),
            "aim-point-up": _action_bindings_to_mapping(
                config.bindings.aim_point_up
            ),
            "aim-point-down": _action_bindings_to_mapping(
                config.bindings.aim_point_down
            ),
            "toggle-recording": _action_bindings_to_mapping(
                config.bindings.toggle_recording
            ),
            "toggle-motor": _action_bindings_to_mapping(
                config.bindings.toggle_motor
            ),
            "toggle-turret-mode": _action_bindings_to_mapping(
                config.bindings.toggle_turret_mode
            ),
            "emergency-stop": _action_bindings_to_mapping(
                config.bindings.emergency_stop
            ),
            "prediction-horizon-decrease": _action_bindings_to_mapping(
                config.bindings.prediction_horizon_decrease
            ),
            "prediction-horizon-increase": _action_bindings_to_mapping(
                config.bindings.prediction_horizon_increase
            ),
            "cycle-camera": _action_bindings_to_mapping(
                config.bindings.cycle_camera
            ),
        },
    }


def config_to_mapping(config: AppConfig) -> dict[str, Any]:
    """Convert a typed schema-v11 snapshot to its persisted JSON structure."""
    return {
        "schema-version": SUPPORTED_SCHEMA_VERSION,
        "vision": {
            "processing-scope": config.vision.processing_scope.value,
            "cameras": {
                "overview": _overview_camera_to_mapping(config.vision.cameras.overview),
                "stereo-left": _camera_to_mapping(config.vision.cameras.stereo_left),
                "stereo-right": _camera_to_mapping(config.vision.cameras.stereo_right),
            },
            "distance": {
                "source": config.vision.distance.source.value,
                "manual-distance-m": config.vision.distance.manual_distance_m,
                "distance-stale-timeout-ms": (
                    config.vision.distance.distance_stale_timeout_ms
                ),
                "stereo": {
                    "stereo-enabled": config.vision.distance.stereo.stereo_enabled,
                    "right-frame-buffer-size": (
                        config.vision.distance.stereo.right_frame_buffer_size
                    ),
                    "pair-timeout-ms": config.vision.distance.stereo.pair_timeout_ms,
                    "calibration-file": (
                        config.vision.distance.stereo.calibration_file
                    ),
                    "method": config.vision.distance.stereo.method.value,
                },
            },
            "camera-stale-timeout-ms": config.vision.camera_stale_timeout_ms,
            "simulation-mode": config.vision.simulation_mode,
            "opencv-threads": config.vision.opencv_threads,
        },
        "aiming": {
            "target-lost-timeout-ms": config.aiming.target_lost_timeout_ms,
            "aim-points": {
                "overview": _aim_point_to_mapping(config.aiming.aim_points.overview),
                "stereo-left": _aim_point_to_mapping(
                    config.aiming.aim_points.stereo_left
                ),
                "stereo-right": _aim_point_to_mapping(
                    config.aiming.aim_points.stereo_right
                ),
            },
        },
        "tracking-control": {
            "velocity-estimator": {
                "window-ms": config.tracking_control.velocity_estimator.window_ms,
                "min-span-ms": (config.tracking_control.velocity_estimator.min_span_ms),
                "min-samples": (config.tracking_control.velocity_estimator.min_samples),
                "max-samples": (config.tracking_control.velocity_estimator.max_samples),
                "max-fit-rms-deg": (
                    config.tracking_control.velocity_estimator.max_fit_rms_deg
                ),
                "max-target-rate-x-deg-s": (
                    config.tracking_control.velocity_estimator.max_target_rate_x_deg_s
                ),
                "max-target-rate-y-deg-s": (
                    config.tracking_control.velocity_estimator.max_target_rate_y_deg_s
                ),
            },
            "feed-forward": {
                "enabled": config.tracking_control.feed_forward.enabled,
                "gain-x": config.tracking_control.feed_forward.gain_x,
                "gain-y": config.tracking_control.feed_forward.gain_y,
            },
            "prediction": {
                "enabled": config.tracking_control.prediction.enabled,
                "horizon-ms": config.tracking_control.prediction.horizon_ms,
                "max-angle-x-deg": (config.tracking_control.prediction.max_angle_x_deg),
                "max-angle-y-deg": (config.tracking_control.prediction.max_angle_y_deg),
            },
            "platform-motion": _platform_motion_to_mapping(
                config.tracking_control.platform_motion
            ),
        },
        "tracking-visualization": {
            "show-search-region": config.tracking_visualization.show_search_region,
            "show-best-candidate": config.tracking_visualization.show_best_candidate,
            "show-control-prediction": (
                config.tracking_visualization.show_control_prediction
            ),
        },
        "recording": {
            "directory": config.recording.directory,
        },
        "imu": {
            "enabled": config.imu.enabled,
            "bind-address": config.imu.bind_address,
            "port": config.imu.port,
            "expected-source": config.imu.expected_source,
            "calibration-file": config.imu.calibration_file,
        },
        "turret": {
            "serial": {
                "port": config.turret.serial.port,
                "baudrate": config.turret.serial.baudrate,
                "response-timeout-ms": config.turret.serial.response_timeout_ms,
                "max-retries": config.turret.serial.max_retries,
                "inter-request-delay-ms": config.turret.serial.inter_request_delay_ms,
            },
            "axes": {
                "x": {
                    "invert": config.turret.axes.x.invert,
                    "full-steps-per-revolution": (
                        config.turret.axes.x.full_steps_per_revolution
                    ),
                    "microstep-divider": config.turret.axes.x.microstep_divider,
                    "max-relative-move-deg": config.turret.axes.x.max_relative_move_deg,
                },
                "y": {
                    "invert": config.turret.axes.y.invert,
                    "full-steps-per-revolution": (
                        config.turret.axes.y.full_steps_per_revolution
                    ),
                    "microstep-divider": config.turret.axes.y.microstep_divider,
                    "max-relative-move-deg": config.turret.axes.y.max_relative_move_deg,
                },
            },
            "controller": _pid_controller_to_mapping(config.turret.controller),
            "stm32": {
                "max-speed-x-deg-s": config.turret.stm32.max_speed_x_deg_s,
                "max-speed-y-deg-s": config.turret.stm32.max_speed_y_deg_s,
                "acceleration-x-deg-s2": config.turret.stm32.acceleration_x_deg_s2,
                "acceleration-y-deg-s2": config.turret.stm32.acceleration_y_deg_s2,
                "velocity-watchdog-timeout-ms": (
                    config.turret.stm32.velocity_watchdog_timeout_ms
                ),
            },
            "emulate-stm32": config.turret.emulate_stm32,
        },
        "ui": {
            "default-camera": {
                CameraRole.OVERVIEW: "overview",
                CameraRole.STEREO_LEFT: "stereo-left",
                CameraRole.STEREO_RIGHT: "stereo-right",
            }[config.ui.default_camera],
            "show-fps": config.ui.show_fps,
            "show-stereo-right-diagnostics": config.ui.show_stereo_right_diagnostics,
            "show-stereo-right-camera": config.ui.show_stereo_right_camera,
            "aim-point-step-px": config.ui.aim_point_step_px,
            "vt11": {
                "experimental-rev6": config.ui.vt11.experimental_rev6,
                "low-light-blur-mode": config.ui.vt11.low_light_blur_mode,
                "auto-select-candidate-on-first-click": (
                    config.ui.vt11.auto_select_candidate_on_first_click
                ),
                "candidate-click-tolerance-px": (
                    config.ui.vt11.candidate_click_tolerance_px
                ),
            },
            "input": _input_config_to_mapping(config.ui.input),
        },
    }


__all__ = [
    "SUPPORTED_BAUDRATES",
    "SUPPORTED_SCHEMA_VERSION",
    "ConfigError",
    "ConfigFileNotFoundError",
    "ConfigJsonError",
    "ConfigPersistenceError",
    "ConfigValidationError",
    "UnsupportedConfigSchemaError",
    "config_to_mapping",
    "load_config",
    "parse_config",
]
