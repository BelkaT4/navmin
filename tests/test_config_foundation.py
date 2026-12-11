from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from navmin.config import (
    AimPointConfig,
    ConfigApplyPolicy,
    ConfigFileNotFoundError,
    ConfigJsonError,
    ConfigManager,
    ConfigValidationError,
    RtpJpegTimestampMode,
    UnsupportedConfigSchemaError,
    changed_config_paths,
    config_apply_policy,
    config_to_mapping,
    load_config,
    parse_config,
    save_config,
)
from navmin.contracts import CameraRole, DistanceSource


def _valid_config() -> dict:
    return {
        "schema-version": 11,
        "vision": {
            "processing-scope": "main-only",
            "cameras": {
                "overview": {
                    "enabled": True,
                    "source": {
                        "type": "rtp-jpeg",
                        "bind-address": "192.168.1.101",
                        "port": 5001,
                        "buffer-size": 1,
                    },
                    "processing-enabled": True,
                    "vision-processor-class": "DefaultVisionProcessor",
                    "vision-processor-profile": "default",
                    "calibration-file": "calibration/overview.json",
                },
                "stereo-left": {
                    "enabled": True,
                    "source": {
                        "type": "rtp-jpeg",
                        "bind-address": "192.168.1.102",
                        "port": 5002,
                        "buffer-size": 1,
                    },
                    "processing-enabled": True,
                    "vision-processor-class": "DefaultVisionProcessor",
                    "vision-processor-profile": "default",
                },
                "stereo-right": {
                    "enabled": True,
                    "source": {
                        "type": "rtp-jpeg",
                        "bind-address": "192.168.1.103",
                        "port": 5003,
                        "buffer-size": 1,
                    },
                    "processing-enabled": False,
                    "vision-processor-class": "DefaultVisionProcessor",
                    "vision-processor-profile": "default",
                },
            },
            "distance": {
                "source": "manual",
                "manual-distance-m": 100.0,
                "distance-stale-timeout-ms": 300,
                "stereo": {
                    "stereo-enabled": False,
                    "right-frame-buffer-size": 4,
                    "pair-timeout-ms": 100,
                    "calibration-file": "calibration/stereo.json",
                },
            },
            "camera-stale-timeout-ms": 500,
            "simulation-mode": False,
        },
        "aiming": {
            "target-lost-timeout-ms": 500,
            "aim-points": {
                "overview": {"x-px": None, "y-px": None},
                "stereo-left": {"x-px": None, "y-px": None},
                "stereo-right": {"x-px": None, "y-px": None},
            },
        },
        "tracking-control": {
            "velocity-estimator": {
                "window-ms": 200,
                "min-span-ms": 100,
                "min-samples": 4,
                "max-samples": 16,
                "max-fit-rms-deg": 1.0,
                "max-target-rate-x-deg-s": 90.0,
                "max-target-rate-y-deg-s": 90.0,
            },
            "feed-forward": {
                "enabled": False,
                "gain-x": 0.0,
                "gain-y": 0.0,
            },
            "prediction": {
                "enabled": False,
                "horizon-ms": 0,
                "max-angle-x-deg": 5.0,
                "max-angle-y-deg": 5.0,
            },
            "platform-motion": {"source": "command-model"},
        },
        "tracking-visualization": {
            "show-search-region": False,
            "show-best-candidate": False,
            "show-control-prediction": False,
        },
        "recording": {"directory": "recordings"},
        "imu": {
            "enabled": False,
            "bind-address": "0.0.0.0",
            "port": 8891,
            "expected-source": None,
            "calibration-file": "calibration/imu.json",
        },
        "turret": {
            "serial": {
                "port": "/dev/ttyUSB0",
                "baudrate": 115200,
                "response-timeout-ms": 100,
                "max-retries": 2,
                "inter-request-delay-ms": 2,
            },
            "axes": {
                "x": {
                    "invert": False,
                    "full-steps-per-revolution": 2000,
                    "microstep-divider": 16,
                    "max-relative-move-deg": 45.0,
                },
                "y": {
                    "invert": False,
                    "full-steps-per-revolution": 2000,
                    "microstep-divider": 16,
                    "max-relative-move-deg": 45.0,
                },
            },
            "controller": {
                "pid-kp-x": 1.0,
                "pid-ki-x": 0.0,
                "pid-kd-x": 0.0,
                "pid-kp-y": 1.0,
                "pid-ki-y": 0.0,
                "pid-kd-y": 0.0,
            },
            "stm32": {
                "max-speed-x-deg-s": 50.0,
                "max-speed-y-deg-s": 50.0,
                "acceleration-x-deg-s2": 100.0,
                "acceleration-y-deg-s2": 100.0,
                "velocity-watchdog-timeout-ms": 200,
            },
            "emulate-stm32": False,
        },
        "ui": {
            "default-camera": "overview",
            "show-fps": True,
            "show-stereo-right-diagnostics": False,
            "show-stereo-right-camera": True,
            "aim-point-step-px": 5,
            "vt11": {
                "low-light-blur-mode": False,
                "auto-select-candidate-on-first-click": False,
                "candidate-click-tolerance-px": 15,
            },
            "input": {
                "enabled": False,
                "deadzone": 0.10,
                "full-max-speed-x-deg-s": 50.0,
                "full-max-speed-y-deg-s": 50.0,
                "trim-max-speed-x-deg-s": 10.0,
                "trim-max-speed-y-deg-s": 10.0,
                "bindings": {
                    "left": {
                        "binding-1": {"type": "keyboard-key", "key": "A"},
                        "binding-2": None,
                    },
                    "right": {
                        "binding-1": {"type": "keyboard-key", "key": "D"},
                        "binding-2": None,
                    },
                    "up": {
                        "binding-1": {"type": "keyboard-key", "key": "W"},
                        "binding-2": None,
                    },
                    "down": {
                        "binding-1": {"type": "keyboard-key", "key": "S"},
                        "binding-2": None,
                    },
                    "toggle-control-mode": {
                        "binding-1": {"type": "keyboard-key", "key": "M"},
                        "binding-2": None,
                    },
                    "crosshair-action": {
                        "binding-1": {"type": "keyboard-key", "key": "Space"},
                        "binding-2": None,
                    },
                    "aim-point-toggle": {
                        "binding-1": None,
                        "binding-2": None,
                    },
                    "aim-point-left": {
                        "binding-1": {"type": "keyboard-key", "key": "Left"},
                        "binding-2": None,
                    },
                    "aim-point-right": {
                        "binding-1": {"type": "keyboard-key", "key": "Right"},
                        "binding-2": None,
                    },
                    "aim-point-up": {
                        "binding-1": {"type": "keyboard-key", "key": "Up"},
                        "binding-2": None,
                    },
                    "aim-point-down": {
                        "binding-1": {"type": "keyboard-key", "key": "Down"},
                        "binding-2": None,
                    },
                    "toggle-recording": {
                        "binding-1": None,
                        "binding-2": None,
                    },
                    "toggle-motor": {
                        "binding-1": None,
                        "binding-2": None,
                    },
                    "toggle-turret-mode": {
                        "binding-1": None,
                        "binding-2": None,
                    },
                    "emergency-stop": {
                        "binding-1": None,
                        "binding-2": None,
                    },
                    "prediction-horizon-decrease": {
                        "binding-1": {"type": "keyboard-key", "key": "Left"},
                        "binding-2": None,
                    },
                    "prediction-horizon-increase": {
                        "binding-1": {"type": "keyboard-key", "key": "Right"},
                        "binding-2": None,
                    },
                    "cycle-camera": {
                        "binding-1": None,
                        "binding-2": None,
                    },
                },
            },
        },
    }


def _write_json(path, data) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_valid_schema_v11_builds_typed_immutable_snapshot() -> None:
    config = parse_config(_valid_config())

    assert config.schema_version == 11
    assert (
        config.vision.cameras.overview.calibration_file == "calibration/overview.json"
    )
    assert not hasattr(config.vision.cameras.stereo_left, "calibration_file")
    assert not hasattr(config.vision.cameras.stereo_right, "calibration_file")
    assert config.vision.distance.source is DistanceSource.MANUAL
    assert config.ui.default_camera is CameraRole.OVERVIEW
    assert config.ui.show_stereo_right_camera
    assert config.ui.aim_point_step_px == 5
    assert config.ui.input.bindings.aim_point_toggle.binding_1 is None
    assert config.ui.input.bindings.aim_point_toggle.binding_2 is None
    assert config.ui.input.bindings.aim_point_left.binding_1.key == "Left"
    assert config.ui.input.bindings.aim_point_left.binding_2 is None
    assert config.ui.input.bindings.aim_point_right.binding_1.key == "Right"
    assert config.ui.input.bindings.aim_point_up.binding_1.key == "Up"
    assert config.ui.input.bindings.aim_point_down.binding_1.key == "Down"
    assert config.ui.input.bindings.toggle_recording.binding_1 is None
    assert config.ui.input.bindings.toggle_motor.binding_1 is None
    assert config.ui.input.bindings.toggle_turret_mode.binding_1 is None
    assert config.ui.input.bindings.emergency_stop.binding_1 is None
    assert config.ui.input.bindings.prediction_horizon_decrease.binding_1.key == "Left"
    assert config.ui.input.bindings.prediction_horizon_increase.binding_1.key == "Right"
    assert config.ui.input.bindings.cycle_camera.binding_1 is None
    assert config.ui.vt11.experimental_rev6
    assert not config.ui.vt11.low_light_blur_mode
    assert not config.ui.vt11.auto_select_candidate_on_first_click
    assert config.ui.vt11.candidate_click_tolerance_px == 15
    assert config.aiming.aim_points.stereo_right.x_px is None
    assert config.vision.cameras.overview.vision_processor_profile == "default"
    assert config.turret.serial.baudrate == 115200
    assert config.turret.controller.pid_integral_limit_x_deg_s is None
    assert config.turret.controller.pid_integral_limit_y_deg_s is None
    assert not config.imu.enabled
    assert config.imu.bind_address == "0.0.0.0"
    assert config.imu.port == 8891
    assert config.imu.expected_source is None
    assert config.imu.calibration_file == "calibration/imu.json"

    with pytest.raises(FrozenInstanceError):
        config.tracking_control.velocity_estimator.window_ms = 10  # type: ignore[misc]


def test_packaged_day_and_thermal_configs_use_explicit_vt11_profiles() -> None:
    root = Path(__file__).resolve().parents[1]
    day = load_config(root / "config" / "day" / "navmin.json")
    thermal = load_config(root / "config" / "thermal" / "navmin.json")

    assert day.vision.cameras.overview.vision_processor_profile == "day"
    assert day.vision.cameras.stereo_left.vision_processor_profile == "day"
    assert thermal.vision.cameras.stereo_left.vision_processor_profile == "thermal"


def test_tracking_control_round_trips_through_mapping() -> None:
    config = parse_config(_valid_config())

    assert parse_config(config_to_mapping(config)) == config


def test_opencv_threads_defaults_to_four_is_strict_and_round_trips() -> None:
    data = _valid_config()

    default_config = parse_config(data)
    assert default_config.vision.opencv_threads == 4

    data["vision"]["opencv-threads"] = 3
    config = parse_config(data)
    assert config.vision.opencv_threads == 3
    assert config_to_mapping(config)["vision"]["opencv-threads"] == 3
    assert parse_config(config_to_mapping(config)) == config

    data["vision"]["opencv-threads"] = 0
    with pytest.raises(ConfigValidationError, match="vision.opencv-threads"):
        parse_config(data)

    assert (
        config_apply_policy("vision.opencv-threads")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )


def test_stereo_right_is_valid_default_camera_and_round_trips() -> None:
    data = _valid_config()
    data["ui"]["default-camera"] = "stereo-right"

    config = parse_config(data)

    assert config.ui.default_camera is CameraRole.STEREO_RIGHT
    assert config_to_mapping(config)["ui"]["default-camera"] == "stereo-right"
    assert parse_config(config_to_mapping(config)) == config


def test_schema_v9_requires_tracking_control_and_rejects_old_pixel_lead() -> None:
    missing = _valid_config()
    missing.pop("tracking-control")
    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(missing)
    assert exc_info.value.path == "tracking-control"

    old_lead = _valid_config()
    old_lead["aiming"]["lead-time-ms"] = 100
    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(old_lead)
    assert exc_info.value.path == "aiming.lead-time-ms"
    assert exc_info.value.reason == "unknown field"


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("velocity-estimator", "window-ms"), 0),
        (("velocity-estimator", "min-span-ms"), 0),
        (("velocity-estimator", "min-samples"), 1),
        (("velocity-estimator", "max-samples"), 1),
        (("velocity-estimator", "max-fit-rms-deg"), 0),
        (("velocity-estimator", "max-target-rate-x-deg-s"), 0),
        (("velocity-estimator", "max-target-rate-y-deg-s"), 0),
        (("feed-forward", "enabled"), 1),
        (("feed-forward", "gain-x"), -0.1),
        (("feed-forward", "gain-y"), -0.1),
        (("prediction", "enabled"), 1),
        (("prediction", "horizon-ms"), -1),
        (("prediction", "max-angle-x-deg"), 0),
        (("prediction", "max-angle-y-deg"), 0),
        (("platform-motion", "source"), "gyro"),
    ],
)
def test_tracking_control_field_validation(path, value) -> None:
    data = _valid_config()
    section, field = path
    data["tracking-control"][section][field] = value

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == f"tracking-control.{section}.{field}"


def test_tracking_control_cross_field_validation() -> None:
    min_span = _valid_config()
    min_span["tracking-control"]["velocity-estimator"]["min-span-ms"] = 201
    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(min_span)
    assert exc_info.value.path == "tracking-control.velocity-estimator.min-span-ms"

    max_samples = _valid_config()
    max_samples["tracking-control"]["velocity-estimator"]["max-samples"] = 3
    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(max_samples)
    assert exc_info.value.path == "tracking-control.velocity-estimator.max-samples"


def test_tracking_control_unknown_field_is_rejected() -> None:
    data = _valid_config()
    data["tracking-control"]["prediction"]["surprise"] = 1

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "tracking-control.prediction.surprise"


def test_rtsp_camera_source_is_strict_typed_union() -> None:
    data = _valid_config()
    data["vision"]["cameras"]["overview"]["source"] = {
        "type": "rtsp",
        "uri": "rtsp://camera.local:8554/stream",
        "protocol": "tcp",
        "decoder-mode": "software",
        "latency-ms": 100,
        "drop-on-latency": True,
        "buffer-size": 1,
    }

    config = parse_config(data)
    source = config.vision.cameras.overview.source

    assert source.uri == "rtsp://camera.local:8554/stream"
    assert source.protocol.value == "tcp"
    assert source.decoder_mode.value == "software"
    assert source.latency_ms == 100
    assert source.drop_on_latency is True


@pytest.mark.parametrize("protocol", ["tcp", "udp"])
def test_rtsp_protocol_tcp_and_udp_are_supported(protocol: str) -> None:
    data = _valid_config()
    data["vision"]["cameras"]["overview"]["source"] = {
        "type": "rtsp",
        "uri": "rtsp://camera.local/stream",
        "protocol": protocol,
        "decoder-mode": "software",
        "latency-ms": 0,
        "drop-on-latency": False,
        "buffer-size": 2,
    }

    source = parse_config(data).vision.cameras.overview.source

    assert source.protocol.value == protocol


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (
            lambda d: d["vision"]["cameras"]["overview"]["source"].__setitem__(
                "type", "gstreamer"
            ),
            "vision.cameras.overview.source.type",
        ),
        (
            lambda d: d["vision"]["cameras"]["overview"]["source"].__setitem__(
                "uri", "rtsp://not-valid-for-rtp"
            ),
            "vision.cameras.overview.source.uri",
        ),
    ],
)
def test_camera_source_invalid_type_or_mixed_fields_are_rejected(
    mutate, expected_path
) -> None:
    data = _valid_config()
    mutate(data)

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == expected_path


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("decoder-mode", "hardware"),
        ("protocol", "auto"),
        ("codec", "h265"),
    ],
)
def test_rtsp_unsupported_modes_and_codec_field_are_rejected(field, value) -> None:
    data = _valid_config()
    source = {
        "type": "rtsp",
        "uri": "rtsp://camera.local/stream",
        "protocol": "tcp",
        "decoder-mode": "software",
        "latency-ms": 100,
        "drop-on-latency": True,
        "buffer-size": 1,
    }
    source[field] = value
    data["vision"]["cameras"]["overview"]["source"] = source

    with pytest.raises(ConfigValidationError):
        parse_config(data)


def test_legacy_flat_camera_schema_is_rejected_without_migration() -> None:
    data = _valid_config()
    data["vision"]["cameras"]["overview"] = {
        "enabled": True,
        "address": "0.0.0.0",
        "port": 8888,
        "rtp-enabled": True,
        "buffer-size": 1,
        "processing-enabled": True,
        "vision-processor-class": "Legacy14VisionProcessor",
    }

    with pytest.raises(ConfigValidationError):
        parse_config(data)


def test_schema_v4_migrates_tracking_visualization_defaults_in_memory() -> None:
    data = _valid_config()
    data["schema-version"] = 4
    data.pop("tracking-visualization")
    data.pop("recording")
    for camera in data["vision"]["cameras"].values():
        camera.pop("vision-processor-profile")
    data["aiming"]["aim-points"].pop("stereo-right")
    data["ui"].pop("show-stereo-right-camera")
    data["ui"].pop("vt11")
    data["ui"].pop("input")
    data["tracking-control"]["prediction"]["max-angle-x-deg"] = 1.0
    data["tracking-control"]["prediction"]["max-angle-y-deg"] = 1.0

    config = parse_config(data)

    assert config.schema_version == 11
    assert not config.tracking_visualization.show_search_region
    assert not config.tracking_visualization.show_best_candidate
    assert not config.tracking_visualization.show_control_prediction
    assert config.tracking_control.prediction.max_angle_x_deg == 1.0
    assert config.tracking_control.prediction.max_angle_y_deg == 1.0


def test_schema_v6_migrates_ui_profiles_and_right_aim_point_in_memory() -> None:
    data = _valid_config()
    data["schema-version"] = 6
    for camera in data["vision"]["cameras"].values():
        camera.pop("vision-processor-profile")
    data["aiming"]["aim-points"].pop("stereo-right")
    data["ui"].pop("show-stereo-right-camera")
    data["ui"].pop("vt11")
    data["ui"].pop("input")

    config = parse_config(data)

    assert config.schema_version == 11
    assert config.vision.cameras.overview.vision_processor_profile == "default"
    assert config.aiming.aim_points.stereo_right == AimPointConfig(None, None)
    assert config.ui.show_stereo_right_camera


def test_schema_v7_migrates_vt11_ui_defaults_in_memory() -> None:
    data = _valid_config()
    data["schema-version"] = 7
    data["ui"].pop("vt11")
    data["ui"].pop("input")

    config = parse_config(data)

    assert config.schema_version == 11
    assert config.ui.vt11.experimental_rev6
    assert not config.ui.vt11.low_light_blur_mode
    assert not config.ui.vt11.auto_select_candidate_on_first_click
    assert config.ui.vt11.candidate_click_tolerance_px == 15


def test_schema_v8_migrates_operator_input_defaults_disabled() -> None:
    data = _valid_config()
    data["schema-version"] = 8
    data["ui"].pop("input")

    config = parse_config(data)

    assert config.schema_version == 11
    assert not config.ui.input.enabled
    assert config.ui.input.deadzone == 0.10
    assert config.ui.input.full_max_speed_x_deg_s == 50.0
    assert config.ui.input.full_max_speed_y_deg_s == 50.0
    assert config.ui.input.trim_max_speed_x_deg_s == 10.0
    assert config.ui.input.trim_max_speed_y_deg_s == 10.0
    assert config.ui.input.bindings.left.binding_1.key == "A"
    assert config.ui.input.bindings.right.binding_1.key == "D"
    assert config.ui.input.bindings.up.binding_1.key == "W"
    assert config.ui.input.bindings.down.binding_1.key == "S"
    assert config.ui.input.bindings.toggle_control_mode.binding_1.key == "M"
    assert config.ui.input.bindings.crosshair_action.binding_1.key == "Space"
    assert config.ui.aim_point_step_px == 5
    assert config.ui.input.bindings.aim_point_toggle.binding_1 is None
    assert config.ui.input.bindings.aim_point_left.binding_1.key == "Left"
    assert config.ui.input.bindings.aim_point_right.binding_1.key == "Right"
    assert config.ui.input.bindings.aim_point_up.binding_1.key == "Up"
    assert config.ui.input.bindings.aim_point_down.binding_1.key == "Down"


def test_schema_v9_migrates_aim_point_controls_without_losing_existing_bindings() -> None:
    data = _valid_config()
    data["schema-version"] = 9
    data["ui"].pop("aim-point-step-px")
    bindings = data["ui"]["input"]["bindings"]
    for key in (
        "aim-point-toggle",
        "aim-point-left",
        "aim-point-right",
        "aim-point-up",
        "aim-point-down",
    ):
        bindings.pop(key)
    bindings["left"]["binding-2"] = {
        "type": "joystick-button",
        "device-guid": "03000000-user-guid",
        "device-name": "User Stick",
        "button": 7,
    }

    config = parse_config(data)

    assert config.schema_version == 11
    assert config.ui.aim_point_step_px == 5
    assert config.ui.input.bindings.left.binding_1.key == "A"
    assert config.ui.input.bindings.left.binding_2.button == 7
    assert config.ui.input.bindings.aim_point_toggle.binding_1 is None
    assert config.ui.input.bindings.aim_point_left.binding_1.key == "Left"
    assert config.ui.input.bindings.aim_point_right.binding_1.key == "Right"
    assert config.ui.input.bindings.aim_point_up.binding_1.key == "Up"
    assert config.ui.input.bindings.aim_point_down.binding_1.key == "Down"


def test_schema_v10_migrates_extended_actions_without_losing_existing_bindings() -> None:
    data = _valid_config()
    data["schema-version"] = 10
    bindings = data["ui"]["input"]["bindings"]
    for key in (
        "toggle-recording",
        "toggle-motor",
        "toggle-turret-mode",
        "emergency-stop",
        "prediction-horizon-decrease",
        "prediction-horizon-increase",
        "cycle-camera",
    ):
        bindings.pop(key)
    bindings["aim-point-toggle"]["binding-2"] = {
        "type": "joystick-button",
        "device-guid": "03000000-user-guid",
        "device-name": "User Stick",
        "button": 3,
    }

    config = parse_config(data)

    assert config.schema_version == 11
    assert config.ui.input.bindings.aim_point_toggle.binding_2.button == 3
    assert config.ui.input.bindings.toggle_recording.binding_1 is None
    assert config.ui.input.bindings.toggle_motor.binding_1 is None
    assert config.ui.input.bindings.toggle_turret_mode.binding_1 is None
    assert config.ui.input.bindings.emergency_stop.binding_1 is None
    assert config.ui.input.bindings.prediction_horizon_decrease.binding_1.key == "Left"
    assert config.ui.input.bindings.prediction_horizon_increase.binding_1.key == "Right"
    assert config.ui.input.bindings.cycle_camera.binding_1 is None


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_schema_v11_validates_aim_point_step_px(value) -> None:
    data = _valid_config()
    data["ui"]["aim-point-step-px"] = value

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "ui.aim-point-step-px"


def test_schema_v11_requires_operator_input_preferences() -> None:
    data = _valid_config()
    data["ui"].pop("input")

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "ui.input"


def test_schema_v11_operator_input_round_trip_supports_all_binding_kinds() -> None:
    data = _valid_config()
    data["ui"]["input"]["enabled"] = True
    data["ui"]["input"]["bindings"]["left"]["binding-2"] = {
        "type": "mouse-button",
        "button": "left",
    }
    data["ui"]["input"]["bindings"]["right"]["binding-2"] = {
        "type": "joystick-button",
        "device-guid": "03000000-test-guid",
        "device-name": "Test Stick",
        "button": 2,
    }
    data["ui"]["input"]["bindings"]["up"]["binding-2"] = {
        "type": "joystick-axis",
        "device-guid": "03000000-test-guid",
        "device-name": "Test Stick",
        "axis": 1,
        "direction": "negative",
    }
    data["ui"]["input"]["bindings"]["down"]["binding-2"] = {
        "type": "joystick-hat",
        "device-guid": "03000000-test-guid",
        "device-name": "Test Stick",
        "hat": 0,
        "direction": "down",
    }

    config = parse_config(data)

    assert config.ui.input.enabled
    assert config_to_mapping(config)["ui"]["input"] == data["ui"]["input"]
    assert parse_config(config_to_mapping(config)) == config


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (
            lambda data: data["ui"]["input"].__setitem__("deadzone", 1.0),
            "ui.input.deadzone",
        ),
        (
            lambda data: data["ui"]["input"].__setitem__(
                "trim-max-speed-x-deg-s", 0
            ),
            "ui.input.trim-max-speed-x-deg-s",
        ),
        (
            lambda data: data["ui"]["input"]["bindings"]["left"][
                "binding-1"
            ].__setitem__("key", ""),
            "ui.input.bindings.left.binding-1.key",
        ),
    ],
)
def test_schema_v10_validates_operator_input(mutate, expected_path) -> None:
    data = _valid_config()
    mutate(data)

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == expected_path


def test_schema_v10_requires_vt11_ui_preferences() -> None:
    data = _valid_config()
    data["ui"].pop("vt11")

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "ui.vt11"


@pytest.mark.parametrize("value", [-1, 51, True, 3.5])
def test_schema_v10_validates_vt11_candidate_click_tolerance(value) -> None:
    data = _valid_config()
    data["ui"]["vt11"]["candidate-click-tolerance-px"] = value

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "ui.vt11.candidate-click-tolerance-px"


def test_schema_v10_vt11_ui_preferences_round_trip() -> None:
    data = _valid_config()
    data["ui"]["vt11"] = {
        "experimental-rev6": False,
        "low-light-blur-mode": True,
        "auto-select-candidate-on-first-click": True,
        "candidate-click-tolerance-px": 27,
    }

    config = parse_config(data)
    mapped = config_to_mapping(config)

    assert not config.ui.vt11.experimental_rev6
    assert config.ui.vt11.low_light_blur_mode
    assert config.ui.vt11.auto_select_candidate_on_first_click
    assert config.ui.vt11.candidate_click_tolerance_px == 27
    assert mapped["ui"]["vt11"] == data["ui"]["vt11"]


def test_schema_v10_requires_tracking_visualization_section() -> None:
    data = _valid_config()
    data.pop("tracking-visualization")

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "tracking-visualization"


def test_schema_v5_migrates_recording_default_in_memory() -> None:
    data = _valid_config()
    data["schema-version"] = 5
    data.pop("recording")
    for camera in data["vision"]["cameras"].values():
        camera.pop("vision-processor-profile")
    data["aiming"]["aim-points"].pop("stereo-right")
    data["ui"].pop("show-stereo-right-camera")
    data["ui"].pop("vt11")
    data["ui"].pop("input")

    config = parse_config(data)

    assert config.schema_version == 11
    assert config.recording.directory == "recordings"


def test_schema_v10_requires_recording_section() -> None:
    data = _valid_config()
    data.pop("recording")

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "recording"


def test_recording_directory_is_strict_and_round_trips(tmp_path) -> None:
    data = _valid_config()
    data["recording"] = {"directory": "captures"}
    config = parse_config(data)
    path = tmp_path / "config.json"

    save_config(path, config)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["recording"] == {"directory": "captures"}
    assert load_config(path).recording == config.recording

    invalid = copy.deepcopy(data)
    invalid["recording"]["directory"] = ""
    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(invalid)
    assert exc_info.value.path == "recording.directory"


def test_tracking_visualization_is_strict_and_round_trips(tmp_path) -> None:
    data = _valid_config()
    data["tracking-visualization"] = {
        "show-search-region": True,
        "show-best-candidate": True,
        "show-control-prediction": True,
    }
    config = parse_config(data)
    path = tmp_path / "config.json"

    save_config(path, config)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["tracking-visualization"] == data["tracking-visualization"]
    assert load_config(path).tracking_visualization == config.tracking_visualization

    invalid = copy.deepcopy(data)
    invalid["tracking-visualization"]["show-search-region"] = 1
    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(invalid)
    assert exc_info.value.path == "tracking-visualization.show-search-region"


@pytest.mark.parametrize(
    ("field", "value", "expected_path"),
    [
        ("uri", "http://camera.local/stream", "vision.cameras.overview.source.uri"),
        ("latency-ms", -1, "vision.cameras.overview.source.latency-ms"),
        (
            "drop-on-latency",
            1,
            "vision.cameras.overview.source.drop-on-latency",
        ),
    ],
)
def test_rtsp_invalid_uri_latency_or_boolean_is_rejected(
    field, value, expected_path
) -> None:
    data = _valid_config()
    source = {
        "type": "rtsp",
        "uri": "rtsp://camera.local/stream",
        "protocol": "tcp",
        "decoder-mode": "software",
        "latency-ms": 100,
        "drop-on-latency": True,
        "buffer-size": 1,
    }
    source[field] = value
    data["vision"]["cameras"]["overview"]["source"] = source

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == expected_path


def test_missing_config_is_explicit_error(tmp_path) -> None:
    with pytest.raises(ConfigFileNotFoundError):
        load_config(tmp_path / "config.json")


def test_malformed_json_is_preserved(tmp_path) -> None:
    path = tmp_path / "config.json"
    original = b'{"schema-version": 6, broken}'
    path.write_bytes(original)

    with pytest.raises(ConfigJsonError):
        load_config(path)

    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("mutation", "path"),
    [
        (lambda data: data.pop("schema-version"), "schema-version"),
        (lambda data: data.__setitem__("schema-version", True), "schema-version"),
        (lambda data: data.__setitem__("schema-version", "6"), "schema-version"),
    ],
)
def test_missing_or_invalid_schema_version_is_validation_error(mutation, path) -> None:
    data = _valid_config()
    mutation(data)

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == path
    assert not isinstance(exc_info.value, UnsupportedConfigSchemaError)


@pytest.mark.parametrize("unsupported", [1, 2, 3, 12])
def test_unsupported_schema_is_distinct_error(unsupported: int) -> None:
    data = _valid_config()
    data["schema-version"] = unsupported

    with pytest.raises(UnsupportedConfigSchemaError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "schema-version"
    assert exc_info.value.actual == unsupported
    assert "expected 11" in str(exc_info.value)


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (lambda d: d.__setitem__("surprise", 1), "surprise"),
        (
            lambda d: d["vision"].__setitem__("surprise", 1),
            "vision.surprise",
        ),
        (
            lambda d: d["vision"]["cameras"]["overview"].__setitem__("surprise", 1),
            "vision.cameras.overview.surprise",
        ),
        (
            lambda d: d["aiming"]["aim-points"]["overview"].__setitem__("surprise", 1),
            "aiming.aim-points.overview.surprise",
        ),
    ],
)
def test_unknown_fields_are_rejected_at_multiple_levels(mutate, expected_path) -> None:
    data = _valid_config()
    mutate(data)

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == expected_path


def test_missing_required_field_reports_exact_path() -> None:
    data = _valid_config()
    del data["turret"]["serial"]["response-timeout-ms"]

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "turret.serial.response-timeout-ms"
    assert "missing required" in exc_info.value.reason


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (
            lambda d: d["vision"]["cameras"]["overview"].pop("calibration-file"),
            "vision.cameras.overview.calibration-file",
        ),
        (
            lambda d: d["vision"]["cameras"]["overview"].__setitem__(
                "calibration-file", ""
            ),
            "vision.cameras.overview.calibration-file",
        ),
        (
            lambda d: d["vision"]["distance"]["stereo"].pop("calibration-file"),
            "vision.distance.stereo.calibration-file",
        ),
        (
            lambda d: d["vision"]["distance"]["stereo"].__setitem__(
                "calibration-file", ""
            ),
            "vision.distance.stereo.calibration-file",
        ),
        (
            lambda d: d["imu"].pop("calibration-file"),
            "imu.calibration-file",
        ),
        (
            lambda d: d["imu"].__setitem__("calibration-file", ""),
            "imu.calibration-file",
        ),
        (
            lambda d: d["vision"]["cameras"]["stereo-left"].__setitem__(
                "calibration-file", "calibration/left.json"
            ),
            "vision.cameras.stereo-left.calibration-file",
        ),
        (
            lambda d: d["vision"]["cameras"]["stereo-right"].__setitem__(
                "calibration-file", "calibration/right.json"
            ),
            "vision.cameras.stereo-right.calibration-file",
        ),
    ],
)
def test_schema_v5_calibration_references_are_required_and_role_owned(
    mutate, expected_path
) -> None:
    data = _valid_config()
    mutate(data)

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == expected_path


def test_config_to_mapping_round_trips_calibration_references() -> None:
    config = parse_config(_valid_config())
    mapped = config_to_mapping(config)

    assert (
        mapped["vision"]["cameras"]["overview"]["calibration-file"]
        == "calibration/overview.json"
    )
    assert (
        mapped["vision"]["distance"]["stereo"]["calibration-file"]
        == "calibration/stereo.json"
    )
    assert "calibration-file" not in mapped["vision"]["cameras"]["stereo-left"]
    assert "calibration-file" not in mapped["vision"]["cameras"]["stereo-right"]
    assert mapped["imu"] == {
        "enabled": False,
        "bind-address": "0.0.0.0",
        "port": 8891,
        "expected-source": None,
        "calibration-file": "calibration/imu.json",
    }


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (lambda d: d.pop("imu"), "imu"),
        (lambda d: d["imu"].__setitem__("enabled", 1), "imu.enabled"),
        (lambda d: d["imu"].__setitem__("bind-address", ""), "imu.bind-address"),
        (lambda d: d["imu"].__setitem__("port", 0), "imu.port"),
        (lambda d: d["imu"].__setitem__("port", 65536), "imu.port"),
        (lambda d: d["imu"].__setitem__("expected-source", ""), "imu.expected-source"),
        (lambda d: d["imu"].__setitem__("expected-source", 123), "imu.expected-source"),
    ],
)
def test_imu_config_is_strict_and_hardware_safe(mutate, expected_path) -> None:
    data = _valid_config()
    mutate(data)

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == expected_path


def test_repository_defaults_parse_with_production_loaders() -> None:
    from pathlib import Path

    from navmin.calibration import load_overview_calibration, load_stereo_calibration
    from navmin.imu import ImuCalibration

    root = Path(__file__).resolve().parents[1]
    defaults = root / "config" / "defaults"

    config = load_config(defaults / "navmin.json")
    overview = load_overview_calibration(defaults / "calibration" / "overview.json")
    stereo = load_stereo_calibration(defaults / "calibration" / "stereo.json")
    imu = ImuCalibration.load(defaults / "calibration" / "imu.json")

    assert config.schema_version == 11
    assert (
        config.vision.cameras.overview.calibration_file == "calibration/overview.json"
    )
    assert config.vision.distance.stereo.calibration_file == "calibration/stereo.json"
    assert config.imu.calibration_file == "calibration/imu.json"
    assert not config.imu.enabled
    assert config.imu.port == 8891
    assert config.imu.expected_source is None
    assert not config.tracking_control.feed_forward.enabled
    assert config.tracking_control.feed_forward.gain_x == 0.0
    assert config.tracking_control.feed_forward.gain_y == 0.0
    assert not config.tracking_control.prediction.enabled
    assert config.tracking_control.prediction.horizon_ms == 0
    assert config.tracking_control.prediction.max_angle_x_deg == 5.0
    assert config.tracking_control.prediction.max_angle_y_deg == 5.0
    assert not config.tracking_visualization.show_search_region
    assert not config.tracking_visualization.show_best_candidate
    assert not config.tracking_visualization.show_control_prediction
    assert overview.schema_version == 1
    assert stereo.schema_version == 1
    assert not imu.gyro_ready
    assert not imu.accel_ready
    assert not imu.mag_ready
    assert imu.axes == [1, 2, 3]


def test_optional_aim_point_missing_and_null_both_mean_center() -> None:
    missing = _valid_config()
    del missing["aiming"]["aim-points"]["overview"]["x-px"]
    del missing["aiming"]["aim-points"]["overview"]["y-px"]
    explicit_null = _valid_config()

    missing_config = parse_config(missing)
    null_config = parse_config(explicit_null)

    assert missing_config.aiming.aim_points.overview.x_px is None
    assert missing_config.aiming.aim_points.overview.y_px is None
    assert null_config.aiming.aim_points.overview.x_px is None
    assert null_config.aiming.aim_points.overview.y_px is None


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (
            lambda d: d["vision"]["cameras"]["overview"]["source"].__setitem__(
                "port", True
            ),
            "vision.cameras.overview.source.port",
        ),
        (
            lambda d: d["turret"]["controller"].__setitem__("pid-kp-x", True),
            "turret.controller.pid-kp-x",
        ),
        (
            lambda d: d["aiming"]["aim-points"]["overview"].__setitem__("x-px", True),
            "aiming.aim-points.overview.x-px",
        ),
    ],
)
def test_bool_is_not_accepted_as_integer_or_number(mutate, expected_path) -> None:
    data = _valid_config()
    mutate(data)

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == expected_path


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected_with_field_path(invalid) -> None:
    data = _valid_config()
    data["vision"]["distance"]["manual-distance-m"] = invalid

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "vision.distance.manual-distance-m"
    assert "finite" in exc_info.value.reason


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (
            lambda d: d["vision"].__setitem__("processing-scope", "everything"),
            "vision.processing-scope",
        ),
        (
            lambda d: d["vision"]["cameras"]["overview"]["source"].__setitem__(
                "port", 0
            ),
            "vision.cameras.overview.source.port",
        ),
        (
            lambda d: d["turret"]["serial"].__setitem__("baudrate", 230400),
            "turret.serial.baudrate",
        ),
        (
            lambda d: d["ui"].__setitem__("default-camera", "sideways"),
            "ui.default-camera",
        ),
    ],
)
def test_invalid_enum_or_range_is_rejected(mutate, expected_path) -> None:
    data = _valid_config()
    mutate(data)

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == expected_path


def test_watchdog_less_than_target_lost_is_not_an_undocumented_hard_rule() -> None:
    data = _valid_config()
    data["turret"]["stm32"]["velocity-watchdog-timeout-ms"] = 900
    data["aiming"]["target-lost-timeout-ms"] = 500

    config = parse_config(data)

    assert config.turret.stm32.velocity_watchdog_timeout_ms == 900


def test_target_lost_timeout_zero_is_valid_and_round_trips() -> None:
    data = _valid_config()
    data["aiming"]["target-lost-timeout-ms"] = 0

    config = parse_config(data)

    assert config.aiming.target_lost_timeout_ms == 0
    assert config_to_mapping(config)["aiming"]["target-lost-timeout-ms"] == 0


def test_target_lost_timeout_negative_is_rejected() -> None:
    data = _valid_config()
    data["aiming"]["target-lost-timeout-ms"] = -1

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "aiming.target-lost-timeout-ms"


def test_target_lost_timeout_zero_runtime_update_is_dynamic_and_persisted(
    tmp_path,
) -> None:
    path = tmp_path / "config.json"
    data = _valid_config()
    _write_json(path, data)
    manager = ConfigManager.load(path)

    changed = copy.deepcopy(data)
    changed["aiming"]["target-lost-timeout-ms"] = 0

    assert manager.apply_runtime_update(changed, persist=True)
    update = manager.aiming_updates.get()
    assert update is not None
    assert update.config.target_lost_timeout_ms == 0
    assert load_config(path).aiming.target_lost_timeout_ms == 0


def test_tracking_visualization_runtime_update_is_dynamic_and_persisted(tmp_path) -> None:
    path = tmp_path / "config.json"
    data = _valid_config()
    _write_json(path, data)
    manager = ConfigManager.load(path)

    changed = copy.deepcopy(data)
    changed["tracking-visualization"]["show-control-prediction"] = True
    assert manager.apply_runtime_update(changed, persist=True)

    update = manager.tracking_visualization_updates.get()
    assert update is not None
    assert update.revision == 1
    assert update.config.show_control_prediction
    assert config_apply_policy(
        "tracking-visualization.show-control-prediction"
    ) is ConfigApplyPolicy.DYNAMIC
    assert load_config(path).tracking_visualization.show_control_prediction


def test_runtime_invalid_update_does_not_replace_snapshot_or_revision(tmp_path) -> None:
    path = tmp_path / "config.json"
    initial_data = _valid_config()
    _write_json(path, initial_data)
    manager = ConfigManager.load(path)
    before = manager.config
    before_vision_update = manager.vision_updates.get()

    invalid = copy.deepcopy(initial_data)
    invalid["vision"]["distance"]["manual-distance-m"] = -1
    with pytest.raises(ConfigValidationError):
        manager.apply_runtime_update(invalid, persist=False)

    assert manager.config == before
    assert manager.revision == 0
    assert manager.vision_updates.get() == before_vision_update


def test_revision_advances_only_for_actual_accepted_changes(tmp_path) -> None:
    path = tmp_path / "config.json"
    initial_data = _valid_config()
    _write_json(path, initial_data)
    manager = ConfigManager.load(path)

    assert manager.revision == 0
    assert manager.vision_updates.get().revision == 0  # type: ignore[union-attr]
    assert manager.aiming_updates.get().revision == 0  # type: ignore[union-attr]

    changed = copy.deepcopy(initial_data)
    changed["aiming"]["target-lost-timeout-ms"] = 600
    assert manager.apply_runtime_update(changed, persist=False)
    assert manager.revision == 1
    assert manager.aiming_updates.get().revision == 1  # type: ignore[union-attr]
    assert manager.vision_updates.get().revision == 0  # type: ignore[union-attr]

    assert not manager.apply_runtime_update(changed, persist=False)
    assert manager.revision == 1


def test_config_manager_publishes_but_does_not_own_restart_reconnect_actions(
    tmp_path,
) -> None:
    path = tmp_path / "config.json"
    data = _valid_config()
    _write_json(path, data)
    manager = ConfigManager.load(path)

    changed = copy.deepcopy(data)
    changed["turret"]["serial"]["port"] = "/dev/ttyUSB1"
    assert manager.apply_runtime_update(changed, persist=False)
    update = manager.turret_updates.get()

    assert update is not None
    assert update.revision == 1
    assert update.config.serial.port == "/dev/ttyUSB1"
    assert not hasattr(manager, "requires_restart")
    assert not hasattr(manager, "restart")
    assert not hasattr(manager, "reconnect")


def test_rtp_timestamp_mode_defaults_to_receive_time_for_schema_v9() -> None:
    config = parse_config(_valid_config())

    assert (
        config.vision.cameras.overview.source.timestamp_mode
        is RtpJpegTimestampMode.RECEIVE_TIME
    )
    assert (
        "timestamp-mode"
        not in config_to_mapping(config)["vision"]["cameras"]["overview"]["source"]
    )



def test_rtp_corrected_frame_contract_defaults_false_and_round_trips_true() -> None:
    default_config = parse_config(_valid_config())
    default_source = default_config.vision.cameras.overview.source
    assert not default_source.frames_already_corrected
    assert (
        "frames-already-corrected"
        not in config_to_mapping(default_config)["vision"]["cameras"]["overview"]["source"]
    )

    data = _valid_config()
    data["vision"]["cameras"]["overview"]["source"]["frames-already-corrected"] = True
    config = parse_config(data)
    mapped = config_to_mapping(config)

    assert config.vision.cameras.overview.source.frames_already_corrected
    assert mapped["vision"]["cameras"]["overview"]["source"]["frames-already-corrected"] is True
    assert parse_config(mapped) == config


def test_rtp_corrected_frame_contract_change_requires_camera_pipeline_restart() -> None:
    old = parse_config(_valid_config())
    data = _valid_config()
    data["vision"]["cameras"]["overview"]["source"]["frames-already-corrected"] = True
    new = parse_config(data)
    path = "vision.cameras.overview.source.frames-already-corrected"

    assert path in changed_config_paths(old, new)
    assert config_apply_policy(path) is ConfigApplyPolicy.CAMERA_PIPELINE_RESTART

def test_rtp_sensor_timestamp_mode_round_trips_explicitly() -> None:
    data = _valid_config()
    data["vision"]["cameras"]["overview"]["source"]["timestamp-mode"] = (
        "sensor-rtp-pts"
    )

    config = parse_config(data)
    mapped = config_to_mapping(config)

    assert (
        config.vision.cameras.overview.source.timestamp_mode
        is RtpJpegTimestampMode.SENSOR_RTP_PTS
    )
    assert (
        mapped["vision"]["cameras"]["overview"]["source"]["timestamp-mode"]
        == "sensor-rtp-pts"
    )


def test_rtp_timestamp_mode_change_requires_camera_pipeline_restart() -> None:
    old = parse_config(_valid_config())
    data = _valid_config()
    data["vision"]["cameras"]["overview"]["source"]["timestamp-mode"] = (
        "sensor-rtp-pts"
    )
    new = parse_config(data)
    path = "vision.cameras.overview.source.timestamp-mode"

    assert path in changed_config_paths(old, new)
    assert config_apply_policy(path) is ConfigApplyPolicy.CAMERA_PIPELINE_RESTART


def test_rtp_timestamp_mode_rejects_unknown_value() -> None:
    data = _valid_config()
    data["vision"]["cameras"]["overview"]["source"]["timestamp-mode"] = "guess"

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "vision.cameras.overview.source.timestamp-mode"


def test_atomic_save_round_trips_in_temp_directory(tmp_path) -> None:
    path = tmp_path / "config.json"
    config = parse_config(_valid_config())

    save_config(path, config)

    assert load_config(path) == config
    assert not list(tmp_path.glob(".config.json.*.tmp"))


def test_rtsp_config_round_trip_preserves_source_specific_fields(tmp_path) -> None:
    path = tmp_path / "config.json"
    data = _valid_config()
    data["vision"]["cameras"]["overview"]["source"] = {
        "type": "rtsp",
        "uri": "rtsp://camera.local:8554/stream",
        "protocol": "udp",
        "decoder-mode": "software",
        "latency-ms": 75,
        "drop-on-latency": False,
        "buffer-size": 2,
    }
    config = parse_config(data)

    save_config(path, config)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["schema-version"] == 11
    assert (
        saved["vision"]["cameras"]["overview"]["source"]
        == data["vision"]["cameras"]["overview"]["source"]
    )
    assert load_config(path) == config


def test_loading_valid_config_does_not_rewrite_optional_fields(tmp_path) -> None:
    path = tmp_path / "config.json"
    data = _valid_config()
    del data["aiming"]["aim-points"]["overview"]["x-px"]
    original = json.dumps(data, indent=3).encode()
    path.write_bytes(original)

    loaded = load_config(path)

    assert loaded.aiming.aim_points.overview.x_px is None
    assert path.read_bytes() == original


def test_change_metadata_reports_only_fixed_architecture_classification() -> None:
    old = parse_config(_valid_config())
    data = _valid_config()
    data["aiming"]["target-lost-timeout-ms"] = 600
    data["vision"]["cameras"]["overview"]["vision-processor-class"] = "Other"
    data["vision"]["cameras"]["overview"]["calibration-file"] = (
        "calibration/overview-b.json"
    )
    data["vision"]["distance"]["stereo"]["calibration-file"] = (
        "calibration/stereo-b.json"
    )
    data["turret"]["serial"]["port"] = "/dev/ttyUSB1"
    data["turret"]["serial"]["baudrate"] = 57600
    data["turret"]["serial"]["response-timeout-ms"] = 150
    data["turret"]["serial"]["max-retries"] = 3
    data["turret"]["serial"]["inter-request-delay-ms"] = 3
    data["turret"]["emulate-stm32"] = True
    data["turret"]["axes"]["x"]["microstep-divider"] = 8
    data["turret"]["axes"]["x"]["max-relative-move-deg"] = 60.0
    data["turret"]["axes"]["y"]["max-relative-move-deg"] = 75.0
    data["vision"]["camera-stale-timeout-ms"] = 700
    data["imu"]["port"] = 9001
    new = parse_config(data)

    paths = changed_config_paths(old, new)

    assert "aiming.target-lost-timeout-ms" in paths
    assert "turret.axes.x.max-relative-move-deg" in paths
    assert "turret.axes.y.max-relative-move-deg" in paths
    assert "vision.cameras.overview.calibration-file" in paths
    assert "vision.distance.stereo.calibration-file" in paths
    assert "imu.port" in paths
    assert (
        config_apply_policy("aiming.target-lost-timeout-ms")
        is ConfigApplyPolicy.DYNAMIC
    )
    assert (
        config_apply_policy("vision.cameras.overview.vision-processor-class")
        is ConfigApplyPolicy.CAMERA_PIPELINE_RESTART
    )
    assert (
        config_apply_policy("vision.cameras.overview.vision-processor-profile")
        is ConfigApplyPolicy.CAMERA_PIPELINE_RESTART
    )
    assert (
        config_apply_policy("vision.cameras.overview.calibration-file")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )
    assert (
        config_apply_policy("vision.distance.stereo.calibration-file")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )
    assert config_apply_policy("imu.port") is ConfigApplyPolicy.APPLICATION_RESTART
    assert (
        config_apply_policy("imu.calibration-file")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )
    assert (
        config_apply_policy("vision.cameras.overview.source.type")
        is ConfigApplyPolicy.CAMERA_PIPELINE_RESTART
    )
    assert (
        config_apply_policy("vision.cameras.overview.source.port")
        is ConfigApplyPolicy.CAMERA_PIPELINE_RESTART
    )
    assert (
        config_apply_policy("turret.serial.port") is ConfigApplyPolicy.TURRET_RECONNECT
    )
    assert (
        config_apply_policy("turret.serial.baudrate")
        is ConfigApplyPolicy.CONTROLLED_SERIAL_TRANSITION
    )
    for path in (
        "turret.serial.response-timeout-ms",
        "turret.serial.max-retries",
        "turret.serial.inter-request-delay-ms",
    ):
        assert config_apply_policy(path) is ConfigApplyPolicy.TURRET_RECONNECT
    assert (
        config_apply_policy("turret.emulate-stm32")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )
    assert (
        config_apply_policy("turret.axes.x.microstep-divider")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )
    assert (
        config_apply_policy("turret.axes.x.max-relative-move-deg")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )
    assert (
        config_apply_policy("turret.axes.y.max-relative-move-deg")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )
    assert config_apply_policy("vision.camera-stale-timeout-ms") is None


@pytest.mark.parametrize(
    "path",
    [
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
        "aiming.aim-points.stereo-right.x-px",
        "aiming.aim-points.stereo-right.y-px",
        "ui.show-stereo-right-camera",
        "ui.aim-point-step-px",
        "ui.vt11.low-light-blur-mode",
        "ui.vt11.auto-select-candidate-on-first-click",
        "ui.vt11.candidate-click-tolerance-px",
        "ui.input.enabled",
        "ui.input.deadzone",
        "ui.input.full-max-speed-x-deg-s",
        "ui.input.bindings.left.binding-1.key",
        "ui.input.bindings.aim-point-left.binding-1.key",
    ],
)
def test_tracking_control_runtime_fields_are_dynamic(path: str) -> None:
    assert config_apply_policy(path) is ConfigApplyPolicy.DYNAMIC


def test_recording_directory_requires_application_restart() -> None:
    assert (
        config_apply_policy("recording.directory")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )


def test_tracking_control_unknown_fields_have_no_implicit_apply_policy() -> None:
    assert config_apply_policy("tracking-control.prediction.future-field") is None
    assert config_apply_policy("tracking-control.feed-forward.future-field") is None
    assert (
        config_apply_policy("tracking-control.velocity-estimator.future-field")
        is None
    )


def test_platform_motion_source_requires_application_restart() -> None:
    assert (
        config_apply_policy("tracking-control.platform-motion.source")
        is ConfigApplyPolicy.APPLICATION_RESTART
    )


def test_persistence_failure_does_not_publish_partial_runtime_update(
    tmp_path, monkeypatch
) -> None:
    from navmin.config.parser import ConfigPersistenceError

    path = tmp_path / "config.json"
    data = _valid_config()
    _write_json(path, data)
    manager = ConfigManager.load(path)
    before = manager.config
    before_update = manager.aiming_updates.get()

    changed = copy.deepcopy(data)
    changed["aiming"]["target-lost-timeout-ms"] = 600

    def fail_save(*args, **kwargs) -> None:
        raise ConfigPersistenceError("simulated persistence failure")

    monkeypatch.setattr("navmin.config.manager.save_config", fail_save)

    with pytest.raises(ConfigPersistenceError):
        manager.apply_runtime_update(changed, persist=True)

    assert manager.config == before
    assert manager.revision == 0
    assert manager.aiming_updates.get() == before_update


def test_atomic_replace_failure_preserves_existing_file(tmp_path, monkeypatch) -> None:
    from navmin.config.parser import ConfigPersistenceError

    path = tmp_path / "config.json"
    original = b"existing config bytes\n"
    path.write_bytes(original)
    config = parse_config(_valid_config())

    def fail_replace(source, destination) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("navmin.config.manager.os.replace", fail_replace)

    with pytest.raises(ConfigPersistenceError):
        save_config(path, config)

    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".config.json.*.tmp"))



def test_pid_integral_limits_are_optional_strict_and_round_trip() -> None:
    default_config = parse_config(_valid_config())
    default_mapping = config_to_mapping(default_config)["turret"]["controller"]
    assert "pid-integral-limit-x-deg-s" not in default_mapping
    assert "pid-integral-limit-y-deg-s" not in default_mapping

    data = _valid_config()
    data["turret"]["controller"]["pid-integral-limit-x-deg-s"] = 12.5
    data["turret"]["controller"]["pid-integral-limit-y-deg-s"] = 0.0
    config = parse_config(data)
    assert config.turret.controller.pid_integral_limit_x_deg_s == pytest.approx(12.5)
    assert config.turret.controller.pid_integral_limit_y_deg_s == 0.0
    mapping = config_to_mapping(config)["turret"]["controller"]
    assert mapping["pid-integral-limit-x-deg-s"] == pytest.approx(12.5)
    assert mapping["pid-integral-limit-y-deg-s"] == 0.0
    assert parse_config(config_to_mapping(config)) == config


@pytest.mark.parametrize("value", [-1, True, "1.0", float("inf")])
def test_pid_integral_limits_reject_invalid_values(value) -> None:
    data = _valid_config()
    data["turret"]["controller"]["pid-integral-limit-x-deg-s"] = value

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "turret.controller.pid-integral-limit-x-deg-s"

def test_platform_motion_video_latency_is_optional_strict_and_round_trips() -> None:
    default_config = parse_config(_valid_config())
    assert default_config.tracking_control.platform_motion.video_latency_ms == 0
    assert (
        "video-latency-ms"
        not in config_to_mapping(default_config)["tracking-control"]["platform-motion"]
    )

    data = _valid_config()
    data["tracking-control"]["platform-motion"]["video-latency-ms"] = 150
    config = parse_config(data)
    assert config.tracking_control.platform_motion.video_latency_ms == 150
    assert (
        config_to_mapping(config)["tracking-control"]["platform-motion"][
            "video-latency-ms"
        ]
        == 150
    )
    assert parse_config(config_to_mapping(config)) == config


@pytest.mark.parametrize("value", [-1, True, 1.5, "150"])
def test_platform_motion_video_latency_rejects_invalid_values(value) -> None:
    data = _valid_config()
    data["tracking-control"]["platform-motion"]["video-latency-ms"] = value

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config(data)

    assert exc_info.value.path == "tracking-control.platform-motion.video-latency-ms"


def test_platform_motion_video_latency_requires_application_restart() -> None:
    old = parse_config(_valid_config())
    data = _valid_config()
    data["tracking-control"]["platform-motion"]["video-latency-ms"] = 150
    new = parse_config(data)
    path = "tracking-control.platform-motion.video-latency-ms"

    assert path in changed_config_paths(old, new)
    assert config_apply_policy(path) is ConfigApplyPolicy.APPLICATION_RESTART


@pytest.mark.parametrize(
    "relative_path",
    (
        "config/navmin.json",
        "config/defaults/navmin.json",
        "config/day/navmin.json",
        "config/thermal/navmin.json",
    ),
)
def test_shipping_tracking_profiles_use_realistic_estimator_window(
    relative_path: str,
) -> None:
    config = load_config(Path(__file__).resolve().parents[1] / relative_path)

    estimator = config.tracking_control.velocity_estimator
    assert estimator.window_ms == 300
    assert estimator.min_samples == 4
    assert estimator.min_span_ms == 100
