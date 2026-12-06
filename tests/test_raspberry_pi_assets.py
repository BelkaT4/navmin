from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RASPBERRY_ROOT = REPO_ROOT / "raspberry_pi"
SENDER_PATH = RASPBERRY_ROOT / "pi_camera_rtp_sender.py"
SYSTEMD_ROOT = RASPBERRY_ROOT / "systemd"


def _load_sender_module():
    spec = importlib.util.spec_from_file_location("navmin_pi_camera_sender", SENDER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_raspberry_camera_sender_defaults_match_live_camera_geometry() -> None:
    sender = _load_sender_module()

    args = sender._parse_args(["--host", "192.168.137.1", "--port", "8888"])

    assert args.width == 1296
    assert args.height == 976
    assert args.fps == 20
    assert args.rotation == 0


@pytest.mark.parametrize(
    "argv",
    (
        [
            "--host",
            "192.168.137.1",
            "--port",
            "8889",
            "--stereo-calibration",
            "stereo.json",
        ],
        [
            "--host",
            "192.168.137.1",
            "--port",
            "8889",
            "--camera-role",
            "stereo-left",
        ],
        [
            "--host",
            "192.168.137.1",
            "--port",
            "8889",
            "--overview-calibration",
            "overview.json",
            "--stereo-calibration",
            "stereo.json",
            "--camera-role",
            "stereo-left",
        ],
    ),
)
def test_raspberry_camera_sender_rejects_incomplete_calibration_selection(
    argv: list[str],
) -> None:
    sender = _load_sender_module()

    with pytest.raises(SystemExit, match="2"):
        sender._parse_args(argv)


@pytest.mark.parametrize("role", ("stereo-left", "stereo-right"))
def test_raspberry_camera_sender_builds_stereo_rectification_maps(role: str) -> None:
    sender = _load_sender_module()
    calibration = REPO_ROOT / "config" / "calibration" / "stereo.json"
    args = sender._parse_args(
        [
            "--host",
            "192.168.137.1",
            "--port",
            "8889",
            "--stereo-calibration",
            str(calibration),
            "--camera-role",
            role,
        ]
    )

    map1, map2 = sender._load_rectify_maps(args)

    assert map1.shape[:2] == (976, 1296)
    assert map2.shape[:2] == (976, 1296)


def test_raspberry_camera_sender_builds_overview_correction_maps() -> None:
    sender = _load_sender_module()
    calibration = REPO_ROOT / "config" / "calibration" / "overview_day.json"
    args = sender._parse_args(
        [
            "--host",
            "192.168.137.1",
            "--port",
            "8888",
            "--overview-calibration",
            str(calibration),
        ]
    )

    map1, map2 = sender._load_rectify_maps(args)

    assert map1.shape[:2] == (976, 1296)
    assert map2.shape[:2] == (976, 1296)


def test_raspberry_camera_sender_rejects_calibration_resolution_mismatch() -> None:
    sender = _load_sender_module()
    calibration = REPO_ROOT / "config" / "calibration" / "overview_day.json"
    args = sender._parse_args(
        [
            "--host",
            "192.168.137.1",
            "--port",
            "8888",
            "--width",
            "640",
            "--height",
            "480",
            "--overview-calibration",
            str(calibration),
        ]
    )

    with pytest.raises(ValueError, match="does not match overview calibration"):
        sender._load_rectify_maps(args)


@pytest.mark.parametrize(
    ("service_name", "user", "port", "extra_args"),
    (
        (
            "navmin-overview-camera.service",
            "pi",
            8888,
            (
                "--rotation 0 --jpeg-encoder software --jpeg-quality 90 "
                "--overview-calibration /opt/navmin/overview.json"
            ),
        ),
        (
            "navmin-stereo-left-camera.service",
            "pi1",
            8889,
            (
                "--rotation 180 --jpeg-encoder software --jpeg-quality 90 "
                "--stereo-calibration /opt/navmin/stereo.json --camera-role stereo-left"
            ),
        ),
        (
            "navmin-stereo-right-camera.service",
            "pi2",
            8890,
            (
                "--rotation 180 --jpeg-encoder software --jpeg-quality 90 "
                "--stereo-calibration /opt/navmin/stereo.json --camera-role stereo-right"
            ),
        ),
    ),
)
def test_raspberry_camera_services_match_hardware_mapping(
    service_name: str,
    user: str,
    port: int,
    extra_args: str,
) -> None:
    unit = (SYSTEMD_ROOT / service_name).read_text(encoding="utf-8")

    assert f"User={user}" in unit
    assert "--host 192.168.137.1" in unit
    assert f"--port {port}" in unit
    assert "--width 1296 --height 976 --fps 20" in unit
    assert extra_args in unit


def test_production_raspberry_camera_config_uses_sensor_rtp_pts() -> None:
    config_path = REPO_ROOT / "config" / "navmin.json"
    data = json.loads(config_path.read_text(encoding="utf-8"))

    cameras = data["vision"]["cameras"]
    for name in ("overview", "stereo-left", "stereo-right"):
        source = cameras[name]["source"]
        assert source["type"] == "rtp-jpeg"
        assert source["timestamp-mode"] == "sensor-rtp-pts"
