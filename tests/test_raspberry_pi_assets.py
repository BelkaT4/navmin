from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RASPBERRY_ROOT = REPO_ROOT / "raspberry_pi"
SENDER_PATH = RASPBERRY_ROOT / "pi_camera_rtp_sender.py"
FOCUS_BUZZER_PATH = RASPBERRY_ROOT / "stereo_optical_focus.py"
SYSTEMD_ROOT = RASPBERRY_ROOT / "systemd"


def _load_focus_buzzer_module():
    spec = importlib.util.spec_from_file_location("navmin_pi_focus_buzzer", FOCUS_BUZZER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    assert args.hardware_quality == "high"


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



def test_raspberry_camera_sender_hardware_format_supports_preencode_rectification() -> None:
    sender = _load_sender_module()

    assert sender._hardware_stream_format(None) == "YUV420"
    assert sender._hardware_stream_format((object(), object())) == "RGB888"


def test_raspberry_camera_sender_hardware_path_rectifies_before_encoding() -> None:
    source = SENDER_PATH.read_text(encoding="utf-8")

    assert 'with MappedArray(request, "main") as mapped:' in source
    assert "_rectify_frame_in_place(mapped.array, rectify_maps, scratch)" in source
    assert "camera.pre_callback = rectify_before_encode" in source

@pytest.mark.parametrize(
    ("service_name", "user", "port", "extra_args"),
    (
        (
            "navmin-overview-camera.service",
            "pi",
            8888,
            (
                "--rotation 0 --jpeg-encoder hardware --hardware-quality high "
                "--overview-calibration /opt/navmin/overview.json"
            ),
        ),
        (
            "navmin-stereo-left-camera.service",
            "pi1",
            8889,
            (
                "--rotation 180 --jpeg-encoder hardware --hardware-quality high "
                "--stereo-calibration /opt/navmin/stereo.json --camera-role stereo-left"
            ),
        ),
        (
            "navmin-stereo-right-camera.service",
            "pi2",
            8890,
            (
                "--rotation 180 --jpeg-encoder hardware --hardware-quality high "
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
        # The live Pi settings menu persists this flag, so either mode is valid.
        assert isinstance(source.get("frames-already-corrected", False), bool)


@pytest.mark.parametrize(
    ("payload", "expected"),
    (
        (b"650", 650),
        (b"2200", 2200),
        (b"649", None),
        (b"2201", None),
        (b"0", None),
        (b"STOP", None),
        (b"1200\n", None),
        (b"", None),
    ),
)
def test_raspberry_focus_buzzer_accepts_only_bounded_ascii_frequency(
    payload: bytes,
    expected: int | None,
) -> None:
    focus = _load_focus_buzzer_module()

    assert focus._decode_frequency(payload) == expected


@pytest.mark.parametrize(
    ("service_name", "user"),
    (
        ("navmin-stereo-left-focus-buzzer.service", "pi1"),
        ("navmin-stereo-right-focus-buzzer.service", "pi2"),
    ),
)
def test_raspberry_focus_buzzer_services_match_hardware_contract(
    service_name: str,
    user: str,
) -> None:
    unit = (SYSTEMD_ROOT / service_name).read_text(encoding="utf-8")

    assert f"User={user}" in unit
    assert "SupplementaryGroups=gpio" in unit
    assert "/opt/navmin/stereo_optical_focus.py" in unit
    assert "--peer 192.168.137.1" in unit
    assert "--port 8893" in unit
    assert "--gpio 18" in unit
    assert "--duty-percent 12" in unit
    assert "--pulse-ms 180" in unit


def test_raspberry_focus_buzzer_script_is_executable() -> None:
    if os.name == "nt":
        pytest.skip("Windows does not expose POSIX executable file mode")
    assert FOCUS_BUZZER_PATH.stat().st_mode & 0o111


class _FakeLgpio:
    TX_PWM = 7

    def __init__(self, *, busy: bool = False) -> None:
        self.busy = busy
        self.calls: list[tuple[int, int, int, float, int]] = []

    def tx_busy(self, chip: int, gpio: int, kind: int) -> bool:
        assert kind == self.TX_PWM
        return self.busy

    def tx_pwm(
        self,
        chip: int,
        gpio: int,
        frequency_hz: int,
        duty_percent: float,
        *,
        pulse_cycles: int,
    ) -> None:
        self.calls.append(
            (chip, gpio, frequency_hz, duty_percent, pulse_cycles)
        )


def test_raspberry_focus_buzzer_executes_valid_peer_frequency_for_180_ms() -> None:
    focus = _load_focus_buzzer_module()
    lgpio = _FakeLgpio()

    accepted = focus._handle_datagram(
        lgpio,
        chip=3,
        gpio=18,
        peer="192.168.137.1",
        data=b"1000",
        address=("192.168.137.1", 54321),
        duty_percent=12.0,
        pulse_ms=180,
    )

    assert accepted
    assert lgpio.calls == [(3, 18, 1000, 12.0, 180)]


@pytest.mark.parametrize(
    ("peer", "payload", "busy"),
    (
        ("192.168.137.99", b"1000", False),
        ("192.168.137.1", b"0", False),
        ("192.168.137.1", b"1000", True),
    ),
)
def test_raspberry_focus_buzzer_ignores_wrong_peer_invalid_or_busy(
    peer: str,
    payload: bytes,
    busy: bool,
) -> None:
    focus = _load_focus_buzzer_module()
    lgpio = _FakeLgpio(busy=busy)

    accepted = focus._handle_datagram(
        lgpio,
        chip=3,
        gpio=18,
        peer="192.168.137.1",
        data=payload,
        address=(peer, 54321),
        duty_percent=12.0,
        pulse_ms=180,
    )

    assert not accepted
    assert lgpio.calls == []


def test_overview_gy85_service_matches_hardware_contract() -> None:
    unit = (SYSTEMD_ROOT / "navmin-overview-gy85.service").read_text(encoding="utf-8")

    assert "User=pi" in unit
    assert "SupplementaryGroups=i2c" in unit
    assert "WorkingDirectory=/opt/navmin" in unit
    assert "/usr/bin/python3 /opt/navmin/send_gy85_udp.py" in unit
    assert "--host 192.168.137.1" in unit
    assert "--port 8891" in unit
    assert "--bus 1" in unit
    assert "Restart=on-failure" in unit


def test_production_imu_config_enables_and_pins_overview_gy85_source() -> None:
    config_path = REPO_ROOT / "config" / "navmin.json"
    data = json.loads(config_path.read_text(encoding="utf-8"))

    imu = data["imu"]
    assert imu["enabled"] is True
    assert imu["bind-address"] == "0.0.0.0"
    assert imu["port"] == 8891
    assert imu["expected-source"] == "192.168.137.2"
    assert imu["calibration-file"] == "calibration/imu.json"
