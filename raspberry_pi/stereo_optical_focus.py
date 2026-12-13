#!/usr/bin/env python3
"""Drive a passive focus buzzer from trusted NavMin UDP frequency packets."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

MIN_FREQUENCY_HZ = 650
MAX_FREQUENCY_HZ = 2200
DEFAULT_PORT = 8893
DEFAULT_GPIO = 18
DEFAULT_DUTY_PERCENT = 12.0
DEFAULT_PULSE_MS = 180
CAMERA_SERVICE = {
    "stereo-left": "navmin-stereo-left-camera.service",
    "stereo-right": "navmin-stereo-right-camera.service",
}
CAMERA_PORT = {"stereo-left": 8889, "stereo-right": 8890}
_FLOAT_LIMITS = {
    "analogue_gain": (1.0, 16.0),
    "red_gain": (0.0, 32.0),
    "blue_gain": (0.0, 32.0),
    "brightness": (-1.0, 1.0),
    "contrast": (0.0, 32.0),
    "saturation": (0.0, 32.0),
    "sharpness": (0.0, 16.0),
}
_CHOICES = {
    "jpeg_encoder": ("auto", "hardware", "software"),
    "hardware_quality": ("very-low", "low", "medium", "high", "very-high"),
    "noise_reduction": (None, "off", "fast", "high-quality"),
    "awb_enabled": ("on", "off"),
}
_OPTIONAL_FLOATS = tuple(_FLOAT_LIMITS)
_SETTING_KEYS = frozenset((
    "fps", "rectification", "jpeg_encoder", "hardware_quality",
    "jpeg_quality", "noise_reduction", "exposure_us", "awb_enabled",
    *_OPTIONAL_FLOATS,
))


def _boot_ns() -> int:
    clock_id = getattr(time, "CLOCK_BOOTTIME", None)
    return time.clock_gettime_ns(clock_id) if clock_id is not None else time.monotonic_ns()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind-address", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--peer", default="192.168.137.1")
    parser.add_argument("--gpio", type=int, default=DEFAULT_GPIO)
    parser.add_argument("--duty-percent", type=float, default=DEFAULT_DUTY_PERCENT)
    parser.add_argument("--pulse-ms", type=int, default=DEFAULT_PULSE_MS)
    parser.add_argument("--camera-role", choices=tuple(CAMERA_SERVICE))
    return parser


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")
    if args.gpio < 0:
        parser.error("--gpio must be >= 0")
    if not 0.0 < args.duty_percent <= 100.0:
        parser.error("--duty-percent must be in (0, 100]")
    if args.pulse_ms <= 0:
        parser.error("--pulse-ms must be > 0")
    return args


def _decode_frequency(data: bytes) -> int | None:
    if not data or not data.isdigit():
        return None
    frequency_hz = int(data)
    if not MIN_FREQUENCY_HZ <= frequency_hz <= MAX_FREQUENCY_HZ:
        return None
    return frequency_hz


def _handle_datagram(
    lgpio_module,
    *,
    chip: int,
    gpio: int,
    peer: str,
    data: bytes,
    address: tuple[str, int],
    duty_percent: float,
    pulse_ms: int,
) -> bool:
    if address[0] != peer:
        return False
    frequency_hz = _decode_frequency(data)
    if frequency_hz is None:
        return False
    if lgpio_module.tx_busy(chip, gpio, lgpio_module.TX_PWM):
        return False
    pulse_cycles = max(1, round(frequency_hz * (pulse_ms / 1000.0)))
    lgpio_module.tx_pwm(
        chip,
        gpio,
        frequency_hz,
        duty_percent,
        pulse_cycles=pulse_cycles,
    )
    return True


def _camera_pid(role: str) -> int:
    service = CAMERA_SERVICE[role]
    result = subprocess.run(
        ["systemctl", "show", service, "-p", "MainPID", "--value"],
        check=True, capture_output=True, text=True, timeout=3,
    )
    pid = int(result.stdout.strip())
    if pid <= 0:
        raise RuntimeError(f"{service} is not running")
    return pid


def _read_camera_argv(role: str) -> list[str]:
    pid = _camera_pid(role)
    return [part.decode("utf-8") for part in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if part]


def _sensor_origin_ns(role: str) -> int:
    path = Path(f"/tmp/navmin-{role}-sensor-origin.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("pid") != _camera_pid(role):
        raise RuntimeError("camera sensor origin belongs to another service run")
    origin = payload.get("sensor_origin_ns")
    if type(origin) is not int or origin < 0:
        raise ValueError("camera sensor origin is invalid")
    return origin


def _argv_options(argv: list[str]) -> dict[str, str]:
    options = {}
    for index, token in enumerate(argv):
        if token.startswith("--") and index + 1 < len(argv):
            options[token[2:].replace("-", "_")] = argv[index + 1]
    return options


def _current_camera_settings(role: str) -> dict:
    opts = _argv_options(_read_camera_argv(role))
    if opts.get("host") != "192.168.137.1" or int(opts.get("port", 0)) != CAMERA_PORT[role]:
        raise RuntimeError("camera service endpoint does not match the fixed stereo mapping")
    result = {
        "fps": int(opts.get("fps", 20)),
        "rectification": "stereo_calibration" in opts,
        "jpeg_encoder": opts.get("jpeg_encoder", "auto"),
        "hardware_quality": opts.get("hardware_quality", "high"),
        "jpeg_quality": int(opts.get("jpeg_quality", 85)),
        "noise_reduction": opts.get("noise_reduction"),
        "exposure_us": int(opts["exposure_us"]) if "exposure_us" in opts else None,
        "awb_enabled": opts.get("awb_enabled", "on"),
        "width": int(opts.get("width", 1296)),
        "height": int(opts.get("height", 976)),
        "rotation": int(opts.get("rotation", 180)),
    }
    for key in _OPTIONAL_FLOATS:
        result[key] = float(opts[key]) if key in opts else None
    return result


def _validated_settings(current: dict, patch: dict) -> dict:
    if not isinstance(patch, dict) or not patch or set(patch) - _SETTING_KEYS:
        raise ValueError("settings contain unsupported or missing fields")
    result = dict(current)
    for key, value in patch.items():
        if key == "rectification":
            if not isinstance(value, bool):
                raise ValueError("rectification must be boolean")
        elif key == "fps":
            if type(value) is not int or not 1 <= value <= 60:
                raise ValueError("fps must be an integer in [1, 60]")
        elif key == "jpeg_quality":
            if type(value) is not int or not 1 <= value <= 100:
                raise ValueError("jpeg_quality must be an integer in [1, 100]")
        elif key == "exposure_us":
            if value is not None and (type(value) is not int or not 30 <= value <= 1_000_000):
                raise ValueError("exposure_us must be null or an integer in [30, 1000000]")
        elif key in _FLOAT_LIMITS:
            low, high = _FLOAT_LIMITS[key]
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high
            ):
                raise ValueError(f"{key} must be null or in [{low}, {high}]")
            if value is not None:
                value = float(value)
        elif key in _CHOICES and value not in _CHOICES[key]:
            raise ValueError(f"unsupported {key}")
        result[key] = value
    if (result["red_gain"] is None) != (result["blue_gain"] is None):
        raise ValueError("red_gain and blue_gain must both be set or both be automatic")
    if (result["exposure_us"] is None) != (result["analogue_gain"] is None):
        raise ValueError("manual exposure and analogue gain must be set together")
    if result["red_gain"] is not None and result["awb_enabled"] == "on":
        raise ValueError("manual colour gains require automatic white balance off")
    return result


def _camera_exec_start(role: str, settings: dict) -> str:
    # Every token is fixed or strictly validated above; no shell is invoked.
    tokens = [
        "/usr/bin/python3", "/opt/navmin/pi_camera_rtp_sender.py",
        "--host", "192.168.137.1", "--port", str(CAMERA_PORT[role]),
        "--width", str(settings["width"]), "--height", str(settings["height"]),
        "--fps", str(settings["fps"]), "--rotation", str(settings["rotation"]),
        "--jpeg-encoder", settings["jpeg_encoder"],
        "--hardware-quality", settings["hardware_quality"],
        "--jpeg-quality", str(settings["jpeg_quality"]),
        "--awb-enabled", settings["awb_enabled"],
        "--camera-role", role,
    ]
    if settings["rectification"]:
        tokens.extend(("--stereo-calibration", "/opt/navmin/stereo.json"))
    for key in ("noise_reduction", "exposure_us", *_OPTIONAL_FLOATS):
        value = settings[key]
        if value is not None:
            tokens.extend((f"--{key.replace('_', '-')}", str(value)))
    return " ".join(tokens)


def _run_privileged(*args: str) -> None:
    subprocess.run(["sudo", "-n", *args], check=True, capture_output=True, text=True, timeout=12)


def _apply_camera_settings(role: str, settings: dict) -> dict:
    service = CAMERA_SERVICE[role]
    override = Path(f"/etc/systemd/system/{service}.d/ui-camera-settings.conf")
    previous = override.read_bytes() if override.exists() else None
    content = f"[Service]\nExecStart=\nExecStart={_camera_exec_start(role, settings)}\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as file:
        file.write(content)
        candidate = file.name
    try:
        try:
            _run_privileged("mkdir", "-p", str(override.parent))
            _run_privileged("install", "-m", "644", candidate, str(override))
            _run_privileged("systemctl", "daemon-reload")
            _run_privileged("systemctl", "restart", service)
            time.sleep(2)
            actual = _current_camera_settings(role)
            if any(actual[key] != value for key, value in settings.items()):
                raise RuntimeError("camera did not apply requested settings")
            return actual
        except Exception:
            if previous is None:
                _run_privileged("rm", "-f", str(override))
            else:
                with tempfile.NamedTemporaryFile(delete=False) as backup:
                    backup.write(previous)
                    backup_path = backup.name
                try:
                    _run_privileged("install", "-m", "644", backup_path, str(override))
                finally:
                    os.unlink(backup_path)
            _run_privileged("systemctl", "daemon-reload")
            _run_privileged("systemctl", "restart", service)
            raise
    finally:
        os.unlink(candidate)


def _handle_settings_datagram(data: bytes, address: tuple[str, int], receiver, *, peer: str, role: str | None) -> None:
    if address[0] != peer or role is None or len(data) > 2048:
        return
    boot_receive_ns = _boot_ns()
    message = None
    try:
        message = json.loads(data)
        if not isinstance(message, dict) or message.get("v") != 1:
            return
        request_id = message.get("id")
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 64 or not request_id.isascii():
            return
        op = message.get("op")
        if op == "get":
            settings = _current_camera_settings(role)
        elif op == "set":
            current = _current_camera_settings(role)
            candidate = _validated_settings(current, message.get("settings"))
            settings = current if candidate == current else _apply_camera_settings(role, candidate)
        elif op == "clock":
            origin_ns = _sensor_origin_ns(role)
            response = {
                "v": 1, "id": request_id, "ok": True,
                "clock": {
                    "boot_receive_ns": boot_receive_ns,
                    "boot_send_ns": _boot_ns(),
                    "sensor_origin_ns": origin_ns,
                },
            }
        else:
            raise ValueError("unsupported operation")
        if op != "clock":
            response = {"v": 1, "id": request_id, "ok": True, "settings": settings}
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        response = {"v": 1, "id": message.get("id") if isinstance(message, dict) else None, "ok": False, "error": str(exc)[:300]}
    receiver.sendto(json.dumps(response, separators=(",", ":")).encode("utf-8"), address)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    import lgpio

    chip = lgpio.gpiochip_open(0)
    try:
        lgpio.gpio_claim_output(chip, args.gpio, 0)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind((args.bind_address, args.port))
            while True:
                data, address = receiver.recvfrom(2049)
                if data.isdigit():
                    _handle_datagram(
                        lgpio, chip=chip, gpio=args.gpio, peer=args.peer,
                        data=data, address=address, duty_percent=args.duty_percent,
                        pulse_ms=args.pulse_ms,
                    )
                else:
                    _handle_settings_datagram(
                        data, address, receiver, peer=args.peer, role=args.camera_role,
                    )
    finally:
        lgpio.gpiochip_close(chip)


if __name__ == "__main__":
    raise SystemExit(main())
