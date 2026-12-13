from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from navmin.contracts import CameraRole
from navmin.vision import pi_camera_settings as pc_settings
from navmin.vision.pipeline import VisionPipeline

FOCUS_PATH = Path(__file__).resolve().parents[1] / "raspberry_pi" / "stereo_optical_focus.py"


def _focus_module():
    spec = importlib.util.spec_from_file_location("pi_focus_settings_test", FOCUS_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _settings() -> dict:
    return {
        "fps": 20, "rectification": True, "jpeg_encoder": "hardware",
        "hardware_quality": "high", "jpeg_quality": 85,
        "noise_reduction": None, "exposure_us": None, "awb_enabled": "on",
        "width": 1296, "height": 976, "rotation": 180,
        "analogue_gain": None, "red_gain": None, "blue_gain": None,
        "brightness": None, "contrast": None, "saturation": None,
        "sharpness": None,
    }


def test_pi_settings_validate_bounds_and_preserve_fixed_geometry() -> None:
    focus = _focus_module()
    current = _settings()
    actual = focus._validated_settings(current, {
        "fps": 60, "rectification": False, "exposure_us": 5000,
        "analogue_gain": 2.5,
    })
    assert actual["fps"] == 60
    assert actual["width"] == 1296
    assert actual["height"] == 976
    assert "--stereo-calibration" not in focus._camera_exec_start("stereo-left", actual)
    assert "--exposure-us 5000" in focus._camera_exec_start("stereo-left", actual)
    for patch in ({"fps": 61}, {"width": 640}, {"rectification": 1}, {"red_gain": 2.0}):
        with pytest.raises(ValueError):
            focus._validated_settings(current, patch)


class _Receiver:
    def __init__(self) -> None:
        self.sent = []

    def sendto(self, data, address):
        self.sent.append((json.loads(data), address))


def test_pi_settings_udp_get_set_and_peer_filter(monkeypatch) -> None:
    focus = _focus_module()
    receiver = _Receiver()
    applied = []
    monkeypatch.setattr(focus, "_current_camera_settings", lambda _role: _settings())
    monkeypatch.setattr(focus, "_apply_camera_settings", lambda role, settings: applied.append((role, settings)) or settings)
    address = ("192.168.137.1", 50123)
    request = {"v": 1, "id": "abc", "op": "set", "settings": {"fps": 30}}
    focus._handle_settings_datagram(json.dumps(request).encode(), address, receiver, peer="192.168.137.1", role="stereo-left")
    assert applied[0][1]["fps"] == 30
    assert receiver.sent[0][0]["ok"] is True
    assert receiver.sent[0][0]["settings"]["fps"] == 30
    focus._handle_settings_datagram(json.dumps(request).encode(), ("192.168.137.99", 50123), receiver, peer="192.168.137.1", role="stereo-left")
    assert len(receiver.sent) == 1
    focus._handle_settings_datagram(b"1000", address, receiver, peer="192.168.137.1", role="stereo-left")
    assert len(applied) == 1


def test_pi_clock_reply_contains_sensor_origin_and_boot_exchange(monkeypatch) -> None:
    focus = _focus_module()
    receiver = _Receiver()
    ticks = iter((1_000_000, 1_100_000))
    monkeypatch.setattr(focus, "_boot_ns", lambda: next(ticks))
    monkeypatch.setattr(focus, "_sensor_origin_ns", lambda _role: 900_000)
    request = {"v": 1, "id": "clock-1", "op": "clock"}
    focus._handle_settings_datagram(
        json.dumps(request).encode(), ("192.168.137.1", 50123), receiver,
        peer="192.168.137.1", role="stereo-left",
    )
    response = receiver.sent[-1][0]
    assert response["clock"] == {
        "boot_receive_ns": 1_000_000,
        "boot_send_ns": 1_100_000,
        "sensor_origin_ns": 900_000,
    }


class _FakeSocket:
    def __init__(self):
        self.request = None
        self.endpoint = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def settimeout(self, _seconds):
        pass

    def sendto(self, data, endpoint):
        self.request = json.loads(data)
        self.endpoint = endpoint

    def recvfrom(self, _size):
        response = {"v": 1, "id": self.request["id"], "ok": True, "settings": _settings()}
        return json.dumps(response).encode(), self.endpoint


def test_pc_settings_client_uses_buzzer_endpoint_and_confirms_response() -> None:
    fake = _FakeSocket()
    client = pc_settings.PiCameraSettingsClient(socket_factory=lambda *_args: fake)
    result = client.get(CameraRole.STEREO_LEFT)
    assert result["fps"] == 20
    assert fake.endpoint == ("192.168.137.4", 8893)
    assert fake.request["op"] == "get"


def test_pc_controller_pauses_before_change_and_resumes_with_matching_corrector(monkeypatch) -> None:
    events = []
    pipeline = SimpleNamespace(
        pause_for_camera_settings=lambda: events.append("pause"),
        resume_after_camera_settings=lambda corrector: events.append(("resume", corrector)),
    )
    worker = SimpleNamespace(pipeline=pipeline)
    raw_corrector = object()
    monkeypatch.setattr(pc_settings, "stereo_left_corrector", lambda _cal: raw_corrector)
    client = SimpleNamespace(
        set=lambda _camera, _patch: events.append("set") or {**_settings(), "rectification": False},
        get=lambda _camera: {**_settings(), "rectification": False},
    )
    controller = pc_settings.PiCameraSettingsController(
        workers={CameraRole.STEREO_LEFT: worker},
        calibration=object(),
        rectification={CameraRole.STEREO_LEFT: True},
        persist_rectification=lambda _camera, value: events.append(("persist", value)),
        client=client,
    )
    result = controller.set(CameraRole.STEREO_LEFT, {"rectification": False})
    assert result["rectification"] is False
    assert events == ["pause", "set", ("resume", raw_corrector), ("persist", False)]


def test_pipeline_settings_pause_starts_new_generation_with_new_mapping() -> None:
    old = SimpleNamespace(camera_model=object())
    new = SimpleNamespace(camera_model=object())
    pipeline = VisionPipeline(camera=CameraRole.STEREO_LEFT, corrector=old)
    first = pipeline.start()
    pipeline.pause_for_camera_settings()
    assert pipeline.process_latest() is None
    pipeline.resume_after_camera_settings(new)
    assert pipeline.generation == first.generation + 1
    pipeline.session_barriers.receive_nowait()
    assert pipeline.session_barriers.receive_nowait().camera_model is new.camera_model


def test_pi_settings_page_collects_exposure_gain_and_correction(monkeypatch) -> None:
    from PyQt6.QtWidgets import QApplication

    from navmin.ui.pi_camera_settings_page import PiCameraSettingsPage

    app = QApplication.instance() or QApplication([])
    page = PiCameraSettingsPage(
        SimpleNamespace(), available_cameras={CameraRole.STEREO_LEFT},
    )
    values = _settings()
    page._values[CameraRole.STEREO_LEFT] = values
    page._show(values)
    page._set_busy(False)
    page.fps.setValue(30)
    page.rectification.setChecked(False)
    page.auto_exposure.setChecked(False)
    page.exposure_us.setValue(5000)
    page.auto_gain.setChecked(False)
    page.analogue_gain.setValue(2.0)
    calls = []
    monkeypatch.setattr(page, "_run", lambda op, role, patch: calls.append((op, role, patch)))
    page.apply()
    assert calls[0][0:2] == ("set", CameraRole.STEREO_LEFT)
    assert calls[0][2]["fps"] == 30
    assert calls[0][2]["rectification"] is False
    assert calls[0][2]["exposure_us"] == 5000
    assert calls[0][2]["analogue_gain"] == 2.0
    page.close()
    assert app is not None
