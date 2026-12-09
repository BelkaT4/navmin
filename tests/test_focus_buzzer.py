from __future__ import annotations

import socket

import cv2
import numpy as np
import pytest

from navmin.contracts import CameraRole, FramePacket
from navmin.vision.focus_buzzer import (
    FocusBuzzerFeedbackSink,
    FocusBuzzerTransport,
    FocusBuzzerTransportConfig,
)
from navmin.vision.focus_feedback import (
    FocusFeedbackMode,
    FocusFeedbackRuntime,
    FocusFeedbackSample,
)


class _FakeSocket:
    def __init__(self, *, fail_send: bool = False) -> None:
        self.fail_send = fail_send
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.closed = False

    def sendto(self, data: bytes, address: tuple[str, int]) -> int:
        if self.fail_send:
            raise OSError("forced UDP failure")
        self.sent.append((data, address))
        return len(data)

    def close(self) -> None:
        self.closed = True


class _SocketFactory:
    def __init__(self, fake_socket: _FakeSocket) -> None:
        self.fake_socket = fake_socket
        self.calls: list[tuple[int, int]] = []

    def __call__(self, family: int, kind: int) -> _FakeSocket:
        self.calls.append((family, kind))
        return self.fake_socket


def _sample(camera: CameraRole, frequency_hz: float, *, frame_id: int = 0) -> FocusFeedbackSample:
    return FocusFeedbackSample(
        session_id=1,
        camera=camera,
        generation=1,
        frame_id=frame_id,
        receive_timestamp_ns=1_000_000_000 + frame_id * 50_000_000,
        raw_score=100.0,
        smoothed_score=100.0,
        best_score=100.0,
        relative_score=1.0,
        frequency_hz=frequency_hz,
    )


def _image(size: int = 96) -> np.ndarray:
    y, x = np.indices((size, size))
    gray = (((x // 4) + (y // 4)) % 2 * 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _frame(camera: CameraRole, frame_id: int) -> FramePacket:
    return FramePacket(
        camera=camera,
        generation=1,
        frame_id=frame_id,
        capture_id=frame_id,
        receive_timestamp_ns=1_000_000_000 + frame_id * 50_000_000,
        image=_image(),
    )


def test_focus_buzzer_transport_default_mapping_matches_stereo_hardware() -> None:
    fake_socket = _FakeSocket()
    factory = _SocketFactory(fake_socket)
    transport = FocusBuzzerTransport(socket_factory=factory)

    assert transport.send_sample(_sample(CameraRole.STEREO_LEFT, 1234.4))
    assert transport.send_sample(_sample(CameraRole.STEREO_RIGHT, 2199.6, frame_id=1))

    assert factory.calls == [(socket.AF_INET, socket.SOCK_DGRAM)]
    assert fake_socket.sent == [
        (b"1234", ("192.168.137.4", 8893)),
        (b"2200", ("192.168.137.3", 8893)),
    ]


def test_focus_buzzer_transport_sends_every_sample_even_when_frequency_is_unchanged() -> None:
    fake_socket = _FakeSocket()
    transport = FocusBuzzerTransport(socket_factory=_SocketFactory(fake_socket))

    for frame_id in range(3):
        assert transport.send_sample(
            _sample(CameraRole.STEREO_LEFT, 1500.0, frame_id=frame_id)
        )

    assert fake_socket.sent == [
        (b"1500", ("192.168.137.4", 8893)),
        (b"1500", ("192.168.137.4", 8893)),
        (b"1500", ("192.168.137.4", 8893)),
    ]


def test_focus_buzzer_transport_has_no_zero_or_stop_packet_on_close() -> None:
    fake_socket = _FakeSocket()
    transport = FocusBuzzerTransport(socket_factory=_SocketFactory(fake_socket))
    transport.send_sample(_sample(CameraRole.STEREO_LEFT, 650.0))

    transport.close()
    transport.close()

    assert fake_socket.sent == [(b"650", ("192.168.137.4", 8893))]
    assert fake_socket.closed
    assert not transport.send_sample(_sample(CameraRole.STEREO_LEFT, 1000.0, frame_id=1))


def test_focus_buzzer_transport_ignores_frequency_outside_receiver_contract() -> None:
    fake_socket = _FakeSocket()
    transport = FocusBuzzerTransport(socket_factory=_SocketFactory(fake_socket))

    assert not transport.send_sample(_sample(CameraRole.STEREO_LEFT, 649.0))
    assert not transport.send_sample(_sample(CameraRole.STEREO_RIGHT, 2201.0))
    assert fake_socket.sent == []


def test_focus_buzzer_udp_failure_is_best_effort_and_does_not_raise() -> None:
    fake_socket = _FakeSocket(fail_send=True)
    transport = FocusBuzzerTransport(socket_factory=_SocketFactory(fake_socket))

    assert not transport.send_sample(_sample(CameraRole.STEREO_LEFT, 1200.0))
    assert not transport.send_sample(_sample(CameraRole.STEREO_LEFT, 1200.0, frame_id=1))


def test_focus_buzzer_feedback_sink_emits_only_for_active_focus_camera() -> None:
    fake_socket = _FakeSocket()
    transport = FocusBuzzerTransport(socket_factory=_SocketFactory(fake_socket))
    runtime = FocusFeedbackRuntime()
    sink = FocusBuzzerFeedbackSink(runtime, transport)

    sink.on_corrected_frame(_frame(CameraRole.STEREO_LEFT, 0))
    assert fake_socket.sent == []

    runtime.set_mode(FocusFeedbackMode.LEFT)
    sink.on_corrected_frame(_frame(CameraRole.STEREO_RIGHT, 0))
    sink.on_corrected_frame(_frame(CameraRole.STEREO_LEFT, 0))
    sink.on_corrected_frame(_frame(CameraRole.STEREO_LEFT, 1))
    assert len(fake_socket.sent) == 2
    assert all(endpoint == ("192.168.137.4", 8893) for _, endpoint in fake_socket.sent)

    runtime.set_mode(FocusFeedbackMode.OFF)
    sink.on_corrected_frame(_frame(CameraRole.STEREO_LEFT, 2))
    assert len(fake_socket.sent) == 2


def test_focus_buzzer_transport_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="port"):
        FocusBuzzerTransportConfig(port=0)
    with pytest.raises(ValueError, match="min_frequency"):
        FocusBuzzerTransportConfig(min_frequency_hz=0)
    with pytest.raises(ValueError, match="max_frequency"):
        FocusBuzzerTransportConfig(min_frequency_hz=2200, max_frequency_hz=2200)
