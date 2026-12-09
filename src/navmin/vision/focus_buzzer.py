"""UDP transport from optical focus samples to Raspberry Pi buzzers."""

from __future__ import annotations

import logging
import socket
from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from navmin.contracts import CameraRole, CameraSessionStarted, FramePacket
from navmin.vision.focus_feedback import FocusFeedbackRuntime, FocusFeedbackSample

LOGGER = logging.getLogger(__name__)


class _DatagramSocket(Protocol):
    def sendto(self, data: bytes, address: tuple[str, int]) -> int: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class FocusBuzzerTransportConfig:
    """Fixed hardware mapping for the two stereo focus buzzers."""

    stereo_left_host: str = "192.168.137.4"
    stereo_right_host: str = "192.168.137.3"
    port: int = 8893
    min_frequency_hz: int = 650
    max_frequency_hz: int = 2200

    def __post_init__(self) -> None:
        for name in ("stereo_left_host", "stereo_right_host"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string")
            if not value:
                raise ValueError(f"{name} must not be empty")
        if isinstance(self.port, bool) or not isinstance(self.port, int):
            raise TypeError("port must be an integer")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be in [1, 65535]")
        for name in ("min_frequency_hz", "max_frequency_hz"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if self.min_frequency_hz <= 0:
            raise ValueError("min_frequency_hz must be > 0")
        if self.max_frequency_hz <= self.min_frequency_hz:
            raise ValueError("max_frequency_hz must be > min_frequency_hz")


class FocusBuzzerTransport:
    """Best-effort UDP sender; one datagram is emitted for every focus sample."""

    def __init__(
        self,
        config: FocusBuzzerTransportConfig | None = None,
        *,
        socket_factory=socket.socket,
    ) -> None:
        self.config = config or FocusBuzzerTransportConfig()
        if not isinstance(self.config, FocusBuzzerTransportConfig):
            raise TypeError("config must be FocusBuzzerTransportConfig")
        self._socket_factory = socket_factory
        self._socket: _DatagramSocket | None = None
        self._closed = False
        self._error_reported = False

    def send_sample(self, sample: FocusFeedbackSample) -> bool:
        if not isinstance(sample, FocusFeedbackSample):
            raise TypeError("sample must be FocusFeedbackSample")
        if self._closed:
            return False
        endpoint = self._endpoint_for_camera(sample.camera)
        if endpoint is None:
            return False
        frequency = float(sample.frequency_hz)
        if not isfinite(frequency):
            LOGGER.warning("Focus buzzer sample ignored: frequency is not finite")
            return False
        frequency_hz = round(frequency)
        if not (
            self.config.min_frequency_hz
            <= frequency_hz
            <= self.config.max_frequency_hz
        ):
            LOGGER.warning(
                "Focus buzzer sample ignored camera=%s frequency_hz=%d",
                sample.camera.value,
                frequency_hz,
            )
            return False
        payload = str(frequency_hz).encode("ascii")
        try:
            sender = self._ensure_socket()
            sender.sendto(payload, endpoint)
        except OSError as error:
            if not self._error_reported:
                LOGGER.warning(
                    "Focus buzzer UDP send failed camera=%s endpoint=%s:%d: %s",
                    sample.camera.value,
                    endpoint[0],
                    endpoint[1],
                    error,
                )
                self._error_reported = True
            return False
        self._error_reported = False
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        sender = self._socket
        self._socket = None
        if sender is None:
            return
        try:
            sender.close()
        except OSError as error:
            LOGGER.warning("Focus buzzer UDP socket close failed: %s", error)

    def _ensure_socket(self) -> _DatagramSocket:
        if self._socket is None:
            self._socket = self._socket_factory(socket.AF_INET, socket.SOCK_DGRAM)
        return self._socket

    def _endpoint_for_camera(self, camera: CameraRole) -> tuple[str, int] | None:
        if camera is CameraRole.STEREO_LEFT:
            return (self.config.stereo_left_host, self.config.port)
        if camera is CameraRole.STEREO_RIGHT:
            return (self.config.stereo_right_host, self.config.port)
        return None


class FocusBuzzerFeedbackSink:
    """Bridge corrected stereo frames through focus scoring into UDP transport."""

    def __init__(
        self,
        runtime: FocusFeedbackRuntime,
        transport: FocusBuzzerTransport,
    ) -> None:
        if not isinstance(runtime, FocusFeedbackRuntime):
            raise TypeError("runtime must be FocusFeedbackRuntime")
        if not isinstance(transport, FocusBuzzerTransport):
            raise TypeError("transport must be FocusBuzzerTransport")
        self._runtime = runtime
        self._transport = transport

    def on_camera_session_started(self, session: CameraSessionStarted) -> None:
        self._runtime.on_camera_session_started(session)

    def on_corrected_frame(self, frame: FramePacket) -> None:
        sample = self._runtime.on_corrected_frame(frame)
        if sample is not None:
            self._transport.send_sample(sample)


__all__ = [
    "FocusBuzzerFeedbackSink",
    "FocusBuzzerTransport",
    "FocusBuzzerTransportConfig",
]
