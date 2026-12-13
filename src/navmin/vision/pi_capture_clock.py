"""Map Raspberry Pi sensor start timestamps into the PC monotonic clock."""

from __future__ import annotations

import json
import secrets
import socket
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns
from typing import ClassVar

from navmin.contracts import CameraRole


@dataclass(frozen=True, slots=True)
class CaptureClockSample:
    sensor_origin_ns: int
    boot_to_pc_offset_ns: int
    uncertainty_ns: int
    observed_pc_ns: int


class PiCaptureClock:
    """Use a bounded two-way clock exchange; never infer offset from video arrival."""

    ENDPOINTS: ClassVar[dict[CameraRole, tuple[str, int]]] = {
        CameraRole.STEREO_LEFT: ("192.168.137.4", 8893),
        CameraRole.STEREO_RIGHT: ("192.168.137.3", 8893),
    }

    def __init__(
        self,
        camera: CameraRole,
        *,
        timeout_s: float = 0.4,
        max_uncertainty_ns: int = 5_000_000,
        max_age_ns: int = 15_000_000_000,
        clock_ns=perf_counter_ns,
        socket_factory=socket.socket,
    ) -> None:
        if camera not in self.ENDPOINTS:
            raise ValueError("capture clock is only available for stereo cameras")
        self.camera = camera
        self._endpoint = self.ENDPOINTS[camera]
        self._timeout_s = timeout_s
        self._max_uncertainty_ns = max_uncertainty_ns
        self._max_age_ns = max_age_ns
        self._clock_ns = clock_ns
        self._socket_factory = socket_factory
        self._lock = Lock()
        self._sample: CaptureClockSample | None = None

    @property
    def sample(self) -> CaptureClockSample | None:
        with self._lock:
            return self._sample

    def invalidate(self) -> None:
        with self._lock:
            self._sample = None

    def refresh(self, *, attempts: int = 3) -> CaptureClockSample:
        candidates = []
        last_error: OSError | ValueError | TypeError | None = None
        for _ in range(attempts):
            try:
                candidates.append(self._exchange())
            except (OSError, ValueError, TypeError) as exc:
                last_error = exc
        if not candidates:
            self.invalidate()
            raise ValueError(f"Pi clock exchange failed: {last_error}") from last_error
        if len({item.sensor_origin_ns for item in candidates}) != 1:
            self.invalidate()
            raise ValueError("Pi camera restarted during clock exchange")
        selected = min(candidates, key=lambda item: item.uncertainty_ns)
        if selected.uncertainty_ns > self._max_uncertainty_ns:
            self.invalidate()
            raise ValueError("Pi clock exchange is too uncertain for stereo capture pairing")
        with self._lock:
            self._sample = selected
        return selected

    def map_pts(self, pts_ns: int, receive_pc_ns: int) -> tuple[int, int] | None:
        with self._lock:
            sample = self._sample
        if sample is None:
            return None
        age_ns = max(0, self._clock_ns() - sample.observed_pc_ns)
        if age_ns > self._max_age_ns:
            return None
        uncertainty_ns = sample.uncertainty_ns + age_ns // 5_000  # 200 ppm drift bound.
        if uncertainty_ns > self._max_uncertainty_ns:
            return None
        capture_pc_ns = sample.sensor_origin_ns + pts_ns + sample.boot_to_pc_offset_ns
        if capture_pc_ns > receive_pc_ns + uncertainty_ns:
            return None
        if receive_pc_ns - capture_pc_ns > 500_000_000:
            return None
        return capture_pc_ns, uncertainty_ns + 12_000

    def now_ns(self) -> int:
        return self._clock_ns()

    def _exchange(self) -> CaptureClockSample:
        request_id = secrets.token_hex(8)
        payload = json.dumps({"v": 1, "id": request_id, "op": "clock"}).encode("ascii")
        with self._socket_factory(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            sender.settimeout(self._timeout_s)
            t1 = self._clock_ns()
            sender.sendto(payload, self._endpoint)
            while True:
                data, peer = sender.recvfrom(1024)
                t4 = self._clock_ns()
                if peer != self._endpoint:
                    continue
                try:
                    response = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(response, dict):
                    continue
                if response.get("v") != 1 or response.get("id") != request_id:
                    continue
                if response.get("ok") is not True:
                    raise ValueError(str(response.get("error", "Pi clock request failed")))
                clock = response.get("clock")
                if not isinstance(clock, dict):
                    raise TypeError("Pi clock response is missing")
                t2 = clock.get("boot_receive_ns")
                t3 = clock.get("boot_send_ns")
                origin = clock.get("sensor_origin_ns")
                if any(type(value) is not int or value < 0 for value in (t2, t3, origin)):
                    raise ValueError("Pi clock response contains invalid timestamps")
                if t3 < t2 or t4 < t1 or t4 - t1 < t3 - t2:
                    raise ValueError("Pi clock exchange has invalid ordering")
                offset = ((t1 - t2) + (t4 - t3)) // 2
                uncertainty = (t4 - t1 - (t3 - t2)) // 2
                return CaptureClockSample(origin, offset, uncertainty, t4)
