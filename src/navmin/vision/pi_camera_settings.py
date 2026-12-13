"""Request acknowledged stereo camera settings over the existing buzzer UDP port."""

from __future__ import annotations

import json
import secrets
import socket
from collections.abc import Mapping
from threading import Lock
from typing import ClassVar

from navmin.calibration import StereoCalibration
from navmin.contracts import CameraRole
from navmin.vision.pipeline import (
    build_precorrected_working_frame_corrector,
    stereo_left_corrector,
    stereo_right_corrector,
)


class PiCameraSettingsError(RuntimeError):
    pass


class PiCameraSettingsClient:
    ENDPOINTS: ClassVar[dict[CameraRole, tuple[str, int]]] = {
        CameraRole.STEREO_LEFT: ("192.168.137.4", 8893),
        CameraRole.STEREO_RIGHT: ("192.168.137.3", 8893),
    }

    def __init__(self, *, timeout_s: float = 6.0, socket_factory=socket.socket) -> None:
        self.timeout_s = timeout_s
        self._socket_factory = socket_factory

    def get(self, camera: CameraRole) -> dict:
        return self._request(camera, "get")

    def set(self, camera: CameraRole, settings: Mapping[str, object]) -> dict:
        if not settings:
            raise ValueError("settings must not be empty")
        return self._request(camera, "set", dict(settings))

    def _request(self, camera: CameraRole, op: str, settings: dict | None = None) -> dict:
        try:
            endpoint = self.ENDPOINTS[camera]
        except KeyError as exc:
            raise ValueError("only stereo cameras have a settings channel") from exc
        request_id = secrets.token_hex(8)
        request = {"v": 1, "id": request_id, "op": op}
        if settings is not None:
            request["settings"] = settings
        payload = json.dumps(request, separators=(",", ":")).encode("utf-8")
        if len(payload) > 2048:
            raise ValueError("settings request is too large")
        try:
            with self._socket_factory(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                sender.settimeout(self.timeout_s)
                sender.sendto(payload, endpoint)
                while True:
                    data, address = sender.recvfrom(4096)
                    if address[0] != endpoint[0] or address[1] != endpoint[1]:
                        continue
                    try:
                        response = json.loads(data)
                    except (UnicodeDecodeError, ValueError):
                        continue
                    if not isinstance(response, dict) or response.get("v") != 1 or response.get("id") != request_id:
                        continue
                    if response.get("ok") is not True:
                        raise PiCameraSettingsError(str(response.get("error", "camera rejected settings")))
                    actual = response.get("settings")
                    if not isinstance(actual, dict):
                        raise PiCameraSettingsError("camera response omitted settings")
                    return actual
        except TimeoutError as exc:
            raise PiCameraSettingsError(f"camera {camera.value} did not confirm settings") from exc
        except OSError as exc:
            raise PiCameraSettingsError(f"camera {camera.value} settings channel failed: {exc}") from exc


class PiCameraSettingsController:
    """Keep the running PC corrector matched to an acknowledged Pi mode."""

    def __init__(
        self,
        *,
        workers: Mapping[CameraRole, object],
        calibration: StereoCalibration,
        rectification: Mapping[CameraRole, bool],
        persist_rectification,
        client: PiCameraSettingsClient | None = None,
    ) -> None:
        self._workers = dict(workers)
        self._calibration = calibration
        self._rectification = dict(rectification)
        self._persist_rectification = persist_rectification
        self._client = client or PiCameraSettingsClient()
        self._lock = Lock()
        self._paused: set[CameraRole] = set()

    @property
    def available_cameras(self) -> frozenset[CameraRole]:
        return frozenset(self._workers)

    def synchronize(self, camera: CameraRole, *, timeout_s: float = 2.0) -> dict:
        """Block frames until the Pi confirms its current rectification mode."""
        with self._lock:
            pipeline = self._pipeline(camera)
            pipeline.pause_for_camera_settings()
            self._paused.add(camera)
            previous_timeout = self._client.timeout_s
            self._client.timeout_s = timeout_s
            try:
                settings = self._client.get(camera)
            finally:
                self._client.timeout_s = previous_timeout
            self._reconcile(camera, settings, already_paused=True)
            return settings

    def get(self, camera: CameraRole) -> dict:
        with self._lock:
            settings = self._client.get(camera)
            self._reconcile(camera, settings, already_paused=camera in self._paused)
            return settings

    def set(self, camera: CameraRole, patch: Mapping[str, object]) -> dict:
        with self._lock:
            pipeline = self._pipeline(camera)
            pipeline.pause_for_camera_settings()
            self._paused.add(camera)
            try:
                settings = self._client.set(camera, patch)
            except PiCameraSettingsError as original:
                try:
                    settings = self._client.get(camera)
                except PiCameraSettingsError:
                    # State is unknown: leave frames paused until Get succeeds.
                    raise original
                self._reconcile(camera, settings, already_paused=True)
                raise
            self._reconcile(camera, settings, already_paused=True)
            return settings

    def _pipeline(self, camera: CameraRole):
        worker = self._workers.get(camera)
        if worker is None:
            raise PiCameraSettingsError(f"camera {camera.value} is unavailable in this launch")
        return worker.pipeline

    def _reconcile(self, camera: CameraRole, settings: dict, *, already_paused: bool = False) -> None:
        rectification = settings.get("rectification")
        if not isinstance(rectification, bool):
            raise PiCameraSettingsError("Pi response omitted rectification state")
        pipeline = self._pipeline(camera)
        if not already_paused and self._rectification.get(camera) == rectification:
            return
        if not already_paused:
            pipeline.pause_for_camera_settings()
        if rectification:
            corrector = build_precorrected_working_frame_corrector(
                camera, stereo_calibration=self._calibration,
            )
        elif camera is CameraRole.STEREO_LEFT:
            corrector = stereo_left_corrector(self._calibration)
        else:
            corrector = stereo_right_corrector(self._calibration)
        pipeline.resume_after_camera_settings(corrector)
        self._paused.discard(camera)
        if self._rectification.get(camera) != rectification:
            self._rectification[camera] = rectification
            self._persist_rectification(camera, rectification)
