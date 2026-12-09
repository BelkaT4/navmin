"""Optical focus scoring for the corrected stereo working-frame boundary."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from threading import Lock

import cv2
import numpy as np

from navmin.concurrency import InvalidatableLatest
from navmin.contracts import CameraRole, CameraSessionStarted, FramePacket

LOGGER = logging.getLogger(__name__)


class FocusFeedbackMode(Enum):
    OFF = "off"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True, slots=True)
class FocusFeedbackConfig:
    """Stable defaults for manual optical-focus feedback."""

    roi_fraction: float = 1.0 / 3.0
    ema_alpha: float = 0.35
    min_frequency_hz: float = 650.0
    max_frequency_hz: float = 2200.0
    frequency_deadband_hz: float = 15.0

    def __post_init__(self) -> None:
        numeric = (
            ("roi_fraction", self.roi_fraction),
            ("ema_alpha", self.ema_alpha),
            ("min_frequency_hz", self.min_frequency_hz),
            ("max_frequency_hz", self.max_frequency_hz),
            ("frequency_deadband_hz", self.frequency_deadband_hz),
        )
        for name, value in numeric:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{name} must be a number")
            if not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 < float(self.roi_fraction) <= 1.0:
            raise ValueError("roi_fraction must be in (0, 1]")
        if not 0.0 < float(self.ema_alpha) <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if float(self.min_frequency_hz) <= 0.0:
            raise ValueError("min_frequency_hz must be > 0")
        if float(self.max_frequency_hz) <= float(self.min_frequency_hz):
            raise ValueError("max_frequency_hz must be > min_frequency_hz")
        if float(self.frequency_deadband_hz) < 0.0:
            raise ValueError("frequency_deadband_hz must be >= 0")


@dataclass(frozen=True, slots=True)
class FocusFeedbackSample:
    session_id: int
    camera: CameraRole
    generation: int
    frame_id: int
    receive_timestamp_ns: int
    raw_score: float
    smoothed_score: float
    best_score: float
    relative_score: float
    frequency_hz: float


@dataclass(frozen=True, slots=True)
class FocusFeedbackState:
    mode: FocusFeedbackMode
    session_id: int
    active_camera: CameraRole | None
    active_generation: int | None
    latest_sample: FocusFeedbackSample | None


class FocusFeedbackRuntime:
    """Compute relative stereo-camera sharpness without owning UI or transport.

    The runtime consumes corrected ``FramePacket`` objects.  One focus session is
    active at a time: OFF, Stereo Left, or Stereo Right.  Session maxima are never
    shared across cameras or camera generations.
    """

    def __init__(
        self,
        config: FocusFeedbackConfig | None = None,
    ) -> None:
        self.config = config or FocusFeedbackConfig()
        if not isinstance(self.config, FocusFeedbackConfig):
            raise TypeError("config must be FocusFeedbackConfig")
        self._lock = Lock()
        self._mode = FocusFeedbackMode.OFF
        self._session_id = 0
        self._active_generation: int | None = None
        self._ema_score: float | None = None
        self._best_score: float | None = None
        self._last_frequency_hz: float | None = None
        self.sample_updates: InvalidatableLatest[FocusFeedbackSample] = (
            InvalidatableLatest()
        )

    @property
    def state(self) -> FocusFeedbackState:
        with self._lock:
            return FocusFeedbackState(
                mode=self._mode,
                session_id=self._session_id,
                active_camera=self._camera_for_mode(self._mode),
                active_generation=self._active_generation,
                latest_sample=self.sample_updates.get(),
            )

    def set_mode(self, mode: FocusFeedbackMode) -> FocusFeedbackState:
        if not isinstance(mode, FocusFeedbackMode):
            raise TypeError("mode must be FocusFeedbackMode")
        with self._lock:
            if mode is self._mode:
                return FocusFeedbackState(
                    mode=self._mode,
                    session_id=self._session_id,
                    active_camera=self._camera_for_mode(self._mode),
                    active_generation=self._active_generation,
                    latest_sample=self.sample_updates.get(),
                )
            self._mode = mode
            self._begin_new_session_locked(generation=None)
            return FocusFeedbackState(
                mode=self._mode,
                session_id=self._session_id,
                active_camera=self._camera_for_mode(self._mode),
                active_generation=self._active_generation,
                latest_sample=None,
            )

    def on_camera_session_started(self, session: CameraSessionStarted) -> None:
        if not isinstance(session, CameraSessionStarted):
            raise TypeError("session must be CameraSessionStarted")
        active_camera = self._camera_for_mode(self._mode)
        if active_camera is None or session.camera is not active_camera:
            return
        with self._lock:
            if self._camera_for_mode(self._mode) is not session.camera:
                return
            if self._active_generation is None:
                self._active_generation = session.generation
                return
            if session.generation <= self._active_generation:
                return
            self._begin_new_session_locked(generation=session.generation)

    def on_corrected_frame(self, frame: FramePacket) -> FocusFeedbackSample | None:
        if not isinstance(frame, FramePacket):
            raise TypeError("frame must be FramePacket")
        if frame.camera not in (CameraRole.STEREO_LEFT, CameraRole.STEREO_RIGHT):
            return None

        with self._lock:
            active_camera = self._camera_for_mode(self._mode)
            if frame.camera is not active_camera:
                return None
            if self._active_generation is None:
                self._active_generation = frame.generation
            elif frame.generation < self._active_generation:
                return None
            elif frame.generation > self._active_generation:
                self._begin_new_session_locked(generation=frame.generation)
            session_id = self._session_id

        try:
            raw_score = self._sharpness_score(frame.image)
        except (TypeError, ValueError, cv2.error) as error:
            with self._lock:
                if (
                    self._session_id == session_id
                    and self._camera_for_mode(self._mode) is frame.camera
                    and self._active_generation == frame.generation
                ):
                    self.sample_updates.invalidate()
            LOGGER.warning(
                "Focus feedback scoring skipped camera=%s generation=%d frame_id=%d: %s",
                frame.camera.value,
                frame.generation,
                frame.frame_id,
                error,
            )
            return None

        with self._lock:
            if (
                self._session_id != session_id
                or self._camera_for_mode(self._mode) is not frame.camera
                or self._active_generation != frame.generation
            ):
                return None

            alpha = float(self.config.ema_alpha)
            if self._ema_score is None:
                smoothed_score = raw_score
            else:
                smoothed_score = alpha * raw_score + (1.0 - alpha) * self._ema_score
            self._ema_score = smoothed_score

            if self._best_score is None or smoothed_score > self._best_score:
                self._best_score = smoothed_score
            best_score = self._best_score
            relative_score = (
                0.0
                if best_score <= 0.0
                else min(1.0, max(0.0, smoothed_score / best_score))
            )
            proposed_frequency_hz = float(self.config.min_frequency_hz) + relative_score * (
                float(self.config.max_frequency_hz) - float(self.config.min_frequency_hz)
            )
            if (
                self._last_frequency_hz is not None
                and abs(proposed_frequency_hz - self._last_frequency_hz)
                < float(self.config.frequency_deadband_hz)
            ):
                frequency_hz = self._last_frequency_hz
            else:
                frequency_hz = proposed_frequency_hz
            self._last_frequency_hz = frequency_hz

            sample = FocusFeedbackSample(
                session_id=self._session_id,
                camera=frame.camera,
                generation=frame.generation,
                frame_id=frame.frame_id,
                receive_timestamp_ns=frame.receive_timestamp_ns,
                raw_score=raw_score,
                smoothed_score=smoothed_score,
                best_score=best_score,
                relative_score=relative_score,
                frequency_hz=frequency_hz,
            )
            self.sample_updates.publish(sample)
            return sample

    def _begin_new_session_locked(self, *, generation: int | None) -> None:
        self._session_id += 1
        self._active_generation = generation
        self._ema_score = None
        self._best_score = None
        self._last_frequency_hz = None
        self.sample_updates.invalidate()

    def _sharpness_score(self, image: np.ndarray) -> float:
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be numpy.ndarray")
        if image.ndim == 2:
            gray = image
        elif image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 3 and image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError("image must be grayscale, BGR, or BGRA")
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            raise ValueError("image is too small for focus scoring")

        roi = self._center_roi(gray)
        score = float(cv2.Laplacian(roi, cv2.CV_64F).var())
        if not isfinite(score) or score < 0.0:
            raise ValueError("focus score must be finite and nonnegative")
        return score

    def _center_roi(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        fraction = float(self.config.roi_fraction)
        roi_width = max(3, min(width, round(width * fraction)))
        roi_height = max(3, min(height, round(height * fraction)))
        x0 = (width - roi_width) // 2
        y0 = (height - roi_height) // 2
        return image[y0 : y0 + roi_height, x0 : x0 + roi_width]

    @staticmethod
    def _camera_for_mode(mode: FocusFeedbackMode) -> CameraRole | None:
        if mode is FocusFeedbackMode.LEFT:
            return CameraRole.STEREO_LEFT
        if mode is FocusFeedbackMode.RIGHT:
            return CameraRole.STEREO_RIGHT
        return None


__all__ = [
    "FocusFeedbackConfig",
    "FocusFeedbackMode",
    "FocusFeedbackRuntime",
    "FocusFeedbackSample",
    "FocusFeedbackState",
]
