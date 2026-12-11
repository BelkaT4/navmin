"""Minimal reusable camera pipeline core for corrected working-frame Vision data."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import Lock
from time import monotonic_ns
from typing import Protocol

import cv2
import numpy as np

from navmin.calibration import (
    OverviewCalibration,
    StereoCalibration,
    overview_camera_model,
    stereo_camera_models,
)
from navmin.concurrency import (
    CameraSessionBarrierChannel,
    InvalidatableLatest,
    LatestValue,
    TargetControlChannel,
    TargetLifecycleEventChannel,
)
from navmin.contracts import (
    CameraModel,
    CameraRole,
    CameraSessionStarted,
    CameraState,
    CameraStatus,
    FramePacket,
    FrameSourceTimestamp,
    FrameTimestampSource,
    TargetAcquired,
    TargetAcquisitionFailed,
    TargetCandidateSet,
    TargetLifecycleEvent,
    TargetTrackingEnded,
    VisionResult,
)
from navmin.diagnostic_logging import emit_event

from .processor import (
    VisionProcessor,
    VisionRuntimeSettings,
    VisionTrackingDiagnostics,
    create_vision_processor,
)

LOGGER = logging.getLogger(__name__)


class VisionPipelineError(RuntimeError):
    """Base error for the prototype Vision camera pipeline."""


class WorkingFrameError(VisionPipelineError):
    """Decoded source frame cannot be converted into the calibrated working frame."""


class MissingCalibrationError(VisionPipelineError):
    """Required calibration was not supplied for the camera role."""


class CorrectedFrameSink(Protocol):
    """Cheap non-blocking observer for corrected frame/session boundaries."""

    def on_camera_session_started(self, session: CameraSessionStarted) -> None: ...

    def on_corrected_frame(self, frame: FramePacket) -> None: ...


class _FrameCorrector(Protocol):
    camera_model: CameraModel

    def correct(self, image: np.ndarray) -> np.ndarray: ...


class _PrecorrectedFrameCorrector:
    """Validate an already-corrected working frame without remapping pixels."""

    def __init__(
        self,
        *,
        image_width: int,
        image_height: int,
        camera_model: CameraModel,
    ) -> None:
        self._width = image_width
        self._height = image_height
        self._identity_map = True
        self.camera_model = camera_model

    def correct(self, image: np.ndarray) -> np.ndarray:
        if not isinstance(image, np.ndarray):
            raise WorkingFrameError("decoded frame must be numpy.ndarray")
        if image.dtype != np.uint8:
            raise WorkingFrameError("decoded frame must use uint8 pixels")
        if image.ndim != 3 or image.shape[2] != 3:
            raise WorkingFrameError(
                f"decoded frame must be BGR HxWx3, got shape={image.shape!r}"
            )
        actual = (image.shape[1], image.shape[0])
        expected = (self._width, self._height)
        if actual != expected:
            raise WorkingFrameError(
                f"source resolution {actual[0]}x{actual[1]} does not match "
                f"calibration {expected[0]}x{expected[1]}"
            )
        if image.flags.c_contiguous and not image.flags.writeable:
            return image
        corrected = np.array(image, dtype=np.uint8, order="C", copy=True)
        corrected.flags.writeable = False
        return corrected


class _OpenCvMapCorrector:
    def __init__(
        self,
        *,
        image_width: int,
        image_height: int,
        map_x: np.ndarray,
        map_y: np.ndarray,
        camera_model: CameraModel,
    ) -> None:
        self._width = image_width
        self._height = image_height
        self._map_x = map_x
        self._map_y = map_y
        x = np.arange(image_width, dtype=np.float32)[None, :]
        y = np.arange(image_height, dtype=np.float32)[:, None]
        self._identity_map = bool(
            np.allclose(map_x, x, rtol=0.0, atol=1e-4)
            and np.allclose(map_y, y, rtol=0.0, atol=1e-4)
        )
        self.camera_model = camera_model

    def correct(self, image: np.ndarray) -> np.ndarray:
        if not isinstance(image, np.ndarray):
            raise WorkingFrameError("decoded frame must be numpy.ndarray")
        if image.dtype != np.uint8:
            raise WorkingFrameError("decoded frame must use uint8 pixels")
        if image.ndim != 3 or image.shape[2] != 3:
            raise WorkingFrameError(
                f"decoded frame must be BGR HxWx3, got shape={image.shape!r}"
            )
        actual = (image.shape[1], image.shape[0])
        expected = (self._width, self._height)
        if actual != expected:
            raise WorkingFrameError(
                f"source resolution {actual[0]}x{actual[1]} does not match "
                f"calibration {expected[0]}x{expected[1]}"
            )
        if self._identity_map:
            if image.flags.c_contiguous and not image.flags.writeable:
                return image
            corrected = np.array(image, dtype=np.uint8, order="C", copy=True)
        else:
            corrected = cv2.remap(
                image,
                self._map_x,
                self._map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
        if corrected.shape != image.shape or corrected.dtype != np.uint8:
            raise WorkingFrameError("OpenCV correction returned an invalid working frame")
        corrected = np.ascontiguousarray(corrected)
        corrected.flags.writeable = False
        return corrected


class _AlreadyCorrectedFrameCorrector:
    """Validate and preserve frames already rectified by their camera source."""

    def __init__(
        self,
        *,
        image_width: int,
        image_height: int,
        camera_model: CameraModel,
    ) -> None:
        self._width = image_width
        self._height = image_height
        self.camera_model = camera_model

    def correct(self, image: np.ndarray) -> np.ndarray:
        if not isinstance(image, np.ndarray):
            raise WorkingFrameError("decoded frame must be numpy.ndarray")
        if image.dtype != np.uint8:
            raise WorkingFrameError("decoded frame must use uint8 pixels")
        if image.ndim != 3 or image.shape[2] != 3:
            raise WorkingFrameError(
                f"decoded frame must be BGR HxWx3, got shape={image.shape!r}"
            )
        actual = (image.shape[1], image.shape[0])
        expected = (self._width, self._height)
        if actual != expected:
            raise WorkingFrameError(
                f"source resolution {actual[0]}x{actual[1]} does not match "
                f"calibration {self._width}x{self._height}"
            )
        corrected = (
            image
            if image.flags.c_contiguous and not image.flags.writeable
            else np.array(image, dtype=np.uint8, order="C", copy=True)
        )
        corrected.flags.writeable = False
        return corrected


def overview_corrector(
    calibration: OverviewCalibration,
    *,
    frames_already_corrected: bool = False,
) -> _FrameCorrector:
    camera_model = overview_camera_model(calibration)
    if frames_already_corrected:
        return _AlreadyCorrectedFrameCorrector(
            image_width=calibration.image_width,
            image_height=calibration.image_height,
            camera_model=camera_model,
        )
    size = (calibration.image_width, calibration.image_height)
    map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
        np.asarray(calibration.K, dtype=np.float64),
        np.asarray(calibration.D, dtype=np.float64).reshape(4, 1),
        np.eye(3, dtype=np.float64),
        np.asarray(calibration.new_camera_matrix, dtype=np.float64),
        size,
        cv2.CV_32FC1,
    )
    return _OpenCvMapCorrector(
        image_width=calibration.image_width,
        image_height=calibration.image_height,
        map_x=map_x,
        map_y=map_y,
        camera_model=camera_model,
    )


def stereo_left_corrector(
    calibration: StereoCalibration,
    *,
    frames_already_corrected: bool = False,
) -> _FrameCorrector:
    left_model, _right_model = stereo_camera_models(calibration)
    if frames_already_corrected:
        return _AlreadyCorrectedFrameCorrector(
            image_width=calibration.image_width,
            image_height=calibration.image_height,
            camera_model=left_model,
        )
    size = (calibration.image_width, calibration.image_height)
    map_x, map_y = cv2.initUndistortRectifyMap(
        np.asarray(calibration.K_left, dtype=np.float64),
        np.asarray(calibration.D_left, dtype=np.float64),
        np.asarray(calibration.R1, dtype=np.float64),
        np.asarray(calibration.P1, dtype=np.float64),
        size,
        cv2.CV_32FC1,
    )
    return _OpenCvMapCorrector(
        image_width=calibration.image_width,
        image_height=calibration.image_height,
        map_x=map_x,
        map_y=map_y,
        camera_model=left_model,
    )


def stereo_right_corrector(
    calibration: StereoCalibration,
    *,
    frames_already_corrected: bool = False,
) -> _FrameCorrector:
    _left_model, right_model = stereo_camera_models(calibration)
    if frames_already_corrected:
        return _AlreadyCorrectedFrameCorrector(
            image_width=calibration.image_width,
            image_height=calibration.image_height,
            camera_model=right_model,
        )
    size = (calibration.image_width, calibration.image_height)
    map_x, map_y = cv2.initUndistortRectifyMap(
        np.asarray(calibration.K_right, dtype=np.float64),
        np.asarray(calibration.D_right, dtype=np.float64),
        np.asarray(calibration.R2, dtype=np.float64),
        np.asarray(calibration.P2, dtype=np.float64),
        size,
        cv2.CV_32FC1,
    )
    return _OpenCvMapCorrector(
        image_width=calibration.image_width,
        image_height=calibration.image_height,
        map_x=map_x,
        map_y=map_y,
        camera_model=right_model,
    )


def build_precorrected_working_frame_corrector(
    camera: CameraRole,
    *,
    overview_calibration: OverviewCalibration | None = None,
    stereo_calibration: StereoCalibration | None = None,
) -> _FrameCorrector:
    """Build a no-remap corrector for Raspberry-prepared working frames.

    Production RTP/JPEG Raspberry senders own lens-distortion correction and, for
    stereo cameras, rectification.  The PC still owns the calibrated CameraModel
    used for pixel/ray geometry and stereo-distance calculations.
    """
    if camera is CameraRole.OVERVIEW:
        if overview_calibration is None:
            raise MissingCalibrationError("Overview calibration is required")
        return _PrecorrectedFrameCorrector(
            image_width=overview_calibration.image_width,
            image_height=overview_calibration.image_height,
            camera_model=overview_camera_model(overview_calibration),
        )
    if camera is CameraRole.STEREO_LEFT:
        if stereo_calibration is None:
            raise MissingCalibrationError("Stereo calibration is required for Stereo Left")
        left_model, _right_model = stereo_camera_models(stereo_calibration)
        return _PrecorrectedFrameCorrector(
            image_width=stereo_calibration.image_width,
            image_height=stereo_calibration.image_height,
            camera_model=left_model,
        )
    if camera is CameraRole.STEREO_RIGHT:
        if stereo_calibration is None:
            raise MissingCalibrationError("Stereo calibration is required for Stereo Right")
        _left_model, right_model = stereo_camera_models(stereo_calibration)
        return _PrecorrectedFrameCorrector(
            image_width=stereo_calibration.image_width,
            image_height=stereo_calibration.image_height,
            camera_model=right_model,
        )
    raise ValueError(f"prototype checkpoint does not build a pipeline for {camera.value}")


def build_working_frame_corrector(
    camera: CameraRole,
    *,
    overview_calibration: OverviewCalibration | None = None,
    stereo_calibration: StereoCalibration | None = None,
) -> _FrameCorrector:
    if camera is CameraRole.OVERVIEW:
        if overview_calibration is None:
            raise MissingCalibrationError("Overview calibration is required")
        return overview_corrector(overview_calibration)
    if camera is CameraRole.STEREO_LEFT:
        if stereo_calibration is None:
            raise MissingCalibrationError("Stereo calibration is required for Stereo Left")
        return stereo_left_corrector(stereo_calibration)
    if camera is CameraRole.STEREO_RIGHT:
        if stereo_calibration is None:
            raise MissingCalibrationError(
                "Stereo calibration is required for Stereo Right"
            )
        return stereo_right_corrector(stereo_calibration)
    raise ValueError(f"prototype checkpoint does not build a pipeline for {camera.value}")


@dataclass(frozen=True)
class DecodedFrame:
    """Already-decoded BGR source frame accepted by an injectable source."""

    image: np.ndarray
    capture_id: int | None = None
    receive_timestamp_ns: int | None = None
    transport_timestamp_ns: int | None = None
    source_timestamp: FrameSourceTimestamp | None = None


class DecodedFrameSource(Protocol):
    """Owner-local source boundary feeding raw decoded BGR frames."""

    @property
    def supports_reconnect(self) -> bool: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def read(self) -> DecodedFrame | None: ...

    @property
    def failure(self) -> BaseException | None: ...


class InMemoryFrameSource:
    """Deterministic hardware-free latest-frame source for prototype tests."""

    def __init__(self, *, timestamp_clock_ns: Callable[[], int] = monotonic_ns) -> None:
        self._latest: LatestValue[DecodedFrame] = LatestValue()
        self._last_read_revision = 0
        self._timestamp_clock_ns = timestamp_clock_ns

    @property
    def supports_reconnect(self) -> bool:
        return False

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    @property
    def failure(self) -> BaseException | None:
        return None

    def push(
        self,
        image: np.ndarray,
        *,
        capture_id: int | None = None,
        receive_timestamp_ns: int | None = None,
    ) -> None:
        timestamp_ns = (
            self._timestamp_clock_ns()
            if receive_timestamp_ns is None
            else receive_timestamp_ns
        )
        self._latest.publish(
            DecodedFrame(
                image=image,
                capture_id=capture_id,
                receive_timestamp_ns=timestamp_ns,
                source_timestamp=FrameSourceTimestamp(
                    source=FrameTimestampSource.RECEIVE_TIME,
                    timestamp_ns=timestamp_ns,
                ),
            )
        )

    def read(self) -> DecodedFrame | None:
        snapshot = self._latest.snapshot()
        if snapshot.value is None or snapshot.revision <= self._last_read_revision:
            return None
        self._last_read_revision = snapshot.revision
        return snapshot.value


@dataclass(frozen=True)
class _PendingFrame:
    generation: int
    image: np.ndarray
    capture_id: int | None
    receive_timestamp_ns: int
    source_timestamp: FrameSourceTimestamp


@dataclass(frozen=True, slots=True)
class CameraRuntimeDiagnostics:
    """Bounded read-only metrics for the current camera generation."""

    camera: CameraRole
    generation: int
    frames_received: int
    first_frame_timestamp_ns: int | None
    latest_frame_timestamp_ns: int | None
    decoded_width: int | None
    decoded_height: int | None
    capture_id_present_count: int
    capture_id_missing_count: int
    received_fps: float | None


class VisionPipeline:
    """Owner-local prototype pipeline with barrier and latest-only result semantics."""

    def __init__(
        self,
        *,
        camera: CameraRole,
        corrector: _FrameCorrector,
        processor: VisionProcessor | None = None,
        session_barriers: CameraSessionBarrierChannel | None = None,
        target_control: TargetControlChannel | None = None,
        target_events: TargetLifecycleEventChannel | None = None,
        corrected_frame_sink: CorrectedFrameSink | None = None,
        latest_result: InvalidatableLatest[VisionResult] | None = None,
        latest_tracking_diagnostics: (
            InvalidatableLatest[VisionTrackingDiagnostics] | None
        ) = None,
        latest_acquisition_candidates: (
            InvalidatableLatest[TargetCandidateSet] | None
        ) = None,
        status: LatestValue[CameraStatus] | None = None,
        timestamp_clock_ns: Callable[[], int] = monotonic_ns,
        processing_enabled: bool = True,
    ) -> None:
        if camera not in (
            CameraRole.OVERVIEW,
            CameraRole.STEREO_LEFT,
            CameraRole.STEREO_RIGHT,
        ):
            raise ValueError("unsupported camera role")
        self.camera = camera
        self._corrector = corrector
        self._processor = processor or create_vision_processor()
        self.session_barriers = session_barriers or CameraSessionBarrierChannel()
        self.target_control = target_control or TargetControlChannel(camera)
        if self.target_control.camera is not camera:
            raise ValueError("target-control channel belongs to another camera")
        self.target_events = target_events or TargetLifecycleEventChannel()
        self._corrected_frame_sink = corrected_frame_sink
        self.latest_result = latest_result or InvalidatableLatest()
        self.latest_tracking_diagnostics = (
            latest_tracking_diagnostics or InvalidatableLatest()
        )
        self.latest_acquisition_candidates = (
            latest_acquisition_candidates or InvalidatableLatest()
        )
        self.status = status or LatestValue()
        self._timestamp_clock_ns = timestamp_clock_ns
        self._processing_enabled = processing_enabled
        self._pending: LatestValue[_PendingFrame] = LatestValue()
        self._last_processed_revision = 0
        self._generation = 0
        self._frame_id = 0
        self._state_lock = Lock()
        self._diagnostic_frames_received = 0
        self._diagnostic_first_frame_timestamp_ns: int | None = None
        self._diagnostic_latest_frame_timestamp_ns: int | None = None
        self._diagnostic_decoded_width: int | None = None
        self._diagnostic_decoded_height: int | None = None
        self._diagnostic_capture_id_present_count = 0
        self._diagnostic_capture_id_missing_count = 0

    def replace_processor(self, processor: VisionProcessor) -> None:
        """Replace the owner-thread processor before starting a new generation."""
        if processor is None:
            raise TypeError("processor must not be None")
        self._processor.reset()
        self._processor = processor

    def apply_processor_runtime_settings(self, settings: VisionRuntimeSettings) -> None:
        """Apply runtime Vision settings on the processor-owner thread."""
        if not isinstance(settings, VisionRuntimeSettings):
            raise TypeError("settings must be VisionRuntimeSettings")
        apply_settings = getattr(self._processor, "apply_runtime_settings", None)
        if apply_settings is not None:
            apply_settings(settings)

    @property
    def generation(self) -> int:
        with self._state_lock:
            return self._generation

    @property
    def diagnostics(self) -> CameraRuntimeDiagnostics:
        with self._state_lock:
            first_ns = self._diagnostic_first_frame_timestamp_ns
            latest_ns = self._diagnostic_latest_frame_timestamp_ns
            frames = self._diagnostic_frames_received
            elapsed_ns = (
                None
                if first_ns is None or latest_ns is None or latest_ns <= first_ns
                else latest_ns - first_ns
            )
            received_fps = (
                None
                if elapsed_ns is None or frames < 2
                else (frames - 1) * 1_000_000_000.0 / elapsed_ns
            )
            return CameraRuntimeDiagnostics(
                camera=self.camera,
                generation=self._generation,
                frames_received=frames,
                first_frame_timestamp_ns=first_ns,
                latest_frame_timestamp_ns=latest_ns,
                decoded_width=self._diagnostic_decoded_width,
                decoded_height=self._diagnostic_decoded_height,
                capture_id_present_count=self._diagnostic_capture_id_present_count,
                capture_id_missing_count=self._diagnostic_capture_id_missing_count,
                received_fps=received_fps,
            )

    def set_processing_enabled(self, enabled: bool) -> None:
        self._processing_enabled = bool(enabled)

    def start(self) -> CameraSessionStarted:
        with self._state_lock:
            self._generation += 1
            generation = self._generation
            self._frame_id = 0
            self._last_processed_revision = self._pending.snapshot().revision
            self.target_control.discard_pending()
            self._processor.reset()
            self.latest_result.invalidate()
            self.latest_tracking_diagnostics.invalidate()
            self.latest_acquisition_candidates.invalidate()
            self._reset_diagnostics_locked()
            timestamp_ns = self._timestamp_clock_ns()
            self.status.publish(
                CameraStatus(
                    camera=self.camera,
                    state=CameraState.STARTING,
                    generation=generation,
                    last_receive_timestamp_ns=None,
                )
            )
            session = CameraSessionStarted(
                camera=self.camera,
                generation=generation,
                camera_model=self._corrector.camera_model,
                timestamp_ns=timestamp_ns,
            )
            if self._corrected_frame_sink is not None:
                self._corrected_frame_sink.on_camera_session_started(session)
            self.session_barriers.publish(session)
        LOGGER.info("Vision pipeline started camera=%s generation=%d", self.camera.value, generation)
        return session

    def apply_latest_target_control(self) -> tuple[TargetLifecycleEvent, ...]:
        """Apply one latest-wins target intent on the pipeline owner thread."""
        with self._state_lock:
            generation = self._generation
            if generation <= 0:
                return ()
            command = self.target_control.consume_latest(generation=generation)
            if command is None:
                return ()
            if command.camera is not self.camera or command.generation != generation:
                raise VisionPipelineError(
                    "target-control command does not belong to the active camera session"
                )
            events = self._processor.apply_target_control(command)
            self._publish_target_events(events, generation=generation)
            return events

    def _publish_target_events(
        self,
        events: tuple[TargetLifecycleEvent, ...],
        *,
        generation: int,
    ) -> None:
        for event in events:
            if isinstance(event, TargetAcquired):
                event_camera = event.target.camera
                event_generation = event.target.generation
            elif isinstance(event, TargetAcquisitionFailed):
                event_camera = event.camera
                event_generation = event.generation
            elif isinstance(event, TargetTrackingEnded):
                event_camera = event.target.camera
                event_generation = event.target.generation
            else:
                raise TypeError("processor returned an unknown target lifecycle event")
            if event_camera is not self.camera or event_generation != generation:
                raise VisionPipelineError(
                    "processor returned a target event for another camera session"
                )
            self.target_events.publish(event)

    def _publish_tracking_diagnostics(
        self,
        diagnostics: VisionTrackingDiagnostics | None,
        *,
        frame: FramePacket,
    ) -> None:
        if diagnostics is None:
            self.latest_tracking_diagnostics.invalidate()
            return
        if (
            diagnostics.camera is not frame.camera
            or diagnostics.generation != frame.generation
            or diagnostics.frame_id != frame.frame_id
        ):
            self.latest_tracking_diagnostics.invalidate()
            LOGGER.warning(
                "Vision tracking diagnostics rejected camera=%s generation=%d "
                "frame_id=%d diagnostics=(%s,%d,%d)",
                frame.camera.value,
                frame.generation,
                frame.frame_id,
                diagnostics.camera.value,
                diagnostics.generation,
                diagnostics.frame_id,
            )
            return
        self.latest_tracking_diagnostics.publish(diagnostics)

    def _publish_acquisition_candidates(
        self,
        candidates: TargetCandidateSet | None,
        *,
        frame: FramePacket,
    ) -> None:
        if candidates is None:
            self.latest_acquisition_candidates.invalidate()
            return
        if (
            candidates.camera is not frame.camera
            or candidates.generation != frame.generation
            or candidates.frame_id != frame.frame_id
        ):
            self.latest_acquisition_candidates.invalidate()
            LOGGER.warning(
                "Vision acquisition candidates rejected camera=%s generation=%d "
                "frame_id=%d candidates=(%s,%d,%d)",
                frame.camera.value,
                frame.generation,
                frame.frame_id,
                candidates.camera.value,
                candidates.generation,
                candidates.frame_id,
            )
            return
        self.latest_acquisition_candidates.publish(candidates)

    def stop(self) -> None:
        with self._state_lock:
            generation = self._generation if self._generation > 0 else None
            current = self.status.get()
            last_receive_timestamp_ns = (
                current.last_receive_timestamp_ns if current is not None else None
            )
            self.status.publish(
                CameraStatus(
                    camera=self.camera,
                    state=CameraState.STOPPED,
                    generation=generation,
                    last_receive_timestamp_ns=last_receive_timestamp_ns,
                )
            )
        LOGGER.info("Vision pipeline stopped camera=%s generation=%s", self.camera.value, generation)

    def report_source_reconnecting(self, error: BaseException) -> None:
        """Publish recoverable source loss without terminating the camera worker."""
        with self._state_lock:
            generation = self._generation if self._generation > 0 else None
            current = self.status.get()
            last_receive_timestamp_ns = (
                current.last_receive_timestamp_ns if current is not None else None
            )
            self.status.publish(
                CameraStatus(
                    camera=self.camera,
                    state=CameraState.RECONNECTING,
                    generation=generation,
                    last_receive_timestamp_ns=last_receive_timestamp_ns,
                    error_code=type(error).__name__,
                    message=str(error),
                )
            )
        LOGGER.warning(
            "Vision source reconnecting camera=%s generation=%s: %s",
            self.camera.value,
            generation,
            error,
        )

    def report_source_failure(self, error: BaseException) -> None:
        with self._state_lock:
            generation = self._generation if self._generation > 0 else None
            current = self.status.get()
            last_receive_timestamp_ns = (
                current.last_receive_timestamp_ns if current is not None else None
            )
            self.status.publish(
                CameraStatus(
                    camera=self.camera,
                    state=CameraState.ERROR,
                    generation=generation,
                    last_receive_timestamp_ns=last_receive_timestamp_ns,
                    error_code=type(error).__name__,
                    message=str(error),
                )
            )
        LOGGER.warning(
            "Vision source failed camera=%s generation=%s: %s",
            self.camera.value,
            generation,
            error,
        )

    def submit_decoded_frame(
        self,
        image: np.ndarray,
        *,
        capture_id: int | None = None,
        receive_timestamp_ns: int | None = None,
        source_timestamp: FrameSourceTimestamp | None = None,
    ) -> None:
        with self._state_lock:
            generation = self._generation
        if generation <= 0:
            raise VisionPipelineError("pipeline must be started before frames are submitted")
        if not isinstance(image, np.ndarray):
            raise WorkingFrameError("decoded frame must be numpy.ndarray")
        stable_image = np.array(image, copy=True, order="C")
        received_ns = (
            self._timestamp_clock_ns()
            if receive_timestamp_ns is None
            else receive_timestamp_ns
        )
        normalized_source_timestamp = source_timestamp or FrameSourceTimestamp(
            source=FrameTimestampSource.RECEIVE_TIME,
            timestamp_ns=received_ns,
        )
        first_frame_evidence: tuple[int, int, int] | None = None
        with self._state_lock:
            if generation != self._generation:
                return
            self._diagnostic_frames_received += 1
            self._diagnostic_latest_frame_timestamp_ns = received_ns
            if capture_id is None:
                self._diagnostic_capture_id_missing_count += 1
            else:
                self._diagnostic_capture_id_present_count += 1
            if self._diagnostic_first_frame_timestamp_ns is None:
                self._diagnostic_first_frame_timestamp_ns = received_ns
                if image.ndim >= 2:
                    self._diagnostic_decoded_width = int(image.shape[1])
                    self._diagnostic_decoded_height = int(image.shape[0])
                    first_frame_evidence = (
                        generation,
                        self._diagnostic_decoded_width,
                        self._diagnostic_decoded_height,
                    )
        if first_frame_evidence is not None:
            evidence_generation, width, height = first_frame_evidence
            LOGGER.info(
                "Vision decoded first frame camera=%s generation=%d "
                "decoded_resolution=%dx%d",
                self.camera.value,
                evidence_generation,
                width,
                height,
            )
        self._pending.publish(
            _PendingFrame(
                generation=generation,
                image=stable_image,
                capture_id=capture_id,
                receive_timestamp_ns=received_ns,
                source_timestamp=normalized_source_timestamp,
            )
        )

    def submit_from_source(self, source: DecodedFrameSource) -> bool:
        decoded = source.read()
        if decoded is None:
            return False
        self.submit_decoded_frame(
            decoded.image,
            capture_id=decoded.capture_id,
            receive_timestamp_ns=decoded.receive_timestamp_ns,
            source_timestamp=decoded.source_timestamp,
        )
        return True

    def process_latest(self) -> VisionResult | None:
        snapshot = self._pending.snapshot()
        if snapshot.value is None or snapshot.revision <= self._last_processed_revision:
            return None
        previous_revision = self._last_processed_revision
        skipped_pending = max(0, snapshot.revision - previous_revision - 1)
        self._last_processed_revision = snapshot.revision
        pending = snapshot.value
        with self._state_lock:
            if pending.generation != self._generation:
                return None
            frame_id = self._frame_id

        source_instance = f"camera:{self.camera.value}:generation:{pending.generation}"
        if skipped_pending:
            emit_event(
                LOGGER,
                "FRAME_DROP",
                source_instance=source_instance,
                camera=self.camera.value,
                generation=pending.generation,
                frame_id=None,
                boundary="vision_pending_latest_only",
                reason="overwritten_before_processing",
                count=skipped_pending,
                queue_depth=1,
                queue_capacity=1,
                last_good_frame_id=max(-1, frame_id - 1),
                next_good_frame_id=frame_id,
            )
        source_timestamp = pending.source_timestamp
        emit_event(
            LOGGER,
            "FRAME_INGRESS",
            source_instance=source_instance,
            camera=self.camera.value,
            generation=pending.generation,
            frame_id=frame_id,
            source_frame_id=None,
            capture_id=pending.capture_id,
            capture_timestamp_ns=None,
            capture_time_domain=None,
            pts_ns=(
                source_timestamp.timestamp_ns
                if source_timestamp.source is FrameTimestampSource.SENSOR_RTP_PTS
                else None
            ),
            source_timestamp_ns=source_timestamp.timestamp_ns,
            source_timestamp_type=source_timestamp.source.value,
            receive_timestamp_ns=pending.receive_timestamp_ns,
            source_resolution_width_px=int(pending.image.shape[1]),
            source_resolution_height_px=int(pending.image.shape[0]),
            payload_bytes=int(pending.image.nbytes),
            source_drop_counter=None,
            transport_state="decoded",
        )
        processing_start_ns = monotonic_ns()
        correction_start_ns = processing_start_ns
        try:
            image = self._corrector.correct(pending.image)
            correction_end_ns = monotonic_ns()
            packet = FramePacket(
                camera=self.camera,
                generation=pending.generation,
                frame_id=frame_id,
                capture_id=(
                    pending.capture_id
                    if self.camera
                    in (CameraRole.STEREO_LEFT, CameraRole.STEREO_RIGHT)
                    else None
                ),
                receive_timestamp_ns=pending.receive_timestamp_ns,
                image=image,
                source_timestamp=pending.source_timestamp,
            )
            if self._corrected_frame_sink is not None:
                with self._state_lock:
                    if pending.generation != self._generation:
                        return None
                    self._corrected_frame_sink.on_corrected_frame(packet)
            vision_start_ns = monotonic_ns()
            processor_output = self._processor.process(
                packet,
                processing_enabled=self._processing_enabled,
            )
            vision_end_ns = monotonic_ns()
            result = processor_output.result
        except Exception as exc:
            with self._state_lock:
                is_current_generation = pending.generation == self._generation
                if is_current_generation:
                    self.status.publish(
                        CameraStatus(
                            camera=self.camera,
                            state=CameraState.ERROR,
                            generation=pending.generation,
                            last_receive_timestamp_ns=pending.receive_timestamp_ns,
                            error_code=type(exc).__name__,
                            message=str(exc),
                        )
                    )
            if is_current_generation:
                LOGGER.warning(
                    "Vision pipeline frame failed camera=%s generation=%d: %s",
                    self.camera.value,
                    pending.generation,
                    exc,
                )
                emit_event(
                    LOGGER,
                    "FRAME_DROP",
                    source_instance=source_instance,
                    camera=self.camera.value,
                    generation=pending.generation,
                    frame_id=frame_id,
                    boundary="vision_processing",
                    reason=type(exc).__name__,
                    count=1,
                    queue_depth=None,
                    queue_capacity=None,
                    last_good_frame_id=max(-1, frame_id - 1),
                    next_good_frame_id=None,
                )
            raise

        publish_start_ns = monotonic_ns()
        with self._state_lock:
            if pending.generation != self._generation:
                return None
            self._frame_id += 1
            self._publish_target_events(
                processor_output.target_events,
                generation=pending.generation,
            )
            self._publish_tracking_diagnostics(
                processor_output.tracking_diagnostics,
                frame=result.frame,
            )
            self._publish_acquisition_candidates(
                processor_output.acquisition_candidates,
                frame=result.frame,
            )
            self.latest_result.publish(result)
            self.status.publish(
                CameraStatus(
                    camera=self.camera,
                    state=CameraState.ONLINE,
                    generation=pending.generation,
                    last_receive_timestamp_ns=pending.receive_timestamp_ns,
                )
            )
        processing_end_ns = monotonic_ns()
        settings_snapshot = getattr(self._processor, "settings_snapshot", None)
        profile = getattr(settings_snapshot, "profile", None)
        integration_settings = getattr(settings_snapshot, "integration_settings", {})
        experimental_rev6 = bool(
            integration_settings.get("experimental_rev6", False)
            if isinstance(integration_settings, Mapping)
            else False
        )
        identity_map = getattr(self._corrector, "_identity_map", None)
        emit_event(
            LOGGER,
            "FRAME_PROCESS",
            source_instance=source_instance,
            camera=self.camera.value,
            generation=pending.generation,
            frame_id=result.frame.frame_id,
            processing_start_ns=processing_start_ns,
            processing_end_ns=processing_end_ns,
            processing_duration_ms=(processing_end_ns - processing_start_ns) / 1_000_000.0,
            correction_applied=None if identity_map is None else not bool(identity_map),
            processor_class=type(self._processor).__name__,
            processor_profile=profile,
            experimental_rev6=experimental_rev6,
            processing_enabled=self._processing_enabled,
            result_delivered=True,
            result_drop_reason=None,
            output_resolution_width_px=int(result.frame.image.shape[1]),
            output_resolution_height_px=int(result.frame.image.shape[0]),
            correction_duration_ms=(correction_end_ns - correction_start_ns) / 1_000_000.0,
            vision_duration_ms=(vision_end_ns - vision_start_ns) / 1_000_000.0,
            publish_duration_ms=(processing_end_ns - publish_start_ns) / 1_000_000.0,
        )
        diagnostics = processor_output.tracking_diagnostics
        tracked = result.tracked_objects[0] if result.tracked_objects else None
        best_bbox = None if diagnostics is None else diagnostics.best_candidate_bbox
        best_center = None if diagnostics is None else diagnostics.best_candidate_center
        transition = None
        transition_reason = None
        if processor_output.target_events:
            lifecycle = processor_output.target_events[-1]
            if isinstance(lifecycle, TargetAcquired):
                transition = "acquired"
            elif isinstance(lifecycle, TargetAcquisitionFailed):
                transition = "acquisition_failed"
                transition_reason = lifecycle.reason.value
            elif isinstance(lifecycle, TargetTrackingEnded):
                transition = "tracking_ended"
                transition_reason = lifecycle.reason.value
        emit_event(
            LOGGER,
            "VISION_TRACKING_FRAME",
            source_instance=source_instance,
            camera=self.camera.value,
            generation=pending.generation,
            frame_id=result.frame.frame_id,
            track_state=(
                "discovery"
                if diagnostics is None
                else f"{diagnostics.phase.lower()}:{diagnostics.status.lower()}"
            ),
            track_id=None if tracked is None else tracked.track_id,
            selected_target_id=None if tracked is None else tracked.track_id,
            candidate_count=(
                len(result.tracked_objects)
                if diagnostics is None
                else diagnostics.candidate_count
            ),
            candidates=(
                []
                if diagnostics is None or diagnostics.candidate_count == 0
                else None
            ),
            selected_center_x_px=(
                None
                if tracked is None
                else tracked.bbox.x + tracked.bbox.width / 2.0
            ),
            selected_center_y_px=(
                None
                if tracked is None
                else tracked.bbox.y + tracked.bbox.height / 2.0
            ),
            selected_bbox=(
                None
                if tracked is None
                else {
                    "x_px": tracked.bbox.x,
                    "y_px": tracked.bbox.y,
                    "width_px": tracked.bbox.width,
                    "height_px": tracked.bbox.height,
                }
            ),
            search_region=(
                None
                if diagnostics is None
                else {
                    "predicted_x_px": diagnostics.predicted_xy[0],
                    "predicted_y_px": diagnostics.predicted_xy[1],
                    "radius_px": diagnostics.search_radius_px,
                    "mode": diagnostics.search_mode,
                }
            ),
            full_frame_search=False if diagnostics is None else diagnostics.full_frame_search,
            best_candidate=(
                None
                if diagnostics is None or best_center is None
                else {
                    "center_x_px": best_center[0],
                    "center_y_px": best_center[1],
                    "bbox": (
                        None
                        if best_bbox is None
                        else {
                            "x_px": best_bbox.x,
                            "y_px": best_bbox.y,
                            "width_px": best_bbox.width,
                            "height_px": best_bbox.height,
                        }
                    ),
                    "confidence": diagnostics.confidence,
                    "prediction_error_px": diagnostics.prediction_error_px,
                }
            ),
            confidence=None if diagnostics is None else diagnostics.confidence,
            detection_channel=(
                None if diagnostics is None else diagnostics.detection_channel
            ),
            separated_from_line=(
                False if diagnostics is None else diagnostics.separated_from_line
            ),
            blur_robust_enabled=(
                False if diagnostics is None else diagnostics.blur_robust_enabled
            ),
            blur_variant=None if diagnostics is None else diagnostics.blur_variant,
            maneuver_state=(
                None if diagnostics is None else diagnostics.maneuver_state
            ),
            maneuver_hits=0 if diagnostics is None else diagnostics.maneuver_hits,
            line_recovery_hits=(
                0 if diagnostics is None else diagnostics.line_recovery_hits
            ),
            decision_reason=(
                None if diagnostics is None else diagnostics.diagnostic_reason
            ),
            adaptation_block_reason=(
                None
                if diagnostics is None
                else diagnostics.adaptation_block_reason
            ),
            transition=transition,
            transition_reason=transition_reason,
            no_detection_reason=(
                None
                if tracked is not None
                else "no_tracking_diagnostics"
                if diagnostics is None
                else diagnostics.diagnostic_reason
            ),
        )
        return result

    def _reset_diagnostics_locked(self) -> None:
        self._diagnostic_frames_received = 0
        self._diagnostic_first_frame_timestamp_ns = None
        self._diagnostic_latest_frame_timestamp_ns = None
        self._diagnostic_decoded_width = None
        self._diagnostic_decoded_height = None
        self._diagnostic_capture_id_present_count = 0
        self._diagnostic_capture_id_missing_count = 0


__all__ = [
    "CameraRuntimeDiagnostics",
    "CorrectedFrameSink",
    "DecodedFrame",
    "DecodedFrameSource",
    "InMemoryFrameSource",
    "MissingCalibrationError",
    "VisionPipeline",
    "VisionPipelineError",
    "WorkingFrameError",
    "build_working_frame_corrector",
    "overview_corrector",
    "stereo_left_corrector",
    "stereo_right_corrector",
]
