"""Low-latency GStreamer decoded-frame sources for Vision."""

from __future__ import annotations

import logging
from collections.abc import Callable
from threading import Event, Lock, Thread
from time import monotonic_ns
from typing import Protocol
from urllib.parse import urlsplit

import numpy as np

from navmin.concurrency import LatestValue
from navmin.config.models import (
    RtpJpegSourceConfig,
    RtpJpegTimestampMode,
    RtspDecoderMode,
    RtspProtocol,
    RtspSourceConfig,
)
from navmin.contracts import FrameSourceTimestamp, FrameTimestampSource
from navmin.vision.pi_capture_clock import PiCaptureClock

from .pipeline import DecodedFrame

LOGGER = logging.getLogger(__name__)

RTP_JPEG_CAPS = (
    "application/x-rtp,media=video,encoding-name=JPEG,payload=26,clock-rate=90000"
)
RTP_JPEG_GSTREAMER_ELEMENTS = (
    "udpsrc",
    "rtpjpegdepay",
    "jpegdec",
    "videoconvert",
    "appsink",
)
RTP_JPEG_SENSOR_TIMESTAMP_GSTREAMER_ELEMENTS = ("rtpjitterbuffer",)
RTSP_H264_GSTREAMER_ELEMENTS = (
    "rtspsrc",
    "rtph264depay",
    "h264parse",
    "avdec_h264",
    "videoconvert",
    "appsink",
)

_GSTREAMER_RUNTIME_LOCK = Lock()
_GSTREAMER_MODULES: list[tuple[object, object]] = []


class CameraSourceError(RuntimeError):
    """Base error for the production decoded-frame source."""


class UnsupportedCameraTransportError(CameraSourceError):
    """The configured transport is not implemented by this source."""


class GStreamerUnavailableError(CameraSourceError):
    """PyGObject/GStreamer runtime is unavailable or incomplete."""


class CameraTimestampDiscontinuityError(CameraSourceError):
    """Configured source timestamp stream is missing or not strictly increasing."""


def _import_gstreamer_modules() -> tuple[object, object]:
    try:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import GLib, Gst, GstApp

        Gst.init(None)
        _ = GstApp.AppSink
    except (AttributeError, ImportError, ValueError) as exc:
        raise GStreamerUnavailableError(
            "PyGObject with Gst 1.0 and GstApp 1.0 is required"
        ) from exc
    return GLib, Gst


def _load_gstreamer_modules() -> tuple[object, object]:
    with _GSTREAMER_RUNTIME_LOCK:
        if _GSTREAMER_MODULES:
            return _GSTREAMER_MODULES[0]
        modules = _import_gstreamer_modules()
        _GSTREAMER_MODULES.append(modules)
        return modules


def initialize_gstreamer_runtime() -> None:
    """Initialize PyGObject/GStreamer once before camera worker threads start."""
    _load_gstreamer_modules()


def find_missing_gstreamer_elements(element_names: tuple[str, ...]) -> tuple[str, ...]:
    """Return missing Gst element factories using the shared initialized runtime."""
    _glib, gst = _load_gstreamer_modules()
    element_factory = gst.ElementFactory
    return tuple(
        name for name in element_names if element_factory.find(name) is None
    )


class _SourceBackend(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def poll_failure(self) -> BaseException | None: ...


BackendFactory = Callable[
    [
        str,
        Callable[[np.ndarray, int | None], None],
        Callable[[BaseException], None],
    ],
    _SourceBackend,
]


def _gst_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def rtsp_uri_for_diagnostics(uri: str) -> str:
    """Return an RTSP endpoint description without userinfo/query credentials."""
    parsed = urlsplit(uri)
    host = parsed.hostname or "<invalid-host>"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = f":{parsed.port}" if parsed.port is not None else ""
    except ValueError:
        port = ":<invalid-port>"
    path = parsed.path or ""
    return f"{parsed.scheme or 'rtsp'}://{host}{port}{path}"


def _rtsp_error_for_diagnostics(error: BaseException, uri: str) -> BaseException:
    """Remove configured RTSP credentials/query data from surfaced error text."""
    text = str(error)
    parsed = urlsplit(uri)
    safe_uri = rtsp_uri_for_diagnostics(uri)
    sanitized = text.replace(uri, safe_uri)
    if parsed.netloc:
        sanitized = sanitized.replace(parsed.netloc, urlsplit(safe_uri).netloc)
    if parsed.query:
        sanitized = sanitized.replace(parsed.query, "<redacted-query>")
    if parsed.password:
        sanitized = sanitized.replace(parsed.password, "<redacted>")
    if parsed.username:
        sanitized = sanitized.replace(parsed.username, "<redacted>")
    if sanitized == text:
        return error
    return CameraSourceError(sanitized)


def _appsink_description(buffer_size: int) -> str:
    return (
        "appsink name=sink emit-signals=true "
        f"max-buffers={buffer_size} drop=true sync=false"
    )


def _transport_timestamp_ns(gst: object, buffer: object) -> int | None:
    pts = int(buffer.pts)
    return None if pts == int(gst.CLOCK_TIME_NONE) else pts


def _is_h264_video_stream_caps(caps: object) -> bool:
    """Return whether pre-transport rtspsrc caps identify H.264 video.

    During ``rtspsrc::select-stream`` the caps are derived from SDP but their
    structure name can still be ``application/x-unknown``.  ``rtspsrc`` changes
    that name to the negotiated RTP media type later, while configuring the
    transport.  The stable fields available at selection time are ``media`` and
    ``encoding-name``.
    """
    try:
        size = int(caps.get_size())
    except (AttributeError, TypeError, ValueError):
        return False
    for index in range(size):
        try:
            structure = caps.get_structure(index)
            media = structure.get_string("media")
            encoding_name = structure.get_string("encoding-name")
        except (AttributeError, TypeError, ValueError):
            continue
        if (
            str(media or "").lower() == "video"
            and str(encoding_name or "").upper() == "H264"
        ):
            return True
    return False


def build_rtp_jpeg_pipeline_description(config: RtpJpegSourceConfig) -> str:
    """Build the production RTP/JPEG receiver pipeline."""
    timestamp_stage = (
        "! rtpjitterbuffer latency=0 mode=0 "
        if config.timestamp_mode is RtpJpegTimestampMode.SENSOR_RTP_PTS
        else ""
    )
    return (
        f"udpsrc address={_gst_quote(config.bind_address)} port={config.port} "
        f"caps={_gst_quote(RTP_JPEG_CAPS)} "
        f"{timestamp_stage}"
        "! rtpjpegdepay "
        "! jpegdec "
        "! videoconvert "
        "! video/x-raw,format=BGR "
        f"! {_appsink_description(config.buffer_size)}"
    )


def build_rtsp_pipeline_description(config: RtspSourceConfig) -> str:
    """Build the H.264 RTSP receiver pipeline for the supported v1 modes."""
    if config.decoder_mode is not RtspDecoderMode.SOFTWARE:
        raise UnsupportedCameraTransportError(
            f"unsupported RTSP decoder mode: {config.decoder_mode!r}"
        )
    if config.protocol not in (RtspProtocol.TCP, RtspProtocol.UDP):
        raise UnsupportedCameraTransportError(
            f"unsupported RTSP protocol: {config.protocol!r}"
        )
    drop_on_latency = "true" if config.drop_on_latency else "false"
    return (
        f"rtspsrc name=rtsp_source location={_gst_quote(config.uri)} "
        f"protocols={config.protocol.value} "
        f"latency={config.latency_ms} "
        f"drop-on-latency={drop_on_latency} "
        "! rtph264depay "
        "! video/x-h264,stream-format=byte-stream,alignment=au "
        "! h264parse config-interval=-1 "
        "! avdec_h264 "
        "! videoconvert "
        "! video/x-raw,format=BGR "
        f"! {_appsink_description(config.buffer_size)}"
    )


class _GStreamerDecodedFrameSource:
    """Shared Gst/appsink lifecycle for transport-specific decoded sources."""

    def __init__(
        self,
        pipeline_description: str,
        *,
        source_description: str,
        supports_reconnect: bool,
        require_strict_transport_timestamp: bool = False,
        frame_timestamp_source: FrameTimestampSource = FrameTimestampSource.RECEIVE_TIME,
        error_sanitizer: Callable[[BaseException], BaseException] | None = None,
        timestamp_clock_ns: Callable[[], int] = monotonic_ns,
        backend_factory: BackendFactory | None = None,
    ) -> None:
        self.pipeline_description = pipeline_description
        self._source_description = source_description
        self._timestamp_clock_ns = timestamp_clock_ns
        self._backend_factory = backend_factory or _default_backend_factory
        self._supports_reconnect = supports_reconnect
        self._require_strict_transport_timestamp = require_strict_transport_timestamp
        self._configured_frame_timestamp_source = frame_timestamp_source
        self._active_frame_timestamp_source = frame_timestamp_source
        self._fallback_receive_time_next_session = False
        self._last_transport_timestamp_ns: int | None = None
        self._error_sanitizer = error_sanitizer or (lambda error: error)
        self._latest: LatestValue[DecodedFrame] = LatestValue()
        self._last_read_revision = 0
        self._backend: _SourceBackend | None = None
        self._active_session_id: int | None = None
        self._next_session_id = 1
        self._failure: BaseException | None = None
        self._started = False
        self._state_lock = Lock()
        self._capture_clock: PiCaptureClock | None = None
        self._capture_clock_stop = Event()
        self._capture_clock_thread: Thread | None = None

    @property
    def supports_reconnect(self) -> bool:
        return self._supports_reconnect

    @property
    def failure(self) -> BaseException | None:
        self._poll_backend_failure()
        with self._state_lock:
            return self._failure

    @property
    def started(self) -> bool:
        with self._state_lock:
            return self._started

    def start(self) -> None:
        with self._state_lock:
            if self._started:
                return
            session_id = self._next_session_id
            self._next_session_id += 1
            self._failure = None
            self._last_transport_timestamp_ns = None
            if self._fallback_receive_time_next_session:
                self._active_frame_timestamp_source = FrameTimestampSource.RECEIVE_TIME
                self._fallback_receive_time_next_session = False
            else:
                self._active_frame_timestamp_source = (
                    self._configured_frame_timestamp_source
                )
            self._last_read_revision = self._latest.snapshot().revision
            try:
                backend = self._backend_factory(
                    self.pipeline_description,
                    lambda frame, transport_timestamp_ns, capture_rtp_timestamp_ns=None: self._publish_frame(
                        session_id,
                        frame,
                        transport_timestamp_ns,
                        capture_rtp_timestamp_ns,
                    ),
                    lambda error: self._record_failure(session_id, error),
                )
            except CameraSourceError as exc:
                safe_error = self._sanitize_error(exc)
                raise safe_error from None
            self._backend = backend
            self._active_session_id = session_id
        try:
            backend.start()
        except CameraSourceError as exc:
            safe_error = self._sanitize_error(exc)
            self._record_failure(session_id, safe_error)
            try:
                backend.stop()
            finally:
                with self._state_lock:
                    if self._active_session_id == session_id:
                        self._backend = None
                        self._active_session_id = None
            raise safe_error from None
        with self._state_lock:
            if self._active_session_id == session_id:
                self._started = True
        LOGGER.info(
            "GStreamer camera source started %s effective_timestamp_source=%s",
            self._source_description,
            self._active_frame_timestamp_source.value,
        )

    def stop(self) -> None:
        self._capture_clock_stop.set()
        clock_thread = self._capture_clock_thread
        if clock_thread is not None:
            clock_thread.join(timeout=2.0)
            self._capture_clock_thread = None
        with self._state_lock:
            backend = self._backend
            was_started = self._started
            self._started = False
            self._backend = None
            self._active_session_id = None
            self._last_transport_timestamp_ns = None
        if backend is not None:
            backend.stop()
        if was_started:
            LOGGER.info("GStreamer camera source stopped %s", self._source_description)

    def read(self) -> DecodedFrame | None:
        self._poll_backend_failure()
        snapshot = self._latest.snapshot()
        if snapshot.value is None or snapshot.revision <= self._last_read_revision:
            return None
        self._last_read_revision = snapshot.revision
        return snapshot.value

    def _publish_frame(
        self,
        session_id: int,
        frame: np.ndarray,
        transport_timestamp_ns: int | None,
        capture_rtp_timestamp_ns: int | None = None,
    ) -> None:
        if not isinstance(frame, np.ndarray):
            self._record_failure(
                session_id, CameraSourceError("decoded frame must be numpy.ndarray")
            )
            return
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            self._record_failure(
                session_id,
                CameraSourceError(
                    "decoded frame must be BGR uint8 HxWx3, "
                    f"got {frame.dtype} {frame.shape!r}"
                ),
            )
            return
        owned = np.array(frame, copy=True, order="C")
        with self._state_lock:
            if session_id != self._active_session_id or self._failure is not None:
                return
            if (
                self._require_strict_transport_timestamp
                and self._active_frame_timestamp_source
                is FrameTimestampSource.SENSOR_RTP_PTS
            ):
                timestamp_error = self._transport_timestamp_error_locked(
                    transport_timestamp_ns
                )
                if timestamp_error is not None:
                    if self._last_transport_timestamp_ns is None:
                        self._active_frame_timestamp_source = (
                            FrameTimestampSource.RECEIVE_TIME
                        )
                        LOGGER.warning(
                            "GStreamer timestamp fallback for current source session "
                            "%s reason=%s",
                            self._source_description,
                            timestamp_error,
                        )
                    else:
                        self._fallback_receive_time_next_session = True
                        if self._failure is None:
                            self._failure = timestamp_error
                        LOGGER.warning(
                            "GStreamer timestamp discontinuity; reconnecting into "
                            "receive-time fallback %s reason=%s",
                            self._source_description,
                            timestamp_error,
                        )
                        return
            receive_timestamp_ns = self._timestamp_clock_ns()
            source_timestamp_ns = (
                transport_timestamp_ns
                if self._active_frame_timestamp_source
                is FrameTimestampSource.SENSOR_RTP_PTS
                else receive_timestamp_ns
            )
            if source_timestamp_ns is None:
                # Sensor mode either publishes a valid PTS or switches the whole
                # source session to receive-time before reaching this boundary.
                return
            capture_mapping = (
                self._capture_clock.map_pts(
                    capture_rtp_timestamp_ns, self._capture_clock.now_ns()
                )
                if self._capture_clock is not None
                and capture_rtp_timestamp_ns is not None
                and self._active_frame_timestamp_source is FrameTimestampSource.SENSOR_RTP_PTS
                else None
            )
            self._latest.publish(
                DecodedFrame(
                    image=owned,
                    capture_id=None,
                    receive_timestamp_ns=receive_timestamp_ns,
                    transport_timestamp_ns=transport_timestamp_ns,
                    source_timestamp=FrameSourceTimestamp(
                        source=self._active_frame_timestamp_source,
                        timestamp_ns=source_timestamp_ns,
                    ),
                    capture_started_pc_ns=(None if capture_mapping is None else capture_mapping[0]),
                    capture_time_uncertainty_ns=(None if capture_mapping is None else capture_mapping[1]),
                )
            )

    def _transport_timestamp_error_locked(
        self, transport_timestamp_ns: int | None
    ) -> CameraTimestampDiscontinuityError | None:
        if transport_timestamp_ns is None:
            return CameraTimestampDiscontinuityError(
                "timestamp-capable RTP/JPEG source produced a frame without PTS"
            )
        if type(transport_timestamp_ns) is not int or transport_timestamp_ns < 0:
            return CameraTimestampDiscontinuityError(
                "timestamp-capable RTP/JPEG source produced an invalid PTS: "
                f"{transport_timestamp_ns!r}"
            )
        previous = self._last_transport_timestamp_ns
        if previous is not None and transport_timestamp_ns <= previous:
            return CameraTimestampDiscontinuityError(
                "timestamp-capable RTP/JPEG source PTS is not strictly increasing: "
                f"previous={previous} current={transport_timestamp_ns}"
            )
        self._last_transport_timestamp_ns = transport_timestamp_ns
        return None

    def _record_failure(self, session_id: int, error: BaseException) -> None:
        safe_error = self._sanitize_error(error)
        with self._state_lock:
            if session_id == self._active_session_id and self._failure is None:
                self._failure = safe_error

    def _sanitize_error(self, error: BaseException) -> BaseException:
        return self._error_sanitizer(error)

    def _poll_backend_failure(self) -> None:
        with self._state_lock:
            backend = self._backend
            session_id = self._active_session_id
        if backend is None or session_id is None:
            return
        error = backend.poll_failure()
        if error is not None:
            self._record_failure(session_id, error)


class GStreamerRtpJpegSource(_GStreamerDecodedFrameSource):
    """RTP/JPEG-over-UDP source exposing only the freshest decoded BGR frame."""

    def __init__(
        self,
        config: RtpJpegSourceConfig,
        *,
        timestamp_clock_ns: Callable[[], int] = monotonic_ns,
        backend_factory: BackendFactory | None = None,
    ) -> None:
        sensor_timestamp_mode = (
            config.timestamp_mode is RtpJpegTimestampMode.SENSOR_RTP_PTS
        )
        super().__init__(
            build_rtp_jpeg_pipeline_description(config),
            source_description=(
                f"bind={config.bind_address} port={config.port} "
                f"timestamp_mode={config.timestamp_mode.value}"
            ),
            supports_reconnect=True,
            require_strict_transport_timestamp=sensor_timestamp_mode,
            frame_timestamp_source=(
                FrameTimestampSource.SENSOR_RTP_PTS
                if sensor_timestamp_mode
                else FrameTimestampSource.RECEIVE_TIME
            ),
            timestamp_clock_ns=timestamp_clock_ns,
            backend_factory=backend_factory,
        )

    def set_capture_clock(self, capture_clock: PiCaptureClock) -> None:
        if self.started:
            raise RuntimeError("capture clock must be attached before source start")
        self._capture_clock = capture_clock
        self.pipeline_description = self.pipeline_description.replace(
            "! rtpjpegdepay ", "! rtpjpegdepay name=rtp_capture_depay ",
        )

    def start(self) -> None:
        if self._capture_clock is not None and not self.started:
            self._capture_clock.invalidate()
        super().start()
        if self._capture_clock is not None and self._capture_clock_thread is None:
            self._capture_clock_stop = Event()
            self._capture_clock_thread = Thread(
                target=self._refresh_capture_clock,
                name="pi-capture-clock",
                daemon=True,
            )
            self._capture_clock_thread.start()

    def _refresh_capture_clock(self) -> None:
        assert self._capture_clock is not None
        while not self._capture_clock_stop.is_set():
            try:
                self._capture_clock.refresh()
            except (OSError, ValueError, TypeError):
                self._capture_clock.invalidate()
            self._capture_clock_stop.wait(5.0)


class GStreamerRtspSource(_GStreamerDecodedFrameSource):
    """H.264 RTSP source exposing only the freshest decoded BGR frame."""

    def __init__(
        self,
        config: RtspSourceConfig,
        *,
        timestamp_clock_ns: Callable[[], int] = monotonic_ns,
        backend_factory: BackendFactory | None = None,
    ) -> None:
        super().__init__(
            build_rtsp_pipeline_description(config),
            source_description=(
                f"uri={rtsp_uri_for_diagnostics(config.uri)} "
                f"protocol={config.protocol.value} "
                f"latency_ms={config.latency_ms}"
            ),
            supports_reconnect=True,
            error_sanitizer=lambda error: _rtsp_error_for_diagnostics(error, config.uri),
            timestamp_clock_ns=timestamp_clock_ns,
            backend_factory=backend_factory,
        )


class _PyGObjectGstBackend:
    """Thin owner-local PyGObject adapter; no GLib application loop is required."""

    def __init__(
        self,
        pipeline_description: str,
        on_frame: Callable[[np.ndarray, int | None], None],
        on_failure: Callable[[BaseException], None],
    ) -> None:
        GLib, Gst = _load_gstreamer_modules()
        self._GLib = GLib
        self._Gst = Gst
        self._on_frame = on_frame
        self._on_failure = on_failure
        try:
            self._pipeline = Gst.parse_launch(pipeline_description)
        except GLib.Error as exc:
            raise CameraSourceError(f"cannot create GStreamer pipeline: {exc}") from exc
        self._sink = self._pipeline.get_by_name("sink")
        if self._sink is None:
            raise CameraSourceError("GStreamer pipeline does not expose appsink 'sink'")
        self._sink.connect("new-sample", self._on_new_sample)
        self._rtp_capture_depay = self._pipeline.get_by_name("rtp_capture_depay")
        self._capture_pts_lock = Lock()
        self._capture_pts_by_gst_pts: dict[int, int] = {}
        if self._rtp_capture_depay is not None:
            pad = self._rtp_capture_depay.get_static_pad("sink")
            if pad is None:
                raise CameraSourceError("RTP capture probe pad is unavailable")
            pad.add_probe(Gst.PadProbeType.BUFFER, self._on_rtp_packet)
        self._selected_rtsp_stream_num: int | None = None
        self._rtsp_source = self._pipeline.get_by_name("rtsp_source")
        self._rtsp_select_stream_handler_id: int | None = None
        if self._rtsp_source is not None:
            self._rtsp_select_stream_handler_id = self._rtsp_source.connect(
                "select-stream", self._on_select_rtsp_stream
            )
        self._bus = self._pipeline.get_bus()

    def start(self) -> None:
        result = self._pipeline.set_state(self._Gst.State.PLAYING)
        if result == self._Gst.StateChangeReturn.FAILURE:
            raise CameraSourceError("GStreamer pipeline failed to enter PLAYING")

    def stop(self) -> None:
        try:
            result = self._pipeline.set_state(self._Gst.State.NULL)
        except self._GLib.Error as exc:
            raise CameraSourceError(f"cannot stop GStreamer pipeline: {exc}") from exc
        finally:
            if (
                self._rtsp_source is not None
                and self._rtsp_select_stream_handler_id is not None
            ):
                self._rtsp_source.disconnect(self._rtsp_select_stream_handler_id)
                self._rtsp_select_stream_handler_id = None
        if result == self._Gst.StateChangeReturn.FAILURE:
            raise CameraSourceError("GStreamer pipeline failed to enter NULL")

    def poll_failure(self) -> BaseException | None:
        message = self._bus.timed_pop_filtered(
            0,
            self._Gst.MessageType.ERROR | self._Gst.MessageType.EOS,
        )
        if message is None:
            return None
        if message.type == self._Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            detail = f": {debug}" if debug else ""
            return CameraSourceError(f"GStreamer error: {error}{detail}")
        return CameraSourceError("GStreamer stream reached EOS")

    def _on_select_rtsp_stream(self, _source, stream_num: int, caps) -> bool:
        if self._selected_rtsp_stream_num is not None:
            return stream_num == self._selected_rtsp_stream_num
        if not _is_h264_video_stream_caps(caps):
            return False
        self._selected_rtsp_stream_num = stream_num
        return True

    def _on_new_sample(self, sink):
        Gst = self._Gst
        try:
            frame, transport_timestamp_ns = self._copy_sample_frame(sink)
        except CameraSourceError as exc:
            self._on_failure(exc)
            return Gst.FlowReturn.ERROR
        if self._rtp_capture_depay is None:
            self._on_frame(frame, transport_timestamp_ns)
        else:
            with self._capture_pts_lock:
                capture_pts_ns = self._capture_pts_by_gst_pts.pop(transport_timestamp_ns, None)
            self._on_frame(frame, transport_timestamp_ns, capture_pts_ns)
        return Gst.FlowReturn.OK

    def _on_rtp_packet(self, _pad, info):
        buffer = info.get_buffer()
        if buffer is None:
            return self._Gst.PadProbeReturn.OK
        gst_pts = _transport_timestamp_ns(self._Gst, buffer)
        if gst_pts is None:
            return self._Gst.PadProbeReturn.OK
        success, mapping = buffer.map(self._Gst.MapFlags.READ)
        if not success:
            return self._Gst.PadProbeReturn.OK
        try:
            data = mapping.data
            if len(data) < 12 or data[0] >> 6 != 2:
                return self._Gst.PadProbeReturn.OK
            rtp_timestamp = int.from_bytes(data[4:8], "big")
        finally:
            buffer.unmap(mapping)
        with self._capture_pts_lock:
            self._capture_pts_by_gst_pts[gst_pts] = rtp_timestamp * 1_000_000_000 // 90_000
            if len(self._capture_pts_by_gst_pts) > 128:
                self._capture_pts_by_gst_pts.pop(next(iter(self._capture_pts_by_gst_pts)))
        return self._Gst.PadProbeReturn.OK

    def _copy_sample_frame(self, sink) -> tuple[np.ndarray, int | None]:
        Gst = self._Gst
        try:
            sample = sink.emit("pull-sample")
            if sample is None:
                raise CameraSourceError("GStreamer appsink returned no sample")
            caps = sample.get_caps()
            if caps is None or caps.get_size() < 1:
                raise CameraSourceError("decoded GStreamer sample has no caps")
            structure = caps.get_structure(0)
            width = int(structure.get_value("width"))
            height = int(structure.get_value("height"))
            if width <= 0 or height <= 0:
                raise CameraSourceError(
                    f"decoded GStreamer sample has invalid size {width}x{height}"
                )
            buffer = sample.get_buffer()
            if buffer is None:
                raise CameraSourceError("decoded GStreamer sample has no buffer")
            transport_timestamp_ns = _transport_timestamp_ns(Gst, buffer)
            success, map_info = buffer.map(Gst.MapFlags.READ)
            if not success:
                raise CameraSourceError("cannot map decoded GStreamer buffer")
            try:
                expected_bytes = width * height * 3
                raw = np.frombuffer(map_info.data, dtype=np.uint8)
                if raw.size != expected_bytes:
                    raise CameraSourceError(
                        "decoded BGR buffer size does not match caps: "
                        f"{raw.size} bytes for {width}x{height}"
                    )
                # Gst owns map_info.data. The independent copy must happen before unmap.
                return raw.reshape((height, width, 3)).copy(), transport_timestamp_ns
            finally:
                buffer.unmap(map_info)
        except CameraSourceError:
            raise
        except (
            self._GLib.Error,
            BufferError,
            OverflowError,
            TypeError,
            ValueError,
        ) as exc:
            raise CameraSourceError(f"cannot decode GStreamer sample: {exc}") from exc


def _default_backend_factory(
    pipeline_description: str,
    on_frame: Callable[[np.ndarray, int | None], None],
    on_failure: Callable[[BaseException], None],
) -> _SourceBackend:
    return _PyGObjectGstBackend(pipeline_description, on_frame, on_failure)


__all__ = [
    "RTP_JPEG_CAPS",
    "RTP_JPEG_GSTREAMER_ELEMENTS",
    "RTP_JPEG_SENSOR_TIMESTAMP_GSTREAMER_ELEMENTS",
    "RTSP_H264_GSTREAMER_ELEMENTS",
    "CameraSourceError",
    "CameraTimestampDiscontinuityError",
    "GStreamerRtpJpegSource",
    "GStreamerRtspSource",
    "GStreamerUnavailableError",
    "UnsupportedCameraTransportError",
    "build_rtp_jpeg_pipeline_description",
    "build_rtsp_pipeline_description",
    "find_missing_gstreamer_elements",
    "initialize_gstreamer_runtime",
    "rtsp_uri_for_diagnostics",
]
