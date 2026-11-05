#!/usr/bin/env python3
"""Send Picamera2 JPEG frames with sensor-relative capture time in RTP PTS."""

from __future__ import annotations

import argparse
import signal
import sys
from collections import deque
from threading import Event, Lock


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--width", type=int, default=1296)
    parser.add_argument("--height", type=int, default=972)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--rotation", type=int, choices=(0, 180), default=0)
    parser.add_argument(
        "--jpeg-encoder", choices=("auto", "hardware", "software"), default="auto"
    )
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument(
        "--noise-reduction",
        choices=("off", "fast", "high-quality"),
        default=None,
    )
    args = parser.parse_args()

    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    from libcamera import Transform, controls
    from picamera2 import Picamera2
    from picamera2.encoders import MJPEGEncoder, Quality
    from picamera2.outputs import Output

    class SensorTimestampMJPEGEncoder(MJPEGEncoder):
        """Preserve sensor timestamps if the V4L2 JPEG driver drops buffer PTS."""

        def __init__(self) -> None:
            super().__init__()
            self.framerate = args.fps
            self._sensor_timestamps: deque[int] = deque()
            self._timestamp_lock = Lock()

        def _timestamp(self, request) -> int:
            timestamp_us = super()._timestamp(request)
            with self._timestamp_lock:
                self._sensor_timestamps.append(timestamp_us)
            return timestamp_us

        def outputframe(
            self,
            frame,
            keyframe=True,
            timestamp=None,
            packet=None,
            audio=False,
        ) -> None:
            with self._timestamp_lock:
                sensor_timestamp = (
                    self._sensor_timestamps.popleft()
                    if self._sensor_timestamps
                    else None
                )
            if sensor_timestamp is None:
                raise RuntimeError("MJPEG encoder output has no sensor timestamp")
            del timestamp
            super().outputframe(
                frame,
                keyframe=keyframe,
                timestamp=sensor_timestamp,
                packet=packet,
                audio=audio,
            )

    hardware_encoder = None
    if args.jpeg_encoder != "software":
        try:
            hardware_encoder = SensorTimestampMJPEGEncoder()
        except RuntimeError:
            if args.jpeg_encoder == "hardware":
                raise
            print(
                "hardware MJPEG encoder unavailable; using software JPEG",
                file=sys.stderr,
            )
    if hardware_encoder is None:
        import simplejpeg

    class GstAppSrcOutput(Output):
        def __init__(self) -> None:
            super().__init__()
            self.failure: BaseException | None = None

        def outputframe(
            self,
            frame,
            keyframe=True,
            timestamp=None,
            packet=None,
            audio=False,
        ) -> None:
            del keyframe, packet
            if audio or frame is None or not self.recording:
                return
            if timestamp is None:
                self.failure = RuntimeError("MJPEG encoder omitted the frame timestamp")
                return
            buffer = Gst.Buffer.new_allocate(None, len(frame), None)
            buffer.fill(0, frame)
            buffer.pts = int(timestamp) * Gst.USECOND
            buffer.dts = Gst.CLOCK_TIME_NONE
            buffer.duration = Gst.SECOND // args.fps
            flow = source.emit("push-buffer", buffer)
            if flow != Gst.FlowReturn.OK:
                self.failure = RuntimeError(f"GStreamer appsrc push failed: {flow}")

    Gst.init(None)
    pipeline = Gst.parse_launch(
        "appsrc name=source is-live=true format=time do-timestamp=false "
        f"caps=image/jpeg,framerate={args.fps}/1 "
        "! jpegparse ! rtpjpegpay pt=26 "
        f"! udpsink host={args.host} port={args.port} sync=false async=false"
    )
    source = pipeline.get_by_name("source")
    if source is None:
        raise RuntimeError("GStreamer appsrc was not created")

    transform = Transform(hflip=args.rotation == 180, vflip=args.rotation == 180)
    camera = Picamera2()
    camera_controls = {"FrameRate": float(args.fps)}
    if args.noise_reduction is not None:
        noise_modes = {
            "off": controls.draft.NoiseReductionModeEnum.Off,
            "fast": controls.draft.NoiseReductionModeEnum.Fast,
            "high-quality": controls.draft.NoiseReductionModeEnum.HighQuality,
        }
        camera_controls["NoiseReductionMode"] = noise_modes[args.noise_reduction]
    camera.configure(
        camera.create_video_configuration(
            main={
                "size": (args.width, args.height),
                "format": "YUV420" if hardware_encoder is not None else "RGB888",
            },
            transform=transform,
            controls=camera_controls,
            buffer_count=4,
        )
    )
    stop_requested = Event()
    camera_started = False
    recording_started = False
    appsrc_output = GstAppSrcOutput() if hardware_encoder is not None else None

    def stop(_signum, _frame):
        stop_requested.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    state = pipeline.set_state(Gst.State.PLAYING)
    if state == Gst.StateChangeReturn.FAILURE:
        camera.close()
        raise RuntimeError("GStreamer pipeline failed to start")

    first_sensor_timestamp: int | None = None
    try:
        if hardware_encoder is not None:
            camera.start_recording(
                hardware_encoder,
                appsrc_output,
                quality=Quality.MEDIUM,
            )
            recording_started = True
        else:
            camera.start()
            camera_started = True

        while not stop_requested.wait(0.1):
            if appsrc_output is not None and appsrc_output.failure is not None:
                raise appsrc_output.failure

            if hardware_encoder is None:
                request = camera.capture_request()
                try:
                    metadata = request.get_metadata()
                    sensor_timestamp = int(metadata["SensorTimestamp"])
                    rgb = request.make_array("main")
                    payload = simplejpeg.encode_jpeg(
                        rgb,
                        quality=args.jpeg_quality,
                        colorspace="rgb",
                        colorsubsampling="420",
                        fastdct=True,
                    )
                finally:
                    request.release()

                if first_sensor_timestamp is None:
                    first_sensor_timestamp = sensor_timestamp
                buffer = Gst.Buffer.new_allocate(None, len(payload), None)
                buffer.fill(0, payload)
                buffer.pts = sensor_timestamp - first_sensor_timestamp
                buffer.dts = Gst.CLOCK_TIME_NONE
                buffer.duration = Gst.SECOND // args.fps
                flow = source.emit("push-buffer", buffer)
                if flow != Gst.FlowReturn.OK:
                    raise RuntimeError(f"GStreamer appsrc push failed: {flow}")
    finally:
        if recording_started:
            camera.stop_recording()
        elif camera_started:
            camera.stop()
        camera.close()
        source.emit("end-of-stream")
        pipeline.set_state(Gst.State.NULL)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"camera sender: {exc}", file=sys.stderr)
        raise SystemExit(1)
