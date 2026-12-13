#!/usr/bin/env python3
"""Send Raspberry Pi camera JPEG frames with sensor-relative RTP timestamps."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from threading import Event, Lock


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--width", type=int, default=1296)
    parser.add_argument("--height", type=int, default=976)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--rotation", type=int, choices=(0, 180), default=0)
    parser.add_argument(
        "--jpeg-encoder",
        choices=("auto", "hardware", "software"),
        default="auto",
    )
    parser.add_argument(
        "--hardware-quality",
        choices=("very-low", "low", "medium", "high", "very-high"),
        default="high",
        help="Picamera2/V4L2 MJPEG quality preset for the hardware encoder",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=85,
        help="JPEG quality used only by the software encoder fallback",
    )
    parser.add_argument("--overview-calibration", type=Path)
    parser.add_argument("--stereo-calibration", type=Path)
    parser.add_argument("--camera-role", choices=("stereo-left", "stereo-right"))
    parser.add_argument(
        "--noise-reduction",
        choices=("off", "fast", "high-quality"),
        default=None,
    )
    parser.add_argument("--exposure-us", type=int)
    parser.add_argument("--analogue-gain", type=float)
    parser.add_argument("--awb-enabled", choices=("on", "off"), default="on")
    parser.add_argument("--red-gain", type=float)
    parser.add_argument("--blue-gain", type=float)
    parser.add_argument("--brightness", type=float)
    parser.add_argument("--contrast", type=float)
    parser.add_argument("--saturation", type=float)
    parser.add_argument("--sharpness", type=float)
    return parser


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.stereo_calibration is not None and args.camera_role is None:
        parser.error("--stereo-calibration requires --camera-role")
    if args.overview_calibration is not None and (
        args.stereo_calibration is not None or args.camera_role is not None
    ):
        parser.error("overview and stereo calibration cannot be used together")
    if args.width <= 0 or args.height <= 0:
        parser.error("camera width and height must be positive")
    if args.fps <= 0:
        parser.error("camera FPS must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    if args.exposure_us is not None and not 30 <= args.exposure_us <= 1_000_000:
        parser.error("--exposure-us must be in [30, 1000000]")
    for name, low, high in (
        ("analogue_gain", 1.0, 16.0),
        ("red_gain", 0.0, 32.0),
        ("blue_gain", 0.0, 32.0),
        ("brightness", -1.0, 1.0),
        ("contrast", 0.0, 32.0),
        ("saturation", 0.0, 32.0),
        ("sharpness", 0.0, 16.0),
    ):
        value = getattr(args, name)
        if value is not None and not low <= value <= high:
            parser.error(f"--{name.replace('_', '-')} must be in [{low}, {high}]")
    if (args.red_gain is None) != (args.blue_gain is None):
        parser.error("--red-gain and --blue-gain must be used together")
    if (args.exposure_us is None) != (args.analogue_gain is None):
        parser.error("--exposure-us and --analogue-gain must be used together")
    if args.red_gain is not None and args.awb_enabled == "on":
        parser.error("manual colour gains require --awb-enabled off")
    return args


def _sensor_origin_path(role: str | None) -> Path | None:
    return None if role is None else Path(f"/tmp/navmin-{role}-sensor-origin.json")


def _write_sensor_origin(path: Path | None, sensor_timestamp_ns: int) -> None:
    if path is None:
        return
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps({"pid": os.getpid(), "sensor_origin_ns": sensor_timestamp_ns}),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_rectify_maps(args: argparse.Namespace):
    if args.overview_calibration is None and args.stereo_calibration is None:
        return None

    import cv2
    import numpy as np

    size = (args.width, args.height)
    if args.overview_calibration is not None:
        calibration = json.loads(args.overview_calibration.read_text(encoding="utf-8"))
        calibrated_size = (calibration["image_width"], calibration["image_height"])
        if size != calibrated_size:
            raise ValueError(
                f"camera size {size[0]}x{size[1]} does not match overview calibration "
                f"{calibrated_size[0]}x{calibrated_size[1]}"
            )
        return cv2.fisheye.initUndistortRectifyMap(
            np.asarray(calibration["K"], dtype=np.float64),
            np.asarray(calibration["D"], dtype=np.float64).reshape(4, 1),
            np.eye(3, dtype=np.float64),
            np.asarray(calibration["new_camera_matrix"], dtype=np.float64),
            size,
            cv2.CV_16SC2,
        )

    calibration = json.loads(args.stereo_calibration.read_text(encoding="utf-8"))
    calibrated_size = (calibration["image_width"], calibration["image_height"])
    if size != calibrated_size:
        raise ValueError(
            f"camera size {size[0]}x{size[1]} does not match stereo calibration "
            f"{calibrated_size[0]}x{calibrated_size[1]}"
        )
    role = "left" if args.camera_role == "stereo-left" else "right"
    matrix = np.asarray(calibration[f"K_{role}"], dtype=np.float64)
    distortion = np.asarray(calibration[f"D_{role}"], dtype=np.float64)
    rotation = np.asarray(
        calibration["R1" if role == "left" else "R2"], dtype=np.float64
    )
    projection = np.asarray(
        calibration["P1" if role == "left" else "P2"], dtype=np.float64
    )
    return cv2.initUndistortRectifyMap(
        matrix,
        distortion,
        rotation,
        projection,
        size,
        cv2.CV_16SC2,
    )


def _hardware_stream_format(rectify_maps) -> str:
    """Use RGB when OpenCV must edit pixels before V4L2 MJPEG encoding."""
    return "RGB888" if rectify_maps is not None else "YUV420"


def _rectify_frame_in_place(image, rectify_maps, scratch) -> None:
    """Remap one RGB/BGR camera buffer and copy the result back before encoding."""
    import cv2

    if image is None:
        raise RuntimeError("Picamera2 mapped camera buffer is unavailable")
    if image.shape != scratch.shape:
        raise RuntimeError(
            f"mapped camera buffer shape {image.shape!r} does not match "
            f"expected {scratch.shape!r}"
        )
    cv2.remap(
        image,
        rectify_maps[0],
        rectify_maps[1],
        interpolation=cv2.INTER_LINEAR,
        dst=scratch,
        borderMode=cv2.BORDER_CONSTANT,
    )
    image[...] = scratch


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    sensor_origin_path = _sensor_origin_path(args.camera_role)
    if sensor_origin_path is not None:
        sensor_origin_path.unlink(missing_ok=True)

    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    from libcamera import Transform, controls
    from picamera2 import MappedArray, Picamera2
    from picamera2.encoders import MJPEGEncoder, Quality
    from picamera2.outputs import Output

    rectify_maps = _load_rectify_maps(args)
    if rectify_maps is not None:
        import cv2
        import numpy as np

    class SensorTimestampMJPEGEncoder(MJPEGEncoder):
        """Preserve sensor timestamps if the V4L2 JPEG driver drops buffer PTS."""

        def __init__(self) -> None:
            super().__init__()
            self.framerate = args.fps
            self._sensor_timestamps: deque[int] = deque()
            self._timestamp_lock = Lock()

        def _timestamp(self, request) -> int:
            timestamp_us = super()._timestamp(request)
            if timestamp_us == 0:
                sensor_timestamp_ns = int(request.request.metadata[controls.SensorTimestamp])
                _write_sensor_origin(sensor_origin_path, sensor_timestamp_ns // 1000 * 1000)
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
        "! jpegparse ! rtpjpegpay pt=26 timestamp-offset=0 "
        f"! udpsink host={args.host} port={args.port} sync=false async=false"
    )
    source = pipeline.get_by_name("source")
    if source is None:
        raise RuntimeError("GStreamer appsrc was not created")

    transform = Transform(hflip=args.rotation == 180, vflip=args.rotation == 180)
    camera = Picamera2()
    camera_controls = {"FrameRate": float(args.fps)}
    if args.exposure_us is not None or args.analogue_gain is not None:
        camera_controls["AeEnable"] = False
    if args.exposure_us is not None:
        camera_controls["ExposureTime"] = args.exposure_us
    if args.analogue_gain is not None:
        camera_controls["AnalogueGain"] = args.analogue_gain
    camera_controls["AwbEnable"] = args.awb_enabled == "on"
    if args.red_gain is not None:
        camera_controls["AwbEnable"] = False
        camera_controls["ColourGains"] = (args.red_gain, args.blue_gain)
    for name, control in (
        ("brightness", "Brightness"),
        ("contrast", "Contrast"),
        ("saturation", "Saturation"),
        ("sharpness", "Sharpness"),
    ):
        value = getattr(args, name)
        if value is not None:
            camera_controls[control] = value
    if args.noise_reduction is not None:
        noise_modes = {
            "off": controls.draft.NoiseReductionModeEnum.Off,
            "fast": controls.draft.NoiseReductionModeEnum.Fast,
            "high-quality": controls.draft.NoiseReductionModeEnum.HighQuality,
        }
        camera_controls["NoiseReductionMode"] = noise_modes[args.noise_reduction]

    hardware_stream_format = (
        _hardware_stream_format(rectify_maps)
        if hardware_encoder is not None
        else "RGB888"
    )
    camera.configure(
        camera.create_video_configuration(
            main={
                "size": (args.width, args.height),
                "format": hardware_stream_format,
            },
            transform=transform,
            controls=camera_controls,
            buffer_count=4,
        )
    )

    if hardware_encoder is not None and rectify_maps is not None:
        scratch = np.empty((args.height, args.width, 3), dtype=np.uint8)

        def rectify_before_encode(request) -> None:
            with MappedArray(request, "main") as mapped:
                _rectify_frame_in_place(mapped.array, rectify_maps, scratch)

        # Picamera2 runs pre_callback before every video encoder. The mapped RGB888
        # buffer is therefore corrected before the V4L2 MJPEG encoder consumes it.
        camera.pre_callback = rectify_before_encode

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
            hardware_quality = {
                "very-low": Quality.VERY_LOW,
                "low": Quality.LOW,
                "medium": Quality.MEDIUM,
                "high": Quality.HIGH,
                "very-high": Quality.VERY_HIGH,
            }[args.hardware_quality]
            camera.start_recording(
                hardware_encoder,
                appsrc_output,
                quality=hardware_quality,
            )
            recording_started = True
        else:
            camera.start()
            camera_started = True

        while not stop_requested.is_set():
            if hardware_encoder is not None:
                if appsrc_output.failure is not None:
                    raise appsrc_output.failure
                stop_requested.wait(0.1)
                continue

            # capture_request() already waits for a new camera frame. An extra
            # polling sleep here throttles the remap/JPEG path and can make its
            # sensor timestamps appear stalled to the RTP receiver.
            request = camera.capture_request()
            try:
                metadata = request.get_metadata()
                sensor_timestamp = int(metadata["SensorTimestamp"])
                bgr = request.make_array("main")
                if rectify_maps is not None:
                    bgr = cv2.remap(
                        bgr,
                        rectify_maps[0],
                        rectify_maps[1],
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                    )
                payload = simplejpeg.encode_jpeg(
                    bgr,
                    quality=args.jpeg_quality,
                    # Picamera2's RGB888 array is BGR-ordered in memory.
                    colorspace="bgr",
                    colorsubsampling="420",
                    fastdct=True,
                )
            finally:
                request.release()

            if first_sensor_timestamp is None:
                first_sensor_timestamp = sensor_timestamp
                _write_sensor_origin(sensor_origin_path, sensor_timestamp)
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
        if sensor_origin_path is not None:
            sensor_origin_path.unlink(missing_ok=True)
        source.emit("end-of-stream")
        pipeline.set_state(Gst.State.NULL)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"camera sender: {exc}", file=sys.stderr)
        raise SystemExit(1)
