from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from navmin.contracts import (
    BBox,
    CameraRole,
    FramePacket,
    TargetRef,
    TrackedObject,
    VisionResult,
)
from navmin.vision.pi_capture_clock import PiCaptureClock
from navmin.vision.stereo_target_join import StereoPairingKind, StereoTargetJoiner
from navmin.vision.stereo_timestamp_pairing import (
    StereoPairTimeBasis,
    TimestampStereoPairer,
)


class _ClockSocket:
    def __init__(self) -> None:
        self.request = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def settimeout(self, _timeout):
        return None

    def sendto(self, data, _endpoint):
        self.request = json.loads(data)

    def recvfrom(self, _size):
        response = {
            "v": 1, "id": self.request["id"], "ok": True,
            "clock": {
                "boot_receive_ns": 1_001_000_000,
                "boot_send_ns": 1_001_100_000,
                "sensor_origin_ns": 900_000_000,
            },
        }
        return json.dumps(response).encode(), ("192.168.137.3", 8893)


def test_pi_capture_clock_maps_sensor_pts_using_two_way_exchange() -> None:
    ticks = iter((2_000_000_000, 2_002_100_000, 2_003_000_000))
    clock = PiCaptureClock(
        CameraRole.STEREO_RIGHT,
        clock_ns=lambda: next(ticks),
        socket_factory=lambda *_args: _ClockSocket(),
    )
    sample = clock.refresh(attempts=1)
    assert sample.uncertainty_ns == 1_000_000
    assert sample.boot_to_pc_offset_ns == 1_000_000_000
    assert clock.map_pts(100_000_000, 2_020_000_000) == (2_000_000_000, 1_012_180)


def _frame(camera: CameraRole, frame_id: int, receive_ms: int, capture_ms: int | None) -> FramePacket:
    return FramePacket(
        camera=camera,
        generation=1,
        frame_id=frame_id,
        capture_id=None,
        receive_timestamp_ns=receive_ms * 1_000_000,
        image=np.zeros((20, 40, 3), dtype=np.uint8),
        capture_started_pc_ns=(None if capture_ms is None else capture_ms * 1_000_000),
        capture_time_uncertainty_ns=(None if capture_ms is None else 1_000_000),
    )


def test_capture_pair_uses_sensor_start_instead_of_receive_time() -> None:
    pairer = TimestampStereoPairer(
        right_frame_buffer_size=4,
        pair_timeout_ms=100,
        max_timestamp_skew_ms=8,
        time_basis=StereoPairTimeBasis.CAPTURE_START,
    )
    pairer.start_generation(CameraRole.STEREO_LEFT, 1)
    pairer.start_generation(CameraRole.STEREO_RIGHT, 1)
    assert pairer.offer_frame(_frame(CameraRole.STEREO_RIGHT, 1, 150, 101)) is None
    pair = pairer.offer_frame(_frame(CameraRole.STEREO_LEFT, 1, 110, 100))
    assert pair is not None
    assert pair.identity.timestamp_skew_ns == 1_000_000
    assert pair.identity.time_basis is StereoPairTimeBasis.CAPTURE_START
    assert pairer.offer_frame(_frame(CameraRole.STEREO_RIGHT, 2, 200, None)) is None


def test_capture_pair_rejects_skew_when_clock_uncertainty_exceeds_budget() -> None:
    pairer = TimestampStereoPairer(
        right_frame_buffer_size=4, pair_timeout_ms=100,
        time_basis=StereoPairTimeBasis.CAPTURE_START,
    )
    pairer.start_generation(CameraRole.STEREO_LEFT, 1)
    pairer.start_generation(CameraRole.STEREO_RIGHT, 1)
    pairer.offer_frame(_frame(CameraRole.STEREO_RIGHT, 1, 150, 107))
    assert pairer.offer_frame(_frame(CameraRole.STEREO_LEFT, 1, 110, 100)) is None


def test_dual_join_requires_matching_right_detection() -> None:
    pairer = TimestampStereoPairer(
        right_frame_buffer_size=4, pair_timeout_ms=100,
        time_basis=StereoPairTimeBasis.CAPTURE_START,
    )
    pairer.start_generation(CameraRole.STEREO_LEFT, 1)
    pairer.start_generation(CameraRole.STEREO_RIGHT, 1)
    right = _frame(CameraRole.STEREO_RIGHT, 1, 150, 101)
    left = _frame(CameraRole.STEREO_LEFT, 1, 110, 100)
    pairer.offer_frame(right)
    pair = pairer.offer_frame(left)
    assert pair is not None
    joiner = StereoTargetJoiner()
    joiner.start_generation(1)
    joiner.set_target(TargetRef(CameraRole.STEREO_LEFT, 1, 7))
    joiner.set_dual_detector_enabled(True)
    left_result = VisionResult(left, (TrackedObject(7, BBox(16, 5, 8, 8), 0, 0, 1),), 0)
    right_result = VisionResult(right, (TrackedObject(9, BBox(12, 6, 8, 8), 0, 0, 1),), 0)
    assert joiner.offer_pair(pair) is None
    assert joiner.offer_vision_result(left_result) is None
    observation = joiner.offer_vision_result(right_result)
    assert observation is not None
    assert observation.pairing_kind is StereoPairingKind.CAPTURE_DUAL

    joiner.offer_pair(pair)
    joiner.offer_vision_result(left_result)
    unrelated = replace(right_result, tracked_objects=(TrackedObject(9, BBox(12, 35, 8, 2), 0, 0, 1),))
    assert joiner.offer_vision_result(unrelated) is None
