from __future__ import annotations

import cv2
import numpy as np
import pytest

from navmin.contracts import CameraRole, CameraSessionStarted, FramePacket
from navmin.vision.focus_feedback import (
    FocusFeedbackConfig,
    FocusFeedbackMode,
    FocusFeedbackRuntime,
)


def _image(*, blur_sigma: float = 0.0, size: int = 96) -> np.ndarray:
    y, x = np.indices((size, size))
    gray = (((x // 4) + (y // 4)) % 2 * 255).astype(np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if blur_sigma > 0.0:
        image = cv2.GaussianBlur(image, (0, 0), blur_sigma)
    return image


def _frame(
    camera: CameraRole,
    image: np.ndarray,
    *,
    generation: int = 1,
    frame_id: int = 0,
) -> FramePacket:
    return FramePacket(
        camera=camera,
        generation=generation,
        frame_id=frame_id,
        capture_id=frame_id,
        receive_timestamp_ns=1_000_000_000 + frame_id * 50_000_000,
        image=image,
    )


def _session(camera: CameraRole, generation: int) -> CameraSessionStarted:
    class _CameraModel:
        def pixel_to_ray(self, x_px: float, y_px: float):  # pragma: no cover - unused
            del x_px, y_px
            raise NotImplementedError

        def ray_to_pixel(self, ray):  # pragma: no cover - unused
            del ray
            raise NotImplementedError

    return CameraSessionStarted(
        camera=camera,
        generation=generation,
        camera_model=_CameraModel(),
        timestamp_ns=0,
    )


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    [
        ({"roi_fraction": 0.0}, ValueError),
        ({"roi_fraction": 1.1}, ValueError),
        ({"ema_alpha": 0.0}, ValueError),
        ({"ema_alpha": 1.1}, ValueError),
        ({"min_frequency_hz": 0.0}, ValueError),
        ({"min_frequency_hz": 2200.0, "max_frequency_hz": 2200.0}, ValueError),
        ({"frequency_deadband_hz": -1.0}, ValueError),
    ],
)
def test_focus_feedback_config_rejects_invalid_values(kwargs, exception) -> None:
    with pytest.raises(exception):
        FocusFeedbackConfig(**kwargs)


def test_focus_feedback_ignores_off_overview_and_nonselected_stereo() -> None:
    runtime = FocusFeedbackRuntime()

    assert runtime.on_corrected_frame(_frame(CameraRole.STEREO_LEFT, _image())) is None

    runtime.set_mode(FocusFeedbackMode.LEFT)
    assert runtime.on_corrected_frame(_frame(CameraRole.OVERVIEW, _image())) is None
    assert runtime.on_corrected_frame(_frame(CameraRole.STEREO_RIGHT, _image())) is None
    assert runtime.state.latest_sample is None


def test_focus_feedback_scores_only_center_third_roi() -> None:
    image = _image()
    image[32:64, 32:64] = 127
    runtime = FocusFeedbackRuntime(FocusFeedbackConfig(ema_alpha=1.0))
    runtime.set_mode(FocusFeedbackMode.LEFT)

    sample = runtime.on_corrected_frame(_frame(CameraRole.STEREO_LEFT, image))

    assert sample is not None
    assert sample.raw_score == pytest.approx(0.0)
    assert sample.smoothed_score == pytest.approx(0.0)
    assert sample.best_score == pytest.approx(0.0)
    assert sample.relative_score == pytest.approx(0.0)
    assert sample.frequency_hz == pytest.approx(650.0)


def test_focus_feedback_best_score_is_session_max_and_tone_falls_when_focus_worsens() -> None:
    runtime = FocusFeedbackRuntime(
        FocusFeedbackConfig(ema_alpha=0.5, frequency_deadband_hz=0.0)
    )
    runtime.set_mode(FocusFeedbackMode.LEFT)

    blurred = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(blur_sigma=3.0), frame_id=0)
    )
    sharp = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(), frame_id=1)
    )
    worse = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(blur_sigma=5.0), frame_id=2)
    )

    assert blurred is not None
    assert sharp is not None
    assert worse is not None
    assert sharp.smoothed_score > blurred.smoothed_score
    assert sharp.best_score == pytest.approx(sharp.smoothed_score)
    assert sharp.relative_score == pytest.approx(1.0)
    assert sharp.frequency_hz == pytest.approx(2200.0)
    assert worse.best_score == pytest.approx(sharp.best_score)
    assert 0.0 <= worse.relative_score < 1.0
    assert 650.0 <= worse.frequency_hz < 2200.0


def test_focus_feedback_deadband_holds_small_frequency_changes() -> None:
    runtime = FocusFeedbackRuntime(
        FocusFeedbackConfig(ema_alpha=1.0, frequency_deadband_hz=100.0)
    )
    scores = iter((100.0, 95.0, 80.0))
    runtime._sharpness_score = lambda _image: next(scores)  # type: ignore[method-assign]
    runtime.set_mode(FocusFeedbackMode.LEFT)

    first = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(), frame_id=0)
    )
    second = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(), frame_id=1)
    )
    third = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(), frame_id=2)
    )

    assert first is not None and second is not None and third is not None
    assert first.frequency_hz == pytest.approx(2200.0)
    assert second.frequency_hz == pytest.approx(first.frequency_hz)
    assert third.frequency_hz < second.frequency_hz


def test_focus_feedback_mode_change_starts_fresh_camera_session() -> None:
    runtime = FocusFeedbackRuntime(FocusFeedbackConfig(ema_alpha=1.0))
    left_state = runtime.set_mode(FocusFeedbackMode.LEFT)
    left = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(), frame_id=0)
    )
    assert left is not None

    right_state = runtime.set_mode(FocusFeedbackMode.RIGHT)
    assert right_state.session_id > left_state.session_id
    assert right_state.latest_sample is None
    assert (
        runtime.on_corrected_frame(
            _frame(CameraRole.STEREO_LEFT, _image(), frame_id=1)
        )
        is None
    )

    right = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_RIGHT, _image(blur_sigma=4.0), frame_id=0)
    )
    assert right is not None
    assert right.session_id == right_state.session_id
    assert right.best_score == pytest.approx(right.smoothed_score)
    assert right.relative_score == pytest.approx(1.0)
    assert right.frequency_hz == pytest.approx(2200.0)


def test_focus_feedback_camera_generation_change_resets_best_and_latest_sample() -> None:
    runtime = FocusFeedbackRuntime(FocusFeedbackConfig(ema_alpha=1.0))
    runtime.set_mode(FocusFeedbackMode.LEFT)
    runtime.on_camera_session_started(_session(CameraRole.STEREO_LEFT, 1))
    first = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(), generation=1, frame_id=0)
    )
    assert first is not None
    first_session_id = first.session_id

    runtime.on_camera_session_started(_session(CameraRole.STEREO_LEFT, 2))
    state = runtime.state
    assert state.session_id > first_session_id
    assert state.active_generation == 2
    assert state.latest_sample is None

    restarted = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(blur_sigma=5.0), generation=2, frame_id=0)
    )
    assert restarted is not None
    assert restarted.session_id == state.session_id
    assert restarted.best_score == pytest.approx(restarted.smoothed_score)
    assert restarted.frequency_hz == pytest.approx(2200.0)


def test_focus_feedback_ignores_stale_generation_after_restart() -> None:
    runtime = FocusFeedbackRuntime(FocusFeedbackConfig(ema_alpha=1.0))
    runtime.set_mode(FocusFeedbackMode.LEFT)
    runtime.on_camera_session_started(_session(CameraRole.STEREO_LEFT, 2))
    current = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(), generation=2, frame_id=0)
    )
    assert current is not None

    stale = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, _image(blur_sigma=5.0), generation=1, frame_id=9)
    )

    assert stale is None
    assert runtime.state.latest_sample == current
    assert runtime.state.active_generation == 2


def test_focus_feedback_off_invalidates_current_session_sample() -> None:
    runtime = FocusFeedbackRuntime()
    runtime.set_mode(FocusFeedbackMode.LEFT)
    assert (
        runtime.on_corrected_frame(_frame(CameraRole.STEREO_LEFT, _image()))
        is not None
    )

    state = runtime.set_mode(FocusFeedbackMode.OFF)

    assert state.mode is FocusFeedbackMode.OFF
    assert state.active_camera is None
    assert state.active_generation is None
    assert state.latest_sample is None
    assert runtime.sample_updates.get() is None


def test_focus_feedback_invalid_images_fail_locally_without_raising() -> None:
    runtime = FocusFeedbackRuntime()
    runtime.set_mode(FocusFeedbackMode.LEFT)

    too_small = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, np.zeros((2, 2, 3), dtype=np.uint8))
    )
    invalid_channels = runtime.on_corrected_frame(
        _frame(CameraRole.STEREO_LEFT, np.zeros((10, 10, 2), dtype=np.uint8))
    )

    assert too_small is None
    assert invalid_channels is None
    assert runtime.sample_updates.get() is None
