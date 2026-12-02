from dataclasses import replace
import inspect

import cv2
import numpy as np
import pytest

from navmin.vision.processors.vt11.acquisition.acquire import Vt11AcquisitionAttempt
from navmin.vision.processors.vt11.acquisition.candidate_detector import (
    CandidateDetectorConfig,
    detect_local_candidates,
)
from navmin.vision.processors.vt11.acquisition.initial_train import (
    InitialTrainConfig,
    run_initial_train,
)
from navmin.vision.processors.vt11.acquisition.roi import make_operator_selection
from navmin.vision.processors.vt11.config.loader import load_profile_config
from navmin.vision.processors.vt11.rev6_profile import apply_rev6_tracking_profile
from navmin.vision.processors.vt11.live_features import Vt11LiveFeatures
from navmin.vision.processors.vt11.runtime_config import (
    Vt11ResolvedConfig,
    Vt11RuntimeSettings,
)
from navmin.vision.processors.vt11.tracking.reacquisition import ReacquisitionConfig
from navmin.vision.processors.vt11.tracking.session import (
    TrackingSessionConfig,
    Vt11TargetSession,
    run_tracking_session,
)
from navmin.vision.processors.vt11.tracking.tracker import TrackingConfig


def _detector_config() -> CandidateDetectorConfig:
    return CandidateDetectorConfig(
        threshold_sigma=1.8,
        min_response=3.0,
        min_area_px=2,
        max_area_px=1200,
        spatial_sigma_px=35.0,
    )


def _frames(count: int, *, invisible: set[int] | None = None) -> list[np.ndarray]:
    invisible = invisible or set()
    frames = []
    for frame_index in range(count):
        frame = np.full((120, 180, 3), 28, np.uint8)
        if frame_index not in invisible:
            x = 38 + 3 * frame_index
            cv2.rectangle(frame, (x, 53), (x + 9, 61), (225, 225, 225), -1)
            cv2.rectangle(frame, (x + 7, 55), (x + 12, 58), (150, 150, 150), -1)
        frames.append(frame)
    return frames


def _stationary_frames(
    count: int, *, invisible: set[int] | None = None
) -> list[np.ndarray]:
    invisible = invisible or set()
    frames = []
    for frame_index in range(count):
        frame = np.full((120, 180, 3), 28, np.uint8)
        if frame_index not in invisible:
            cv2.rectangle(frame, (43, 53), (52, 61), (225, 225, 225), -1)
            cv2.rectangle(frame, (50, 55), (55, 58), (150, 150, 150), -1)
        frames.append(frame)
    return frames


def _train(frames: list[np.ndarray]):
    detector = _detector_config()
    selection = make_operator_selection(0, (43, 57), 65, 180, 120)
    candidate = detect_local_candidates(
        frames[0], selection, top_k=5, config=detector
    ).candidates[0]

    def reader(index: int) -> tuple[int, np.ndarray]:
        return index, frames[index].copy()

    train = run_initial_train(
        frame_reader=reader,
        frame_count=len(frames),
        frame_width=180,
        frame_height=120,
        start_frame=0,
        initial_candidate=candidate,
        roi_radius_px=65,
        detector_config=detector,
        config=InitialTrainConfig(initial_frames=7, top_k=5),
    )
    assert train.decision == "CONFIRMED"
    selected = [item for item in train.frames if item.selected is not None]
    return detector, train, selected, reader


def test_resolved_config_keeps_original_algorithm_budgets() -> None:
    day = Vt11ResolvedConfig.from_effective_config(
        "day", load_profile_config("day")
    )
    thermal = Vt11ResolvedConfig.from_effective_config(
        "thermal", load_profile_config("thermal")
    )
    assert day.initial_train.initial_frames == 7
    assert not day.initial_train.temporal_click_acquire_enabled
    assert thermal.initial_train.temporal_click_acquire_enabled
    assert thermal.initial_train.temporal_click_bootstrap_frames == 5
    assert day.reacquisition.max_frames == thermal.reacquisition.max_frames == 90
    assert not day.tracking.day_maneuver_search_enabled
    assert not thermal.tracking.day_maneuver_search_enabled
    assert day.finite_session.max_reacq_cycles == 5


def test_acquisition_attempt_is_bounded_and_creates_session_only_on_confirmed() -> None:
    frames = _frames(20)
    resolved = Vt11ResolvedConfig.from_effective_config(
        "day", load_profile_config("day")
    )
    attempt = Vt11AcquisitionAttempt(
        frame_index=0,
        frame_bgr=frames[0],
        click_xy=(43, 57),
        frame_width=180,
        frame_height=120,
        resolved_config=resolved,
    )
    assert attempt.required_window_frames == resolved.initial_train.initial_frames
    for frame_index in range(1, attempt.required_window_frames):
        assert attempt.collection_state_sizes()["raw_frames"] <= attempt.required_window_frames
        attempt.step(frame_index, frames[frame_index])
    assert attempt.result is not None
    assert attempt.result.decision == "CONFIRMED"
    assert attempt.result.target_session is not None
    assert attempt.result.target_session.next_frame_index == 7
    assert attempt.result.retrospective_replay_frames == 0
    assert attempt.collection_state_sizes()["raw_frames"] == 0


def test_acquisition_attempt_does_not_extend_ambiguous_train() -> None:
    frames = _frames(7, invisible=set(range(1, 7)))
    resolved = Vt11ResolvedConfig.from_effective_config(
        "day", load_profile_config("day")
    )
    attempt = Vt11AcquisitionAttempt(
        frame_index=0,
        frame_bgr=frames[0],
        click_xy=(43, 57),
        frame_width=180,
        frame_height=120,
        resolved_config=resolved,
    )
    for frame_index in range(1, attempt.required_window_frames):
        attempt.step(frame_index, frames[frame_index])
    assert attempt.result is not None
    assert attempt.result.decision == "AMBIGUOUS"
    assert attempt.result.target_session is None
    assert len(attempt.result.train_result.frames) == 7

    observe_config = replace(
        resolved,
        initial_train=replace(
            resolved.initial_train,
            confirm_min_valid_fraction=1.0,
            confirm_min_median_score=1.0,
            confirm_min_median_gap=1.0,
            observe_min_valid_fraction=0.0,
            observe_min_median_score=0.0,
        ),
    )
    visible = _frames(7, invisible={3})
    observe = Vt11AcquisitionAttempt(
        frame_index=0,
        frame_bgr=visible[0],
        click_xy=(43, 57),
        frame_width=180,
        frame_height=120,
        resolved_config=observe_config,
    )
    for frame_index in range(1, observe.required_window_frames):
        observe.step(frame_index, visible[frame_index])
    assert observe.result is not None
    assert observe.result.decision == "OBSERVE_MORE"
    assert observe.result.target_session is None
    assert len(observe.result.train_result.frames) == 7


def test_retrospective_catch_up_is_hidden_and_enforces_integration_limit() -> None:
    frames = _frames(20)
    resolved = Vt11ResolvedConfig.from_effective_config(
        "day", load_profile_config("day")
    )
    temporal_train = replace(
        resolved.initial_train,
        temporal_click_acquire_enabled=True,
        temporal_click_bootstrap_frames=5,
    )
    resolved = replace(resolved, initial_train=temporal_train)
    attempt = Vt11AcquisitionAttempt(
        frame_index=0,
        frame_bgr=frames[0],
        click_xy=(43, 57),
        frame_width=180,
        frame_height=120,
        resolved_config=resolved,
    )
    for frame_index in range(1, attempt.required_window_frames):
        attempt.step(frame_index, frames[frame_index])
    assert attempt.result is not None
    assert attempt.result.decision == "CONFIRMED"
    assert attempt.result.retrospective_replay_frames == 4
    assert attempt.result.target_session is not None
    assert attempt.result.target_session.next_frame_index == 11

    rejected = Vt11AcquisitionAttempt(
        frame_index=0,
        frame_bgr=frames[0],
        click_xy=(43, 57),
        frame_width=180,
        frame_height=120,
        resolved_config=resolved,
        runtime_settings=Vt11RuntimeSettings(max_retrospective_replay_frames=3),
    )
    for frame_index in range(1, rejected.required_window_frames):
        rejected.step(frame_index, frames[frame_index])
    assert rejected.result is not None
    assert rejected.result.target_session is None
    assert rejected.result.continuation_error is not None
    assert rejected.result.continuation_error.startswith(
        "RETROSPECTIVE_REPLAY_LIMIT_EXCEEDED"
    )


def test_target_session_uses_explicit_read_only_transition_api() -> None:
    frames = _frames(12)
    detector, train, selected, _reader = _train(frames)
    session = Vt11TargetSession(
        frame_width=180,
        frame_height=120,
        start_frame=7,
        reference_bank=train.reference_bank,
        initial_history=[item.selected.center for item in selected],
        initial_history_frames=[item.frame_index for item in selected],
        detector_config=detector,
        tracking_config=TrackingConfig(min_confidence_gap=0.0),
        reacquisition_config=ReacquisitionConfig(),
    )
    session.step(7, frames[7])
    snapshot = session.tracking_continuity_snapshot
    assert snapshot is not None
    assert snapshot.motion_history
    assert snapshot.previous_frame is not None
    assert not snapshot.previous_frame.flags.writeable
    source = inspect.getsource(Vt11TargetSession)
    assert "gi_frame" not in source
    assert "f_locals" not in source
    session.close()


def test_live_session_has_no_five_cycle_limit_but_batch_keeps_it() -> None:
    frame_count = 75
    invisible: set[int] = set()
    for lost_start in range(9, frame_count, 7):
        invisible.update((lost_start, lost_start + 1))
    frames = _stationary_frames(frame_count, invisible=invisible)
    detector, train, selected, reader = _train(frames)
    tracking = TrackingConfig(
        search_radius_px=65,
        max_search_radius_px=130,
        min_confidence_gap=0.0,
        lost_after_misses=2,
        track_warmup_frames=0,
    )
    reacquisition = ReacquisitionConfig(
        initial_radius_px=90,
        max_radius_px=170,
        radius_growth_px_per_frame=15,
        confirm_frames=3,
        confirm_window_frames=5,
        max_frames=8,
        min_confidence_gap=0.0,
        max_confirmation_error_px=80,
    )
    batch = run_tracking_session(
        frame_reader=reader,
        frame_count=frame_count,
        frame_width=180,
        frame_height=120,
        start_frame=7,
        reference_bank=train.reference_bank,
        initial_history=[item.selected.center for item in selected],
        initial_history_frames=[item.frame_index for item in selected],
        detector_config=detector,
        tracking_config=tracking,
        reacquisition_config=reacquisition,
        session_config=TrackingSessionConfig(max_reacq_cycles=5),
    )
    assert batch.status == "REACQ_LIMIT"
    assert batch.reacq_successes == 5

    live = Vt11TargetSession(
        frame_width=180,
        frame_height=120,
        start_frame=7,
        reference_bank=train.reference_bank,
        initial_history=[item.selected.center for item in selected],
        initial_history_frames=[item.frame_index for item in selected],
        detector_config=detector,
        tracking_config=tracking,
        reacquisition_config=reacquisition,
    )
    while live.next_frame_index < frame_count and live.terminal_status is None:
        frame_index = live.next_frame_index
        live.step(frame_index, frames[frame_index])
        sizes = live.collection_state_sizes()
        assert sizes["motion_history"] <= 40
        assert sizes.get("adaptation_events", 0) <= 32
    assert live.terminal_status is None
    assert live.reacq_successes > 5
    assert live.reacq_attempts > 5
    live.close()


def test_rev6_runtime_setting_is_typed_and_default_off() -> None:
    settings = Vt11RuntimeSettings()
    settings.validate()
    assert settings.experimental_rev6 is False

    with pytest.raises(TypeError, match="experimental_rev6 must be bool"):
        Vt11RuntimeSettings(experimental_rev6="yes").validate()  # type: ignore[arg-type]


def test_rev6_tracking_profile_is_day_only_and_does_not_mutate_inputs() -> None:
    detector = CandidateDetectorConfig()
    tracking = replace(TrackingConfig(), global_shift_enabled=True)
    reacquisition = replace(ReacquisitionConfig(), global_shift_enabled=True)

    day_detector, day_tracking, day_reacquisition = apply_rev6_tracking_profile(
        detector,
        tracking,
        reacquisition,
        is_thermal=False,
    )

    assert detector.visible_component_split_enabled is False
    assert detector.visible_window_reconstruction_enabled is False
    assert tracking.global_shift_enabled is True
    assert reacquisition.global_shift_enabled is True

    assert day_detector.visible_component_split_enabled is True
    assert day_detector.visible_window_reconstruction_enabled is True
    assert day_detector.visible_window_confirmation_enabled is True
    assert day_detector.visible_viewpoint_window_enabled is True
    assert day_detector.visible_registered_seed_enabled is True
    assert day_detector.visible_geometry_support_enabled is True
    assert day_detector.visible_window_grouping_enabled is True
    assert day_detector.visible_foreground_identity_enabled is False
    assert day_detector.visible_window_handoff_enabled is True
    assert day_detector.visible_window_pending_maneuver_enabled is True
    assert day_tracking.global_shift_enabled is False
    assert day_reacquisition.global_shift_enabled is False

    thermal = apply_rev6_tracking_profile(
        detector,
        tracking,
        reacquisition,
        is_thermal=True,
    )
    assert thermal == (detector, tracking, reacquisition)


def test_rev6_target_session_preserves_window_state_across_live_feature_toggle() -> None:
    frames = _stationary_frames(12)
    detector, train, selected, _reader = _train(frames)
    detector, tracking, reacquisition = apply_rev6_tracking_profile(
        detector,
        TrackingConfig(min_confidence_gap=0.0),
        ReacquisitionConfig(),
        is_thermal=False,
    )
    live_features = Vt11LiveFeatures("day")
    session = Vt11TargetSession(
        frame_width=180,
        frame_height=120,
        start_frame=7,
        reference_bank=train.reference_bank,
        initial_history=[item.selected.center for item in selected],
        initial_history_frames=[item.frame_index for item in selected],
        detector_config=detector,
        tracking_config=tracking,
        reacquisition_config=reacquisition,
        live_features=live_features,
    )

    reconstructor = session.window_reconstructor
    assert reconstructor is not None
    assert session._tracking_runtime is not None
    assert session._tracking_runtime.window_reconstructor is reconstructor
    assert session.detector_config.visible_window_reconstruction_enabled
    assert session.detector_config.visible_window_confirmation_enabled

    session.step(7, frames[7], source_timestamp_s=0.28)
    assert live_features.set_low_light_blur_mode(True)
    session.step(8, frames[8], source_timestamp_s=0.32)
    assert session.window_reconstructor is reconstructor
    assert session._tracking_runtime is not None
    assert session._tracking_runtime.window_reconstructor is reconstructor
    assert session.detector_config.visible_window_reconstruction_enabled
    assert session.detector_config.visible_window_confirmation_enabled

    assert live_features.set_low_light_blur_mode(False)
    session.step(9, frames[9], source_timestamp_s=0.36)
    assert session.window_reconstructor is reconstructor
    assert session._tracking_runtime is not None
    assert session._tracking_runtime.window_reconstructor is reconstructor

    # TRACK segment recreation (the same boundary used after successful REACQ)
    # must keep the one session-owned REV6 window state.
    session._tracking_runtime.close()
    session._start_tracking_runtime(session.next_frame_index)
    assert session.window_reconstructor is reconstructor
    assert session._tracking_runtime is not None
    assert session._tracking_runtime.window_reconstructor is reconstructor

    confirmation = reconstructor.confirmation
    session.close()
    assert session.window_reconstructor is None
    if confirmation is not None:
        assert not confirmation.images
        assert not confirmation.hits


def test_rev6_is_applied_only_after_confirmed_day_train() -> None:
    frames = _frames(20)
    resolved = Vt11ResolvedConfig.from_effective_config(
        "day", load_profile_config("day")
    )
    assert not resolved.detector.visible_window_reconstruction_enabled

    attempt = Vt11AcquisitionAttempt(
        frame_index=0,
        frame_bgr=frames[0],
        click_xy=(43, 57),
        frame_width=180,
        frame_height=120,
        resolved_config=resolved,
        runtime_settings=Vt11RuntimeSettings(experimental_rev6=True),
        source_timestamp_s=0.0,
    )
    assert not attempt.resolved_config.detector.visible_window_reconstruction_enabled
    for frame_index in range(1, attempt.required_window_frames):
        attempt.step(
            frame_index,
            frames[frame_index],
            source_timestamp_s=frame_index * 0.1,
        )

    assert attempt.result is not None
    assert attempt.result.decision == "CONFIRMED"
    session = attempt.result.target_session
    assert session is not None
    assert session.detector_config.visible_component_split_enabled
    assert session.detector_config.visible_window_reconstruction_enabled
    assert session.detector_config.visible_window_confirmation_enabled
    assert session.detector_config.visible_viewpoint_window_enabled
    assert session.detector_config.visible_registered_seed_enabled
    assert session.detector_config.visible_geometry_support_enabled
    assert session.detector_config.visible_window_grouping_enabled
    assert not session.detector_config.visible_foreground_identity_enabled
    assert session.detector_config.visible_window_handoff_enabled
    assert session.detector_config.visible_window_pending_maneuver_enabled
    assert not resolved.detector.visible_component_split_enabled
    assert not resolved.detector.visible_window_reconstruction_enabled
    session.close()


def test_rev6_retrospective_catchup_uses_exact_source_timestamps() -> None:
    frames = _frames(20)
    resolved = Vt11ResolvedConfig.from_effective_config(
        "day", load_profile_config("day")
    )
    resolved = replace(
        resolved,
        initial_train=replace(
            resolved.initial_train,
            temporal_click_acquire_enabled=True,
            temporal_click_bootstrap_frames=5,
        ),
    )
    attempt = Vt11AcquisitionAttempt(
        frame_index=0,
        frame_bgr=frames[0],
        click_xy=(43, 57),
        frame_width=180,
        frame_height=120,
        resolved_config=resolved,
        runtime_settings=Vt11RuntimeSettings(experimental_rev6=True),
        source_timestamp_s=0.0,
    )
    for frame_index in range(1, attempt.required_window_frames):
        assert attempt.collection_state_sizes()["source_timestamps"] <= (
            attempt.required_window_frames
        )
        attempt.step(
            frame_index,
            frames[frame_index],
            source_timestamp_s=frame_index * 0.1,
        )

    assert attempt.result is not None
    assert attempt.result.retrospective_replay_frames == 4
    session = attempt.result.target_session
    assert session is not None
    reconstructor = session.window_reconstructor
    assert reconstructor is not None
    confirmation = reconstructor.confirmation
    assert confirmation is not None
    assert confirmation.last_frame == 10
    assert confirmation.last_time == 1.0
    assert len(confirmation.images) == 4
    assert attempt.collection_state_sizes()["source_timestamps"] == 0
    session.close()


def test_rev6_acquisition_window_state_stays_bounded() -> None:
    frames = _frames(30)
    resolved = Vt11ResolvedConfig.from_effective_config(
        "day", load_profile_config("day")
    )
    attempt = Vt11AcquisitionAttempt(
        frame_index=0,
        frame_bgr=frames[0],
        click_xy=(43, 57),
        frame_width=180,
        frame_height=120,
        resolved_config=resolved,
        runtime_settings=Vt11RuntimeSettings(experimental_rev6=True),
        source_timestamp_s=0.0,
    )
    for frame_index in range(1, attempt.required_window_frames):
        attempt.step(
            frame_index,
            frames[frame_index],
            source_timestamp_s=frame_index * 0.04,
        )
    assert attempt.result is not None
    assert attempt.result.decision == "CONFIRMED"
    session = attempt.result.target_session
    assert session is not None

    while session.next_frame_index < len(frames) and session.terminal_status is None:
        frame_index = session.next_frame_index
        session.step(
            frame_index,
            frames[frame_index],
            source_timestamp_s=frame_index * 0.04,
        )
        sizes = session.collection_state_sizes()
        assert sizes.get("window_confirmation_images", 0) <= 8
        assert sizes.get("window_confirmation_hits", 0) <= 4
        assert sizes["motion_history"] <= 40
        assert sizes.get("adaptation_events", 0) <= 32

    assert session.next_frame_index == len(frames)
    session.close()
