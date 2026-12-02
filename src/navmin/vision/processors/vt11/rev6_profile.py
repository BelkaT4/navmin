"""Experimental REV6 TRACK/REACQ profile for the embedded VT11 backend.

Acquisition and INITIAL TRAIN intentionally remain on the ordinary DAY profile.
The returned dataclasses are copies; caller-owned baseline configuration is never
mutated.  THERMAL is deliberately unchanged by REV6.
"""
from __future__ import annotations

from dataclasses import replace

from navmin.vision.processors.vt11.acquisition.candidate_detector import (
    CandidateDetectorConfig,
)
from navmin.vision.processors.vt11.tracking.reacquisition import ReacquisitionConfig
from navmin.vision.processors.vt11.tracking.tracker import TrackingConfig


def apply_rev6_tracking_profile(
    detector_config: CandidateDetectorConfig,
    tracking_config: TrackingConfig,
    reacquisition_config: ReacquisitionConfig,
    *,
    is_thermal: bool,
) -> tuple[CandidateDetectorConfig, TrackingConfig, ReacquisitionConfig]:
    """Return the frozen REV6 review profile without mutating its inputs."""
    if is_thermal:
        return detector_config, tracking_config, reacquisition_config

    return (
        replace(
            detector_config,
            visible_component_split_enabled=True,
            visible_window_reconstruction_enabled=True,
            visible_window_confirmation_enabled=True,
            visible_viewpoint_window_enabled=True,
            visible_registered_seed_enabled=True,
            visible_geometry_support_enabled=True,
            visible_window_grouping_enabled=True,
            visible_foreground_identity_enabled=False,
            visible_window_handoff_enabled=True,
            visible_window_pending_maneuver_enabled=True,
        ),
        replace(tracking_config, global_shift_enabled=False),
        replace(reacquisition_config, global_shift_enabled=False),
    )


__all__ = ["apply_rev6_tracking_profile"]
