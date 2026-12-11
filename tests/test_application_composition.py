from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pytest

import navmin.application as application_module
from navmin.application import (
    ApplicationFactories,
    ApplicationShutdownError,
    build_application_runtime,
)
from navmin.calibration import OverviewCalibration, StereoCalibration
from navmin.concurrency import LatestValue
from navmin.config import load_config
from navmin.config.models import (
    AimingConfig,
    AimPointConfig,
    AimPointsConfig,
    AppConfig,
    AxesConfig,
    AxisMechanicsConfig,
    CameraConfig,
    CamerasConfig,
    ImuConfig,
    OverviewCameraConfig,
    PidControllerConfig,
    ProcessingScope,
    RtpJpegSourceConfig,
    RtspDecoderMode,
    RtspProtocol,
    RtspSourceConfig,
    SerialConfig,
    StereoDistanceConfig,
    Stm32Config,
    TrackingVisualizationConfig,
    TurretConfig,
    UiConfig,
    VisionConfig,
    VisionDistanceConfig,
)
from navmin.contracts import (
    CameraRole,
    ConfigUpdate,
    DistanceSource,
    MotorState,
    MoveRelativeCommand,
    PlatformMotionRate,
    TargetRef,
    TrackingError,
    TurretConnectionState,
)
from navmin.core import DistanceMeasurementMode
from navmin.imu import ImuCalibration, ImuRuntime
from navmin.motion_calibration import MotionProfile
from navmin.turret.protocol import CommandCode
from navmin.turret.simulator import FakeStm32Endpoint, FakeTransport
from navmin.turret.worker import TurretWorker
from navmin.vision.camera_source import create_camera_source
from navmin.vision.focus_buzzer import FocusBuzzerTransport
from navmin.vision.focus_feedback import FocusFeedbackMode
from navmin.vision.gstreamer_source import (
    GStreamerRtpJpegSource,
    GStreamerRtspSource,
)
from navmin.vision.pipeline import InMemoryFrameSource
from navmin.vision.processor import VisionProcessorSelection, VisionRuntimeSettings

WIDTH = 32
HEIGHT = 24
K = ((20.0, 0.0, 15.0), (0.0, 20.0, 11.0), (0.0, 0.0, 1.0))
IDENTITY_3X3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


def _camera(
    port: int,
    *,
    enabled: bool = True,
    processing_enabled: bool = False,
    frames_already_corrected: bool = False,
) -> CameraConfig:
    return CameraConfig(
        enabled=enabled,
        source=RtpJpegSourceConfig(
            bind_address="0.0.0.0",
            port=port,
            buffer_size=1,
            frames_already_corrected=frames_already_corrected,
        ),
        processing_enabled=processing_enabled,
        vision_processor_class="Legacy14VisionProcessor",
        vision_processor_profile="default",
    )


def _overview_camera(
    port: int,
    *,
    processing_enabled: bool = False,
) -> OverviewCameraConfig:
    camera = _camera(port, processing_enabled=processing_enabled)
    return OverviewCameraConfig(
        enabled=camera.enabled,
        source=camera.source,
        processing_enabled=camera.processing_enabled,
        vision_processor_class=camera.vision_processor_class,
        vision_processor_profile=camera.vision_processor_profile,
        calibration_file="calibration/overview.json",
    )


def _rtsp_camera(uri: str) -> CameraConfig:
    return CameraConfig(
        enabled=True,
        source=RtspSourceConfig(
            uri=uri,
            protocol=RtspProtocol.TCP,
            decoder_mode=RtspDecoderMode.SOFTWARE,
            latency_ms=100,
            drop_on_latency=True,
            buffer_size=1,
        ),
        processing_enabled=False,
        vision_processor_class="Legacy14VisionProcessor",
        vision_processor_profile="default",
    )


def _default_tracking_control_config():
    defaults = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "defaults"
        / "navmin.json"
    )
    return load_config(defaults).tracking_control


def _config(
    *,
    stereo_left_enabled: bool = True,
    stereo_right_enabled: bool = False,
    stereo_enabled: bool = False,
    imu_enabled: bool = False,
    overview_processing_enabled: bool = False,
    stereo_left_processing_enabled: bool = False,
    stereo_right_processing_enabled: bool = False,
    processing_scope: ProcessingScope = ProcessingScope.MAIN_AND_PREVIEW,
    default_camera: CameraRole = CameraRole.OVERVIEW,
    opencv_threads: int = 4,
) -> AppConfig:
    center = AimPointConfig(x_px=None, y_px=None)
    axis = AxisMechanicsConfig(
        invert=False,
        full_steps_per_revolution=2000,
        microstep_divider=16,
        max_relative_move_deg=45.0,
    )
    return AppConfig(
        schema_version=7,
        vision=VisionConfig(
            processing_scope=processing_scope,
            cameras=CamerasConfig(
                overview=_overview_camera(
                    8888,
                    processing_enabled=overview_processing_enabled,
                ),
                stereo_left=_camera(
                    8889,
                    enabled=stereo_left_enabled,
                    processing_enabled=stereo_left_processing_enabled,
                ),
                stereo_right=_camera(
                    8890,
                    enabled=stereo_right_enabled,
                    processing_enabled=stereo_right_processing_enabled,
                ),
            ),
            distance=VisionDistanceConfig(
                source=DistanceSource.MANUAL,
                manual_distance_m=100.0,
                distance_stale_timeout_ms=300,
                stereo=StereoDistanceConfig(
                    stereo_enabled=stereo_enabled,
                    right_frame_buffer_size=4,
                    pair_timeout_ms=100,
                    calibration_file="calibration/stereo.json",
                ),
            ),
            camera_stale_timeout_ms=500,
            simulation_mode=False,
            opencv_threads=opencv_threads,
        ),
        aiming=AimingConfig(
            target_lost_timeout_ms=500,
            aim_points=AimPointsConfig(overview=center, stereo_left=center, stereo_right=center),
        ),
        tracking_control=_default_tracking_control_config(),
        tracking_visualization=TrackingVisualizationConfig(
            show_search_region=False,
            show_best_candidate=False,
            show_control_prediction=False,
        ),
        imu=ImuConfig(
            enabled=imu_enabled,
            bind_address="0.0.0.0",
            port=8891,
            expected_source=None,
            calibration_file="calibration/imu.json",
        ),
        turret=TurretConfig(
            serial=SerialConfig(
                port="/dev/ttyUSB0",
                baudrate=9600,
                response_timeout_ms=25,
                max_retries=1,
                inter_request_delay_ms=1,
            ),
            axes=AxesConfig(x=axis, y=axis),
            controller=PidControllerConfig(
                pid_kp_x=1.0,
                pid_ki_x=0.0,
                pid_kd_x=0.0,
                pid_kp_y=1.0,
                pid_ki_y=0.0,
                pid_kd_y=0.0,
            ),
            stm32=Stm32Config(
                max_speed_x_deg_s=50.0,
                max_speed_y_deg_s=50.0,
                acceleration_x_deg_s2=100.0,
                acceleration_y_deg_s2=100.0,
                velocity_watchdog_timeout_ms=200,
            ),
            emulate_stm32=False,
        ),
        ui=UiConfig(
            default_camera=default_camera,
            show_fps=False,
            show_stereo_right_diagnostics=False,
            show_stereo_right_camera=True,
        ),
    )


def _overview_calibration() -> OverviewCalibration:
    return OverviewCalibration(
        schema_version=1,
        image_width=WIDTH,
        image_height=HEIGHT,
        K=K,
        D=(0.0, 0.0, 0.0, 0.0),
        new_camera_matrix=K,
    )


def _stereo_calibration() -> StereoCalibration:
    projection = (
        (20.0, 0.0, 15.0, 0.0),
        (0.0, 20.0, 11.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
    )
    return StereoCalibration(
        schema_version=1,
        translation_unit="m",
        image_width=WIDTH,
        image_height=HEIGHT,
        K_left=K,
        D_left=(0.0, 0.0, 0.0, 0.0, 0.0),
        K_right=K,
        D_right=(0.0, 0.0, 0.0, 0.0, 0.0),
        R=IDENTITY_3X3,
        T=(-0.46, 0.0, 0.0),
        R1=IDENTITY_3X3,
        R2=IDENTITY_3X3,
        P1=projection,
        P2=projection,
        Q=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
    )


def test_runtime_rtp_production_source_uses_precorrected_working_frame(monkeypatch) -> None:
    sentinel = object()
    calls: list[CameraRole] = []

    def build_precorrected(camera, **_kwargs):
        calls.append(camera)
        return sentinel

    monkeypatch.setattr(
        application_module,
        "build_precorrected_working_frame_corrector",
        build_precorrected,
    )
    monkeypatch.setattr(
        application_module,
        "stereo_left_corrector",
        lambda _calibration: pytest.fail("production RTP must not remap on the PC"),
    )

    actual = application_module._runtime_camera_corrector(
        camera=CameraRole.STEREO_LEFT,
        camera_config=_camera(8889, frames_already_corrected=True),
        source_factory=create_camera_source,
        stereo_calibration=_stereo_calibration(),
    )

    assert actual is sentinel
    assert calls == [CameraRole.STEREO_LEFT]


def test_runtime_raw_rtp_production_source_keeps_pc_side_correction(monkeypatch) -> None:
    sentinel = object()
    calls: list[str] = []

    monkeypatch.setattr(
        application_module,
        "build_precorrected_working_frame_corrector",
        lambda *_args, **_kwargs: pytest.fail("raw RTP must be remapped on the PC"),
    )
    monkeypatch.setattr(
        application_module,
        "stereo_left_corrector",
        lambda _calibration: calls.append("raw") or sentinel,
    )

    actual = application_module._runtime_camera_corrector(
        camera=CameraRole.STEREO_LEFT,
        camera_config=_camera(8889, frames_already_corrected=False),
        source_factory=create_camera_source,
        stereo_calibration=_stereo_calibration(),
    )

    assert actual is sentinel
    assert calls == ["raw"]


def test_runtime_injected_rtp_source_keeps_pc_side_correction(monkeypatch) -> None:
    sentinel = object()
    calls: list[str] = []

    monkeypatch.setattr(
        application_module,
        "build_precorrected_working_frame_corrector",
        lambda *_args, **_kwargs: pytest.fail("injected source must keep PC correction"),
    )
    monkeypatch.setattr(
        application_module,
        "stereo_left_corrector",
        lambda _calibration: calls.append("raw") or sentinel,
    )

    actual = application_module._runtime_camera_corrector(
        camera=CameraRole.STEREO_LEFT,
        camera_config=_camera(8889),
        source_factory=lambda _config: InMemoryFrameSource(),
        stereo_calibration=_stereo_calibration(),
    )

    assert actual is sentinel
    assert calls == ["raw"]


def test_runtime_rtsp_source_keeps_pc_side_correction(monkeypatch) -> None:
    sentinel = object()
    calls: list[str] = []

    monkeypatch.setattr(
        application_module,
        "build_precorrected_working_frame_corrector",
        lambda *_args, **_kwargs: pytest.fail("RTSP must keep PC correction"),
    )
    monkeypatch.setattr(
        application_module,
        "stereo_left_corrector",
        lambda _calibration: calls.append("raw") or sentinel,
    )

    actual = application_module._runtime_camera_corrector(
        camera=CameraRole.STEREO_LEFT,
        camera_config=replace(
            _camera(8889),
            source=_rtsp_camera("rtsp://camera/stream").source,
        ),
        source_factory=create_camera_source,
        stereo_calibration=_stereo_calibration(),
    )

    assert actual is sentinel
    assert calls == ["raw"]


class _FakeFocusBuzzerTransport(FocusBuzzerTransport):
    def __init__(self) -> None:
        self.samples = []
        self.closed = False

    def send_sample(self, sample) -> bool:
        if self.closed:
            return False
        self.samples.append(sample)
        return True

    def close(self) -> None:
        self.closed = True


def _injected_runtime(
    *,
    stereo_left_enabled: bool = True,
    stereo_right_enabled: bool = False,
    stereo_enabled: bool = False,
    imu_enabled: bool = False,
    overview_processing_enabled: bool = False,
    stereo_left_processing_enabled: bool = False,
    stereo_right_processing_enabled: bool = False,
    processing_scope: ProcessingScope = ProcessingScope.MAIN_AND_PREVIEW,
    default_camera: CameraRole = CameraRole.OVERVIEW,
    opencv_threads: int = 4,
    imu_runtime_factory=ImuRuntime,
    focus_buzzer_transport_factory=None,
    camera_motion_control_roles: frozenset[CameraRole] | None = None,
):
    sources = {
        CameraRole.OVERVIEW: InMemoryFrameSource(),
        CameraRole.STEREO_LEFT: InMemoryFrameSource(),
    }
    if stereo_right_enabled:
        sources[CameraRole.STEREO_RIGHT] = InMemoryFrameSource()
    endpoint = FakeStm32Endpoint()
    focus_buzzer_transport = _FakeFocusBuzzerTransport()
    if focus_buzzer_transport_factory is None:
        focus_buzzer_transport_factory = lambda: focus_buzzer_transport

    def overview_factory(_config: CameraConfig) -> InMemoryFrameSource:
        return sources[CameraRole.OVERVIEW]

    def stereo_left_factory(_config: CameraConfig) -> InMemoryFrameSource:
        return sources[CameraRole.STEREO_LEFT]

    def stereo_right_factory(_config: CameraConfig) -> InMemoryFrameSource:
        return sources[CameraRole.STEREO_RIGHT]

    def transport_factory(
        _port: str,
        baudrate: int,
        _emulate_stm32: bool,
    ) -> FakeTransport:
        return FakeTransport(endpoint, baudrate=baudrate)

    runtime = build_application_runtime(
        config=_config(
            stereo_left_enabled=stereo_left_enabled,
            stereo_right_enabled=stereo_right_enabled,
            stereo_enabled=stereo_enabled,
            imu_enabled=imu_enabled,
            overview_processing_enabled=overview_processing_enabled,
            stereo_left_processing_enabled=stereo_left_processing_enabled,
            stereo_right_processing_enabled=stereo_right_processing_enabled,
            processing_scope=processing_scope,
            default_camera=default_camera,
            opencv_threads=opencv_threads,
        ),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
        factories=ApplicationFactories(
            overview_source_factory=overview_factory,
            stereo_left_source_factory=stereo_left_factory,
            stereo_right_source_factory=stereo_right_factory,
            turret_transport_factory=transport_factory,
            imu_runtime_factory=imu_runtime_factory,
            focus_buzzer_transport_factory=focus_buzzer_transport_factory,
        ),
        camera_motion_control_roles=camera_motion_control_roles,
    )
    return runtime, sources, endpoint


class _FakeImuRuntime:
    def __init__(
        self,
        events: list[str] | None = None,
        *,
        fail_start: bool = False,
    ) -> None:
        self.state_updates = LatestValue()
        self._events = events
        self._fail_start = fail_start

    def start(self) -> None:
        if self._events is not None:
            self._events.append("imu")
        if self._fail_start:
            raise OSError("forced IMU bind failure")

    def shutdown(self, timeout: float) -> None:
        del timeout
        if self._events is not None:
            self._events.append("stop-imu")


def _wait_until(predicate, *, timeout: float = 2.0) -> None:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        sleep(0.005)
    raise AssertionError("condition did not become true")


def test_imu_disabled_does_not_construct_runtime() -> None:
    calls: list[dict[str, object]] = []

    def forbidden_factory(**kwargs):
        calls.append(kwargs)
        raise AssertionError("disabled IMU runtime factory was called")

    runtime = build_application_runtime(
        config=_config(imu_enabled=False),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
        factories=ApplicationFactories(imu_runtime_factory=forbidden_factory),
    )

    assert calls == []
    assert runtime.imu_runtime is None
    assert runtime.imu_states is None
    assert runtime.ui_dependencies.imu_controls is None
    assert runtime.turret_worker._imu_states is None
    assert runtime.turret_worker._backlash_calibration is None


def test_imu_enabled_constructs_runtime_from_config_and_loaded_calibration() -> None:
    captured: dict[str, object] = {}
    fake = _FakeImuRuntime()
    calibration = ImuCalibration(
        accel_bias=[0.1, 0.2, 0.3],
        accel_ready=True,
    )

    def factory(**kwargs):
        captured.update(kwargs)
        return fake

    config = replace(
        _config(imu_enabled=True),
        imu=ImuConfig(
            enabled=True,
            bind_address="127.0.0.1",
            port=12345,
            expected_source="192.0.2.10",
            calibration_file="calibration/imu.json",
        ),
    )
    runtime = build_application_runtime(
        config=config,
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
        imu_calibration=calibration,
        factories=ApplicationFactories(imu_runtime_factory=factory),
    )

    assert captured == {
        "bind_address": "127.0.0.1",
        "port": 12345,
        "expected_source": "192.0.2.10",
        "calibration": calibration,
    }
    assert runtime.imu_runtime is fake
    assert runtime.imu_states is fake.state_updates
    assert runtime.ui_dependencies.imu_controls is fake


def test_imu_enabled_follows_startup_and_shutdown_lifecycle(monkeypatch) -> None:
    events: list[str] = []
    fake = _FakeImuRuntime(events)
    runtime, _sources, _endpoint = _injected_runtime(
        imu_enabled=True,
        imu_runtime_factory=lambda **_kwargs: fake,
    )

    monkeypatch.setattr(runtime.turret_worker, "start", lambda: events.append("turret"))
    monkeypatch.setattr(
        runtime.overview_worker,
        "start",
        lambda: events.append("overview"),
    )
    monkeypatch.setattr(
        runtime.stereo_left_worker,
        "start",
        lambda: events.append("stereo-left"),
    )
    monkeypatch.setattr(
        runtime.stereo_left_worker,
        "stop",
        lambda *, timeout: events.append("stop-stereo-left") or True,
    )
    monkeypatch.setattr(
        runtime.overview_worker,
        "stop",
        lambda *, timeout: events.append("stop-overview") or True,
    )
    monkeypatch.setattr(
        runtime.turret_worker,
        "shutdown",
        lambda *, timeout: events.append("stop-turret"),
    )

    runtime.start()
    runtime.shutdown()

    assert events == [
        "turret",
        "imu",
        "overview",
        "stereo-left",
        "stop-stereo-left",
        "stop-overview",
        "stop-imu",
        "stop-turret",
    ]


def test_blocked_overview_hides_camera_driven_video_latency_calibration() -> None:
    runtime, _sources, _endpoint = _injected_runtime(
        camera_motion_control_roles=frozenset({CameraRole.STEREO_LEFT})
    )

    assert runtime.mediator.camera_motion_control_roles == frozenset(
        {CameraRole.STEREO_LEFT}
    )
    assert runtime.ui_dependencies.video_latency_calibration_states is None
    assert runtime.ui_dependencies.start_video_latency_calibration is None
    assert runtime.ui_dependencies.cancel_video_latency_calibration is None
    assert runtime.start_video_latency_calibration() is False


def test_imu_bind_failure_rolls_back_already_started_turret(monkeypatch) -> None:
    events: list[str] = []
    fake = _FakeImuRuntime(events, fail_start=True)
    runtime, _sources, _endpoint = _injected_runtime(
        imu_enabled=True,
        imu_runtime_factory=lambda **_kwargs: fake,
    )
    monkeypatch.setattr(runtime.turret_worker, "start", lambda: events.append("turret"))
    monkeypatch.setattr(
        runtime.turret_worker,
        "shutdown",
        lambda *, timeout: events.append("stop-turret"),
    )
    monkeypatch.setattr(
        runtime.overview_worker,
        "start",
        lambda: events.append("overview"),
    )

    with pytest.raises(OSError, match="forced IMU bind failure"):
        runtime.start()

    assert events == ["turret", "imu", "stop-turret"]


def test_imu_enablement_does_not_change_tracking_estimator_output() -> None:
    fake = _FakeImuRuntime()
    disabled = build_application_runtime(
        config=_config(imu_enabled=False),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )
    enabled = build_application_runtime(
        config=_config(imu_enabled=True),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
        imu_calibration=ImuCalibration(),
        factories=ApplicationFactories(
            imu_runtime_factory=lambda **_kwargs: fake,
        ),
    )
    target = TargetRef(CameraRole.OVERVIEW, 1, 9)
    samples = (
        (1_000_000_000, 1.0, -2.0),
        (1_050_000_000, 0.8, -1.7),
        (1_100_000_000, 0.6, -1.4),
        (1_150_000_000, 0.4, -1.1),
    )

    disabled_diagnostics = None
    enabled_diagnostics = None
    for timestamp_ns, error_x, error_y in samples:
        error = TrackingError(target, error_x, error_y, timestamp_ns)
        platform = PlatformMotionRate(timestamp_ns, 0.25, -0.5)
        disabled_diagnostics = disabled.mediator.tracking_estimator.observe(
            error,
            platform,
        )
        enabled_diagnostics = enabled.mediator.tracking_estimator.observe(
            error,
            platform,
        )

    assert enabled_diagnostics == disabled_diagnostics
    assert (
        enabled.mediator.tracking_estimator.config
        == disabled.mediator.tracking_estimator.config
    )
    assert (
        enabled.turret_worker.platform_motion_snapshot()
        == disabled.turret_worker.platform_motion_snapshot()
    )


def test_production_runtime_initializes_gstreamer_before_starting_workers(
    monkeypatch,
) -> None:
    runtime = build_application_runtime(
        config=_config(),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )
    events: list[str] = []

    monkeypatch.setattr(
        "navmin.application.initialize_gstreamer_runtime",
        lambda: events.append("gstreamer"),
    )
    monkeypatch.setattr(runtime.turret_worker, "start", lambda: events.append("turret"))
    monkeypatch.setattr(
        runtime.overview_worker,
        "start",
        lambda: events.append("overview"),
    )
    monkeypatch.setattr(
        runtime.stereo_left_worker,
        "start",
        lambda: events.append("stereo_left"),
    )

    runtime.start()

    assert events == ["gstreamer", "turret", "overview", "stereo_left"]


def test_default_construction_uses_only_production_transport_boundaries() -> None:
    factories = ApplicationFactories()
    runtime = build_application_runtime(
        config=_config(),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )

    assert set(runtime.camera_workers) == {
        CameraRole.OVERVIEW,
        CameraRole.STEREO_LEFT,
    }
    assert isinstance(runtime.overview_worker.source, GStreamerRtpJpegSource)
    assert isinstance(runtime.stereo_left_worker.source, GStreamerRtpJpegSource)
    assert isinstance(runtime.turret_worker, TurretWorker)
    assert factories.turret_transport_factory is None


def test_stereo_right_disabled_does_not_call_source_factory() -> None:
    calls: list[CameraConfig] = []

    def forbidden_right_factory(config: CameraConfig) -> InMemoryFrameSource:
        calls.append(config)
        raise AssertionError("disabled Stereo Right source factory was called")

    runtime = build_application_runtime(
        config=_config(stereo_right_enabled=False),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
        factories=ApplicationFactories(
            stereo_right_source_factory=forbidden_right_factory,
        ),
    )

    assert calls == []
    assert runtime.stereo_right_worker is None
    assert CameraRole.STEREO_RIGHT not in runtime.camera_workers
    assert CameraRole.STEREO_RIGHT not in runtime.camera_bindings


def test_stereo_right_enabled_is_owned_observable_and_wired_for_targeting() -> None:
    runtime, sources, _endpoint = _injected_runtime(stereo_right_enabled=True)

    assert runtime.stereo_right_worker is not None
    assert runtime.stereo_right_worker.source is sources[CameraRole.STEREO_RIGHT]
    assert set(runtime.camera_workers) == {
        CameraRole.OVERVIEW,
        CameraRole.STEREO_LEFT,
        CameraRole.STEREO_RIGHT,
    }
    assert set(runtime.camera_bindings) == {
        CameraRole.OVERVIEW,
        CameraRole.STEREO_LEFT,
        CameraRole.STEREO_RIGHT,
    }
    assert set(runtime.mediator._target_controls) == {
        CameraRole.OVERVIEW,
        CameraRole.STEREO_LEFT,
        CameraRole.STEREO_RIGHT,
    }
    assert set(runtime.mediator._vision_processing_enabled) == {
        CameraRole.OVERVIEW,
        CameraRole.STEREO_LEFT,
        CameraRole.STEREO_RIGHT,
    }
    assert runtime.mediator._vision_processing_enabled[CameraRole.STEREO_RIGHT] is False


def test_processing_scope_main_and_preview_preserves_configured_processing() -> None:
    runtime, _sources, _endpoint = _injected_runtime(
        stereo_right_enabled=True,
        overview_processing_enabled=True,
        stereo_left_processing_enabled=True,
        stereo_right_processing_enabled=True,
        processing_scope=ProcessingScope.MAIN_AND_PREVIEW,
    )

    assert runtime.overview_worker.pipeline._processing_enabled
    assert runtime.stereo_left_worker.pipeline._processing_enabled
    assert runtime.stereo_right_worker is not None
    assert runtime.stereo_right_worker.pipeline._processing_enabled


def test_processing_scope_main_only_follows_main_camera_without_restarting_workers() -> None:
    runtime, _sources, _endpoint = _injected_runtime(
        stereo_right_enabled=True,
        overview_processing_enabled=True,
        stereo_left_processing_enabled=True,
        stereo_right_processing_enabled=True,
        processing_scope=ProcessingScope.MAIN_ONLY,
    )

    assert runtime.overview_worker.pipeline._processing_enabled
    assert not runtime.stereo_left_worker.pipeline._processing_enabled
    assert runtime.stereo_right_worker is not None
    assert not runtime.stereo_right_worker.pipeline._processing_enabled

    runtime.ui_dependencies.apply_vision_processing_scope(
        ProcessingScope.MAIN_ONLY,
        CameraRole.STEREO_LEFT,
    )

    assert not runtime.overview_worker.pipeline._processing_enabled
    assert runtime.stereo_left_worker.pipeline._processing_enabled
    assert not runtime.stereo_right_worker.pipeline._processing_enabled

    runtime.ui_dependencies.apply_vision_processing_scope(
        ProcessingScope.MAIN_AND_PREVIEW,
        CameraRole.STEREO_LEFT,
    )
    assert runtime.overview_worker.pipeline._processing_enabled
    assert runtime.stereo_left_worker.pipeline._processing_enabled
    assert runtime.stereo_right_worker.pipeline._processing_enabled


def test_processing_scope_never_overrides_camera_processing_disabled() -> None:
    runtime, _sources, _endpoint = _injected_runtime(
        stereo_right_enabled=True,
        overview_processing_enabled=True,
        stereo_left_processing_enabled=True,
        stereo_right_processing_enabled=False,
        processing_scope=ProcessingScope.MAIN_ONLY,
        default_camera=CameraRole.STEREO_RIGHT,
    )

    assert not runtime.overview_worker.pipeline._processing_enabled
    assert not runtime.stereo_left_worker.pipeline._processing_enabled
    assert runtime.stereo_right_worker is not None
    assert not runtime.stereo_right_worker.pipeline._processing_enabled

    runtime.ui_dependencies.apply_vision_processing_scope(
        ProcessingScope.MAIN_AND_PREVIEW,
        CameraRole.STEREO_RIGHT,
    )
    assert runtime.overview_worker.pipeline._processing_enabled
    assert runtime.stereo_left_worker.pipeline._processing_enabled
    assert not runtime.stereo_right_worker.pipeline._processing_enabled



def test_focus_feedback_runtime_observes_corrected_frames_when_detector_is_disabled() -> None:
    runtime, _sources, _endpoint = _injected_runtime(
        stereo_right_enabled=True,
        stereo_left_processing_enabled=False,
        stereo_right_processing_enabled=False,
        processing_scope=ProcessingScope.MAIN_ONLY,
    )
    runtime.focus_feedback_runtime.set_mode(FocusFeedbackMode.LEFT)
    pipeline = runtime.stereo_left_worker.pipeline
    pipeline.start()
    y, x = np.indices((HEIGHT, WIDTH))
    gray = (((x // 2) + (y // 2)) % 2 * 255).astype(np.uint8)
    frame = np.repeat(gray[:, :, None], 3, axis=2)

    pipeline.submit_decoded_frame(frame, receive_timestamp_ns=123_000_000)
    result = pipeline.process_latest()

    assert result is not None
    assert not pipeline._processing_enabled
    sample = runtime.focus_feedback_runtime.state.latest_sample
    assert sample is not None
    assert sample.camera is CameraRole.STEREO_LEFT
    assert sample.generation == pipeline.generation
    assert sample.frame_id == result.frame.frame_id
    assert sample.receive_timestamp_ns == result.frame.receive_timestamp_ns
    assert sample.best_score == pytest.approx(sample.smoothed_score)
    assert isinstance(runtime.focus_buzzer_transport, _FakeFocusBuzzerTransport)
    assert runtime.focus_buzzer_transport.samples == [sample]

    pipeline.submit_decoded_frame(frame, receive_timestamp_ns=173_000_000)
    second = pipeline.process_latest()
    assert second is not None
    assert len(runtime.focus_buzzer_transport.samples) == 2


def test_application_shutdown_closes_focus_buzzer_without_stop_packet() -> None:
    runtime, _sources, _endpoint = _injected_runtime(stereo_right_enabled=True)
    transport = runtime.focus_buzzer_transport
    assert isinstance(transport, _FakeFocusBuzzerTransport)

    runtime.start()
    runtime.shutdown()

    assert transport.closed
    assert runtime.focus_feedback_runtime.state.mode is FocusFeedbackMode.OFF


def test_focus_feedback_ui_dependencies_control_runtime() -> None:
    runtime, _sources, _endpoint = _injected_runtime(stereo_right_enabled=True)
    ui = runtime.ui_dependencies

    assert ui.focus_feedback_state_provider is not None
    assert ui.set_focus_feedback_mode is not None
    assert ui.focus_feedback_state_provider().mode is FocusFeedbackMode.OFF

    left = ui.set_focus_feedback_mode(FocusFeedbackMode.LEFT)
    assert left.mode is FocusFeedbackMode.LEFT
    assert left.active_camera is CameraRole.STEREO_LEFT
    assert ui.focus_feedback_state_provider().mode is FocusFeedbackMode.LEFT

    off = ui.set_focus_feedback_mode(FocusFeedbackMode.OFF)
    assert off.mode is FocusFeedbackMode.OFF
    assert off.active_camera is None


def test_application_composition_applies_configured_opencv_thread_limit(monkeypatch) -> None:
    applied: list[int] = []
    monkeypatch.setattr(
        "navmin.application.configure_opencv_threads",
        lambda count: applied.append(count) or count,
    )

    _injected_runtime(opencv_threads=3)

    assert applied == [3]


def test_stereo_right_can_be_an_explicit_camera_motion_control_role() -> None:
    runtime, _sources, _endpoint = _injected_runtime(
        stereo_right_enabled=True,
        camera_motion_control_roles=frozenset({CameraRole.STEREO_RIGHT}),
    )

    assert runtime.mediator.camera_motion_control_roles == frozenset(
        {CameraRole.STEREO_RIGHT}
    )


@pytest.mark.parametrize(
    ("stereo_left_enabled", "stereo_right_enabled", "stereo_enabled"),
    [
        (True, False, True),
        (True, True, False),
        (False, True, True),
    ],
)
def test_stereo_pairer_is_inactive_when_any_prerequisite_is_disabled(
    stereo_left_enabled: bool,
    stereo_right_enabled: bool,
    stereo_enabled: bool,
) -> None:
    runtime, _sources, _endpoint = _injected_runtime(
        stereo_left_enabled=stereo_left_enabled,
        stereo_right_enabled=stereo_right_enabled,
        stereo_enabled=stereo_enabled,
    )

    assert runtime.stereo_pairer is None
    assert runtime.stereo_target_joiner is None
    assert runtime.stereo_distance_worker is None


def test_stereo_disabled_keeps_modes_selectable_without_compute_path() -> None:
    runtime, _sources, _endpoint = _injected_runtime(
        stereo_right_enabled=True,
        stereo_enabled=False,
    )

    assert runtime.stereo_pairer is None
    assert runtime.stereo_target_joiner is None
    assert runtime.stereo_distance_worker is None
    assert runtime.mediator.swap_main_preview() is CameraRole.STEREO_LEFT

    runtime.mediator.set_distance_mode(DistanceMeasurementMode.STEREO_EXACT)
    assert runtime.mediator.distance_mode is DistanceMeasurementMode.STEREO_EXACT
    assert runtime.mediator.current_distance is None

    runtime.mediator.set_distance_mode(DistanceMeasurementMode.STEREO_TIMESTAMP)
    assert runtime.mediator.distance_mode is DistanceMeasurementMode.STEREO_TIMESTAMP
    assert runtime.mediator.current_distance is None


def test_enabled_stereo_right_has_motion_calibration_identity() -> None:
    runtime, _sources, _endpoint = _injected_runtime(stereo_right_enabled=True)

    identities = runtime.motion_calibration_runtime.camera_identities
    assert CameraRole.STEREO_RIGHT in identities
    assert identities[CameraRole.STEREO_RIGHT] == identities[CameraRole.STEREO_LEFT]



def test_right_tracking_hfov_dependencies_follow_right_camera_availability() -> None:
    enabled_runtime, _sources, _endpoint = _injected_runtime(
        stereo_right_enabled=True
    )
    disabled_runtime, _sources, _endpoint = _injected_runtime(
        stereo_right_enabled=False
    )

    enabled_ui = enabled_runtime.ui_dependencies
    assert enabled_ui.tracking_stereo_left_nominal_hfov_deg is not None
    assert enabled_ui.tracking_stereo_left_hfov_deg is not None
    assert enabled_ui.tracking_stereo_right_nominal_hfov_deg is not None
    assert enabled_ui.tracking_stereo_right_hfov_deg is not None
    assert enabled_ui.apply_tracking_stereo_right_hfov_deg is not None
    assert (
        disabled_runtime.ui_dependencies.tracking_stereo_right_nominal_hfov_deg is None
    )
    assert disabled_runtime.ui_dependencies.tracking_stereo_right_hfov_deg is None


def test_enabled_stereo_pairer_receives_both_corrected_frame_paths_and_resets() -> None:
    runtime, sources, _endpoint = _injected_runtime(
        stereo_right_enabled=True,
        stereo_enabled=True,
    )
    pairer = runtime.stereo_pairer
    joiner = runtime.stereo_target_joiner
    distance_worker = runtime.stereo_distance_worker
    diagnostics_reporter = runtime.stereo_diagnostics_reporter
    assert pairer is not None
    assert runtime.stereo_timestamp_pairer is not None
    assert joiner is not None
    assert distance_worker is not None
    assert diagnostics_reporter is not None
    assert runtime.stereo_right_worker is not None
    assert set(runtime.camera_bindings) == {
        CameraRole.OVERVIEW,
        CameraRole.STEREO_LEFT,
        CameraRole.STEREO_RIGHT,
    }
    assert CameraRole.STEREO_RIGHT in runtime.mediator._target_controls
    assert CameraRole.STEREO_RIGHT in runtime.mediator._vision_processing_enabled

    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    runtime.mediator.set_distance_mode(DistanceMeasurementMode.STEREO_EXACT)
    runtime.start()
    try:
        sources[CameraRole.STEREO_LEFT].push(
            frame,
            capture_id=42,
            receive_timestamp_ns=1_000_000,
        )
        sources[CameraRole.STEREO_RIGHT].push(
            frame,
            capture_id=42,
            receive_timestamp_ns=2_000_000,
        )
        _wait_until(lambda: pairer.latest_pair is not None)

        pair = pairer.latest_pair
        assert pair is not None
        assert pair.identity.capture_id == 42
        assert pair.left.camera is CameraRole.STEREO_LEFT
        assert pair.right.camera is CameraRole.STEREO_RIGHT
        assert pair.left.generation == runtime.stereo_left_worker.pipeline.generation
        assert pair.right.generation == runtime.stereo_right_worker.pipeline.generation

        runtime.mediator.set_distance_mode(DistanceMeasurementMode.STEREO_TIMESTAMP)
        sources[CameraRole.STEREO_RIGHT].push(
            frame, capture_id=None, receive_timestamp_ns=10_000_000
        )
        sources[CameraRole.STEREO_LEFT].push(
            frame, capture_id=None, receive_timestamp_ns=10_010_000
        )
        timestamp_pairer = runtime.stereo_timestamp_pairer
        assert timestamp_pairer is not None
        _wait_until(lambda: timestamp_pairer.latest_pair is not None)
        timestamp_pair = timestamp_pairer.latest_pair
        assert timestamp_pair is not None
        assert timestamp_pair.left.capture_id is None
        assert timestamp_pair.right.capture_id is None
        assert pairer.latest_pair is None  # mode transition cleared old exact pair
    finally:
        runtime.shutdown()

    assert pairer.latest_pair is None
    assert runtime.stereo_timestamp_pairer is not None
    assert runtime.stereo_timestamp_pairer.latest_pair is None
    assert runtime.stereo_timestamp_pairer.state.left_generation is None
    assert runtime.stereo_timestamp_pairer.state.right_generation is None
    assert pairer.state.left_generation is None
    assert pairer.state.right_generation is None
    assert joiner.state.left_generation is None
    assert joiner.state.target is None
    assert joiner.observations.get() is None
    assert not distance_worker.is_alive()
    assert not diagnostics_reporter.is_alive()


def test_stereo_right_enabled_follows_startup_and_reverse_shutdown_order(
    monkeypatch,
) -> None:
    runtime, _sources, _endpoint = _injected_runtime(stereo_right_enabled=True)
    assert runtime.stereo_right_worker is not None
    events: list[str] = []

    monkeypatch.setattr(runtime.turret_worker, "start", lambda: events.append("turret"))
    monkeypatch.setattr(
        runtime.overview_worker,
        "start",
        lambda: events.append("overview"),
    )
    monkeypatch.setattr(
        runtime.stereo_left_worker,
        "start",
        lambda: events.append("stereo-left"),
    )
    monkeypatch.setattr(
        runtime.stereo_right_worker,
        "start",
        lambda: events.append("stereo-right"),
    )
    monkeypatch.setattr(
        runtime.stereo_right_worker,
        "stop",
        lambda *, timeout: events.append("stop-stereo-right") or True,
    )
    monkeypatch.setattr(
        runtime.stereo_left_worker,
        "stop",
        lambda *, timeout: events.append("stop-stereo-left") or True,
    )
    monkeypatch.setattr(
        runtime.overview_worker,
        "stop",
        lambda *, timeout: events.append("stop-overview") or True,
    )
    monkeypatch.setattr(
        runtime.turret_worker,
        "shutdown",
        lambda *, timeout: events.append("stop-turret"),
    )

    runtime.start()
    runtime.shutdown()

    assert events == [
        "turret",
        "overview",
        "stereo-left",
        "stereo-right",
        "stop-stereo-right",
        "stop-stereo-left",
        "stop-overview",
        "stop-turret",
    ]


def test_production_gstreamer_detection_includes_stereo_right(monkeypatch) -> None:
    sources = {
        CameraRole.OVERVIEW: InMemoryFrameSource(),
        CameraRole.STEREO_LEFT: InMemoryFrameSource(),
    }
    runtime = build_application_runtime(
        config=_config(stereo_right_enabled=True),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
        factories=ApplicationFactories(
            overview_source_factory=lambda _config: sources[CameraRole.OVERVIEW],
            stereo_left_source_factory=lambda _config: sources[CameraRole.STEREO_LEFT],
        ),
    )
    events: list[str] = []
    monkeypatch.setattr(
        "navmin.application.initialize_gstreamer_runtime",
        lambda: events.append("gstreamer"),
    )
    monkeypatch.setattr(runtime.turret_worker, "start", lambda: None)
    for worker in runtime.camera_workers.values():
        monkeypatch.setattr(worker, "start", lambda: None)

    runtime.start()

    assert events == ["gstreamer"]


def test_runtime_pid_tuning_dependencies_use_loaded_config_and_monotonic_updates(
    monkeypatch,
    caplog,
) -> None:
    config = _config()
    runtime = build_application_runtime(
        config=config,
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )
    queued: list[ConfigUpdate[TurretConfig]] = []
    monkeypatch.setattr(runtime.turret_worker, "submit_config_update", queued.append)
    caplog.set_level(logging.INFO, logger="navmin.application")

    ui = runtime.ui_dependencies
    assert ui.aiming_config is config.aiming
    assert ui.pid_controller_config is config.turret.controller
    assert ui.stm32_config is config.turret.stm32
    assert ui.ui_config is config.ui

    first = PidControllerConfig(0.25, 0.01, 0.04, 0.30, 0.02, 0.05)
    second = PidControllerConfig(0.35, 0.03, 0.06, 0.40, 0.04, 0.07)
    third = PidControllerConfig(0.45, 0.05, 0.08, 0.50, 0.06, 0.09)
    for gains in (first, second, third):
        ui.apply_pid_tuning(gains)

    assert [update.revision for update in queued] == [1, 2, 3]
    assert [update.config.controller for update in queued] == [first, second, third]
    for update in queued:
        assert update.config.serial == config.turret.serial
        assert update.config.axes == config.turret.axes
        assert update.config.stm32 == config.turret.stm32
        assert update.config.emulate_stm32 == config.turret.emulate_stm32
    assert queued[-1].config == replace(config.turret, controller=third)
    assert "PID tuning update queued revision=3" in caplog.text


def test_ui_motion_limits_update_is_separate_from_pid_and_preserves_watchdog(
    monkeypatch,
) -> None:
    config = _config()
    runtime = build_application_runtime(
        config=config,
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )
    queued: list[ConfigUpdate[TurretConfig]] = []
    monkeypatch.setattr(runtime.turret_worker, "submit_config_update", queued.append)

    updated = replace(
        config.turret.stm32,
        max_speed_x_deg_s=12.5,
        max_speed_y_deg_s=13.5,
        acceleration_x_deg_s2=20.0,
        acceleration_y_deg_s2=21.0,
    )
    runtime.ui_dependencies.apply_motion_limits_tuning(updated)

    assert len(queued) == 1
    assert queued[0].config.stm32 == updated
    assert queued[0].config.controller == config.turret.controller
    assert (
        queued[0].config.stm32.velocity_watchdog_timeout_ms
        == config.turret.stm32.velocity_watchdog_timeout_ms
    )


def test_ui_vision_processor_selection_is_queued_to_camera_owner(
    monkeypatch,
) -> None:
    runtime, _sources, _endpoint = _injected_runtime(stereo_right_enabled=True)
    worker = runtime.camera_workers[CameraRole.OVERVIEW]
    queued: list[VisionProcessorSelection] = []
    monkeypatch.setattr(worker, "submit_processor_selection", queued.append)
    selection = VisionProcessorSelection("Vt11VisionProcessor", "thermal")

    runtime.ui_dependencies.apply_vision_processor_selection(
        CameraRole.OVERVIEW, selection
    )

    assert queued == [selection]
    assert (
        runtime.ui_dependencies.vision_processor_selections[CameraRole.OVERVIEW]
        == selection
    )


def test_ui_vt11_low_light_setting_queues_one_atomic_runtime_update_per_camera(
    monkeypatch,
) -> None:
    runtime, _sources, _endpoint = _injected_runtime(stereo_right_enabled=True)
    queued: dict[CameraRole, list[ConfigUpdate[VisionRuntimeSettings]]] = {
        camera: [] for camera in runtime.camera_workers
    }
    for camera, worker in runtime.camera_workers.items():
        monkeypatch.setattr(
            worker,
            "submit_runtime_settings",
            queued[camera].append,
        )

    initial = runtime.ui_dependencies.ui_config.vt11
    enabled = replace(initial, low_light_blur_mode=True)
    runtime.ui_dependencies.apply_vt11_ui_config(enabled)

    assert all(len(items) == 1 for items in queued.values())
    for items in queued.values():
        assert items[0].revision == 1
        assert items[0].config == VisionRuntimeSettings(low_light_blur_mode=True)

    ui_only_change = replace(
        enabled,
        auto_select_candidate_on_first_click=True,
        candidate_click_tolerance_px=23,
    )
    runtime.ui_dependencies.apply_vt11_ui_config(ui_only_change)
    assert all(len(items) == 1 for items in queued.values())


def test_ui_vt11_rev6_setting_restarts_only_active_day_processors(
    monkeypatch,
) -> None:
    runtime, _sources, _endpoint = _injected_runtime(stereo_right_enabled=True)

    day = VisionProcessorSelection(
        "Vt11VisionProcessor",
        "day",
        experimental_rev6=True,
    )
    thermal = VisionProcessorSelection("Vt11VisionProcessor", "thermal")
    runtime.ui_dependencies.apply_vision_processor_selection(CameraRole.OVERVIEW, day)
    runtime.ui_dependencies.apply_vision_processor_selection(
        CameraRole.STEREO_LEFT, thermal
    )

    queued: dict[CameraRole, list[VisionProcessorSelection]] = {
        camera: [] for camera in runtime.camera_workers
    }
    for camera, worker in runtime.camera_workers.items():
        monkeypatch.setattr(
            worker,
            "submit_processor_selection",
            queued[camera].append,
        )

    disabled = replace(
        runtime.ui_dependencies.ui_config.vt11,
        experimental_rev6=False,
    )
    runtime.ui_dependencies.apply_vt11_ui_config(disabled)

    assert queued[CameraRole.OVERVIEW] == [
        VisionProcessorSelection(
            "Vt11VisionProcessor",
            "day",
            experimental_rev6=False,
        )
    ]
    assert queued[CameraRole.STEREO_LEFT] == []
    assert queued[CameraRole.STEREO_RIGHT] == []
    assert (
        runtime.ui_dependencies.vision_processor_selections[
            CameraRole.OVERVIEW
        ].experimental_rev6
        is False
    )
    assert (
        runtime.ui_dependencies.vision_processor_selections[
            CameraRole.STEREO_LEFT
        ].experimental_rev6
        is False
    )


def test_motion_calibration_profile_is_temporary_bounded_and_restored_once(
    monkeypatch,
) -> None:
    config = _config()
    runtime = build_application_runtime(
        config=config,
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )
    queued: list[ConfigUpdate[TurretConfig]] = []
    monkeypatch.setattr(runtime.turret_worker, "submit_config_update", queued.append)
    profile = MotionProfile(5.0, 10.0, 750)

    runtime.begin_motion_calibration_profile(profile)

    assert queued[-1].revision == 1
    assert queued[-1].config.stm32 == replace(
        config.turret.stm32,
        max_speed_x_deg_s=5.0,
        max_speed_y_deg_s=5.0,
        acceleration_x_deg_s2=10.0,
        acceleration_y_deg_s2=10.0,
    )
    with pytest.raises(RuntimeError, match="during motion calibration"):
        runtime.apply_pid_tuning(config.turret.controller)

    runtime.restore_motion_calibration_profile()
    runtime.restore_motion_calibration_profile()

    assert [update.revision for update in queued] == [1, 2]
    assert queued[-1].config == config.turret


@pytest.mark.parametrize(
    "profile",
    [MotionProfile(51.0, 10.0, 0), MotionProfile(5.0, 101.0, 0)],
)
def test_motion_calibration_profile_rejects_hardware_limit_excess(
    monkeypatch,
    profile: MotionProfile,
) -> None:
    runtime = build_application_runtime(
        config=_config(),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )
    queued: list[ConfigUpdate[TurretConfig]] = []
    monkeypatch.setattr(runtime.turret_worker, "submit_config_update", queued.append)

    with pytest.raises(ValueError):
        runtime.begin_motion_calibration_profile(profile)

    assert queued == []


@pytest.mark.parametrize("invalid", [-0.1, float("nan"), float("inf")])
def test_runtime_pid_tuning_rejects_invalid_gains_without_publishing(
    monkeypatch,
    invalid: float,
) -> None:
    runtime = build_application_runtime(
        config=_config(),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )
    queued: list[ConfigUpdate[TurretConfig]] = []
    monkeypatch.setattr(runtime.turret_worker, "submit_config_update", queued.append)
    gains = PidControllerConfig(invalid, 0.0, 0.0, 1.0, 0.0, 0.0)

    with pytest.raises(ValueError):
        runtime.apply_pid_tuning(gains)

    assert queued == []


def test_runtime_tracking_tuning_uses_one_revision_for_core_and_turret(
    monkeypatch,
    caplog,
) -> None:
    config = _config()
    runtime = build_application_runtime(
        config=config,
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )
    queued: list[ConfigUpdate] = []
    monkeypatch.setattr(
        runtime.turret_worker,
        "submit_tracking_control_config_update",
        queued.append,
    )
    caplog.set_level(logging.INFO, logger="navmin.application")
    estimator = runtime.mediator.tracking_estimator
    target = TargetRef(CameraRole.OVERVIEW, 1, 7)
    estimator.observe(
        TrackingError(target, 1.0, 2.0, 1_000_000_000),
        PlatformMotionRate(1_000_000_000, 0.0, 0.0),
    )

    control_only = replace(
        config.tracking_control,
        feed_forward=replace(
            config.tracking_control.feed_forward,
            enabled=True,
            gain_x=0.4,
            gain_y=0.5,
        ),
        prediction=replace(
            config.tracking_control.prediction,
            enabled=True,
            horizon_ms=75,
        ),
    )
    runtime.apply_tracking_control_tuning(control_only)

    assert estimator.sample_count == 1
    assert estimator.diagnostics.target == target
    assert queued == [ConfigUpdate(1, control_only)]

    estimator_change = replace(
        control_only,
        velocity_estimator=replace(
            control_only.velocity_estimator,
            window_ms=250,
        ),
    )
    runtime.apply_tracking_control_tuning(estimator_change)

    assert estimator.sample_count == 0
    assert estimator.diagnostics.target == target
    assert queued == [ConfigUpdate(1, control_only), ConfigUpdate(2, estimator_change)]
    messages = [
        record.getMessage()
        for record in caplog.records
        if "Tracking tuning update queued" in record.getMessage()
    ]
    assert len(messages) == 2
    assert "revision=2" in messages[-1]
    assert "gain=(0.4,0.5)" in messages[-1]
    assert "horizon=75" in messages[-1]
    assert "window=250" in messages[-1]


def test_default_composition_supports_overview_rtsp_and_stereo_left_rtp() -> None:
    base = _config()
    cameras = replace(
        base.vision.cameras,
        overview=_rtsp_camera("rtsp://overview.local/stream"),
    )
    config = replace(base, vision=replace(base.vision, cameras=cameras))

    runtime = build_application_runtime(
        config=config,
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )

    assert isinstance(runtime.overview_worker.source, GStreamerRtspSource)
    assert isinstance(runtime.stereo_left_worker.source, GStreamerRtpJpegSource)


def test_default_composition_supports_overview_rtp_and_stereo_left_rtsp() -> None:
    base = _config()
    cameras = replace(
        base.vision.cameras,
        stereo_left=_rtsp_camera("rtsp://stereo-left.local/stream"),
    )
    config = replace(base, vision=replace(base.vision, cameras=cameras))

    runtime = build_application_runtime(
        config=config,
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
    )

    assert isinstance(runtime.overview_worker.source, GStreamerRtpJpegSource)
    assert isinstance(runtime.stereo_left_worker.source, GStreamerRtspSource)

def test_shared_runtime_starts_and_exposes_complete_ui_dependency_surface() -> None:
    runtime, sources, _endpoint = _injected_runtime()
    runtime.start()
    try:
        _wait_until(
            lambda: runtime.overview_worker.pipeline.generation == 1
            and runtime.stereo_left_worker.pipeline.generation == 1
            and runtime.turret_worker.current_state.connection_state
            is TurretConnectionState.READY
        )

        bindings = runtime.camera_bindings
        assert set(bindings) == {
            CameraRole.OVERVIEW,
            CameraRole.STEREO_LEFT,
        }
        assert runtime.overview_worker.source is sources[CameraRole.OVERVIEW]
        assert runtime.stereo_left_worker.source is sources[CameraRole.STEREO_LEFT]
        assert (
            bindings[CameraRole.OVERVIEW].latest_result
            is runtime.overview_worker.pipeline.latest_result
        )
        assert (
            bindings[CameraRole.OVERVIEW].tracking_diagnostics
            is runtime.overview_worker.pipeline.latest_tracking_diagnostics
        )
        assert (
            bindings[CameraRole.STEREO_LEFT].session_barriers
            is runtime.stereo_left_worker.pipeline.session_barriers
        )
        assert (
            bindings[CameraRole.OVERVIEW].target_events
            is runtime.overview_worker.pipeline.target_events
        )

        for binding in bindings.values():
            session = binding.session_barriers.receive(timeout=0.5)
            assert runtime.mediator.accept_camera_session(session)
        assert runtime.mediator.session_gate.accepted_generation(
            CameraRole.OVERVIEW
        ) == 1
        assert runtime.mediator.session_gate.accepted_generation(
            CameraRole.STEREO_LEFT
        ) == 1

        ui = runtime.ui_dependencies
        assert ui.mediator is runtime.mediator
        assert ui.camera_bindings is runtime.camera_bindings
        assert ui.turret_states is runtime.turret_worker.state_updates
        assert ui.imu_states is runtime.imu_states
        assert ui.imu_controls is runtime.imu_runtime
        assert ui.camera_stale_timeout_ms == 500
        expected_config = _config(stereo_left_enabled=True)
        assert ui.aiming_config == expected_config.aiming
        assert ui.stm32_config == expected_config.turret.stm32
        assert ui.ui_config == expected_config.ui
        assert ui.tracking_control_config == expected_config.tracking_control
        assert (
            ui.tracking_visualization_config
            == expected_config.tracking_visualization
        )
    finally:
        runtime.shutdown(timeout=1.0)
        runtime.shutdown(timeout=1.0)

    assert not runtime.overview_worker.is_alive()
    assert not runtime.stereo_left_worker.is_alive()
    assert not runtime.turret_worker.is_alive()


def test_shutdown_does_not_issue_turret_control_or_change_motor_power(
    monkeypatch,
) -> None:
    runtime, _sources, endpoint = _injected_runtime()
    runtime.start()
    _wait_until(
        lambda: runtime.turret_worker.current_state.connection_state
        is TurretConnectionState.READY
    )
    assert runtime.turret_worker.motor_on()
    _wait_until(
        lambda: runtime.turret_worker.current_state.motor_state is MotorState.ON
    )

    original_shutdown = runtime.turret_worker.shutdown
    motor_state_at_worker_shutdown: list[MotorState] = []

    def checking_shutdown(timeout: float) -> None:
        motor_state_at_worker_shutdown.append(
            runtime.turret_worker.current_state.motor_state
        )
        original_shutdown(timeout)

    monkeypatch.setattr(runtime.turret_worker, "shutdown", checking_shutdown)
    history_start = len(endpoint.executed_request_history)
    runtime.shutdown(timeout=1.0)

    commands = [
        request.command for request in endpoint.executed_request_history[history_start:]
    ]
    assert CommandCode.SET_VELOCITY not in commands
    assert CommandCode.EMERGENCY_STOP not in commands
    assert CommandCode.MOTOR_OFF not in commands
    assert CommandCode.MOTOR_ON not in commands
    assert motor_state_at_worker_shutdown == [MotorState.ON]
    assert endpoint.status.motors_on is True
    assert not runtime.turret_worker.is_alive()


def test_shutdown_does_not_interrupt_accepted_relative_move() -> None:
    runtime, _sources, endpoint = _injected_runtime()
    runtime.start()
    _wait_until(
        lambda: runtime.turret_worker.current_state.connection_state
        is TurretConnectionState.READY
    )
    assert runtime.turret_worker.motor_on()
    _wait_until(
        lambda: runtime.turret_worker.current_state.motor_state is MotorState.ON
    )

    runtime.turret_worker.submit_move_relative(MoveRelativeCommand(1.0, 0.0))
    _wait_until(lambda: endpoint.status.motion_active)

    history_start = len(endpoint.executed_request_history)
    runtime.shutdown(timeout=1.0)

    commands = [
        request.command for request in endpoint.executed_request_history[history_start:]
    ]
    assert CommandCode.SET_VELOCITY not in commands
    assert CommandCode.EMERGENCY_STOP not in commands
    assert CommandCode.MOTOR_OFF not in commands
    assert CommandCode.MOTOR_ON not in commands
    assert endpoint.status.motors_on is True
    assert endpoint.status.motion_active is True
    assert not runtime.turret_worker.is_alive()


def test_synchronous_partial_start_failure_rolls_back_started_workers(
    monkeypatch,
) -> None:
    runtime, _sources, _endpoint = _injected_runtime()

    def fail_stereo_left_start() -> None:
        raise RuntimeError("forced Stereo Left startup failure")

    monkeypatch.setattr(runtime.stereo_left_worker, "start", fail_stereo_left_start)

    with pytest.raises(RuntimeError, match="forced Stereo Left startup failure"):
        runtime.start()

    assert not runtime.overview_worker.is_alive()
    assert not runtime.stereo_left_worker.is_alive()
    assert not runtime.turret_worker.is_alive()
    runtime.shutdown(timeout=1.0)
    runtime.shutdown(timeout=1.0)


def test_stereo_right_start_failure_rolls_back_started_workers(
    monkeypatch,
) -> None:
    runtime, _sources, _endpoint = _injected_runtime(stereo_right_enabled=True)
    assert runtime.stereo_right_worker is not None
    calls: list[str] = []

    original_stereo_left_stop = runtime.stereo_left_worker.stop
    original_overview_stop = runtime.overview_worker.stop
    original_turret_shutdown = runtime.turret_worker.shutdown

    def fail_stereo_right_start() -> None:
        raise RuntimeError("forced Stereo Right startup failure")

    def forbidden_stereo_right_stop(*, timeout: float) -> bool:
        calls.append("stereo-right")
        return True

    def stereo_left_stop(*, timeout: float) -> bool:
        calls.append("stereo-left")
        return original_stereo_left_stop(timeout=timeout)

    def overview_stop(*, timeout: float) -> bool:
        calls.append("overview")
        return original_overview_stop(timeout=timeout)

    def turret_shutdown(*, timeout: float) -> None:
        calls.append("turret")
        original_turret_shutdown(timeout=timeout)

    monkeypatch.setattr(runtime.stereo_right_worker, "start", fail_stereo_right_start)
    monkeypatch.setattr(runtime.stereo_right_worker, "stop", forbidden_stereo_right_stop)
    monkeypatch.setattr(runtime.stereo_left_worker, "stop", stereo_left_stop)
    monkeypatch.setattr(runtime.overview_worker, "stop", overview_stop)
    monkeypatch.setattr(runtime.turret_worker, "shutdown", turret_shutdown)

    with pytest.raises(RuntimeError, match="forced Stereo Right startup failure"):
        runtime.start()

    assert calls == ["stereo-left", "overview", "turret"]
    assert not runtime.stereo_right_worker.is_alive()
    assert not runtime.stereo_left_worker.is_alive()
    assert not runtime.overview_worker.is_alive()
    assert not runtime.turret_worker.is_alive()
    runtime.shutdown(timeout=1.0)
    runtime.shutdown(timeout=1.0)


def test_shutdown_attempts_all_workers_before_raising_aggregate_error(
    monkeypatch,
) -> None:
    runtime, _sources, _endpoint = _injected_runtime()
    runtime.start()
    original_overview_stop = runtime.overview_worker.stop
    original_stereo_stop = runtime.stereo_left_worker.stop
    original_turret_shutdown = runtime.turret_worker.shutdown
    calls: list[str] = []

    def failing_overview_stop(timeout: float) -> bool:
        calls.append("overview")
        assert original_overview_stop(timeout)
        raise RuntimeError("reported Overview shutdown failure")

    def stereo_stop(timeout: float) -> bool:
        calls.append("stereo-left")
        return original_stereo_stop(timeout)

    def turret_shutdown(timeout: float) -> None:
        calls.append("turret")
        original_turret_shutdown(timeout)

    monkeypatch.setattr(runtime.overview_worker, "stop", failing_overview_stop)
    monkeypatch.setattr(runtime.stereo_left_worker, "stop", stereo_stop)
    monkeypatch.setattr(runtime.turret_worker, "shutdown", turret_shutdown)

    with pytest.raises(ApplicationShutdownError) as exc_info:
        runtime.shutdown(timeout=1.0)

    assert calls == ["stereo-left", "overview", "turret"]
    assert [failure.component for failure in exc_info.value.failures] == [
        "Overview CameraWorker"
    ]
    assert not runtime.overview_worker.is_alive()
    assert not runtime.stereo_left_worker.is_alive()
    assert not runtime.turret_worker.is_alive()

    monkeypatch.setattr(runtime.overview_worker, "stop", original_overview_stop)
    runtime.shutdown(timeout=1.0)
    runtime.shutdown(timeout=1.0)


def test_backlash_controller_is_composed_only_with_real_stm32_and_enabled_imu(
    tmp_path: Path,
) -> None:
    real = build_application_runtime(
        config=_config(imu_enabled=True),
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
        motion_calibration_path=tmp_path / "motion-real.json",
        backlash_calibration_path=tmp_path / "backlash-real.json",
    )
    assert real.backlash_calibration_controller is not None
    assert real.ui_dependencies.backlash_calibration_states is not None
    assert real.ui_dependencies.start_backlash_calibration is not None
    assert real.ui_dependencies.cancel_backlash_calibration is not None
    assert real.ui_dependencies.backlash_calibration_runtime is real.backlash_calibration_runtime
    assert real.turret_worker._imu_states is real.imu_runtime.state_updates
    assert (
        real.turret_worker._backlash_calibration
        is real.backlash_calibration_runtime
    )

    simulated_config = replace(
        _config(imu_enabled=True),
        turret=replace(_config().turret, emulate_stm32=True),
    )
    simulated = build_application_runtime(
        config=simulated_config,
        overview_calibration=_overview_calibration(),
        stereo_calibration=_stereo_calibration(),
        motion_calibration_path=tmp_path / "motion-sim.json",
        backlash_calibration_path=tmp_path / "backlash-sim.json",
    )
    assert simulated.backlash_calibration_controller is None
    assert simulated.ui_dependencies.backlash_calibration_states is None
    assert simulated.ui_dependencies.start_backlash_calibration is None
    assert simulated.ui_dependencies.cancel_backlash_calibration is None
    assert simulated.turret_worker._imu_states is None
    assert simulated.turret_worker._backlash_calibration is None
