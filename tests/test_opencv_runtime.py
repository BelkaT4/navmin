from __future__ import annotations

import pytest

from navmin.vision import opencv_runtime


def test_configure_opencv_threads_applies_requested_limit(monkeypatch) -> None:
    applied: list[int] = []
    monkeypatch.setattr(
        opencv_runtime.cv2,
        "setNumThreads",
        lambda count: applied.append(count),
    )
    monkeypatch.setattr(opencv_runtime.cv2, "getNumThreads", lambda: 3)

    assert opencv_runtime.configure_opencv_threads(3) == 3
    assert applied == [3]


@pytest.mark.parametrize("value", (0, -1))
def test_configure_opencv_threads_rejects_non_positive_values(value: int) -> None:
    with pytest.raises(ValueError, match="thread_count must be >= 1"):
        opencv_runtime.configure_opencv_threads(value)


@pytest.mark.parametrize("value", (True, 1.5, "4"))
def test_configure_opencv_threads_requires_plain_integer(value: object) -> None:
    with pytest.raises(TypeError, match="thread_count must be int"):
        opencv_runtime.configure_opencv_threads(value)
