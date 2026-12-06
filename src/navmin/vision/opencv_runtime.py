"""Process-global OpenCV runtime controls owned by application composition."""

from __future__ import annotations

import logging

import cv2

LOGGER = logging.getLogger(__name__)


def configure_opencv_threads(thread_count: int) -> int:
    """Apply one bounded OpenCV worker-thread limit before Vision workers exist."""
    if isinstance(thread_count, bool) or not isinstance(thread_count, int):
        raise TypeError("thread_count must be int")
    if thread_count < 1:
        raise ValueError("thread_count must be >= 1")
    cv2.setNumThreads(thread_count)
    effective = int(cv2.getNumThreads())
    LOGGER.info(
        "OpenCV thread limit applied requested=%d effective=%d",
        thread_count,
        effective,
    )
    return effective


__all__ = ["configure_opencv_threads"]
