"""Owner-local defaults for the embedded VT11 backend."""

from typing import Literal

VT11_PROFILE: Literal["day", "thermal"] = "day"
VT11_EXPERIMENTAL_REV6: bool = True

__all__ = ["VT11_EXPERIMENTAL_REV6", "VT11_PROFILE"]
