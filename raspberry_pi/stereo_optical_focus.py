#!/usr/bin/env python3
"""Drive a passive focus buzzer from trusted NavMin UDP frequency packets."""

from __future__ import annotations

import argparse
import socket
from collections.abc import Sequence

MIN_FREQUENCY_HZ = 650
MAX_FREQUENCY_HZ = 2200
DEFAULT_PORT = 8893
DEFAULT_GPIO = 18
DEFAULT_DUTY_PERCENT = 12.0
DEFAULT_PULSE_MS = 180


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind-address", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--peer", default="192.168.137.1")
    parser.add_argument("--gpio", type=int, default=DEFAULT_GPIO)
    parser.add_argument("--duty-percent", type=float, default=DEFAULT_DUTY_PERCENT)
    parser.add_argument("--pulse-ms", type=int, default=DEFAULT_PULSE_MS)
    return parser


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")
    if args.gpio < 0:
        parser.error("--gpio must be >= 0")
    if not 0.0 < args.duty_percent <= 100.0:
        parser.error("--duty-percent must be in (0, 100]")
    if args.pulse_ms <= 0:
        parser.error("--pulse-ms must be > 0")
    return args


def _decode_frequency(data: bytes) -> int | None:
    if not data or not data.isdigit():
        return None
    frequency_hz = int(data)
    if not MIN_FREQUENCY_HZ <= frequency_hz <= MAX_FREQUENCY_HZ:
        return None
    return frequency_hz


def _handle_datagram(
    lgpio_module,
    *,
    chip: int,
    gpio: int,
    peer: str,
    data: bytes,
    address: tuple[str, int],
    duty_percent: float,
    pulse_ms: int,
) -> bool:
    if address[0] != peer:
        return False
    frequency_hz = _decode_frequency(data)
    if frequency_hz is None:
        return False
    if lgpio_module.tx_busy(chip, gpio, lgpio_module.TX_PWM):
        return False
    pulse_cycles = max(1, round(frequency_hz * (pulse_ms / 1000.0)))
    lgpio_module.tx_pwm(
        chip,
        gpio,
        frequency_hz,
        duty_percent,
        pulse_cycles=pulse_cycles,
    )
    return True


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    import lgpio

    chip = lgpio.gpiochip_open(0)
    try:
        lgpio.gpio_claim_output(chip, args.gpio, 0)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind((args.bind_address, args.port))
            while True:
                data, address = receiver.recvfrom(16)
                _handle_datagram(
                    lgpio,
                    chip=chip,
                    gpio=args.gpio,
                    peer=args.peer,
                    data=data,
                    address=address,
                    duty_percent=args.duty_percent,
                    pulse_ms=args.pulse_ms,
                )
    finally:
        lgpio.gpiochip_close(chip)


if __name__ == "__main__":
    raise SystemExit(main())
