"""Standalone optical focus aid for the stereo RTP/JPEG stream."""

import argparse
import socket
from time import monotonic


def camera(pi: str) -> None:
    import cv2

    from navmin.config.models import RtpJpegSourceConfig
    from navmin.vision.gstreamer_source import (
        GStreamerRtpJpegSource,
        initialize_gstreamer_runtime,
    )

    initialize_gstreamer_runtime()
    source = GStreamerRtpJpegSource(RtpJpegSourceConfig("0.0.0.0", 8889, 1))
    window = "Stereo optical focus"
    active = False
    calibration_score = 1.0
    score = 0.0
    last_frame = last_send = monotonic()

    def handle_mouse(event, x, y, _flags, _context):
        nonlocal active, calibration_score
        if event == cv2.EVENT_LBUTTONDOWN and 20 <= y <= 80 and 20 <= x <= 240:
            active = not active
            calibration_score = max(score, 1.0)

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, handle_mouse)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        source.start()
        try:
            while True:
                frame = source.read()
                now = monotonic()
                if frame is not None:
                    last_frame = now
                    image = frame.image.copy()
                    height, width = image.shape[:2]
                    x, y = width // 3, height // 3
                    region = image[y:2*y, x:2*x]
                    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    if active:
                        sharpness = min(1.0, max(0.0, score / (2 * calibration_score)))
                        hz = round(650 + 1550 * sharpness)
                    else:
                        hz = 0
                    if now - last_send >= 0.20:
                        sender.sendto(str(hz).encode("ascii"), (pi, 8893))
                        last_send = now
                    cv2.rectangle(image, (x, y), (2*x, 2*y), (0, 255, 0), 2)
                    cv2.rectangle(image, (20, 20), (240, 80),
                                  (0, 180, 0) if active else (80, 80, 80), -1)
                    cv2.putText(image, "STOP FOCUS" if active else "START FOCUS",
                                (30, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(image, f"Sharpness {score:.1f} | F: toggle | ESC: exit",
                                (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 255, 0), 2)
                    cv2.imshow(window, image)
                    key = cv2.waitKey(1)
                    if key == 27:
                        break
                    if key in (ord("f"), ord("F")):
                        active = not active
                        calibration_score = max(score, 1.0)
                elif source.failure is not None:
                    raise RuntimeError("Stereo receiver failed") from source.failure
                elif now - last_frame > 3:
                    raise RuntimeError("No stereo video received on UDP 8889")
        finally:
            source.stop()
            cv2.destroyAllWindows()


def buzzer(peer: str) -> None:
    import lgpio

    chip = lgpio.gpiochip_open(0)
    try:
        lgpio.gpio_claim_output(chip, 18, 0)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(("0.0.0.0", 8893))
            while True:
                data, address = receiver.recvfrom(8)
                if address[0] != peer or not data.isdigit():
                    continue
                hz = int(data)
                if 650 <= hz <= 2200 and not lgpio.tx_busy(chip, 18, lgpio.TX_PWM):
                    lgpio.tx_pwm(chip, 18, hz, 12, pulse_cycles=round(hz * 0.18))
    finally:
        lgpio.gpiochip_close(chip)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("camera", "buzzer"))
    parser.add_argument("--pi", default="192.168.137.4")
    parser.add_argument("--peer", default="192.168.137.1")
    args = parser.parse_args()
    if args.mode == "camera":
        camera(args.pi)
    else:
        buzzer(args.peer)
