
import math
import time

import cv2
import numpy as np
import avisengine

try:
    import config
except ImportError:
    config = None


# ---------------------------- Simulator setup ---------------------------- #

SIMULATOR_IP = getattr(config, "SIMULATOR_IP", "127.0.0.1")
SIMULATOR_PORT = getattr(config, "SIMULATOR_PORT", 25001)

SENSOR_ANGLE_DEG = 30

# setSpeed() is a throttle/control command (-100..100), NOT a km/h target.
BASE_THROTTLE = 25
MIN_THROTTLE = 13
MAX_THROTTLE = 32

# Camera perception. The defaults target bright/white track boundaries.
ROI_TOP_RATIO = 0.43
CANNY_LOW = 55
CANNY_HIGH = 150
HOUGH_THRESHOLD = 28
MIN_LINE_LENGTH = 22
MAX_LINE_GAP = 35

# Approximate apparent track width, used when only one boundary is visible.
# Tune this after looking at the camera overlay.
TRACK_WIDTH_RATIO = 0.48

# Lookahead point in the image. Larger values generally make steering smoother.
LOOKAHEAD_Y_RATIO = 0.66
BOTTOM_Y_RATIO = 0.91

# Steering calibration: image-space target error -> simulator steering.
MAX_STEERING = 65
STEERING_GAIN = 1.25
STEERING_SMOOTHING = 0.62  # fraction of previous command retained

# Speed supervision. These are throttle reductions, not speed units.
CURVE_SLOWDOWN = 15
SENSOR_CAUTION_CM = 95
SENSOR_BRAKE_CM = 48
SENSOR_STOP_CM = 27

LOST_LINE_LIMIT = 9
LOOP_DELAY = 0.005
SHOW_DEBUG = True


def clamp(value, low, high):
    return max(low, min(high, value))


def safe_float(value, default=float("inf")):
    try:
        value = float(value)
        if not math.isfinite(value):
            return default
        return value
    except (TypeError, ValueError):
        return default


def get_camera_frame(car):
    """Return a valid BGR OpenCV frame or None."""
    frame = car.getImage()
    if frame is None:
        return None

    # Most AVIS API builds return a BGR ndarray. Handle encoded bytes too.
    if isinstance(frame, (bytes, bytearray, memoryview)):
        encoded = np.frombuffer(frame, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    if not isinstance(frame, np.ndarray):
        return None

    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    if frame.ndim != 3 or frame.shape[2] != 3:
        return None
    return frame


def fit_boundary_x_of_y(lines, width, height):
    """
    Fit x = a*y + b for one side of the track.
    Returns (a, b), or None.
    """
    if not lines:
        return None

    points = []
    for x1, y1, x2, y2 in lines:
        points.append((x1, y1))
        points.append((x2, y2))

    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 4:
        return None

    # cv2.fitLine returns a direction vector and a point on the fitted line.
    vx, vy, x0, y0 = cv2.fitLine(
        pts.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01
    ).flatten()

    if abs(float(vy)) < 1e-5:
        return None

    a = float(vx / vy)
    b = float(x0 - a * y0)

    # Reject nearly horizontal or implausibly steep image lines.
    if abs(a) > 3.5:
        return None
    return a, b


def detect_track_target(frame):
    """
    Detect left/right bright track boundaries and estimate the path centre.
    Returns: target_x, target_y, confidence, debug_frame.
    """
    h, w = frame.shape[:2]
    debug = frame.copy()

    roi_top = int(h * ROI_TOP_RATIO)
    roi = frame[roi_top:, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)

    # Hough detects the high-contrast edges of the track boundaries.
    segments = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=MIN_LINE_LENGTH,
        maxLineGap=MAX_LINE_GAP,
    )

    left_segments = []
    right_segments = []

    if segments is not None:
    # Support both OpenCV output formats:
    # (N, 1, 4) and (N, 4)
        segments = np.asarray(segments).reshape(-1, 4)

        for item in segments:
            x1, y1, x2, y2 = map(int, item)

            y1 += roi_top
            y2 += roi_top

            dx = x2 - x1
            dy = y2 - y1

            if abs(dy) < 5:
                continue

            x_mid = (x1 + x2) / 2.0
            slope_xy = dx / float(dy)

            if x_mid < w * 0.50 and slope_xy < 0.25:
                left_segments.append((x1, y1, x2, y2))

            elif x_mid > w * 0.50 and slope_xy > -0.25:
                right_segments.append((x1, y1, x2, y2))

    left_fit = fit_boundary_x_of_y(left_segments, w, h)
    right_fit = fit_boundary_x_of_y(right_segments, w, h)

    y_target = int(h * LOOKAHEAD_Y_RATIO)
    y_bottom = int(h * BOTTOM_Y_RATIO)
    nominal_width = w * TRACK_WIDTH_RATIO

    def line_x(fit, y):
        if fit is None:
            return None
        a, b = fit
        return a * y + b

    left_target = line_x(left_fit, y_target)
    right_target = line_x(right_fit, y_target)
    left_bottom = line_x(left_fit, y_bottom)
    right_bottom = line_x(right_fit, y_bottom)

    confidence = 0.0
    target_x = None

    if left_target is not None and right_target is not None:
        measured_width = right_target - left_target
        if 0.18 * w < measured_width < 0.95 * w:
            target_x = (left_target + right_target) / 2.0
            confidence = 1.0
        else:
            # If the two fits are inconsistent, trust the clearer boundary.
            if len(left_segments) >= len(right_segments):
                target_x = left_target + nominal_width / 2.0
            else:
                target_x = right_target - nominal_width / 2.0
            confidence = 0.45
    elif left_target is not None:
        target_x = left_target + nominal_width / 2.0
        confidence = 0.55
    elif right_target is not None:
        target_x = right_target - nominal_width / 2.0
        confidence = 0.55

    if target_x is not None:
        target_x = clamp(target_x, 0.05 * w, 0.95 * w)

    # Debug overlay
    cv2.line(debug, (0, roi_top), (w, roi_top), (255, 180, 0), 1)
    cv2.line(debug, (0, y_target), (w, y_target), (0, 180, 255), 1)
    cv2.line(debug, (0, y_bottom), (w, y_bottom), (255, 0, 255), 1)

    for segments_for_side, color in (
        (left_segments, (255, 0, 0)),
        (right_segments, (0, 255, 0)),
    ):
        for x1, y1, x2, y2 in segments_for_side:
            cv2.line(debug, (x1, y1), (x2, y2), color, 2)

    if left_fit is not None:
        cv2.circle(debug, (int(clamp(left_target, 0, w - 1)), y_target),
                   5, (255, 0, 0), -1)
    if right_fit is not None:
        cv2.circle(debug, (int(clamp(right_target, 0, w - 1)), y_target),
                   5, (0, 255, 0), -1)

    if target_x is not None:
        cv2.circle(debug, (int(target_x), y_target), 8, (0, 255, 255), -1)
        cv2.line(debug, (w // 2, h - 1), (int(target_x), y_target),
                 (0, 255, 255), 2)

    return target_x, y_target, confidence, debug


def pure_pursuit_steering(target_x, target_y, frame_shape):
    """
    Image-plane Pure-Pursuit approximation.

    The image centre at the bottom is the vehicle's forward axis. The target
    point defines a lookahead vector; its angle is mapped to steering input.
    This is a practical camera controller, not a metric bicycle-model MPC.
    """
    h, w = frame_shape[:2]
    dx = float(target_x - (w / 2.0))
    dy = float(max(1, h - target_y))

    heading_error = math.atan2(dx, dy)
    steering = math.degrees(heading_error) * STEERING_GAIN
    return int(round(clamp(steering, -MAX_STEERING, MAX_STEERING)))


def read_front_distance(sensors):
    """AVIS getSensors() is documented as [left, middle, right] in cm."""
    if sensors is None:
        return float("inf")
    try:
        values = list(sensors)
        if len(values) < 2:
            return float("inf")
        # The middle sensor is the forward-facing sensor.
        return safe_float(values[1])
    except (TypeError, ValueError):
        return float("inf")


def choose_throttle(steering, front_distance, confidence, lost_frames):
    """Conservative throttle supervisor for the first track trials."""
    curve = abs(steering) / float(MAX_STEERING)
    throttle = BASE_THROTTLE - CURVE_SLOWDOWN * curve
    throttle = clamp(throttle, MIN_THROTTLE, MAX_THROTTLE)

    if confidence < 0.6:
        throttle = min(throttle, 18)

    if lost_frames > 0:
        throttle = min(throttle, max(MIN_THROTTLE, 20 - lost_frames))

    if front_distance < SENSOR_CAUTION_CM:
        # Progressively reduce throttle as the forward obstacle gets closer.
        factor = clamp(
            (front_distance - SENSOR_BRAKE_CM)
            / max(1.0, SENSOR_CAUTION_CM - SENSOR_BRAKE_CM),
            0.0, 1.0
        )
        throttle = min(throttle, MIN_THROTTLE + factor * 8)

    if front_distance <= SENSOR_BRAKE_CM:
        throttle = 0

    if front_distance <= SENSOR_STOP_CM:
        throttle = 0

    return int(round(clamp(throttle, 0, MAX_THROTTLE)))


def main():
    car = avisengine.Car()
    previous_steering = 0
    lost_frames = 0
    frame_count = 0

    print(f"Connecting to AVIS Engine at {SIMULATOR_IP}:{SIMULATOR_PORT} ...")
    car.connect(SIMULATOR_IP, SIMULATOR_PORT)
    time.sleep(2)

    try:
        car.setSensorAngle(SENSOR_ANGLE_DEG)
        print("Connected. Start/ resume the race in the simulator.")
        print("Press q in the camera window to stop.")

        while True:
            # Request a fresh simulator packet before reading camera/sensors.
            car.getData()

            frame = get_camera_frame(car)
            sensors = car.getSensors()
            front_distance = read_front_distance(sensors)

            if frame is None:
                car.setSpeed(0)
                car.setSteering(0)
                print("No valid camera frame received; holding vehicle.")
                time.sleep(0.05)
                continue

            target_x, target_y, confidence, debug = detect_track_target(frame)

            if target_x is None:
                lost_frames += 1
                # Do not invent a new path when perception is lost.
                steering = previous_steering
                throttle = 0 if lost_frames >= LOST_LINE_LIMIT else MIN_THROTTLE
            else:
                lost_frames = 0
                raw_steering = pure_pursuit_steering(
                    target_x, target_y, frame.shape
                )
                steering = int(round(
                    STEERING_SMOOTHING * previous_steering
                    + (1.0 - STEERING_SMOOTHING) * raw_steering
                ))
                throttle = choose_throttle(
                    steering, front_distance, confidence, lost_frames
                )

            # Final safety override.
            if lost_frames >= LOST_LINE_LIMIT:
                throttle = 0

            car.setSteering(int(clamp(steering, -100, 100)))
            car.setSpeed(int(clamp(throttle, -100, 100)))

            previous_steering = steering
            frame_count += 1

            if SHOW_DEBUG:
                status = (
                    f"steer={steering:4d} throttle={throttle:2d} "
                    f"front={front_distance:5.1f}cm "
                    f"confidence={confidence:.2f} lost={lost_frames}"
                )
                cv2.putText(
                    debug, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2
                )
                cv2.imshow("FIRA Racetrack Controller", debug)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

            if lost_frames >= LOST_LINE_LIMIT:
                print("Track not detected for too long. Vehicle stopped.")
                break

            time.sleep(LOOP_DELAY)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        try:
            car.setSpeed(0)
            car.setSteering(0)
        except Exception:
            pass
        cv2.destroyAllWindows()
        print("Vehicle stopped; controller closed.")


if __name__ == "__main__":
    main()
