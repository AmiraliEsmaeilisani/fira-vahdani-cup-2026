"""EVE - FIRA Cup Race / AVIS Engine - SAFE-BUT-FAST PRESET
Obstacle-free race controller with multi-row yellow-line & lane-geometry
perception, connected-component filtering, translate()-based steering mapping,
smooth curvature-aware speed/throttle scheduling, non-deadlocking LOST recovery,
and comprehensive OpenCV debug view.

AVIS Engine API notes:
- car.getData() updates simulator state.
- car.getImage() returns an OpenCV-compatible image (typically BGR).
- car.getSpeed() returns measured speed in km/h.
- car.setSpeed() accepts throttle in [-100, 100] (NOT target km/h).
- car.setSteering() accepts steering command in [-100, 100].
- Checkpoints/laps are tracked by the simulator as the car stays on course.
"""

import math
import sys
import time
import cv2
import numpy as np

try:
    import avisengine
except ImportError:
    print("ERROR: avisengine.py is not available in Python path")
    sys.exit(1)


# ===========================================================================
# Tunable Configuration Parameters - SAFE-BUT-FAST PRESET
# ===========================================================================
SERVER = "127.0.0.1"
PORT = 25001

IMAGE_WIDTH = 512
LOOP_SLEEP = 0.015
DEBUG = True
PRINT_EVERY_N_FRAMES = 15

# Throttle commands sent to car.setSpeed() in [-100, 100].
THROTTLE_STRAIGHT_MAX = 100.0
THROTTLE_CURVE = 72.0
THROTTLE_TIGHT_CURVE = 50.0
THROTTLE_LOST_CRAWL = 30.0
THROTTLE_RAMP_UP_PER_SEC = 140.0
THROTTLE_RAMP_DOWN_PER_SEC = 220.0    # faster braking before curves

# Reference speeds (km/h). Aggressive but curve-aware.
TARGET_SPEED_STRAIGHT_KMH = 60.0
TARGET_SPEED_CURVE_KMH = 36.0
TARGET_SPEED_TIGHT_KMH = 25.0
TARGET_SPEED_LOST_KMH = 10

# Steering limits, symmetry, and rate limiting.
MAX_STEER = 50.0
STEER_SIGN = 1.0
MAX_ERROR_PX_FOR_TRANSLATE = 95.0
CENTER_DEADBAND_PX = 5.0
MAX_STEER_DELTA_PER_SEC = 150.0

# Yellow HSV thresholds (unchanged from proven baseline).
YELLOW_HSV_LOW = np.array([18, 100, 100], dtype=np.uint8)
YELLOW_HSV_HIGH = np.array([38, 255, 255], dtype=np.uint8)

# Polygon ROI ratios (x_ratio, y_ratio) focused on visible road surface.
ROI_POLYGON_RATIOS = (
    (0.20, 0.75),
    (0.20, 0.55),
    (0.80, 0.55),
    (0.80, 0.75),
)

# Multi-row horizontal scan heights (from far lookahead to near road).
# Added 0.46 for earlier curve detection at high speed.
SCAN_RATIOS = (0.46, 0.52, 0.58, 0.64, 0.70, 0.76, 0.82, 0.88, 0.92)
SCAN_BAND_HALF_H = 2
MIN_RUN_WIDTH_PX = 3
MAX_RUN_WIDTH_PX = 75

# Connected component geometry filters.
MIN_COMPONENT_AREA = 12
MAX_COMPONENT_AREA = 6500
MAX_COMPONENT_WIDTH_RATIO = 0.40
MAX_ASPECT_RATIO_W_OVER_H = 8.5

# Lane geometry estimation.
YELLOW_TO_LANE_CENTER_OFFSET_PX = 44.0
LOOKAHEAD_CURVATURE_GAIN = 0.65     # increased lookahead for curve anticipation

# Curvature thresholds (|far_x - near_x| in pixels at IMAGE_WIDTH=320).
# CURVATURE_DEADBAND: small noise doesn't slow the car.
CURVATURE_DEADBAND_PX = 3.0
CURVE_THRESHOLD_PX = 10.0
TIGHT_CURVE_THRESHOLD_PX = 24.0

# Short-term memory, prev_line_x reset, and non-deadlocking LOST recovery.
LOST_HOLD_MAX_FRAMES = 15
LOST_RESET_PREV_X_FRAMES = 5
LOST_PAUSE_FRAMES = 14
LOST_RECOVERY_CYCLE_FRAMES = 70
LOST_SEARCH_MAX_STEER = 14.0
MAX_FRAME_JUMP_PX = 110.0           # increased to tolerate high-speed displacement


def translate(value, in_min, in_max, out_min, out_max):
    """Linearly map a value from [in_min, in_max] to [out_min, out_max] safely."""
    in_span = float(in_max) - float(in_min)
    if abs(in_span) < 1e-9:
        return float(0.5 * (float(out_min) + float(out_max)))
    scaled = (float(value) - float(in_min)) / in_span
    return float(out_min) + scaled * (float(out_max) - float(out_min))


def symmetric_error_to_steer(error_px, max_error_px, max_steer, deadband_px=0.0):
    """Smooth signed lateral-error → steering mapping with deadband."""
    max_err = max(float(max_error_px), 1.0)
    limit = abs(float(max_steer))
    abs_err = abs(float(error_px))
    if abs_err <= deadband_px:
        return 0.0
    sign = 1.0 if error_px >= 0.0 else -1.0
    effective_err = min(abs_err - deadband_px, max_err)
    effective_span = max(max_err - deadband_px, 1e-3)
    norm = effective_err / effective_span
    shaped = norm ** 0.85
    mapped = translate(shaped, 0.0, 1.0, 0.0, limit)
    return sign * float(np.clip(mapped, 0.0, limit))


class PID:
    """PID controller with anti-windup."""

    def __init__(self, kp, ki, kd, output_limit, integral_limit=40.0):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.output_limit = abs(float(output_limit))
        self.integral_limit = abs(float(integral_limit))
        self.integral = 0.0
        self.prev_error = None

    def reset(self):
        self.integral = 0.0
        self.prev_error = None

    def compute(self, error, dt):
        dt = max(float(dt), 1e-3)
        self.integral = float(np.clip(
            self.integral + float(error) * dt,
            -self.integral_limit,
            self.integral_limit
        ))
        if self.prev_error is None:
            derivative = 0.0
        else:
            derivative = (float(error) - self.prev_error) / dt
        self.prev_error = float(error)
        raw = self.kp * float(error) + self.ki * self.integral + self.kd * derivative
        return float(np.clip(raw, -self.output_limit, self.output_limit))


def normalize_to_bgr(frame):
    """Ensure AVIS camera output is a standard uint8 3-channel BGR image."""
    if frame is None:
        return None
    arr = np.asarray(frame)
    if arr.ndim == 2:
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        bgr = arr
    else:
        return None
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    return bgr


def build_roi_polygon(h, w):
    """Build polygon vertices and binary ROI mask covering the road surface."""
    pts = np.array([
        [int(round(xr * w)), int(round(yr * h))]
        for xr, yr in ROI_POLYGON_RATIOS
    ], dtype=np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [pts], 255)
    return pts, roi_mask


def filter_yellow_mask(bgr_frame, roi_mask):
    """HSV yellow segmentation + connected-component filtering."""
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    raw_yellow = cv2.inRange(hsv, YELLOW_HSV_LOW, YELLOW_HSV_HIGH)
    masked = cv2.bitwise_and(raw_yellow, roi_mask)

    h, w = masked.shape[:2]
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(masked, cv2.MORPH_OPEN, open_kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    clean_mask = np.zeros_like(opened)

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if area < MIN_COMPONENT_AREA or area > MAX_COMPONENT_AREA:
            continue
        if bw > int(MAX_COMPONENT_WIDTH_RATIO * w):
            continue
        if bh > 0 and (bw / float(bh)) > MAX_ASPECT_RATIO_W_OVER_H and area > 80:
            continue
        clean_mask[labels == label_id] = 255

    close_kernel = np.ones((3, 3), np.uint8)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    return clean_mask


def extract_row_runs(binary_row, min_w, max_w):
    """Return list of (start_x, end_x, width_px, center_x) for valid horizontal runs."""
    xs = np.flatnonzero(binary_row)
    if xs.size == 0:
        return []
    splits = np.where(np.diff(xs) > 1)[0] + 1
    groups = np.split(xs, splits)
    runs = []
    for g in groups:
        width = int(len(g))
        if min_w <= width <= max_w:
            x0, x1 = int(g[0]), int(g[-1])
            runs.append((x0, x1, width, 0.5 * (x0 + x1)))
    return runs


def detect_lane_geometry(bgr_frame, prev_line_x=None):
    """Multi-row yellow-line detection → lane center, curvature, target."""
    h, w = bgr_frame.shape[:2]
    roi_pts, roi_mask = build_roi_polygon(h, w)
    clean_mask = filter_yellow_mask(bgr_frame, roi_mask)

    detected_points = []
    ref_x = prev_line_x if prev_line_x is not None else (0.38 * w)

    for ratio in SCAN_RATIOS:
        y = int(np.clip(round(h * ratio), 0, h - 1))
        y0 = max(0, y - SCAN_BAND_HALF_H)
        y1 = min(h, y + SCAN_BAND_HALF_H + 1)
        band = clean_mask[y0:y1, :]
        row_profile = (np.count_nonzero(band, axis=0) >= 1).astype(np.uint8)

        runs = extract_row_runs(row_profile, MIN_RUN_WIDTH_PX, MAX_RUN_WIDTH_PX)
        if not runs:
            continue

        best = min(
            runs,
            key=lambda r: abs(r[3] - ref_x) + 0.20 * max(0.0, r[2] - 14.0)
        )
        if prev_line_x is not None and abs(best[3] - prev_line_x) > MAX_FRAME_JUMP_PX:
            continue

        cx_pt = float(best[3])
        detected_points.append((cx_pt, float(y)))
        ref_x = cx_pt

    if len(detected_points) < 2:
        return {
            "valid": False, "line_near_x": None, "line_far_x": None,
            "lane_center_x": None, "target_x": None, "lateral_error_px": None,
            "curvature_px": 0.0, "heading_angle_deg": 0.0,
            "points": detected_points, "mask": clean_mask, "roi_pts": roi_pts,
        }

    far_pts = detected_points[:max(1, len(detected_points) // 2)]
    near_pts = detected_points[max(1, len(detected_points) // 2):]

    line_far_x = float(np.mean([p[0] for p in far_pts]))
    line_far_y = float(np.mean([p[1] for p in far_pts]))
    line_near_x = float(np.mean([p[0] for p in near_pts]))
    line_near_y = float(np.mean([p[1] for p in near_pts]))

    curvature_px = float(line_far_x - line_near_x)
    dy = max(1.0, abs(line_near_y - line_far_y))
    heading_angle_deg = float(np.degrees(np.arctan2(line_far_x - line_near_x, dy)))

    scale_w = float(w) / 320.0
    lane_shift = YELLOW_TO_LANE_CENTER_OFFSET_PX * scale_w
    lane_center_x = float(np.clip(line_near_x + lane_shift, 0.0, float(w - 1)))

    target_x = float(np.clip(
        lane_center_x + LOOKAHEAD_CURVATURE_GAIN * curvature_px,
        0.0, float(w - 1)
    ))

    image_center_x = 0.5 * float(w)
    lateral_error_px = float(target_x - image_center_x)

    return {
        "valid": True,
        "line_near_x": line_near_x, "line_far_x": line_far_x,
        "lane_center_x": lane_center_x, "target_x": target_x,
        "lateral_error_px": lateral_error_px,
        "curvature_px": curvature_px, "heading_angle_deg": heading_angle_deg,
        "points": detected_points, "mask": clean_mask, "roi_pts": roi_pts,
    }


def classify_road_state(is_valid, abs_curvature_px, abs_angle_deg):
    """Classify road state into STRAIGHT, CURVE, TIGHT_CURVE, or LOST."""
    if not is_valid:
        return "LOST"
    if abs_curvature_px >= TIGHT_CURVE_THRESHOLD_PX or abs_angle_deg >= 18.0:
        return "TIGHT_CURVE"
    if abs_curvature_px >= CURVE_THRESHOLD_PX or abs_angle_deg >= 8.0:
        return "CURVE"
    return "STRAIGHT"


def compute_curvature_throttle_and_speed(state, abs_curvature_px, abs_steer_norm):
    """
    SMOOTH continuous speed/throttle mapping based on curvature.

    Design goals:
    - No discrete jumps at threshold boundaries (prevents PID oscillation).
    - Small curvature deadband keeps full straight speed on noisy straights.
    - Steering safety factor only in CURVE zone (matches original stable behavior).
    - Curvature increases → speed and throttle decrease smoothly.
    """
    if state == "LOST":
        return float(THROTTLE_LOST_CRAWL), float(TARGET_SPEED_LOST_KMH)

    # Deadband: tiny curvature = noise, keep full straight speed.
    if abs_curvature_px <= CURVATURE_DEADBAND_PX:
        return float(THROTTLE_STRAIGHT_MAX), float(TARGET_SPEED_STRAIGHT_KMH)

    # Transition zone: deadband → CURVE_THRESHOLD (straight → curve).
    if abs_curvature_px < CURVE_THRESHOLD_PX:
        span = max(CURVE_THRESHOLD_PX - CURVATURE_DEADBAND_PX, 1.0)
        frac = float(np.clip((abs_curvature_px - CURVATURE_DEADBAND_PX) / span, 0.0, 1.0))
        base_spd = translate(frac, 0.0, 1.0, TARGET_SPEED_STRAIGHT_KMH, TARGET_SPEED_CURVE_KMH)
        base_thr = translate(frac, 0.0, 1.0, THROTTLE_STRAIGHT_MAX, THROTTLE_CURVE)
        return float(np.clip(base_thr, 0.0, 100.0)), float(base_spd)

    # Curve zone: CURVE_THRESHOLD → TIGHT_CURVE_THRESHOLD (curve → tight).
    if abs_curvature_px < TIGHT_CURVE_THRESHOLD_PX:
        span = max(TIGHT_CURVE_THRESHOLD_PX - CURVE_THRESHOLD_PX, 1.0)
        curv_frac = float(np.clip((abs_curvature_px - CURVE_THRESHOLD_PX) / span, 0.0, 1.0))
        # Steering safety: hard steering in curve → slow down more.
        frac = max(curv_frac, 0.5 * abs_steer_norm)
        base_spd = translate(frac, 0.0, 1.0, TARGET_SPEED_CURVE_KMH, TARGET_SPEED_TIGHT_KMH)
        base_thr = translate(frac, 0.0, 1.0, THROTTLE_CURVE, THROTTLE_TIGHT_CURVE)
        return float(np.clip(base_thr, 0.0, 100.0)), float(base_spd)

    # Tight curve: hold tight-curve speed.
    return float(THROTTLE_TIGHT_CURVE), float(TARGET_SPEED_TIGHT_KMH)


def main():
    car = avisengine.Car()
    if not car.connect(SERVER, PORT):
        print("ERROR: could not connect to AVIS Engine on %s:%d" % (SERVER, PORT))
        return

    print("Connected to AVIS Engine on %s:%d" % (SERVER, PORT))
    print("SAFE-BUT-FAST PRESET ACTIVE | straight=%.0f curve=%.0f tight=%.0f km/h"
          % (TARGET_SPEED_STRAIGHT_KMH, TARGET_SPEED_CURVE_KMH, TARGET_SPEED_TIGHT_KMH))

    lane_pid = PID(kp=0.35, ki=0.03, kd=0.15, output_limit=MAX_STEER, integral_limit=50.0)
    # Speed PID: responsive kp, moderate ki/kd, generous output headroom.
    speed_pid = PID(kp=1.8, ki=0.15, kd=0.10, output_limit=22.0, integral_limit=35.0)

    prev_line_x = None
    lost_frames = 0
    lost_pause_counter = 0
    lost_cycle_counter = 0
    last_steer = 0.0
    last_throttle = 0.0
    prev_time = time.time()
    frame_count = 0

    try:
        while True:
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt <= 0 or dt > 0.5:
                dt = LOOP_SLEEP

            car.getData()
            frame = car.getImage()
            current_speed = float(car.getSpeed())

            bgr = normalize_to_bgr(frame)
            if bgr is None:
                print("WARN: invalid frame")
                time.sleep(LOOP_SLEEP)
                continue

            if frame_count == 0:
                print("image shape:", bgr.shape)

            if bgr.shape[1] != IMAGE_WIDTH:
                scale = IMAGE_WIDTH / float(bgr.shape[1])
                new_h = int(round(bgr.shape[0] * scale))
                bgr = cv2.resize(bgr, (IMAGE_WIDTH, new_h))

            geom = detect_lane_geometry(bgr, prev_line_x)
            state = classify_road_state(
                geom["valid"],
                abs(geom["curvature_px"]),
                abs(geom["heading_angle_deg"]),
            )

            abs_steer_norm = abs(last_steer) / max(MAX_STEER, 1.0)
            base_throttle, target_speed = compute_curvature_throttle_and_speed(
                state, abs(geom["curvature_px"]), abs_steer_norm
            )

            if geom["valid"]:
                lost_frames = 0
                prev_line_x = geom["line_near_x"]
                error_px = geom["lateral_error_px"] - 30.0  # TARGET_OFFSET
                steer_cmd = symmetric_error_to_steer(
                    error_px,
                    MAX_ERROR_PX_FOR_TRANSLATE,
                    MAX_STEER,
                    CENTER_DEADBAND_PX,
                )
                steer_cmd += lane_pid.compute(error_px, dt)
                steer_cmd = float(np.clip(steer_cmd, -MAX_STEER, MAX_STEER)) * STEER_SIGN
            else:
                lost_frames += 1
                if lost_frames <= LOST_HOLD_MAX_FRAMES:
                    steer_cmd = last_steer
                else:
                    lost_pause_counter += 1
                    if lost_pause_counter < LOST_PAUSE_FRAMES:
                        steer_cmd = 0.0
                    else:
                        lost_cycle_counter += 1
                        phase = (lost_cycle_counter % LOST_RECOVERY_CYCLE_FRAMES)
                        if phase < LOST_RECOVERY_CYCLE_FRAMES // 2:
                            steer_cmd = -LOST_SEARCH_MAX_STEER
                        else:
                            steer_cmd = LOST_SEARCH_MAX_STEER
                        if lost_cycle_counter >= LOST_RECOVERY_CYCLE_FRAMES:
                            lost_cycle_counter = 0
                            lost_pause_counter = 0
                    if lost_frames % LOST_RESET_PREV_X_FRAMES == 0:
                        prev_line_x = None
                steer_cmd = float(np.clip(steer_cmd, -MAX_STEER, MAX_STEER)) * STEER_SIGN

            # Longitudinal: PID speed trim + throttle scheduling
            speed_error = target_speed - current_speed
            speed_trim = speed_pid.compute(speed_error, dt)
            throttle_cmd = float(np.clip(base_throttle + speed_trim, 0.0, 100.0))

            # Rate-limit steering and throttle
            max_steer_delta = MAX_STEER_DELTA_PER_SEC * dt
            steer_cmd = last_steer + float(np.clip(steer_cmd - last_steer, -max_steer_delta, max_steer_delta))
            max_thr_up = THROTTLE_RAMP_UP_PER_SEC * dt
            max_thr_down = THROTTLE_RAMP_DOWN_PER_SEC * dt
            thr_delta = throttle_cmd - last_throttle
            if thr_delta > 0:
                throttle_cmd = last_throttle + min(thr_delta, max_thr_up)
            else:
                throttle_cmd = last_throttle + max(thr_delta, -max_thr_down)
            throttle_cmd = float(np.clip(throttle_cmd, 0.0, 100.0))

            car.setSteering(int(round(steer_cmd)))
            car.setSpeed(int(round(throttle_cmd)))

            last_steer = steer_cmd
            last_throttle = throttle_cmd

            if DEBUG and frame_count % PRINT_EVERY_N_FRAMES == 0:
                err_str = "None" if geom["lateral_error_px"] is None else f"{geom['lateral_error_px']:.1f}"
                print(f"state:{state} valid:{geom['valid']} "
                      f"curv:{geom['curvature_px']:.1f} err:{err_str} "
                      f"tgt_spd:{target_speed:.1f} "
                      f"steer:{steer_cmd:.1f} thr:{throttle_cmd:.1f} spd:{current_speed:.1f}")
                vis = bgr.copy()
                cv2.polylines(vis, [geom["roi_pts"]], True, (0, 255, 0), 1)
                for (px, py) in geom["points"]:
                    cv2.circle(vis, (int(px), int(py)), 3, (0, 0, 255), -1)
                if geom["target_x"] is not None:
                    cv2.line(vis, (int(geom["target_x"]), 0), (int(geom["target_x"]), vis.shape[0]), (255, 0, 255), 1)
                cv2.imshow("EVE debug", vis)
                cv2.waitKey(1)

            frame_count += 1
            time.sleep(LOOP_SLEEP)

    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        car.stop()
        cv2.destroyAllWindows()
        print("Stopped")


if __name__ == "__main__":
    main()