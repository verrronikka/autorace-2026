#!/usr/bin/env python3
"""Perception for the AutoRace robocar.

Everything the mission needs, from three sensors only (RGB, 2-D lidar, TF):

  lane       -> /perception/lane        (bird's-eye lane geometry)
  landmarks  -> /perception/landmarks   (stop bar, checkers, braking zone, parking, barrier)
  traffic    -> /perception/light       (traffic light colour)
  obstacles  -> /perception/obstacles   (lidar clusters in the robot frame, 8 per cluster:
                                     nearest bearing, range, width, points, then bearing/range of both ends)
  debug      -> /perception/debug_image

Design notes (why it is built this way):
  * The lane is measured on a metric bird's-eye view (BEV) obtained from the
    camera calibration + TF, so the same code runs on any camera mount.
  * The lane surface is everything that is not LIGHT (the white tapes, the
    light infield / outer floor and glare are light; dark asphalt, the green
    start zone, the orange braking zone and the yellow tape are not). So the
    lane edges are found wherever the floor is, without relying on the tape
    colour (which bright light washes out).
  * At stations along a *predicted* lane path the surface is measured along
    the normal of the path (not along straight rows), so tight hairpins are
    measured correctly. Every frame a small grid of paths (straight, or a
    short straight followed by a left / right bend of several curvatures) is
    probed and the lane is measured along the best one, with a bonus for the
    path tracked from the previous frame: a bend ahead is measured before the
    robot is inside it, and the far outer edge of a bend is used when its
    inner edge is out of view. The boundaries and the centre are circles
    fitted with RANSAC.
  * If a side is lost it is reconstructed from the other side with the
    tracked lane width; if both are lost the last geometry is held for a
    short time and the confidence drops so the mission slows down. Then the
    tracked lane is dropped and the next frame searches afresh, so one bad
    frame or a wrong circle cannot lose the lane for good.
  * The traffic light is searched only above the image horizon, so the yellow
    tape on the floor can never be mistaken for the yellow lamp.
  * Lidar points are transformed through TF into the robot frame, so a lidar
    mounted backwards (0 deg = robot rear) works exactly like a forward one.
"""
import math
import signal
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo, LaserScan
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformListener

SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST, depth=5)
LATCH_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                       history=HistoryPolicy.KEEP_LAST, depth=1,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL)


def quat_to_mat(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]])


def quat_yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


R_MAX = 60.0                                   # a "straight" lane is a circle of this radius
CURVE_MIN_RMS = 0.010                         # points must bend > this (m, rms) to count as a curve
STRAIGHT = (0.0, R_MAX, R_MAX)                 # no prior yet: the lane runs along the robot axis


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def fit_circle(X, Y):
    """least-squares circle through points -> (cx, cy, r) with r <= R_MAX (a
    straight run becomes a very large circle), or None if degenerate.
    Over the short measured span the algebraic fit is ill-conditioned, so a
    curvature is only accepted when the points really bend away from their
    straight line by more than the measurement noise."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if len(X) < 3:
        return None
    mx, my = float(np.mean(X)), float(np.mean(Y))
    try:
        _, _, vt = np.linalg.svd(np.column_stack([X - mx, Y - my]), full_matrices=False)
    except Exception:
        return None
    vx, vy = float(vt[0][0]), float(vt[0][1])
    rms = float(np.sqrt(np.mean(((X - mx) * -vy + (Y - my) * vx) ** 2)))     # distance from the line
    if rms > CURVE_MIN_RMS:
        A = np.column_stack([X, Y, np.ones_like(X)])
        try:
            sol = np.linalg.lstsq(A, -(X * X + Y * Y), rcond=None)[0]
        except Exception:
            return None
        cx, cy = -sol[0] / 2.0, -sol[1] / 2.0
        r2 = cx * cx + cy * cy - sol[2]
        if np.isfinite(r2) and 0.04 < r2 <= R_MAX * R_MAX:
            return (float(cx), float(cy), float(math.sqrt(r2)))
    if abs(vx) > 0.2:
        if vx < 0:
            vx, vy = -vx, -vy
    elif vy < 0:
        vx, vy = -vx, -vy
    return (mx - vy * R_MAX, my + vx * R_MAX, R_MAX)      # centre on the left of the line


def circle_resid(c, X, Y):
    return np.abs(np.hypot(X - c[0], Y - c[1]) - c[2])


def shift_circle(c, delta):
    """the same curve moved `delta` metres to the RIGHT (negative = left)."""
    s = 1.0 if c[1] > 0 else -1.0                # +1: centre of the turn on the left
    return (c[0], c[1], max(0.05, c[2] + s * delta))


def arc_at(c, d):
    """point of circle c at (chord) distance d from the robot origin, with its
    forward tangent and left normal: (px, py, tx, ty, nx, ny) or None."""
    cx, cy, r = c
    dist = math.hypot(cx, cy)
    if dist < 1e-9:
        return (d, 0.0, 1.0, 0.0, 0.0, 1.0)
    ux, uy = -cx / dist, -cy / dist                       # centre -> robot
    a = (r * r - d * d + dist * dist) / (2.0 * dist)
    h2 = r * r - a * a
    if h2 < 0.0:
        return None
    h = math.sqrt(h2)
    mx, my = cx + a * ux, cy + a * uy
    left = cy > 0                                         # turn direction
    th0 = math.atan2(-cy, -cx)
    best = None
    for px, py in ((mx - h * uy, my + h * ux), (mx + h * uy, my - h * ux)):
        fwd = wrap(math.atan2(py - cy, px - cx) - th0)
        if (left and fwd >= 0) or ((not left) and fwd <= 0):
            if best is None or abs(fwd) < abs(best[0]):
                best = (fwd, px, py)
    if best is None:
        return None
    _, px, py = best
    ux2, uy2 = (px - cx) / r, (py - cy) / r               # centre -> point
    if left:
        tx, ty = -uy2, ux2
    else:
        tx, ty = uy2, -ux2
    return (px, py, tx, ty, -ty, tx)                      # left normal = rot90(tangent)


def circle_from(e, psi, kappa):
    """circle whose closest point lies `e` metres to the left of the robot origin
    with its tangent heading `psi` and signed curvature kappa (+ = left turn)."""
    tx, ty = math.cos(psi), math.sin(psi)
    nx, ny = -ty, tx                                    # left normal of the lane
    r = R_MAX if abs(kappa) < 1e-6 else min(R_MAX, 1.0 / abs(kappa))
    s = 1.0 if kappa >= 0.0 else -1.0                   # centre on the left (+) or right (-)
    return (e * nx + s * r * nx, e * ny + s * r * ny, r)


def arc_state(c):
    """(e, heading, curvature) of circle c seen from the robot at the origin."""
    cx, cy, r = c
    dist = math.hypot(cx, cy)
    if dist < 1e-9:
        return 0.0, 0.0, 0.0
    ux, uy = -cx / dist, -cy / dist
    qx, qy = cx + r * ux, cy + r * uy                     # lane point closest to the robot
    left = cy > 0
    tx, ty = (-uy, ux) if left else (uy, -ux)
    return (tx * qy - ty * qx), math.atan2(ty, tx), (1.0 if left else -1.0) / r



def paired_midpoint(circle, yellow, white, valid, blocked, x0, half_y, ppm, width):
    """Estimate a lateral translation along normals of the tracked lane from
    the yellow and white boundary pair (both colour orders are tried)."""
    stations = [arc_at(circle, d) for d in np.arange(0.30, 0.79, 0.025)]
    points = np.array([p for p in stations if p is not None])
    if len(points) < 6:
        return None
    dist = np.arange(0.005, 0.50, 1.0 / ppm)
    offsets = np.array([1., -1.])[:, None, None] * dist
    x = points[:, 0, None] + offsets * points[:, 4, None]
    y = points[:, 1, None] + offsets * points[:, 5, None]
    row = np.rint((x - x0) * ppm).astype(int)
    col = np.rint((half_y - y) * ppm).astype(int)
    h, w = valid.shape
    inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    idx = (row.clip(0, h - 1), col.clip(0, w - 1))
    visible = inside & valid[idx]
    if blocked is not None:
        visible &= ~blocked[idx]
    visible = np.logical_and.accumulate(visible, axis=2)

    def edges(mask):
        samples = mask[idx] & visible
        runs = samples[:, :, :-2] & samples[:, :, 1:-1] & samples[:, :, 2:]
        start = runs.argmax(axis=2)
        return np.where(runs.any(axis=2), dist[start], np.nan)

    yl, yr = edges(yellow)
    wl, wr = edges(white)

    def inner(tape, paint):
        return np.where((paint < tape) & (tape - paint <= 0.055), paint, tape)

    yl_inner, yr_inner = inner(yl, wl), inner(yr, wr)
    choices = []
    for left, right, order in ((yl_inner, wr, 'YW'), (wl, yr_inner, 'WY')):
        span = left + right
        ok = ((left >= 0.14) & (right >= 0.14) & (span >= 0.46)
              & (span <= 0.75) & (np.abs(span - width) <= 0.09))
        ok &= np.minimum(np.nan_to_num(yl, nan=1.), np.nan_to_num(yr, nan=1.)) > 0.12
        ok &= np.minimum(np.nan_to_num(wl, nan=1.), np.nan_to_num(wr, nan=1.)) > 0.12
        if ok.sum() < 6:
            continue
        mid = (left - right) * 0.5
        keep = (ok & (np.abs(mid - np.median(mid[ok])) <= 0.025)
                & (np.abs(span - np.median(span[ok])) <= 0.035))
        if keep.sum() < 6 or np.ptp(points[keep, 0]) < 0.11:
            continue
        delta = float(np.median(mid[keep]))
        if abs(delta) <= 0.075:
            choices.append((int(keep.sum()), delta, float(np.median(span[keep])), order))
    if len(choices) != 1:
        return None
    return choices[0]


class Perception(Node):

    def __init__(self):
        super().__init__('perception')
        p = self.declare_parameters('', [
            ('image_topic', '/camera/image_raw'), ('info_topic', '/camera/camera_info'),
            ('scan_topic', '/scan'), ('base_frame', 'base_footprint'),
            ('camera_frame', 'camera_optical_frame'),
            ('debug', True), ('debug_rate', 4.0), ('downscale', 0.5),
            ('bev_x0', 0.13), ('bev_x1', 1.15), ('bev_half_y', 0.55), ('bev_ppm', 400.0),
            ('lane_width_nominal', 0.65), ('lane_width_min', 0.40), ('lane_width_max', 0.75),
            # lane stations start where the camera sees a full lane width (the near
            # corners of the bird's-eye view are outside the camera image)
            ('row_x_min', 0.30), ('row_x_max', 1.00), ('land_x_min', 0.20),
            ('ransac_iter', 40), ('ransac_tol', 0.015),
            ('min_inliers', 6), ('gate_m', 0.16),
            ('light_s', 0.22), ('light_v', 0.55), ('edge_run_m', 0.07), ('hold_frames', 8),
            ('stripe_min_m', 0.012), ('stripe_max_m', 0.090),
            ('stripe_support_m', 0.06), ('stripe_contrast', 0.10),
            # White transverse paint (stop bars, floor stripes) is not a lane edge:
            # wide laterally, thin along the road. Treat it as surface for lane walk.
            ('transverse_markings_on', True),
            ('transverse_min_w_m', 0.16), ('transverse_max_d_m', 0.08),
            # Continuous longitudinal yellow lane tape is a trusted lane edge;
            # yellow transverse/hatched stop-cell paint is a landmark/surface.
            ('yellow_solid_on', True), ('yellow_min_len_m', 0.10),
            ('yellow_max_thick_m', 0.09),
            # Yellow stop-cell bars: transverse yellow strips across the lane
            # (the camera confirmation for the yellow-cell stop used to miss
            # them when the tan colour gate failed -> ACCEL waited forever).
            ('stopcell_on', True), ('stopcell_min_w_m', 0.12),
            ('stopcell_max_h_m', 0.10), ('stopcell_min_parts', 2),
            ('stopcell_half_y_m', 0.45),
            ('tape_seam_m', 0.04), ('edge_step_m', 0.08), ('island_max_m', 0.25), ('tape_band_m', 0.08),               # white line inside the tape: rules of walk()
            ('jump_e', 0.25), ('jump_psi', 0.45), ('jump_k', 3.0),      # further than this = wrong match, hold
            ('jump_psi_both', 0.9),       # the same, for a lane seen with both boundaries
            # max change of the lane per frame, tied to the robot dynamics (1.8 rad/s
            # at 15 frames/s = 0.12 rad per frame; 0.3 m/s lateral = 0.02 m per frame)
            ('rate_e', 0.05), ('rate_psi', 0.10), ('rate_k', 0.5),
            ('agree_psi', 0.45), ('agree_k', 1.6),                   # single boundary vs path agreement
            ('fallback_camera_xyz', [0.065, -0.00567, 0.103]), ('fallback_camera_rpy', [0.0, 0.20, 0.0]),
            ('fallback_hfov', 2.0071),
            # camera_model 'fallback': always the values below, never camera_info / TF (the real
            # robot publishes the uncalibrated stock ones; its measured profile is params_robot.yaml).
            # fallback_camera_k = [fx, fy, cx, cy] (a shorter list = K from fallback_hfov), _d = [k1, k2]
            ('camera_model', 'auto'), ('fallback_camera_k', [0.0]), ('fallback_camera_d', [0.0, 0.0]),
            ('fallback_scan_xyz', [-0.13, 0.0, 0.1135]), ('fallback_scan_yaw', 0.0),
            ('scan_yaw_force', -99.0),
            # colour gates (OpenCV hue 0..180)
            ('y_h0', 13.0), ('y_h1', 36.0), ('y_s', 0.55), ('y_v', 0.18),
            ('w_s', 0.30), ('w_v', 0.50),
            ('tan_h0', 8.0), ('tan_h1', 30.0), ('tan_s0', 0.28), ('tan_s1', 0.60), ('tan_v', 0.30),
            ('blue_h0', 95.0), ('blue_h1', 125.0), ('blue_s', 0.40), ('blue_v', 0.0),
            # the traffic light is looked for above the horizon row, plus this fraction of
            # the image height below it (real robot: the lamp is about at the camera height)
            ('light_below_frac', 0.0),
            ('r_h', 8.0), ('r_s', 0.50), ('r_v', 0.35),
            ('stop_line_frac', 0.55), ('beam_frac', 0.60), ('beam_mode', 'red'),
            # the checker band must repeat over consecutive BEV rows and have
            # physical depth: a reflection/stripe patch is not a band
            ('checker_min_rows', 8), ('checker_min_depth_m', 0.030),
            ('checker_dark_s', 0.45), ('checker_dark_v', 0.42),
            ('checker_dark_frac', 0.08), ('checker_side_frac', 0.08),
            # Calibrated finish band: two rows of alternating white squares on
            # the dark blue floor (raw frames at 0.77 m, 28.12.2026). Detected
            # in BEV along the band line (any robot/lane angle), unlike the old
            # row-only checker that missed the diagonal band and fired falsely.
            ('finish_checker_on', True),
            ('finish_checker_min_count', 29),
            ('finish_checker_min_span_m', 0.20),
            ('finish_checker_contrast', 38.0),
            ('finish_checker_prod', 1100.0),
            ('finish_checker_x0', 0.28),
            ('finish_checker_x1', 1.15),
            ('finish_checker_y', 0.48),
            # patch75: classify the band as a two-row checker grid of compact
            # white squares (alternating near/far cells, dark road just outside
            # the band) instead of accepting any alternating contrast stripe.
            ('finish_grid_min_cells', 4),
            ('finish_grid_cell_min_m', 0.025),
            ('finish_grid_cell_max_m', 0.120),
            ('finish_grid_gap_cols', 4),
            ('finish_grid_out_rows', 4),
            ('finish_grid_out_contrast', 25.0),
            ('finish_grid_out_frac', 0.60),
            ('finish_grid_min_span_m', 0.24),
            ('finish_mask_margin_m', 0.05),
            ('finish_mask_depth_m', 0.11),
            ('light_frames', 2),
            ('small_led_mode', False),
            ('led_roi', [0.05, 0.0, 0.95, 1.0]),
            ('led_min_peak', 0.80),
            ('led_min_dark', 0.40),
            # a lamp is a blob of at least light_min_area px; its score is a / light_area_ref
            # (the real traffic light: LED dots of 3-4 px in the full 640x480 frame)
            ('light_min_area', 8), ('light_area_ref', 40.0),
            ('paired_edges', False), ('paired_correction_limit', 0.035),
            # Real barrier: a red-white striped shield on a lever (the judge raises it).
            # It is not a red beam; detect the striped panel in the raw image and report
            # it in the BEAM_X slot (>0 = shield closed/visible, estimated distance).
            # Red stripes are grouped into one candidate panel; the box must hold both
            # red and bright unsaturated white parts and alternating stripes.
            ('barrier_shield_on', True),
            ('barrier_shield_y_min', 20.0), ('barrier_shield_y_max', 300.0),
            ('barrier_shield_area_min', 100.0), ('barrier_shield_area_max', 40000.0),
            ('barrier_shield_wh_min', 8.0), ('barrier_shield_wh_max', 220.0),
            ('barrier_shield_aspect', [0.35, 1.25]), ('barrier_shield_fill', [0.15, 0.65]),
            ('barrier_shield_x_frac', [0.18, 0.99]),
            ('barrier_shield_red_h', 9.0), ('barrier_shield_red_s', 0.42),
            ('barrier_shield_red_v', 0.30), ('barrier_shield_white_s', 0.30),
            ('barrier_shield_white_v', 0.62),
            ('barrier_shield_bright_frac', 0.20), ('barrier_shield_bright_frac_max', 0.60),
            ('barrier_shield_stripes_min', 4), ('barrier_shield_min_parts', 3),
            # 2 consecutive raw detections confirm closed; once confirmed, a short
            # hold (seconds) bridges missed frames before the shield counts as gone.
            ('barrier_shield_frames', 2), ('barrier_shield_hold_s', 0.45),
            ('barrier_shield_height_m', 0.18),
            # lane gating of the barrier panel: a striped panel standing beside the
            # lane is seen (red square) but is not a stop reason (green square)
            ('barrier_lane_margin', 0.05), ('barrier_lane_fallback_half', 0.35),
            # One-boundary curvature: limited (patch 10) so a single floor edge
            # cannot invent a false tight turn, plus frame-to-frame rate limiting.
            ('one_edge_k_max', 0.80), ('one_edge_k_step', 0.12),
            # patch63: solid / dashed line search before repeating the old lane
            ('line_fallback_on', True),
        ])
        gp = lambda k: self.get_parameter(k).value
        self.gp = gp
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.scan_mount = None

        self.K = None
        self.dist = (0.0, 0.0)     # radial distortion (k1, k2) that goes with self.K
        self.ipm = None            # (map_x, map_y, bev_w, bev_h, xs, ys)
        self.have_tf = False
        self.width = self.height = 0
        self.ds = float(gp('downscale'))
        self.last_lane = None      # (circleL, circleR, width, circleCentre, okL, okR)
        self.hold_count = 0
        self.width_ema = float(gp('lane_width_nominal'))
        self.light_hist = []
        self.light_state = (0, 0.0)
        self.light_pos = None
        self.shield_hist = []      # raw barrier-shield detections, for temporal confirmation
        self.shield_state = -1.0   # confirmed closed shield distance (>0) or -1.0
        self.shield_hit_n = 0      # consecutive raw shield detections
        self.shield_last_t = None  # monotonic time of the last raw shield detection
        self.shield_last_d = -1.0
        self.shield_box = None
        self.shield_raw_d = -1.0
        self.shield_seen_t = 0.0
        self.shield_seen_d = -1.0
        self.shield_in_lane = False
        self.shield_px = (-1.0, -1.0)
        self.shield_geom = None
        self.scan = None
        self.debug_count = 0

        self.pub_lane = self.create_publisher(Float64MultiArray, '/perception/lane', 5)
        self.pub_land = self.create_publisher(Float64MultiArray, '/perception/landmarks', 5)
        self.pub_light = self.create_publisher(Float64MultiArray, '/perception/light', 5)
        self.pub_obs = self.create_publisher(Float64MultiArray, '/perception/obstacles', 5)
        self.pub_sides = self.create_publisher(Float64MultiArray, '/perception/block_sides', 5)
        self.pub_dbg = self.create_publisher(Image, '/perception/debug_image', 2)
        self.create_subscription(CameraInfo, gp('info_topic'), self.on_info, SENSOR_QOS)
        self.create_subscription(Image, gp('image_topic'), self.on_image, SENSOR_QOS)
        self.create_subscription(LaserScan, gp('scan_topic'), self.on_scan, SENSOR_QOS)
        self.timer = self.create_timer(0.05, self.on_timer)
        self.get_logger().info('perception: waiting for camera, TF and lidar')

    # ---------------------------------------------------------------- setup
    def on_info(self, msg):
        if self.gp('camera_model') == 'fallback':
            return
        if self.K is not None and (msg.width, msg.height) == (self.width, self.height):
            return
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist = (0.0, 0.0)
        self.setup_ipm(K, msg.width, msg.height)

    def camera_pose(self):
        """T base<-camera (optical) from TF, or from the fallback parameters."""
        try:
            if self.gp('camera_model') == 'fallback':
                raise LookupError('camera_model fallback')
            tr = self.tf_buffer.lookup_transform(self.gp('base_frame'), self.gp('camera_frame'),
                                                 rclpy.time.Time())
            R = quat_to_mat(tr.transform.rotation)
            t = np.array([tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z])
            return R, t, True
        except Exception:
            r, p, y = [float(v) for v in self.gp('fallback_camera_rpy')]
            R = rpy_to_mat(r, p, y) @ rpy_to_mat(-math.pi / 2, 0.0, -math.pi / 2)
            return R, np.array(self.gp('fallback_camera_xyz'), dtype=float), False

    def setup_ipm(self, K, width, height):
        try:
            R, t, from_tf = self.camera_pose()
        except Exception as e:            # pragma: no cover
            self.get_logger().error(f'camera pose unavailable: {e}')
            return
        ppm = float(self.gp('bev_ppm'))
        x0, x1, hy = float(self.gp('bev_x0')), float(self.gp('bev_x1')), float(self.gp('bev_half_y'))
        bw, bh = int(round(2 * hy * ppm)), int(round((x1 - x0) * ppm))   # cols = left/right, rows = forward
        xs = x0 + np.arange(bh) / ppm                       # forward (rows)
        ys = hy - np.arange(bw) / ppm                       # left (cols), top row = +y
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        P = np.stack([X, Y, np.zeros_like(X), np.ones_like(X)], axis=-1).reshape(-1, 4)   # ground plane
        Pc = (P[:, :3] - t) @ R                             # R^T (p - t) row-wise
        z = np.maximum(Pc[:, 2], 1e-3)
        s = self.ds
        # where a ground point lands in the image: the pinhole model, then the radial distortion
        # of the lens (OpenCV k1, k2; both 0 = none). The forward model needs no iteration.
        xn, yn = Pc[:, 0] / z, Pc[:, 1] / z
        k1, k2 = self.dist
        r2 = xn * xn + yn * yn
        fr = 1.0 + k1 * r2 + k2 * r2 * r2
        u = (K[0, 0] * xn * fr + K[0, 2]) * s
        v = (K[1, 1] * yn * fr + K[1, 2]) * s
        mx = u.reshape(bh, bw).astype(np.float32)
        my = v.reshape(bh, bw).astype(np.float32)
        valid = (Pc[:, 2] > 0.01).reshape(bh, bw) & (u.reshape(bh, bw) >= 0) & (u.reshape(bh, bw) < width * s - 1) \
            & (v.reshape(bh, bw) >= 0) & (v.reshape(bh, bw) < height * s - 1)
        mx[~valid] = -1.0
        my[~valid] = -1.0
        self.K, self.ipm, self.width, self.height = K, (mx, my, bw, bh, xs, ys), width, height
        self.cam_xy = (float(t[0]), float(t[1]))     # camera in base_link: obstacle corridors start here
        self.cam_R = R                               # camera optical -> base_link
        self.cam_t = t                               # camera origin in base_link
        self.obs_corridor = np.zeros((bh, bw), bool)
        self.obs_corridor_full = np.zeros((bh, bw), bool)   # near boxes only: no lane edge may lie in it
        self.have_tf = from_tf
        # horizon row (small image): optical ray horizontal  ->  v = cy - fy * tan(pitch)
        pitch_down = math.asin(max(-1.0, min(1.0, -R[2, 2])))   # camera forward axis: z-component below level
        self.v_horizon = (K[1, 2] - K[1, 1] * math.tan(pitch_down)) * s
        self.get_logger().info(
            f'perception: IPM {bw}x{bh} px, camera from {"TF" if from_tf else "fallback params"} '
            f'(x={t[0]:.3f} y={t[1]:.3f} z={t[2]:.3f}), distortion {k1:+.4f}/{k2:+.4f}, '
            f'horizon row {self.v_horizon:.0f}, image {width}x{height}')

    def ensure_ipm(self, msg):
        if self.K is None:
            k4 = [float(v) for v in self.gp('fallback_camera_k')]
            if len(k4) == 4:
                K = np.array([[k4[0], 0, k4[2]], [0, k4[1], k4[3]], [0, 0, 1]])
            else:
                hfov = float(self.gp('fallback_hfov'))
                f = (msg.width / 2.0) / math.tan(hfov / 2.0)
                K = np.array([[f, 0, msg.width / 2.0], [0, f, msg.height / 2.0], [0, 0, 1]])
            self.dist = tuple(float(v) for v in self.gp('fallback_camera_d')[:2])
            self.setup_ipm(K, msg.width, msg.height)
            if self.K is None:
                return False
        return True

    # ---------------------------------------------------------------- sensors
    def on_scan(self, msg):
        self.scan = msg

    def on_image(self, msg):
        try:
            self.process(msg)
        except Exception as e:            # never let one bad frame kill the node
            self.get_logger().error(f'perception frame failed: {e!r}', throttle_duration_sec=2.0)

    def process(self, msg):
        if self.ipm is None or self.K is None or (msg.width, msg.height) != (self.width, self.height):
            if not self.ensure_ipm(msg) or (msg.width, msg.height) != (self.width, self.height):
                return
        self.last_img_stamp = msg.header.stamp
        t0 = time.perf_counter()
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        small = cv2.resize(img, None, fx=self.ds, fy=self.ds, interpolation=cv2.INTER_AREA)
        light = self.detect_light(small)
        mx, my, bw, bh, xs, ys = self.ipm
        bev = cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        lane, land, dbg = self.analyze_bev(bev, bw, bh, xs, ys)
        # BEAM_X slot is the real barrier shield (red-white striped panel on a lever),
        # not an optical red beam. > 0 only when the confirmed shield is IN the lane
        # (a stop reason); extra landmarks carry seen-but-ignored status and pixel.
        land[5] = self.detect_barrier_shield(small, lane)
        px_u, px_v = self.shield_px
        stop_reason = bool(land[5] > 0.0 and self.shield_in_lane)
        land.extend([self.shield_seen_d, 1.0 if stop_reason else 0.0, px_u, px_v])
        # Patch64 finish checker metadata (same frame as land[1]): lateral
        # centre y, band slope and span; -1/0 when no band is accepted.
        fg = getattr(self, 'finish_geom', None) if land[1] > 0.0 else None
        land.extend([float(fg['y']) if fg else -1.0,
                     float(fg['slope']) if fg else 0.0,
                     float(fg['span']) if fg else 0.0])
        lane.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)   # capture time
        # Optional second geometry from the same frame (after the timestamp at 12,
        # as in colleagues' course/vision.py): outer rim arc of the first left bend.
        rim = self.outer_arc_bev(bev, bw, bh)
        if rim is not None:
            lane.extend(rim)
        self.pub_lane.publish(self.pack(lane))
        self.pub_land.publish(self.pack(land))
        self.pub_light.publish(self.pack(light))
        self.publish_obstacles()
        self.publish_block_sides(bev, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        if self.gp('debug'):
            self.debug_count += 1
            if self.debug_count >= max(1, int(round(15.0 / float(self.gp('debug_rate'))))):
                self.debug_count = 0
                canvas = self.make_debug(small, bev, dbg, light, msg.header.stamp, land)
                if canvas is not None:
                    self.pub_dbg.publish(canvas)
        self.frame_cost(t0)

    def frame_cost(self, t0):
        """processing time per frame, logged now and then (the Orange Pi must keep up)"""
        dt = time.perf_counter() - t0
        self.proc_n = getattr(self, 'proc_n', 0) + 1
        self.proc_t = getattr(self, 'proc_t', dt) * 0.95 + dt * 0.05
        if self.proc_n % 300 == 0:
            self.get_logger().info(f'perception: {self.proc_t * 1000:.0f} ms per frame (mean)')

    # ---------------------------------------------------------------- lane
    def masks(self, bev):
        hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
        H = hsv[:, :, 0].astype(np.float32)
        S = hsv[:, :, 1].astype(np.float32) / 255.0
        V = hsv[:, :, 2].astype(np.float32) / 255.0
        g = self.gp
        yellow = (H >= g('y_h0')) & (H <= g('y_h1')) & (S > g('y_s')) & (V > g('y_v'))
        white = (S < g('w_s')) & (V > g('w_v'))
        tan = (H >= g('tan_h0')) & (H <= g('tan_h1')) & (S > g('tan_s0')) & (S < g('tan_s1')) \
            & (V > g('tan_v')) & ~yellow
        blue = (H >= g('blue_h0')) & (H <= g('blue_h1')) & (S > g('blue_s')) & (V > g('blue_v'))
        red = ((H < g('r_h')) | (H > 180 - g('r_h'))) & (S > g('r_s')) & (V > g('r_v'))
        # The lane surface is everything that is not LIGHT: the light areas are the
        # white tape, the light infield / outer floor and glare. Dark asphalt, the
        # green start zone, the orange braking zone and the yellow tape all count as
        # surface, so the lane edges are found wherever the floor is, by brightness
        # AND low saturation (a bright green floor is not "light").
        light = (S < g('light_s')) & (V > g('light_v'))
        self.bev_v = V
        valid = (bev != 0).any(axis=2)                # outside the camera view (remap border)
        # Blue inside the corridor from the camera to a lidar obstacle is surface: a tall
        # block is smeared along that ray by the ground-plane projection and its blue
        # must not pass for a lane edge. Light pixels stay edges (a corridor may cross
        # the real white line / tape of the lane).
        cor = getattr(self, 'obs_corridor', None)
        road = ~light & (~blue | (cor if cor is not None else False))
        thr = float(g('light_v'))
        return road, yellow, white, tan, blue, red, thr, valid


    def outer_arc_bev(self, bev, bw, bh):
        """Right outer rim of the first left bend, fitted as a circle on the BEV.

        Ported from colleagues' autorace_route/bend07.py: on the first left
        bend the left/inner tape vanishes and the main lane solver often has
        only fragments; the dark rim between the right white stripe and the
        light floor is visible longer. Fit it with a bounded radius (0.90-1.70 m)
        and shift it 0.37 m inward to the lane-centre circle. Returns the
        12-field lane geometry (ok=1, okL=0, okR=1) or None.
        """
        if self.ipm is None:
            return None
        g = self.gp
        x0, hy, ppm = float(g('bev_x0')), float(g('bev_half_y')), float(g('bev_ppm'))
        xs = np.arange(.32, .7301, .01, dtype=np.float32)
        ys = np.arange(-.50, .5001, .005, dtype=np.float32)
        Y, X = np.meshgrid(ys, xs)
        map_x = ((hy - Y) * ppm).astype(np.float32)
        map_y = ((X - x0) * ppm).astype(np.float32)
        grid = cv2.remap(bev, map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)
        gray = cv2.cvtColor(grid, cv2.COLOR_BGR2GRAY).astype(np.int16)
        mid = gray[:, 6:-6]
        flank = np.minimum(gray[:, :-12], gray[:, 12:])
        hit = (flank > 94) & (mid < 145) & (flank - mid > 35)
        rows = np.flatnonzero(hit.any(axis=1))
        if len(rows) < 15:
            return None
        cols = hit[rows].argmax(axis=1)
        x, y = xs[rows].astype(float), ys[cols + 6].astype(float)
        breaks = np.flatnonzero((np.diff(x) > .035) | (np.abs(np.diff(y)) > .055)) + 1
        run = max(np.split(np.arange(len(x)), breaks), key=len)
        x, y = x[run], y[run]
        if len(x) < 15 or x[0] > .49 or x[-1] - x[0] < .16 or y[0] > .16 \
                or y[-1] - y[0] < .065:
            return None
        dx, dy = x[-1] - x[0], y[-1] - y[0]
        chord = math.hypot(dx, dy)
        radii = np.arange(.90, 1.7101, .025)
        along = np.sqrt(radii ** 2 - .25 * chord ** 2) / chord
        cx = .5 * (x[-1] + x[0]) - dy * along
        cy = .5 * (y[-1] + y[0]) + dx * along
        err = np.hypot(x[:, None] - cx, y[:, None] - cy) - radii
        rms = np.sqrt(np.mean(err ** 2, axis=0))
        i = int(np.argmin(rms))
        if rms[i] > .012 or cy[i] <= 0:
            return None
        radius = float(radii[i] - .37)
        e = math.hypot(cx[i], cy[i]) - radius
        psi = math.atan2(-cx[i], cy[i])
        if abs(e) > .30 or abs(psi) > .95:
            return None
        return [1., .48, e, psi, 1. / radius, .6, .74, 0., 1.,
                float(cx[i]), float(cy[i]), radius]

    def stripe_mask(self, white, valid, bev):
        """Find narrow white runs brighter than the ground on both sides.
        Require support ahead and behind in BEV. Keep transverse paint separate.
        """
        g = self.gp
        ppm = float(g('bev_ppm'))
        h, w = white.shape
        val = np.max(bev, axis=2).astype(np.int16)
        runs = np.diff(np.pad((white & valid).astype(np.int8), ((0, 0), (1, 1))), axis=1)
        rows, lo = np.where(runs == 1)
        _, hi = np.where(runs == -1)
        # hi is exclusive. Sample the floor just outside each stripe.
        margin = max(1, round(.01 * ppm))
        a, b = lo - margin, hi + margin - 1
        ok = ((hi - lo >= g('stripe_min_m') * ppm) & (hi - lo <= g('stripe_max_m') * ppm)
              & (a >= 0) & (b < w))
        rows, lo, hi, a, b = (v[ok] for v in (rows, lo, hi, a, b))
        mid = (lo + hi) // 2
        contrast = val[rows, mid] - np.maximum(val[rows, a], val[rows, b])
        keep = valid[rows, a] & valid[rows, b] & (contrast >= 255 * g('stripe_contrast'))
        rows, lo, hi, mid = (v[keep] for v in (rows, lo, hi, mid))
        centres = np.zeros((h, w), np.int16)
        centres[rows, mid] = 1
        counts = np.pad(np.cumsum(centres, axis=1, dtype=np.int16), ((0, 0), (1, 0)))
        step = max(1, round(ppm * g('stripe_support_m')))
        keep = (rows >= step) & (rows + step < h)
        for d in (-step, -max(1, step // 2), max(1, step // 2), step):
            r = np.clip(rows + d, 0, h - 1)
            span = abs(d) + 2
            keep &= counts[r, np.minimum(w, mid + span + 1)] > counts[r, np.maximum(0, mid - span)]
        fill = np.zeros((h, w + 1), np.int8)
        fill[rows[keep], lo[keep]] = 1
        fill[rows[keep], hi[keep]] = -1
        return np.cumsum(fill[:, :w], axis=1, dtype=np.int16) > 0
    def transverse_mask(self, white, valid):
        """White paint that runs across the road (stop bar, transverse floor
        stripe): laterally wide (>= transverse_min_w_m) and thin along the road
        (<= transverse_max_d_m). Such paint must not be taken for a lane boundary
        or for a bend; it is added back to the lane surface in analyze_bev."""
        g = self.gp
        ppm = float(g('bev_ppm'))
        w = (white & valid).astype(np.uint8)
        min_w = max(3, int(round(float(g('transverse_min_w_m')) * ppm)))
        max_d = max(2, int(round(float(g('transverse_max_d_m')) * ppm)))
        horiz = cv2.morphologyEx(w, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (min_w, 1)))
        thick = cv2.morphologyEx(horiz, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, (1, max_d + 1)))
        return (horiz > 0) & ~(thick > 0) & valid

    def solid_yellow_mask(self, yellow, valid):
        """Continuous longitudinal yellow lane tape (the trusted lane edge).
        Yellow stop-cell bars / hatched paint run across the lane (bbox wider
        than long, or just short across X), so they stay lane surface and are
        not used as lane edges."""
        g = self.gp
        if not bool(g('yellow_solid_on')):
            return np.zeros_like(yellow, dtype=bool)
        ppm = float(g('bev_ppm'))
        y = (yellow & valid).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(y, 8)
        out = np.zeros_like(y, dtype=bool)
        min_len = max(8, int(round(float(g('yellow_min_len_m')) * ppm)))
        max_thick = max(3.0, float(g('yellow_max_thick_m')) * ppm)
        for i in range(1, n):
            x, yy, w, h, area = [int(v) for v in stats[i]]
            if h < min_len or h < 1.15 * w:
                continue                       # transverse stop-cell bar / short mark
            if area <= 0 or area / max(1.0, float(h)) > max_thick:
                continue                       # too thick / a filled yellow patch
            out |= (lab == i)
        return out

    def walk(self, road, valid, tape, px, py, nx, ny, sign, max_m=0.60):
        """distance to the lane edge, or None when the "edge" lies in the corridor of a
        near box the lidar sees (a construction block): its face smears in the bird's-eye
        view and its light parts would pass for a lane edge that bends the lane."""
        d = self.walk_raw(road, valid, tape, px, py, nx, ny, sign, max_m)
        full = getattr(self, 'obs_corridor_full', None)
        if d is None or full is None:
            return d
        g = self.gp
        ppm = float(g('bev_ppm'))
        X = px + sign * d * nx
        Y = py + sign * d * ny
        r = int(round((X - float(g('bev_x0'))) * ppm))
        c = int(round((float(g('bev_half_y')) - Y) * ppm))
        if 0 <= r < full.shape[0] and 0 <= c < full.shape[1] and full[r, c]:
            return None                      # the box, not a lane edge (the tape behind it is hidden anyway)
        return d

    def walk_raw(self, road, valid, tape, px, py, nx, ny, sign, max_m=0.60):
        """distance (m) from station point (px, py) along +-normal where the lane
        surface ends; None if the surface continues to the bird's-eye edge.
        A non-surface patch right at the start (paint, glare under the predicted
        centre) is skipped (max 0.10 m)."""
        g = self.gp
        ppm = float(g('bev_ppm'))
        x0, hy = float(g('bev_x0')), float(g('bev_half_y'))
        stripes = getattr(self, 'stripes', None)
        ytape = getattr(self, 'yellow_solid', None)
        t = np.arange(2, int(max_m * ppm) + 1)
        X = px + sign * t * nx / ppm
        Y = py + sign * t * ny / ppm
        r = np.round((X - x0) * ppm).astype(int)
        c = np.round((hy - Y) * ppm).astype(int)
        ok = (r >= 0) & (r < road.shape[0]) & (c >= 0) & (c < road.shape[1])
        if not ok.all():
            n = int(np.argmin(ok))
            t, r, c = t[:n], r[:n], c[:n]
        if len(t) < 4:
            return None
        surf = road[r, c]
        seen = valid[r, c]
        inv = np.nonzero(~seen)[0]
        cut = bool(len(inv))
        if cut:                                    # outside the camera view: edge unknown there
            surf, t = surf[:inv[0]], t[:inv[0]]
        if len(t) < 4:
            return None
        start = 0
        while start < len(surf) and (not surf[start]) and t[start] <= 0.10 * ppm:
            start += 1
        if start >= len(surf) or not surf[start]:
            return None
        surf, t = surf[start:], t[start:]
        r, c = r[start:start + len(t)], c[start:start + len(t)]
        # An edge is where the lane surface ends for good. Runs of non-surface are
        # inspected from the station outwards:
        #  * paint right under the predicted centre is skipped;
        #  * a light run that ends in the yellow tape within a seam of a few px is the
        #    white line INSIDE the tape: that is the lane edge (both sides of the lane,
        #    "white line + tape" and "white line only", are then measured alike);
        #  * a light strip right after the tape is the thin white floor beyond it: the
        #    edge is the white line before that tape band, or the strip without one;
        #  * a closed light island no longer than `island_max_m` (the top of a
        #    construction block, a painted rectangle) is an obstacle, not an edge;
        #  * a long light run is the infield / the outer floor: the edge.
        need = int(float(g('edge_run_m')) * ppm)
        seam = int(float(g('tape_seam_m')) * ppm)
        band = int(float(g('tape_band_m')) * ppm)
        patch = int(0.10 * ppm)
        island = float(g('island_max_m')) * ppm
        d = np.diff(np.concatenate(([1], surf.astype(np.int8), [1])))
        beg, end = np.nonzero(d == -1)[0], np.nonzero(d == 1)[0]   # non-surface runs [beg, end)
        prev = None                                   # (b, e) of the last short closed light run
        for b, e in zip(beg, end):
            closed = e < len(surf)                  # a surface pixel follows the run
            # paint (chevrons) right under the predicted centre is skipped; a light run
            # that ends in the tape is the white line before the tape, however close
            if t[b] <= patch and e - b <= patch \
                    and not tape[r[e:e + seam + 1], c[e:e + seam + 1]].any():
                continue
            # A solid longitudinal yellow tape is the lane boundary itself;
            # trust it before white/light edge rules (the stop-cell bars are
            # excluded from yellow_solid, so they cannot become edges).
            if ytape is not None and (ytape[r[b], c[b]]
                                      or ytape[r[(b + e - 1) // 2], c[(b + e - 1) // 2]]):
                return float(t[b]) / ppm
            if not closed:
                if e - b >= need and not cut:
                    return float(t[b]) / ppm        # the outside runs on to the bird's-eye edge
                continue                             # ... or into the unseen area: edge unknown
            # Patch 27: a white lane boundary painted on the blue floor has
            # blue road on both sides, so walk_raw sees it as a short closed
            # stripe. Patch 16 ignored every non-tape stripe -> only one edge
            # (the yellow side) was detected on the whole blue track, lane fits
            # became one-sided and the robot drifted off in bends. Treat a
            # stripe as an edge unless it is right under the predicted centre
            # (internal bay line / arrow marking).
            if stripes is not None and stripes[r[(b + e - 1) // 2], c[(b + e - 1) // 2]]:
                if t[b] >= 0.12 * ppm:
                    return float(t[b]) / ppm
                continue
            k = slice(e, e + seam + 1)
            if tape[r[k], c[k]].any():
                return float(t[b]) / ppm            # white line | tape
            k = slice(max(0, b - seam), b + 1)
            if tape[r[k], c[k]].any():
                if prev is not None and b - prev[1] <= band:
                    return float(t[prev[0]]) / ppm  # white line | tape | thin white floor
                return float(t[b]) / ppm            # tape | thin white floor (no inner line)
            if e - b > max(need, island):
                return float(t[b]) / ppm            # the infield, the outer floor
            prev = (b, e)
        return None

    ARC_MAX = 1.31                                  # an arc is followed for at most 75 degrees

    def stations(self, centre, d_lo, d_hi, step=0.0125):
        """points along the predicted lane at growing distance from the robot:
        (px, py, tx, ty, nx, ny). `centre` is a circle (cx, cy, r) or a path
        (straight_len, kappa): straight for `straight_len` metres, then a bend."""
        out = []
        if len(centre) == 2:
            a, kappa = centre
            r = R_MAX if abs(kappa) < 1e-6 else 1.0 / abs(kappa)
            s = 1.0 if kappa >= 0.0 else -1.0         # bend to the left (+) or right (-)
            d_hi = min(d_hi, a + r * self.ARC_MAX)
            d = d_lo
            while d <= d_hi + 1e-9:
                if d <= a:
                    out.append((d, 0.0, 1.0, 0.0, 0.0, 1.0))
                else:
                    st_, ct = math.sin((d - a) / r), math.cos((d - a) / r)
                    tx, ty = ct, s * st_
                    out.append((a + r * st_, s * r * (1.0 - ct), tx, ty, -ty, tx))
                d += step
            return out
        d = d_lo
        while d <= d_hi + 1e-9:
            st = arc_at(centre, d)
            if st is None:
                break
            out.append(st)
            d += step
        return out

    @staticmethod
    def lane_y(centre, x):
        """lateral offset of the predicted lane at the forward distance `x`."""
        if len(centre) == 2:
            a, kappa = centre
            r = R_MAX if abs(kappa) < 1e-6 else 1.0 / abs(kappa)
            if x <= a or r >= R_MAX:
                return 0.0
            sn = (x - a) / r
            if abs(sn) >= 1.0:
                return None                         # the arc does not reach that far
            return (1.0 if kappa >= 0.0 else -1.0) * r * (1.0 - math.sqrt(1.0 - sn * sn))
        st = arc_at(centre, x)
        return st[1] if st is not None else None

    def ransac_circle(self, X, Y, prior=None):
        """robust circle through boundary points: (circle, n_inliers) or None.
        A prior circle gates the inliers (the lane cannot jump between frames)."""
        g = self.gp
        n = len(X)
        if n < 3:
            return None
        tol = float(g('ransac_tol'))
        rng = np.random.default_rng(0)
        best, best_n = None, -1
        for _ in range(int(g('ransac_iter'))):
            idx = rng.choice(n, 3, replace=False)
            c = fit_circle(X[idx], Y[idx])
            if c is None:
                continue
            inl = circle_resid(c, X, Y) < tol
            if prior is not None:
                inl &= circle_resid(prior, X, Y) < float(g('gate_m'))
            k = int(inl.sum())
            if k > best_n:
                best_n, best = k, inl
        if best is None or best_n < int(g('min_inliers')):
            return None
        c = fit_circle(X[best], Y[best])
        if c is None:
            return None
        inl = circle_resid(c, X, Y) < tol
        if prior is not None:
            inl &= circle_resid(prior, X, Y) < float(g('gate_m'))
        return c, int(inl.sum())

    # Lane paths probed every frame to find the one the lane is really seen along
    # (a bend ahead must be measured before the robot is inside it):
    # (straight_len, kappa): straight for `straight_len` metres, then a bend of
    # curvature kappa in 1/m (+ = left turn).
    SWEEP_STRAIGHT = (0.0,)                        # arcs start at the robot
    SWEEP_KAPPA = (-5.5, -3.5, -2.0, -1.0, 0.0, 1.0, 2.0, 3.5, 5.5)

    def select_edges(self, dl, dr, prev_l=None, prev_r=None):
        # Do not promote impossible pairs. A plausible single edge can survive.
        dl = dl if dl is not None and dl >= .08 else None
        dr = dr if dr is not None and dr >= .08 else None
        step = float(self.gp('edge_step_m'))
        if dl is not None and prev_l is not None and abs(dl - prev_l) > step:
            dl = None
        if dr is not None and prev_r is not None and abs(dr - prev_r) > step:
            dr = None
        if dl is None or dr is None or self.gp('lane_width_min') < dl + dr < self.gp('lane_width_max'):
            return dl, dr
        half = .5 * self.width_ema
        a = abs(dl - (prev_l if prev_l is not None else half))
        b = abs(dr - (prev_r if prev_r is not None else half))
        if min(a, b) > step or abs(a - b) < .015:
            return None, None
        return (dl, None) if a < b else (None, dr)

    def probe(self, centre, road, valid, tape):
        """how well the lane is seen along `centre`: every station with both
        boundaries and a sane width scores, far stations more; a station with a
        single boundary half (the outer edge of a tight bend is often the only
        one in view)."""
        total = 0.0
        pl = pr = None
        for (px, py, tx, ty, nx, ny) in self.stations(centre, self.gp('row_x_min'), self.gp('row_x_max'), 0.10):
            dl = self.walk(road, valid, tape, px, py, nx, ny, +1.0)
            dr = self.walk(road, valid, tape, px, py, nx, ny, -1.0)
            dl, dr = self.select_edges(dl, dr, pl, pr)
            has_l, has_r = dl is not None, dr is not None
            if has_l:
                pl = dl
            if has_r:
                pr = dr
            far = 0.5 * (px - 0.30) / 0.70
            if has_l and has_r:
                total += 1.5 + far
            elif has_l or has_r:
                total += 0.5 + 0.5 * far
        return total

    @staticmethod
    def path_circle(centre):
        """circle of a lane hypothesis: a grid path (straight_len, kappa) or already a circle."""
        if len(centre) != 2:
            return centre
        a, kappa = centre
        r = R_MAX if abs(kappa) < 1e-6 else 1.0 / abs(kappa)
        return (a, r if kappa >= 0.0 else -r, r)

    def sweep(self, road, valid, tape):
        """best lane path of the grid: ((straight_len, kappa), score)."""
        best, s_best = (0.0, 0.0), -1.0
        for a in self.SWEEP_STRAIGHT:
            for k in self.SWEEP_KAPPA:
                sc = self.probe((a, k), road, valid, tape)
                if sc > s_best:
                    best, s_best = (a, k), sc
        return best, s_best

    def sane(self, cC, XC, prior=False):
        """False for a lane that cannot be right: a straight line tilted more than
        34 degrees (only a bend is that steep), or a "both boundaries" lane that
        was only seen on a short stretch far ahead (a corner of the bird's-eye view).
        With a tracked lane the measurement is gated on it (track), so a shorter
        stretch near the robot is enough: the lane straightening after a corner."""
        _, psi, kappa = arc_state(cC)
        if abs(psi) > 0.6 and abs(kappa) < 0.8:
            return False
        if len(XC) == 0:
            return True
        n_min, span = (6, 0.15) if prior else (10, 0.30)
        return len(XC) >= n_min and (float(np.max(XC)) - float(np.min(XC))) >= span and float(np.min(XC)) <= 0.55

    def track(self, cC, priorC, jump_psi=None):
        """gate a measured circle on the tracked one: None if it is a wrong match
        (too far away), otherwise the tracked lane moved towards the measurement by
        at most `rate_*` per frame, so one odd frame (a bump, a glare patch, an
        S-shaped edge) cannot jerk the steering. jump_psi: a wider heading gate for
        a lane seen with both boundaries (the straight lane after a corner is
        tilted against the stale bend; the rate limit still moves it slowly)."""
        g = self.gp
        if priorC is None:
            return cC
        e0, psi0, k0 = arc_state(priorC)
        e1, psi1, k1 = arc_state(cC)
        if abs(e1 - e0) > float(g('jump_e')) \
                or abs(wrap(psi1 - psi0)) > (float(g('jump_psi')) if jump_psi is None else jump_psi) \
                or abs(k1 - k0) > float(g('jump_k')):
            return None
        e = e0 + max(-float(g('rate_e')), min(float(g('rate_e')), e1 - e0))
        psi = psi0 + max(-float(g('rate_psi')), min(float(g('rate_psi')), wrap(psi1 - psi0)))
        kappa = k0 + max(-float(g('rate_k')), min(float(g('rate_k')), k1 - k0))
        return circle_from(e, psi, kappa)

    def measure(self, centre, road, valid, tape):
        """boundaries and midpoints of the lane measured at stations along the
        path `centre` -> (points, widths, n_stations, n_left_missing, dl, dr)."""
        g = self.gp
        w_min, w_max = float(g('lane_width_min')), float(g('lane_width_max'))
        XL, YL, XR, YR, XC, YC, widths, dls, drs = [], [], [], [], [], [], [], [], []
        n_st, n_left_missing, n_obs = 0, 0, 0

        last_dl = last_dr = None               # boundary distance at the previous station
        for (px, py, tx, ty, nx, ny) in self.stations(centre, float(g('row_x_min')), float(g('row_x_max')), 0.02):
            n_st += 1
            dl = self.walk(road, valid, tape, px, py, nx, ny, +1.0)
            dr = self.walk(road, valid, tape, px, py, nx, ny, -1.0)
            dl, dr = self.select_edges(dl, dr, last_dl, last_dr)
            if dl is not None:
                last_dl = dl
            if dr is not None:
                last_dr = dr
            if dl is not None or dr is not None:
                n_obs += 1                      # stations where at least one edge was visible
            if dl is None:
                n_left_missing += 1
            else:
                XL.append(px + dl * nx); YL.append(py + dl * ny); dls.append(dl)
            if dr is not None:
                XR.append(px - dr * nx); YR.append(py - dr * ny); drs.append(dr)
            if dl is not None and dr is not None and w_min < dl + dr < w_max:
                XC.append(px + 0.5 * (dl - dr) * nx); YC.append(py + 0.5 * (dl - dr) * ny)
                widths.append(dl + dr)
        pts = [np.array(a, dtype=float) for a in (XL, YL, XR, YR, XC, YC)]
        return pts, np.array(widths, dtype=float), n_st, n_left_missing, dls, drs, n_obs

    def solve(self, centre, M, prev, cross, reacq, thr, ref=None, trust_prior=True):
        """lane geometry from the measurements M taken along the hypothesis path
        `centre`; ref = the circle of the grid's best path, the independent reference
        for the single-boundary agreement test. (lane, land, dbg) or None.
        reacq: a fresh search with no tracked lane to gate on, so only a lane
        seen along most of the path is accepted (lower quality)."""
        g = self.gp
        (XL, YL, XR, YR, XC, YC), widths, n_st, n_left_missing, dls, drs, n_obs = M
        need = int(g('min_inliers'))
        D = getattr(self, 'dbg', None)
        if D is not None:
            D.clear()
            D.update(n=(n_st, len(XL), len(XR), len(XC)), n_obs=n_obs, reacq=int(reacq))
        # the tracked lane gates every measurement, the one along the grid path
        # included: a lane may not jump between frames (rate limits of track()).
        # Only without a tracked lane (after a real loss) the search is free.
        gated = prev
        priorL = gated[0] if (gated is not None and gated[0] is not None) else None
        priorR = gated[1] if (gated is not None and gated[1] is not None) else None
        priorC = gated[3] if (gated is not None and gated[3] is not None) else None
        fL = self.ransac_circle(XL, YL, priorL) if len(XL) >= need else None
        fR = self.ransac_circle(XR, YR, priorR) if len(XR) >= need else None
        cL = fL[0] if fL else None
        cR = fR[0] if fR else None
        okL, okR = cL is not None, cR is not None
        # the left tape is missing for most stations while the right one is seen: parking gap
        gap_left = 1.0 if (n_st and n_left_missing > 0.5 * n_st and len(XR) > 0.6 * n_st) else 0.0
        # landmark order of lane_msg: stop bar, checkers, braking zone, parking gap, blue floor, beam
        land = (cross[0], cross[1], cross[2], gap_left, cross[3], cross[4])
        half_w = self.width_ema / 2.0

        # 1) both boundaries: the lane centre is the circle through the station midpoints.
        #    A centre seen on too short a stretch, or one that jumps away from the
        #    tracked lane, is not trusted on its own: the one-boundary solution
        #    below is tried instead (one boundary seen along the whole path is enough).
        both = False
        fC = self.ransac_circle(XC, YC, priorC) if len(XC) >= need else None
        if fC is not None:
            cC, n_in = fC
            both = (not reacq or (n_in >= 0.6 * len(XC) and len(XC) >= 0.5 * n_st)) \
                and self.sane(cC, XC, priorC is not None)
            if D is not None:
                D.update(both=int(both), n_in=n_in, sane=int(self.sane(cC, XC, priorC is not None)),
                         kC=round(arc_state(cC)[2], 2), eC=round(arc_state(cC)[0], 2), pC=round(arc_state(cC)[1], 2))
            if both:
                cC = self.track(cC, priorC, float(g('jump_psi_both')))
                both = cC is not None
            if both:
                # Lane width is a physical constant (~0.62-0.65 m). Update it only
                # when a real paired measurement exists on enough stations, and do it
                # slowly: under poor lighting or partial edges a single noisy width
                # used to shrink the EMA (down to 0.44 m in the bad-light run), which
                # then shifted the centre and the stop-bar window for all later frames.
                if okL and okR and n_in >= .7 * len(XC) and widths.size >= max(8, 0.25 * n_st):
                    self.width_ema = 0.8 * self.width_ema + 0.2 * float(np.median(widths))
                conf = min(1.0, 0.5 + 0.5 * n_in / max(1, len(XC)))
                self.last_lane = (cL, cR, self.width_ema, cC, okL, okR)
                self.hold_count = 0
                quality = 1.0
                if reacq:
                    conf, quality = 0.6 * conf, 0.6
                return self.lane_msg(cC, conf, quality, okL, okR, *land, XL, YL, XR, YR, XC, YC, cL, cR, thr)

        # 2) one boundary. Its own circle is followed only when it agrees with the
        #    hypothesis path: an S-shaped outer edge at a corner exit would bend the
        #    lane the wrong way. Otherwise the path shape is kept and only the
        #    lateral offset comes from the boundary (median over the stations).
        if okL or okR:
            # Prefer right on comparable support only. Count fitted inliers.
            left = okL and (not okR or fL[1] > 1.15 * fR[1])
            fit, side_x, side_y, ds = (fL, XL, YL, dls) if left else (fR, XR, YR, drs)
            inliers = circle_resid(fit[0], side_x, side_y) < float(g('ransac_tol'))
            n_one = fit[1]
            # Reacquisition must judge the support against the stations where a
            # boundary was actually visible (n_obs), not against all 36 stations:
            # at the brake zone the wooden bumps / people close to the lane mask
            # half the stations in the lidar obstacle corridor, leaving ~6-12
            # valid edge points. Requiring 18/36 stopped lane acquisition for 40 s
            # even though a boundary was clearly visible.
            if n_one < need or (reacq and n_one < 0.5 * max(need, n_obs)):
                return None
            d_med = float(np.median(np.asarray(ds)[inliers]))
            e_b = (d_med - half_w) if left else (half_w - d_med)
            cB = shift_circle(cL if left else cR, (1.0 if left else -1.0) * half_w)
            hyp = self.path_circle(centre) if ref is None else ref
            _, psi_h, k_h = arc_state(hyp)
            _, psi_b, k_b = arc_state(cB)
            # the boundary's own shape is trusted only along a long, near stretch
            side_X = side_x[inliers]
            # Fewer/lower stations are enough to trust the boundary's own curvature
            # (the near part is often hidden by the wooden bumps); the one-boundary
            # curvature ramp still limits frame-to-frame jumps.
            long_run = len(side_X) >= 8 and (float(np.max(side_X)) - float(np.min(side_X))) >= 0.30 \
                and float(np.min(side_X)) <= 0.55
            def agree(c):
                _, psi_c, k_c = arc_state(c)
                return abs(wrap(psi_b - psi_c)) <= float(g('agree_psi')) \
                    and abs(k_b - k_c) <= float(g('agree_k'))
            # The boundary's own shape is trusted when it agrees with the tracked lane or
            # with the grid path (the grid paths all start along the robot axis: a lane the
            # robot is yawed away from, as in a slalom, is only represented by the tracked one).
            # Otherwise the tracked shape is kept and only the lateral offset is corrected.
            # A boundary less curved than the tracked lane is the lane straightening after a
            # corner: always plausible (the tracked bend must not freeze at the corner exit).
            k_t = arc_state(priorC)[2] if priorC is not None else 0.0
            # (an S-shaped edge at a corner exit bends the OTHER way: that is not relaxing)
            relaxing = abs(k_b) <= abs(k_t) + 0.3 and (k_b * k_t >= 0.0 or abs(k_b) < 0.5)
            # The stretch of one boundary in view is short, and a bend looks almost
            # straight on it (the outer edge of a hairpin fits a tilted line). So the
            # boundary may not make the tracked lane straighter than the grid path sees
            # the bend - unless the grid is straight itself (a corner really ends).
            straightens = priorC is not None and abs(k_b) < abs(k_t) - 0.05
            grid_bends = abs(k_h) >= 0.5 and abs(k_b) < abs(k_h) - 0.3
            from_grid = False
            if long_run and self.sane(cB, []) \
                    and ((priorC is not None and agree(priorC)) or agree(hyp) or relaxing) \
                    and not (straightens and grid_bends):
                cC = cB
            else:
                # trust_prior: the tracked path was probed against the grid path; when the
                # grid path stays on the road clearly longer, the tracked shape is stale
                # (a bend that stayed after a corner) and the grid path gives the shape
                from_grid = not (priorC is not None and trust_prior)
                base = hyp if from_grid else priorC
                cC = (base[0], base[1] + e_b, base[2])
            if D is not None:
                D.update(side='L' if left else 'R', n_one=n_one, eb=round(e_b, 2), kb=round(k_b, 2), psb=round(psi_b, 2),
                         long=int(long_run), kt=round(k_t, 2), kg=round(k_h, 2), psg=round(psi_h, 2),
                         agrP=int(priorC is not None and agree(priorC)), agrH=int(agree(hyp)), relax=int(relaxing),
                         gb=int(straightens and grid_bends), trust=int(trust_prior), grid=int(from_grid),
                         ksel=round(arc_state(cC)[2], 2))

            if not self.sane(cC, []):
                if D is not None:
                    D['out'] = 'insane'
                return None
            cC = self.track(cC, priorC, float(g('jump_psi_both')) if from_grid else None)
            if D is not None:
                D['out'] = 'none' if cC is None else 'ok%.2f' % arc_state(cC)[2]
            if cC is None:
                return None
            conf = 0.55 * min(1.0, n_one / max(float(need), 0.5 * max(need, n_obs)))
            self.hold_count = 0
            result = self.lane_msg(cC, conf, 0.6, okL, okR, *land, XL, YL, XR, YR, XC, YC, cL, cR, thr,
                                   single_fit=True)
            self.last_lane = (cL, cR, self.width_ema, tuple(result[0][9:12]), okL, okR)
            return result
        return None                             # 3) both lost along this path

    def yellow_stop_cell_x(self, yellow, valid):
        """Distance to the yellow stop cell: at least `stopcell_min_parts`
        transverse yellow bars across the lane centre in the near range.
        Returns -1.0 when no cell is visible."""
        g = self.gp
        if not bool(g('stopcell_on')):
            return -1.0
        ppm = float(g('bev_ppm'))
        x0, hy = float(g('bev_x0')), float(g('bev_half_y'))
        m = (yellow & valid).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        bars = []
        for i in range(1, n):
            c, r, w, h, area = [int(v) for v in stats[i]]
            wm, hm = w / ppm, h / ppm
            if wm < float(g('stopcell_min_w_m')) or hm > float(g('stopcell_max_h_m')):
                continue
            if w < 1.6 * h or area < 0.25 * w * h:
                continue
            lat = hy - (c + 0.5 * w) / ppm
            xf = x0 + (r + 0.5 * h) / ppm
            if abs(lat) > float(g('stopcell_half_y_m')) or not (0.18 <= xf <= 1.10):
                continue
            bars.append(xf)
        if len(bars) < int(g('stopcell_min_parts')):
            return -1.0
        return float(min(bars))

    def line_fallback(self, road, yellow, valid):
        """patch63: the lane from the lines alone, used only when the normal solver found
        no edge (it would repeat its old lane). Right side: solid white edge, road on its
        left and light floor beyond it, at any angle up to 1 rad. Left side: dashed yellow
        line = 2 or more short yellow marks in a row. Two consecutive frames must agree.
        -> (centre circle, conf, okL, okR, (XL, YL), (XR, YR)) or None"""
        g = self.gp
        if not bool(g('line_fallback_on')):
            return None
        # Patch66: a confirmed finish checker band is not a solid white lane
        # edge, but it must NOT disable the dashed-yellow fallback (patch64
        # returned None for the whole fallback, which also blocked dashes).
        allow_white = getattr(self, 'finish_check', None) is None
        try:
            fb = self._line_fallback(road, yellow, valid, allow_white=allow_white)
        except Exception as e:                     # never worse than the old behaviour
            self.get_logger().error(f'line fallback failed: {e!r}', throttle_duration_sec=2.0)
            fb = None
        t, last = time.monotonic(), getattr(self, 'fb_last', None)
        self.fb_last = None if fb is None else (t, arc_state(fb[0]))
        if fb is None or last is None or t - last[0] > 0.5:
            return None
        (e0, p0, _), (e1, p1, _) = last[1], arc_state(fb[0])
        if abs(e1 - e0) > 0.08 or abs(wrap(p1 - p0)) > 0.25:
            return None
        self.get_logger().info(
            f'lane fallback: {"dashed yellow" if fb[2] else ""}{" + " if fb[2] and fb[3] else ""}'
            f'{"solid white" if fb[3] else ""} e={e1:+.2f} psi={p1:+.2f}', throttle_duration_sec=1.0)
        return fb

    def _line_fallback(self, road, yellow, valid, allow_white=True):
        g = self.gp
        ppm, x0, hy = float(g('bev_ppm')), float(g('bev_x0')), float(g('bev_half_y'))
        full = getattr(self, 'obs_corridor_full', None)
        ok = valid if full is None else (valid & ~full)
        half = 0.5 * self.width_ema
        light = self.pair_masks[1] & ~road           # white paint / floor, not the blue floor
        none = (np.zeros(0), np.zeros(0))
        h, w = road.shape
        a, b1, b2 = int(0.09 * ppm), int(0.09 * ppm), int(0.20 * ppm)

        def edge(R, V):
            """road -> light steps along axis 1, road before and light floor beyond"""
            n = R.shape[1]
            cr = np.pad(np.cumsum(R & V, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
            cl = np.pad(np.cumsum(~R & V, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
            out = np.zeros(R.shape, bool)
            c = np.arange(a, n - b2)
            out[:, c] = (R[:, c - 1] & ~R[:, c] & V[:, c - 1] & V[:, c]
                         & (cr[:, c] - cr[:, c - a] >= 0.85 * a)
                         & (cl[:, c + b2] - cl[:, c + b1] >= 0.75 * (b2 - b1)))
            return out
        white = None
        r, c = np.nonzero(edge(road, ok) | edge(road.T, ok.T).T)
        if len(r) >= 40:
            pick = np.linspace(0, len(r) - 1, min(240, len(r))).astype(int)
            X, Y = x0 + r[pick] / ppm, hy - c[pick] / ppm
            f = self.ransac_circle(X, Y)
            if f is not None and f[1] >= 0.45 * len(X):
                m = circle_resid(f[0], X, Y) < float(g('ransac_tol'))
                X, Y = X[m], Y[m]
                cc = shift_circle(f[0], -half)
                e, psi, k = arc_state(cc)
                if math.hypot(np.ptp(X), np.ptp(Y)) >= 0.35 and float(X.min()) <= 0.60 \
                        and abs(psi) <= 1.0 and abs(e) <= 0.45 and abs(k) <= 1.5:
                    white = (circle_from(e, psi, 0.0 if abs(k) < 0.15 else k), X, Y)
        if white is not None and not allow_white:
            white = None
        dash = None
        n, lab, st, cen = cv2.connectedComponentsWithStats((yellow & ok).astype(np.uint8), 8)
        P = []
        for i in range(1, n):
            bw, bh, area = int(st[i][2]), int(st[i][3]), int(st[i][4])
            size = math.hypot(bw, bh) / ppm
            if area < 40 or not 0.03 <= size <= 0.17 or not 0.004 <= area / ppm / ppm / size <= 0.06:
                continue
            if float(self.bev_v[lab == i].mean()) < 0.62:      # wood (bump, block) is darker than tape
                continue
            P.append((x0 + cen[i][1] / ppm, hy - cen[i][0] / ppm))
        P = np.array(P).reshape(-1, 2)
        best = None
        for i in range(len(P)):
            for j in range(len(P)):
                d = P[j] - P[i]
                if d[0] <= 0.05:
                    continue
                L = float(np.hypot(*d))
                u = d / L
                q = np.sort((P - P[i])[np.abs((P - P[i]) @ np.array([-u[1], u[0]])) < 0.025] @ u)
                gaps = np.diff(q)
                if len(gaps) == 0 or gaps.min() < 0.09 or gaps.max() > 0.33:
                    continue
                psi = math.atan2(u[1], u[0])
                e = float(P[i] @ np.array([-u[1], u[0]])) - half
                if abs(psi) > 1.0 or abs(e) > 0.45 or float(P[:, 0].min()) > 0.80:
                    continue
                # real dashes have dark / blue floor on BOTH sides; pieces of a solid yellow
                # tape have the white floor on their outer side
                T, O = np.meshgrid(np.linspace(q[0], q[-1], 24), np.linspace(0.05, 0.11, 7))
                side = []
                for sg in (1.0, -1.0):
                    rr = np.rint((P[i][0] + T * u[0] - sg * O * u[1] - x0) * ppm).astype(int)
                    cc_ = np.rint((hy - (P[i][1] + T * u[1] + sg * O * u[0])) * ppm).astype(int)
                    ins = (rr >= 0) & (rr < h) & (cc_ >= 0) & (cc_ < w)
                    ins[ins] = valid[rr[ins], cc_[ins]]
                    side.append(float(light[rr[ins], cc_[ins]].mean()) if ins.sum() >= 30 else 1.0)
                if max(side) > 0.45:
                    continue
                if best is None or len(q) > best[0]:
                    m = np.abs((P - P[i]) @ np.array([-u[1], u[0]])) < 0.025
                    best = (len(q), e, psi, P[m, 0], P[m, 1])
        if best is not None and (best[0] >= 3 or white is not None or self.last_lane is not None):
            dash = best
        if white is not None:
            e, psi, k = arc_state(white[0])
            if dash is not None and abs(wrap(dash[2] - psi)) <= 0.25 and abs(dash[1] - e) <= 0.12:
                c = circle_from(0.5 * (e + dash[1]), 0.5 * (psi + dash[2]), 0.0 if abs(k) < 0.3 else k)
                return c, 0.6, True, True, dash[3:5], white[1:3]
            return white[0], 0.45, False, True, none, white[1:3]
        if dash is not None:
            return circle_from(dash[1], dash[2], 0.0), 0.40, True, False, dash[3:5], none
        return None

    def analyze_bev(self, bev, bw, bh, xs, ys):
        g = self.gp
        if not hasattr(self, 'dbg_on'):
            import os
            self.dbg_on = bool(os.environ.get('ARC_DEBUG'))
            self.dbg = {}
            self.dbg_n = 0
        road, yellow, white, tan, blue, red, thr, valid = self.masks(bev)
        self.pair_masks = (yellow, white, valid)
        self._pair_x0, self._pair_half_y = float(xs[0]), float(ys[0])
        # Checker cells are neutral black/white. A brown wooden bump or a white
        # curved boundary has no neutral dark cells across both halves of the band.
        hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
        chk_sat = hsv[:, :, 1].astype(np.float32) / 255.0
        chk_val = hsv[:, :, 2].astype(np.float32) / 255.0
        checker_dark = ((chk_sat <= float(g('checker_dark_s')))
                        & (chk_val <= float(g('checker_dark_v'))))
        # the yellow tape dilated by 2 px: an edge is accepted on a thin white
        # line when the tape starts within this window right behind it
        tape = cv2.dilate(yellow.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        rows = [i for i in range(bh) if float(g('land_x_min')) <= xs[i] <= float(g('bev_x1'))]  # landmarks: far range too
        brake_x, blue_x = -1.0, -1.0
        c_blue = int((ys[0] - 0.35) * float(g('bev_ppm')))
        for i in rows:
            if blue_x < 0 and blue[i, :c_blue].mean() > 0.30:
                blue_x = float(xs[i])
            if brake_x < 0 and tan[i, int(bw * 0.25):int(bw * 0.75)].mean() > 0.45:
                brake_x = float(xs[i])
        if brake_x < 0:
            brake_x = self.yellow_stop_cell_x(yellow, valid)

        self.finish_check = self.finish_checker_bev(bev, xs, ys, valid)
        finish_cx = self.finish_check[0] if self.finish_check is not None else -1.0
        # Patch64: the white checker cells are paint on the road surface, not a
        # lane edge or a bend. Mask the confirmed band as surface so the lane
        # solver walks straight across it (run 100636: k=-0.8 on one edge turned
        # the robot off the lane at the finish).
        self.finish_surface = self.finish_surface_mask(xs, ys)

        def cross(centre):
            """cross-line landmarks, searched under the lane predicted by `centre`."""
            y_pred = {}
            for i in rows:
                y = self.lane_y(centre, float(xs[i]))
                if y is not None:
                    y_pred[i] = y
            sx, cx_, bx = self.find_cross_lines(road, white, red, rows, xs, ys, y_pred,
                                                checker_dark)
            # The old row checker missed the real finish band on a bend and fired
            # on blocks; use the calibrated two-row finish detector only.
            cx_ = finish_cx
            return (sx, cx_, brake_x, blue_x, bx)       # lane_msg order: stop, checkers, brake, blue, beam

        self.stripes = self.stripe_mask(white, valid, bev)
        if self.finish_surface is not None:
            self.stripes &= ~self.finish_surface
        self.transverse = (self.transverse_mask(white, valid)
                           if bool(g('transverse_markings_on'))
                           else np.zeros_like(white, dtype=bool))
        # Keep the original road mask for cross-line landmarks. For the lane
        # walk, transverse white paint and the confirmed finish checker band are
        # surface (not an edge/bend); solid longitudinal yellow tape is removed
        # from the surface so walk_raw hits it as the boundary.
        self.yellow_solid = self.solid_yellow_mask(yellow, valid)
        fsurf = self.finish_surface if self.finish_surface is not None else np.zeros_like(road)
        lane_road = (road | self.transverse | fsurf) & ~self.stripes & ~self.yellow_solid
        prev = self.last_lane
        tracked = prev[3] if (prev is not None and prev[3] is not None) else None
        best_path, s_best = self.sweep(lane_road, valid, tape)
        gridC = self.path_circle(best_path)            # independent of the tracked lane
        # the tracked lane is tried first unless the grid clearly sees the lane better;
        # if the tracked one is not confirmed, the best grid path is measured afresh
        tries = []
        p_tr = self.probe(tracked, lane_road, valid, tape) if tracked is not None else -1.0
        if tracked is not None and 1.05 * p_tr >= s_best:
            tries.append(tracked)
        tries.append(best_path)
        strict = tracked is None       # a fresh search (no lane to gate on) must see the lane along most of the path
        # The lane is solved along the path where it was seen best. A tracked bend
        # that stayed after a corner runs off the road: along it only a short
        # stretch of one boundary is found (and it reports the robot far off the
        # centre), while the grid path sees both boundaries of the straight lane.
        cands = []
        for cand in tries:
            M_c = self.measure(cand, lane_road, valid, tape)
            cands.append(((len(M_c[0][4]), max(len(M_c[4]), len(M_c[5]))), cand, M_c))
        if len(cands) == 2 and (cands[1][0][0] > cands[0][0][0] + 2
                                or (cands[1][0][0] >= cands[0][0][0] and cands[1][0][1] > cands[0][0][1] + 4)):
            cands.reverse()
        res, M, centre = None, None, best_path
        trust = tracked is None or 1.05 * p_tr >= s_best       # is the tracked path still the better-probed one
        for sup, cand, M_c in cands:
            centre, M = cand, M_c
            w0 = self.width_ema
            res = self.solve(cand, M, prev, cross(cand), strict, thr, gridC, trust)
            if res is None:
                self.width_ema = w0
            if self.dbg_on:
                self.dbg_n += 1
                print('SOLVE n=%d %s sup=%s reacq=%d grid=%s %.2f tr=%.2f %s' % (
                    self.dbg_n, 'T' if cand is not best_path else 'G', sup, strict,
                    tuple(round(v, 1) for v in best_path), s_best, p_tr, dict(self.dbg)), flush=True)
            if res is not None:
                break
        if res is not None:
            return self._paired_adjust(res)
        (XL, YL, XR, YR, XC, YC) = M[0]
        centre = prev[3] if (prev is not None and prev[3] is not None) else centre
        c5 = cross(centre)
        land = (c5[0], c5[1], c5[2], 0.0, c5[3], c5[4])
        # patch63: before repeating the old lane, look for the lines themselves:
        # the solid white edge at any angle, then the dashed yellow line
        fb = self.line_fallback(road, yellow, valid)
        if fb is not None:
            cF, conf, okL, okR, PL, PR = fb
            self.last_lane = (None, None, self.width_ema, cF, okL, okR)
            self.hold_count = 0
            none = np.zeros(0)
            return self._paired_adjust(self.lane_msg(
                cF, conf, 0.6, okL, okR, *land, *PL, *PR, none, none, None, None, thr))
        # both lost: hold the last geometry for a few frames, then start afresh
        if prev is not None and prev[3] is not None and self.hold_count < int(g('hold_frames')):
            self.hold_count += 1
            conf = max(0.0, 0.5 - 0.06 * self.hold_count)
            # quality 0.5: brief glare / bump occlusion holds the last geometry
            # instead of counting as lane absent; conf still drops and slows the robot
            return self._paired_adjust(self.lane_msg(
                prev[3], conf, 0.5, False, False, *land, XL, YL, XR, YR, XC, YC,
                None, None, thr))
        self.last_lane = None                      # lost for good: no stale prior next frame
        self.hold_count = int(g('hold_frames'))
        return self._paired_adjust(self.lane_msg(
            None, 0.0, 0.0, False, False, *land, XL, YL, XR, YR, XC, YC,
            None, None, thr))

    def finish_checker_grid_ok(self, grid, base, slope, idx, gy, th):
        """Patch75: classify the candidate stripe as a two-row checker grid.
        Across the band the near/far rows must alternate bright/dark in runs of
        compact square width (a staggered grid of white squares), with dark
        road just outside each bright cell. Solid/diagonal white lines and
        floor glare fail the alternation or continue outside the band."""
        g = self.gp
        nr, nc = grid.shape
        c0 = nc // 2
        D = 2
        cols = np.arange(nc)
        off = slope * (cols - c0)
        rt = np.clip(np.rint(base + off - D).astype(int), 0, nr - 1)
        rb = np.clip(np.rint(base + off + D).astype(int), 0, nr - 1)
        C = grid[rt, cols] - grid[rb, cols]
        sgn = np.where(C > th, 1, np.where(C < -th, -1, 0))
        dy = abs(float(gy[1] - gy[0])) if len(gy) > 1 else 0.005
        pad = max(1, int(round(0.08 / max(1e-6, dy))))
        a = max(0, int(idx.min()) - pad)
        b = min(nc - 1, int(idx.max()) + pad)
        gap_max = int(g('finish_grid_gap_cols'))
        segs = []
        i = a
        while i <= b:
            if sgn[i] == 0:
                i += 1
                continue
            s = int(sgn[i])
            j = i
            last = i
            while j <= b:
                if sgn[j] == s:
                    last = j
                    j += 1
                elif sgn[j] == 0:
                    k = j
                    while k <= b and sgn[k] == 0:
                        k += 1
                    if k <= b and sgn[k] == s and (k - j) <= gap_max:
                        last = k
                        j = k + 1
                    else:
                        break
                else:
                    break
            segs.append((i, last, s))
            i = last + 1
        cmin = max(1, int(round(float(g('finish_grid_cell_min_m')) / dy)))
        cmax = max(cmin, int(round(float(g('finish_grid_cell_max_m')) / dy)))
        runs = [r for r in segs if cmin <= (r[1] - r[0] + 1) <= cmax]
        if len(runs) < int(g('finish_grid_min_cells')):
            return None
        if any(runs[k][2] == runs[k + 1][2] for k in range(len(runs) - 1)):
            return None
        npos = sum(1 for r in runs if r[2] > 0)
        nneg = len(runs) - npos
        if npos < 2 or nneg < 2:
            return None
        lo = float(gy[runs[0][0]])
        hi = float(gy[runs[-1][1]])
        span = abs(hi - lo) + dy
        if span < float(g('finish_grid_min_span_m')):
            return None
        out_off = int(g('finish_grid_out_rows'))
        contrasts = []
        for a0, b0, sg in runs:
            for col in range(a0, b0 + 1):
                if sg > 0:
                    br = float(grid[rt[col], col])
                    out = float(grid[max(0, int(rt[col]) - out_off), col])
                else:
                    br = float(grid[rb[col], col])
                    out = float(grid[min(nr - 1, int(rb[col]) + out_off), col])
                contrasts.append(br - out)
        if not contrasts:
            return None
        arr = np.asarray(contrasts, dtype=np.float32)
        cmed = float(np.median(arr))
        cfrac = float(np.mean(arr > float(g('finish_grid_out_contrast'))))
        if cmed < float(g('finish_grid_out_contrast')) \
                or cfrac < float(g('finish_grid_out_frac')):
            return None
        return {'lo': lo, 'hi': hi, 'span': span, 'cells': len(runs),
                'contrast': cmed, 'frac': cfrac}

    def finish_checker_bev(self, bev, xs, ys, valid):
        """Two-row white checker band of the finish line (calibrated 28.12.2026).
        In BEV the band can be diagonal (robot not parallel to the lane after the
        sharp turn before the finish), so we scan lines across the near field at
        several slopes and require alternating row contrast along the band.
        Patch75: the best contrast candidate is only accepted after the grid
        classifier confirms a staggered two-row checker pattern with dark road
        outside the band; other candidates are tried if the first fails.
        Returns (x_m, count, span_m, slope) or None."""
        g = self.gp
        self.finish_geom = None
        if not bool(g('finish_checker_on')):
            return None
        x0, hy = float(xs[0]), float(ys[0])
        ppm = float(g('bev_ppm'))
        gx = np.arange(float(g('finish_checker_x0')),
                       float(g('finish_checker_x1')) + 1e-6, 0.015, dtype=np.float32)
        gy = np.arange(-float(g('finish_checker_y')),
                       float(g('finish_checker_y')) + 1e-6, 0.005, dtype=np.float32)
        mapx = ((hy - gy) * ppm)[None, :] * np.ones((len(gx), 1), dtype=np.float32)
        mapy = ((gx - x0) * ppm)[:, None] * np.ones((1, len(gy)), dtype=np.float32)
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        grid = cv2.remap(gray, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        nr, nc = grid.shape
        c0 = nc // 2
        cols = np.arange(nc)[None, :]
        cc = np.arange(nc, dtype=np.float32)
        slopes = np.arange(-0.50, 0.501, 0.05, dtype=np.float32)
        off = slopes[:, None] * (cc[None, :] - c0)
        th = float(g('finish_checker_contrast'))
        prod = float(g('finish_checker_prod'))
        steps = (8, 10, 12, 14)
        D = 2                                   # +-2 rows * 0.015 m = 6 cm band depth
        min_count = int(g('finish_checker_min_count'))
        min_span = float(g('finish_checker_min_span_m'))
        cands = []
        for base in range(D + 1, nr - D - 1):
            rt = np.clip(np.rint(base + off - D).astype(int), 0, nr - 1)
            rb = np.clip(np.rint(base + off + D).astype(int), 0, nr - 1)
            C = grid[rt, cols] - grid[rb, cols]
            sc = np.zeros((len(slopes), nc), dtype=bool)
            for st in steps:
                m = ((np.abs(C[:, st:nc - st]) > th)
                     & (C[:, st:nc - st] * C[:, :nc - 2 * st] < -prod)
                     & (C[:, st:nc - st] * C[:, 2 * st:] < -prod))
                sc[:, st:nc - st] |= m
            cnt = sc.sum(axis=1)
            si = int(cnt.argmax())
            c = int(cnt[si])
            if c < min_count:
                continue
            idx = np.flatnonzero(sc[si])
            if idx.size == 0:
                continue
            span = (int(idx.max() - idx.min()) + 1) * 0.005
            if span < min_span:
                continue
            cands.append((c, span, base, si, idx))
        if not cands:
            return None
        cands.sort(key=lambda q: -q[0])
        accepted = None
        tried = set()
        for c, span, base, si, idx in cands:
            key = (base // 2, si)
            if key in tried:
                continue
            tried.add(key)
            if len(tried) > 60:
                break
            ok = self.finish_checker_grid_ok(grid, base, float(slopes[si]), idx, gy, th)
            if ok is not None:
                accepted = (c, span, base, si, ok)
                break
        if accepted is None:
            return None
        c, span, base, si, ok = accepted
        x = float(gx[base])
        slope = float(slopes[si])
        # Patch64 metadata: lateral centre/limits and slope for masking the band
        # as road surface and steering across it in the FINISH state.
        self.finish_geom = {'x': x, 'slope': slope, 'yc': float(gy[c0]),
                            'y': 0.5 * (ok['lo'] + ok['hi']),
                            'lo': ok['lo'], 'hi': ok['hi'], 'span': ok['span'],
                            'cells': ok['cells'], 'grid_contrast': ok['contrast']}
        return x, float(c), ok['span'], slope

    def finish_surface_mask(self, xs, ys):
        """Patch64: BEV mask of the confirmed finish checker band (forward x from
        the detector's base row + slope across the band, lateral extent from the
        matched columns). None when no checker band is accepted this frame."""
        geom = getattr(self, 'finish_geom', None)
        if not geom:
            return None
        g = self.gp
        X = xs[:, None]
        Y = ys[None, :]
        # off = slope * (col - c0) rows; 1 row = 0.015 m, 1 col = 0.005 m
        x_line = geom['x'] + geom['slope'] * 0.015 * ((Y - geom['yc']) / 0.005)
        margin = float(g('finish_mask_margin_m'))
        depth = float(g('finish_mask_depth_m'))
        return ((Y >= geom['lo'] - margin) & (Y <= geom['hi'] + margin)
                & (np.abs(X - x_line) <= depth))

    def find_cross_lines(self, road, white, red, rows, xs, ys, y_pred,
                         checker_dark=None):
        """white bar across the lane (stop bar), black/white checker band and
        the red barrier beam (a raised object smears towards the far rows in
        the bird's-eye view, so it is looked for over the whole range)."""
        g = self.gp
        ppm = float(g('bev_ppm'))
        stop_x, check_x, beam_x = -1.0, -1.0, -1.0
        # window stays inside the tapes even in the narrow lanes (0.40 / 0.50 m)
        half = int(max(0.08, min(0.30, 0.5 * self.width_ema - 0.06)) * ppm)
        half_b = int(0.12 * ppm)
        check_run = 0
        check_start = None
        check_start_row = None
        check_lo = check_hi = None
        self.check_box = None
        self.check_cand_box = None
        chk_stats = {'n': 0, 'dark': 0.0, 'left': 0.0, 'right': 0.0}
        check_min_rows = max(
            1, int(g('checker_min_rows')),
            int(round(float(g('checker_min_depth_m')) * ppm)))
        for i in rows:
            if i not in y_pred:
                continue
            c = int((ys[0] - y_pred[i]) * ppm)
            lo, hi = max(0, c - half), min(road.shape[1] - 1, c + half)
            wr = white[i, lo:hi]
            if wr.size < 12:
                continue
            cov = float(wr.mean())
            # the stop bar spans the whole lane, so it reaches both ends of the window
            # (the window stays 6 cm inside the lane edges). A light plate lying on the
            # road is wide too, but it ends before the lane edges.
            across = bool(wr[:3].all()) and bool(wr[-3:].all())
            if across and cov > float(g('stop_line_frac')) and stop_x < 0:
                stop_x = float(xs[i])
            hit_check = False
            if 0.30 < cov < 0.70:
                # the checkered band: cells of ~5 cm across the whole lane, so many
                # alternations; a plate or an arrow on the road gives few
                trans = int(np.abs(np.diff(wr.astype(np.int8))).sum())
                hit_check = trans >= 8
            if hit_check:
                if check_run == 0:
                    check_start = float(xs[i])
                    check_start_row = i
                    check_lo, check_hi = lo, hi
                    chk_stats = {'n': 0, 'dark': 0.0, 'left': 0.0, 'right': 0.0}
                check_run += 1
                check_lo = min(check_lo, lo)
                check_hi = max(check_hi, hi)
                chk_stats['n'] += 1
                third = max(1, wr.size // 3)
                chk_stats['left'] += float(wr[:third].mean())
                chk_stats['right'] += float(wr[-third:].mean())
                if checker_dark is not None:
                    chk_stats['dark'] += float(checker_dark[i, lo:hi].mean())
                # a real band is several cm deep along the lane: require consecutive
                # rows and neutral dark cells across both halves of the band
                if check_run >= check_min_rows and check_x < 0:
                    n = max(1, chk_stats['n'])
                    dark_ok = (checker_dark is None
                               or chk_stats['dark'] / n >= float(g('checker_dark_frac')))
                    sides_ok = (chk_stats['left'] / n >= float(g('checker_side_frac'))
                                and chk_stats['right'] / n >= float(g('checker_side_frac')))
                    box = (int(check_start_row), int(i),
                           int(check_lo), int(check_hi))
                    if dark_ok and sides_ok:
                        check_x = check_start
                        self.check_box = box
                    else:
                        self.check_cand_box = box
            else:
                check_run = 0
                check_start = None
                check_start_row = None
                check_lo = check_hi = None
                self.check_cand_box = None
            if beam_x < 0:
                lo, hi = max(0, c - half_b), min(road.shape[1] - 1, c + half_b)
                if hi - lo >= 10:
                    band = red[i, lo:hi] if g('beam_mode') == 'red' else (~road[i, lo:hi] & ~white[i, lo:hi])
                    if float(band.mean()) > float(g('beam_frac')):
                        beam_x = float(xs[i])
        return stop_x, check_x, beam_x

    def detect_barrier_shield(self, small, lane=None):
        """Recognised barrier state in the BEAM_X slot (>0 = confirmed striped
        shield IN the lane with an estimated distance; -1 = no stop reason).
        The raw per-frame detection must be seen in `barrier_shield_frames`
        consecutive frames to confirm a closed shield. Once confirmed, the state is
        HELD for `barrier_shield_hold_s` seconds after the last raw detection, so a
        few missed frames (motion blur, a shadow) do not open the barrier or make
        the mission leave its hold; only a sustained disappearance does.
        Lane gating: a panel beside the lane is still reported for the live view
        (shield_seen_d + pixel, red square) but does not enter the stop slot."""
        g = self.gp
        if not bool(g('barrier_shield_on')) or self.K is None:
            self.shield_hist = []
            self.shield_state = -1.0
            self.shield_hit_n = 0
            self.shield_last_t = None
            self.shield_seen_d = -1.0
            self.shield_in_lane = False
            self.shield_px = (-1.0, -1.0)
            return -1.0
        raw = self.detect_barrier_shield_raw(small)
        now = time.monotonic()
        need = max(1, int(g('barrier_shield_frames')))
        hold_s = float(g('barrier_shield_hold_s'))
        if raw > 0.0:
            self.shield_hit_n = getattr(self, 'shield_hit_n', 0) + 1
            self.shield_last_t = now
            self.shield_last_d = float(raw)
            if self.shield_hit_n >= need:
                self.shield_state = self.shield_last_d
            if self.shield_box is not None:
                self.shield_seen_t = now
                self.shield_raw_d = float(raw)
                self.shield_geom = self._shield_lane_geometry(self.shield_box, float(raw), lane)
        else:
            self.shield_hit_n = 0
            if self.shield_state > 0.0:
                if self.shield_last_t is None:
                    self.shield_last_t = now
                if now - self.shield_last_t >= hold_s:
                    self.shield_state = -1.0
        if self.shield_state > 0.0:
            seen_d = self.shield_state
        elif raw > 0.0:
            seen_d = float(raw)
        elif now - self.shield_seen_t <= 0.25 and self.shield_raw_d > 0.0:
            seen_d = self.shield_raw_d
        else:
            seen_d = -1.0
        self.shield_seen_d = seen_d
        geom = self.shield_geom
        self.shield_in_lane = bool(seen_d > 0.0 and geom is not None and geom.get('in_lane'))
        if seen_d > 0.0 and geom is not None:
            self.shield_px = (geom['u'], geom['v'])
        else:
            self.shield_px = (-1.0, -1.0)
            if seen_d < 0.0:
                self.shield_geom = None
        self.shield_hist.append(raw)
        self.shield_hist = self.shield_hist[-8:]
        if self.shield_state > 0.0 and self.shield_in_lane:
            return self.shield_state
        return -1.0

    def _shield_lane_geometry(self, box, d, lane=None):
        """Estimate the barrier panel's ground position and whether it is in the
        lane corridor: returns pixel (full-res), x/y in robot frame and in_lane."""
        g = self.gp
        x0, y0, x1, y1 = box
        u_s = 0.5 * (x0 + x1)
        v_s = 0.5 * (y0 + y1)
        uf, vf = u_s / self.ds, v_s / self.ds
        try:
            K = self.K
            xn = (uf - K[0, 2]) / K[0, 0]
            yn = (vf - K[1, 2]) / K[1, 1]
            R = getattr(self, 'cam_R', None)
            if R is not None:
                dir_b = R @ np.array([xn, yn, 1.0])
            else:
                dir_b = np.array([1.0, -xn, yn])
            ang = math.atan2(float(dir_b[1]), float(dir_b[0]))
        except Exception:
            ang = 0.0
        x = float(d) * math.cos(ang)
        y = float(d) * math.sin(ang)
        lane_ok = (lane is not None and len(lane) >= 7 and lane[0] >= 0.5
                   and lane[5] >= 0.5 and 0.40 <= float(lane[6]) <= 1.10)
        if lane_ok:
            e_lane, psi = float(lane[2]), float(lane[3])
            half = 0.5 * float(lane[6])
            yl = y - (e_lane + psi * x)
            in_lane = abs(yl) <= half + float(g('barrier_lane_margin'))
        else:
            yl = y
            in_lane = abs(y) <= float(g('barrier_lane_fallback_half'))
        return {'u': uf, 'v': vf, 'x': x, 'y': y, 'yl': yl,
                'in_lane': bool(in_lane), 'lane_ok': bool(lane_ok)}

    def detect_barrier_shield_raw(self, small):
        """Real barrier shield: a red-white striped panel on a lever, lowered across
        the lane in the closed state. Returns an estimated distance (> 0) while the
        shield is clearly visible/closed, otherwise -1.0. The panel consists of
        several red stripes separated by white ones, so red pieces close to each
        other are grouped into one candidate box; the box must hold both red and
        bright unsaturated white parts and alternating stripes. This rejects the
        orange base, plain red clothing (a red sweater) and red objects with a
        small white logo; the mask works on a full-resolution 640x480 frame."""
        g = self.gp
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        rh = float(g('barrier_shield_red_h'))
        # Thresholds in the 8-bit HSV of OpenCV are equivalent to the float
        # conditions H<rh or H>180-rh, S>red_s, V>red_v (red wraps at 180).
        s_lo = int(math.floor(float(g('barrier_shield_red_s')) * 255.0)) + 1
        v_lo = int(math.floor(float(g('barrier_shield_red_v')) * 255.0)) + 1
        h_hi = max(0, int(math.ceil(rh)) - 1)
        h_lo = min(180, int(math.floor(180.0 - rh)) + 1)
        red = cv2.inRange(hsv, (0, s_lo, v_lo), (h_hi, 255, 255)) \
            | cv2.inRange(hsv, (h_lo, s_lo, v_lo), (180, 255, 255))
        # White stripes: bright and unsaturated, not merely any bright background.
        ws_hi = max(0, int(math.ceil(float(g('barrier_shield_white_s')) * 255.0)) - 1)
        wv_lo = min(255, int(math.floor(float(g('barrier_shield_white_v')) * 255.0)) + 1)
        white = cv2.bitwise_and(cv2.inRange(hsv, (0, 0, wv_lo), (180, ws_hi, 255)),
                                cv2.bitwise_not(red))
        n, lab, st, cen = cv2.connectedComponentsWithStats(red)
        sc = self.ds
        ymin = float(g('barrier_shield_y_min')) * sc
        ymax = float(g('barrier_shield_y_max')) * sc
        part_min_a = 6.0 * sc * sc          # one red stripe piece
        reds = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < part_min_a or w < 3.0 * sc or h < 2.0 * sc:
                continue
            if y < ymin or y > ymax:
                continue
            reds.append((int(x), int(y), int(w), int(h), int(a)))
        if not reds:
            self.shield_d = -1.0
            self.shield_box = None
            return -1.0
        # Nearby red pieces (separated by a white stripe or the lever) -> one panel.
        m = len(reds)
        par = list(range(m))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a

        pad = max(1.0, 2.0 * sc)
        for i in range(m):
            x, y, w, h, a = reds[i]
            for j in range(i + 1, m):
                x2, y2, w2, h2, a2 = reds[j]
                if x > x2 + w2 + pad or x2 > x + w + pad \
                        or y > y2 + h2 + pad or y2 > y + h + pad:
                    continue
                ri, rj = find(i), find(j)
                if ri != rj:
                    par[rj] = ri
        groups = {}
        for i in range(m):
            groups.setdefault(find(i), []).append(reds[i])

        amin = float(g('barrier_shield_area_min'))
        amax = float(g('barrier_shield_area_max'))
        wmin = float(g('barrier_shield_wh_min')) * sc
        wmax = float(g('barrier_shield_wh_max')) * sc
        asp0, asp1 = [float(v) for v in g('barrier_shield_aspect')]
        fill0, fill1 = [float(v) for v in g('barrier_shield_fill')]
        cx0, cx1 = [float(v) for v in g('barrier_shield_x_frac')]
        wfrac0 = float(g('barrier_shield_bright_frac'))
        wfrac1 = float(g('barrier_shield_bright_frac_max'))
        stripes_min = int(g('barrier_shield_stripes_min'))
        parts_min = int(g('barrier_shield_min_parts'))
        W = small.shape[1]

        def red_runs(v):
            v = v.astype(np.int8)
            d = np.diff(np.concatenate(([0], v, [0])))
            return int((d == 1).sum())

        best = None
        for grp in groups.values():
            if len(grp) < parts_min:
                continue
            x0 = min(c[0] for c in grp)
            y0 = min(c[1] for c in grp)
            x1 = max(c[0] + c[2] for c in grp)
            y1 = max(c[1] + c[3] for c in grp)
            bw, bh = x1 - x0, y1 - y0
            if bw < wmin or bh < wmin or bw > wmax or bh > wmax:
                continue
            if y0 < ymin or y1 > ymax:
                continue
            asp = bw / float(max(1, bh))
            if not (asp0 <= asp <= asp1):
                continue
            cxf = (x0 + 0.5 * bw) / float(W)
            if not (cx0 <= cxf <= cx1):
                continue
            sub = red[y0:y1, x0:x1] > 0
            red_px = int(sub.sum())
            if red_px < amin or red_px > amax:
                continue
            fill = red_px / float(max(1, bw * bh))
            if not (fill0 <= fill <= fill1):
                continue
            wfrac = float(white[y0:y1, x0:x1].mean()) / 255.0
            if wfrac < wfrac0 or wfrac > wfrac1:
                continue
            maxa = max(c[4] for c in grp)
            n_sig = sum(1 for c in grp if c[4] >= max(part_min_a, 0.15 * maxa))
            if n_sig < parts_min:
                continue
            # Alternating red/white stripes: a vertical/horizontal line crosses the
            # red mask many times in one direction and much less in the other.
            tcs = [red_runs(sub[:, min(bw - 1, c)])
                   for c in range(bw // 5, bw - bw // 5 + 1, max(1, bw // 10))]
            trs = [red_runs(sub[min(bh - 1, r), :])
                   for r in range(bh // 5, bh - bh // 5 + 1, max(1, bh // 10))]
            tc = int(np.median(tcs)) if tcs else 0
            tr = int(np.median(trs)) if trs else 0
            hi, lo = max(tc, tr), min(tc, tr)
            if hi < stripes_min or hi < 2.0 * lo:
                continue
            if best is None or red_px > best[0]:
                best = (red_px, float(bh), x0, y0, x1, y1)
        if best is None:
            self.shield_d = -1.0
            self.shield_box = None
            return -1.0
        self.shield_box = best[2:6]
        fy = float(self.K[1, 1]) * self.ds       # focal length in the (possibly downscaled) image
        d = fy * float(g('barrier_shield_height_m')) / max(1.0, best[1])
        self.shield_d = max(0.10, min(3.5, d))
        return self.shield_d

    def lane_msg(self, cC, conf, quality, okL, okR, stop_x, check_x, brake_x, gap_left, blue_x, beam_x,
                 XL, YL, XR, YR, XC, YC, cL, cR, thr, single_fit=False):
        g = self.gp
        if cC is None:
            self.last_kappa = None
            lane = [0.0, 0.0, 0.0, 0.0, 0.0, quality, self.width_ema, 0.0, 0.0, 0.0, 0.0, 0.0]
        else:
            e, psi, kappa = arc_state(cC)
            # A lane fitted from only one boundary can jump to a false tight curve
            # (shadows/glare on the start mat) or miss a real hairpin if clamped too
            # hard. Rate-limit the curvature when only one boundary is seen: a real
            # bend is accepted within a few frames, while a one-frame spike is not.
            if single_fit:
                base = getattr(self, 'last_kappa', None)
                base = 0.0 if base is None else float(base)
                step = float(g('one_edge_k_step'))
                kmax = float(g('one_edge_k_max'))
                kappa = base + max(-step, min(step, kappa - base))
                kappa = max(-kmax, min(kmax, kappa))
                cC = circle_from(e, psi, kappa)
                e, psi, kappa = arc_state(cC)
            self.last_kappa = kappa
            # layout: ok, conf, e, heading, curvature, quality, width, okL, okR, cx, cy, r
            #   e      = lateral offset of the lane at its closest point (+ = lane to the left), m
            #   heading= lane direction there, rad (+ = lane heads to the left)
            #   kappa  = lane curvature, 1/m (+ = left turn)
            #   (cx, cy, r) = the lane centre circle in the robot frame at capture time
            lane = [1.0, conf, e, psi, kappa, quality, self.width_ema,
                    1.0 if okL else 0.0, 1.0 if okR else 0.0, cC[0], cC[1], cC[2]]
        land = [stop_x, check_x, brake_x, gap_left, blue_x, beam_x]
        dbg = (XL, YL, XR, YR, XC, YC, cL, cR, cC, thr)
        return lane, land, dbg

    def pack(self, values):
        m = Float64MultiArray()
        m.data = [float(v) for v in values]
        return m

    # ---------------------------------------------------------------- traffic light
    def detect_light(self, small):
        """bright lamp blobs above the horizon only."""
        g = self.gp
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        H = hsv[:, :, 0]
        S = hsv[:, :, 1].astype(np.float32) / 255.0
        V = hsv[:, :, 2].astype(np.float32) / 255.0
        h, w = H.shape
        vh = int(getattr(self, 'v_horizon', h * 0.45))
        roi_rows = slice(0, max(10, min(h, vh + int(float(g('light_below_frac')) * h))))
        gate = {
            1: ((H < 7) | (H > 168)) & (S > 0.55) & (V > 0.55),          # red
            2: (H >= 17) & (H <= 34) & (S > 0.60) & (V > 0.65),           # yellow lamp
            3: (H >= 40) & (H <= 90) & (S > 0.45) & (V > 0.45),           # green
        }
        small_led = g('small_led_mode')
        if small_led:
            # At the start the lit core can be just 3 x 2 pixels.
            # The bright centre is less saturated than the edge of the LED.
            gate[1] = ((H < 8) | (H > 168)) & (S > 0.25) & (V > 0.57)
            left, top, right, bottom = g('led_roi')
            roi_rows = slice(int(top * h), int(bottom * h))
            roi_cols = slice(int(left * w), int(right * w))
        else:
            roi_cols = slice(int(0.05 * w), int(0.95 * w))
        best = (0, 0.0, 0.0, 0.0)
        dark = cv2.dilate((V < 0.30).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        for state, m in gate.items():
            mm = np.zeros_like(m, dtype=np.uint8)
            mm[roi_rows, roi_cols] = m[roi_rows, roi_cols]
            if not small_led:
                mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            n, lab, st, cen = cv2.connectedComponentsWithStats(mm)
            for i in range(1, n):
                a = st[i][4]
                if a < int(g('light_min_area')) or a > 0.02 * w * h:
                    continue
                cu, cv_ = cen[i]
                wr, hr = st[i][2], st[i][3]
                min_side = 2 if small_led else 3
                if min(wr, hr) < min_side or max(wr, hr) > 3.5 * min(wr, hr):
                    continue
                if small_led:
                    x, y = st[i][:2]
                    box = np.s_[y:y + hr, x:x + wr]
                    if V[box][lab[box] == i].max() < g('led_min_peak'):
                        continue
                    # Require the dark housing around the lit pixels.
                    radius = max(6, max(wr, hr))
                    patch = V[max(0, y-radius):y+hr+radius, max(0, x-radius):x+wr+radius]
                    if (patch < 0.42).mean() < g('led_min_dark'):
                        continue
                surround = dark[max(0, int(cv_ - hr)):int(cv_ + 2 * hr), max(0, int(cu - wr)):int(cu + 2 * wr)]
                ring = float(surround.mean()) if surround.size else 0.0
                # prefer blobs seen at the same place as before (tracking)
                if self.light_pos is None:
                    track = 1.0
                else:
                    du = math.hypot(cu - self.light_pos[0], cv_ - self.light_pos[1]) / w
                    track = 1.0 if du < 0.08 else (0.7 if du < 0.2 else 0.4)
                score = min(1.0, a / float(g('light_area_ref'))) * (0.5 + 0.8 * ring) * track
                if small_led and best[0] in (1, 2) and state == 3:
                    continue
                if score > best[1]:
                    best = (state, score, cu, cv_)
        self.light_hist.append(best[0])
        self.light_hist = self.light_hist[-8:]
        need = int(g('light_frames'))
        hist = self.light_hist[-need:]
        if len(hist) == need and all(v == hist[0] for v in hist):
            state = hist[0]                  # confirmed new state (0 = nothing seen)
        else:
            state = self.light_state[0]      # not stable yet: keep the last confirmed state
        if best[0] == state and state != 0:
            self.light_pos = (best[2], best[3])
        conf = best[1] if best[0] == state else 0.0
        self.light_state = (state, conf)
        return [float(state), float(conf), float(best[0]), float(best[1])]

    # ---------------------------------------------------------------- lidar
    def get_scan_mount(self, frame_id):
        """(yaw, x, y) of the scan frame in the base frame (static, looked up once)."""
        if self.scan_mount is not None:
            return self.scan_mount
        try:
            tr = self.tf_buffer.lookup_transform(self.gp('base_frame'), frame_id or 'laser_frame',
                                                 rclpy.time.Time())
            self.scan_mount = (quat_yaw(tr.transform.rotation),
                               tr.transform.translation.x, tr.transform.translation.y)
            self.get_logger().info(f'perception: scan frame {frame_id} from TF '
                                   f'(yaw {self.scan_mount[0]:.2f}, x {self.scan_mount[1]:.3f}, y {self.scan_mount[2]:.3f})')
        except Exception:
            self.scan_mount = None
        return self.scan_mount

    def publish_obstacles(self):
        msg = self.scan
        if msg is None or len(msg.ranges) == 0:
            return
        mount = self.get_scan_mount(msg.header.frame_id)
        if mount is None:
            fx, fy, fz = [float(v) for v in self.gp('fallback_scan_xyz')]
            mount = (float(self.gp('fallback_scan_yaw')), fx, fy)
        force = float(self.gp('scan_yaw_force'))
        if force > -9.0:
            mount = (force, mount[1], mount[2])
        n = len(msg.ranges)
        ang = msg.angle_min + np.arange(n) * msg.angle_increment
        r = np.array(msg.ranges, dtype=float)
        ok = np.isfinite(r) & (r > 0.06) & (r < 3.5)
        ang, r = ang[ok], r[ok]
        out = []
        if len(r) >= 3:
            yaw, ox, oy = mount
            c, s = math.cos(yaw), math.sin(yaw)
            x = r * np.cos(ang)
            y = r * np.sin(ang)
            xb, yb = c * x - s * y + ox, s * x + c * y + oy
            b = np.arctan2(yb, xb)
            rb = np.hypot(xb, yb)
            order = np.argsort(b)
            b, rb = b[order], rb[order]
            # new cluster at an angular gap OR an absolute range jump (0.10 m). The old
            # relative jump (15 % of range) merged blocks 1.4 m away into the wall behind.
            jump = np.abs(np.diff(rb)) > 0.10
            gaps = np.where((np.diff(b) > 0.09) | jump)[0]
            for seg in np.split(np.arange(len(b)), gaps + 1):
                if len(seg) < 3:
                    continue
                k = int(np.argmin(rb[seg]))
                # chord between the cluster ends (arc length over-estimates a partly
                # seen face and under-counts a broken one); clusters wider than a box
                # are wall/background and are not published as obstacles
                p0 = (rb[seg[0]] * math.cos(b[seg[0]]), rb[seg[0]] * math.sin(b[seg[0]]))
                p1 = (rb[seg[-1]] * math.cos(b[seg[-1]]), rb[seg[-1]] * math.sin(b[seg[-1]]))
                width = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                if width > 1.0:
                    continue
                # ends of the cluster = the corners of a box face: their mid-point is the box
                out += [float(b[seg][k]), float(rb[seg][k]), width, float(len(seg)),
                        float(b[seg[0]]), float(rb[seg[0]]), float(b[seg[-1]]), float(rb[seg[-1]])]
        self.obs_vis = out
        self.update_corridor(out)
        self.pub_obs.publish(self.pack(out))

    def publish_block_sides(self, bev, stamp):
        """Where is the road beside each lidar block? From every box-sized cluster walk
        along its face to the left and to the right over the floor just IN FRONT of it
        (behind the face the box is smeared) until a painted line / light floor. Measured
        directly in this frame: no lane model, no extrapolated lane centre.
        Message: [stamp, then per block x, y, width, dL, dR, aL, aR]; d = shortest distance
        block centre -> line (-1: no line seen), a = direction of that line, rad."""
        out = [float(stamp)]
        obs = getattr(self, 'obs_vis', None) or []
        cand = []
        for i in range(0, len(obs) - 7, 8):
            _, _, w, n, b1, r1, b2, r2 = obs[i:i + 8]
            x1, y1, x2, y2 = r1 * math.cos(b1), r1 * math.sin(b1), r2 * math.cos(b2), r2 * math.sin(b2)
            x, y = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if n >= 4 and 0.05 <= w <= 0.32 and 0.30 <= x <= 1.10 and abs(y) < 0.50:
                # unit vector along the face, pointing left as seen from the robot
                fx, fy = (x1 - x2) / w, (y1 - y2) / w
                if x * fy - y * fx < 0:
                    fx, fy = -fx, -fy
                cand.append((x, y, w, fx, fy))
        if cand and self.ipm is not None:
            g = self.gp
            _, _, bw, bh, _, _ = self.ipm
            ppm, x0, hy = float(g('bev_ppm')), float(g('bev_x0')), float(g('bev_half_y'))
            hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
            H, S, V = hsv[:, :, 0], hsv[:, :, 1] / 255.0, hsv[:, :, 2] / 255.0
            line = ((S < float(g('light_s'))) & (V > float(g('light_v')))) \
                | ((H >= g('y_h0')) & (H <= g('y_h1')) & (S > max(0.40, float(g('y_s')))) & (V > 0.45))
            valid = (bev != 0).any(axis=2)
            need = max(3, int(round(0.012 * ppm)))
            u = np.arange(0.0, 0.70, 1.0 / ppm)
            q = np.arange(0.035, 0.22, 0.01)            # distance in front of the face
            for x, y, w, fx, fy in cand:
                mx_, my_ = -fy, fx                      # face normal towards the robot
                res = []
                for sign in (1.0, -1.0):                # left, right
                    PX = x + mx_ * q[:, None] + sign * fx * u[None, :]
                    PY = y + my_ * q[:, None] + sign * fy * u[None, :]
                    R = np.rint((PX - x0) * ppm).astype(int)
                    C = np.rint((hy - PY) * ppm).astype(int)
                    ins = (R >= 0) & (R < bh) & (C >= 0) & (C < bw)
                    R, C = np.clip(R, 0, bh - 1), np.clip(C, 0, bw - 1)
                    ok, seg = ins & valid[R, C], line[R, C]
                    pts = []
                    for k in range(len(q)):
                        if not ok[k, 0] or seg[k, :need].any():
                            continue
                        end = len(u) if ok[k].all() else int(np.argmin(ok[k]))
                        if end <= need:
                            continue
                        run = np.convolve(seg[k, :end].astype(np.int8), np.ones(need, np.int8), 'valid') == need
                        if run.any():
                            pts.append((q[k], u[int(np.argmax(run))]))
                    d, a = -1.0, 0.0
                    if len(pts) >= 5:
                        p = np.array(pts)
                        c = np.polyfit(p[:, 0], p[:, 1], 1)
                        keep = np.abs(np.polyval(c, p[:, 0]) - p[:, 1]) < 0.03
                        if keep.sum() >= 5:
                            c = np.polyfit(p[keep, 0], p[keep, 1], 1)
                            d = float(max(0.0, c[1]) * math.cos(math.atan(c[0])))
                            a = math.atan2(-(my_ + sign * fy * c[0]), -(mx_ + sign * fx * c[0]))
                    res.append((d, a))
                out += [x, y, w, res[0][0], res[1][0], res[0][1], res[1][1]]
        self.pub_sides.publish(self.pack(out))

    def update_corridor(self, out):
        """bird's-eye mask of the camera ray band towards every lidar cluster: from 28 %
        (where the top of a 0.2 m box at 0.10 m camera height is projected) to 106 % of
        the way to the cluster, half-width = cluster half-width + margin."""
        cor = getattr(self, 'obs_corridor', None)
        if cor is None or self.ipm is None:
            return
        cor[:] = False
        full = getattr(self, 'obs_corridor_full', None)
        if full is not None:
            full[:] = False
        mx, my, bw, bh, xs, ys = self.ipm
        X, Y = xs[:, None], ys[None, :]
        cx, cy = self.cam_xy
        for i in range(0, len(out) - 3, 4):
            b, r, w, n = out[i:i + 4]
            if n < 3:
                continue
            vx, vy = r * math.cos(b) - cx, r * math.sin(b) - cy
            L2 = vx * vx + vy * vy
            if L2 < 0.01:
                continue
            u = ((X - cx) * vx + (Y - cy) * vy) / L2
            dist = np.abs((X - cx) * vy - (Y - cy) * vx) / math.sqrt(L2)
            band = (u >= 0.28) & (u <= 1.06) & (dist <= 0.5 * w + 0.035)
            cor |= band
            if full is not None and r < 1.4 and w < 0.35:      # a near, narrow box
                # (the 0.43 m wide wooden speed bumps are low lane furniture, not
                #  construction boxes: masking their wedge hid the lane edges at
                #  the brake zone)
                # its smear is a wedge from the camera (the face seen under an angle), not
                # a band: near the robot it is only a few pixels wide
                full |= (u >= 0.28) & (u <= 1.06) & (dist <= u * (0.5 * w + 0.035) + 0.015)

    def _paired_adjust(self, result):
        """Opt-in paired yellow/white centering correction on the BEV lane."""
        if not bool(self.gp('paired_edges')):
            return result
        lane, land, dbg = result
        if not lane or not lane[0] or lane[5] < 0.5 or abs(lane[4]) > 1.2:
            return result
        if not hasattr(self, 'pair_masks'):
            return result
        pair = paired_midpoint(lane[9:12], *self.pair_masks,
                               getattr(self, 'obs_corridor_full', None),
                               self._pair_x0, self._pair_half_y,
                               float(self.gp('bev_ppm')), lane[6])
        if pair is None:
            return result
        count, delta, width, order = pair
        adjust = 0.70 * delta
        error = lane[2] + delta
        if (count >= 9 and abs(lane[4]) < 0.30 and abs(lane[3]) < 0.18
                and 0.035 < abs(error) < 0.15 and abs(delta) < 0.04):
            ahead = error + 0.45 * np.sin(lane[3])
            if ahead * error > 0:
                adjust += 0.28 * np.sign(error) * min(abs(error), abs(ahead))
        limit = float(self.gp('paired_correction_limit'))
        adjust = float(np.clip(adjust, -limit, limit))
        circle = shift_circle(lane[9:12], -adjust)
        lane[2], lane[3], lane[4] = arc_state(circle)
        lane[9:12] = circle
        dbg = (*dbg[:8], circle, dbg[9])
        self.get_logger().debug(
            f'pair {order} n={count} width={width:.3f} correction={adjust:+.3f}')
        return lane, land, dbg

    # ---------------------------------------------------------------- debug
    def make_debug(self, small, bev, dbg, light, stamp, land=None):
        XL, YL, XR, YR, XC, YC, cL, cR, cC, thr = dbg
        g = self.gp
        ppm, hy, x0 = float(g('bev_ppm')), float(g('bev_half_y')), float(g('bev_x0'))

        def to_px(x, y):
            return (int((hy - y) * ppm), int((x - x0) * ppm))
        vis = bev.copy()
        vis[self.stripes] = (60, 210, 100)

        # Pink outline: detected finish checker band and rejected checker
        # candidates (decision-relevant only; all white pixels are not drawn).
        def draw_fin_box(box, accepted):
            if box is None:
                return
            r0, r1, c0, c1 = box
            pink = (180, 105, 255)
            thick = 3 if accepted else 2
            label = 'FINISH' if accepted else 'FIN CAND'
            cv2.rectangle(vis, (int(c0), int(r0)), (int(c1), int(r1)), pink,
                          thick, cv2.LINE_AA)
            cv2.putText(vis, label, (int(c0), max(12, int(r0) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, pink, 1, cv2.LINE_AA)
            if self.ipm is not None:
                mx, my = self.ipm[0], self.ipm[1]
                poly = []
                for cc, rr in ((c0, r0), (c1, r0), (c1, r1), (c0, r1)):
                    cc = int(np.clip(cc, 0, mx.shape[1] - 1))
                    rr = int(np.clip(rr, 0, mx.shape[0] - 1))
                    u, v = float(mx[rr, cc]), float(my[rr, cc])
                    if np.isfinite(u) and np.isfinite(v) \
                            and 0 <= u < small.shape[1] and 0 <= v < small.shape[0]:
                        poly.append((int(u), int(v)))
                if len(poly) >= 3:
                    cv2.polylines(small, [np.array(poly, np.int32)], True,
                                  pink, thick, cv2.LINE_AA)
                cv2.putText(small, label, (int(poly[0][0]), max(14, int(poly[0][1]) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, pink, 1, cv2.LINE_AA)

        accepted_box = None
        if land is not None and len(land) >= 2 and land[1] > 0.0:
            accepted_box = getattr(self, 'check_box', None)
        if accepted_box is not None:
            draw_fin_box(accepted_box, True)
        else:
            draw_fin_box(getattr(self, 'check_cand_box', None), False)
        # Lidar clusters: draw the same obstacle classes as the web panel on the
        # debug camera + BEV (orange BLOCK, red NEAR/STOP, grey WIDE).
        def bev_to_small(x, y):
            if self.ipm is None:
                return None
            mx, my = self.ipm[0], self.ipm[1]
            rr = int(round((x - x0) * ppm))
            cc = int(round((hy - y) * ppm))
            if not (0 <= rr < mx.shape[0] and 0 <= cc < mx.shape[1]):
                return None
            u, v = float(mx[rr, cc]), float(my[rr, cc])
            if not (np.isfinite(u) and np.isfinite(v)):
                return None
            if not (0 <= u < small.shape[1] and 0 <= v < small.shape[0]):
                return None
            return (int(u), int(v))
        obs_vis = getattr(self, 'obs_vis', []) or []
        for i in range(0, len(obs_vis) - 7, 8):
            b, r, w, n, b1, r1, b2, r2 = [float(v) for v in obs_vis[i:i + 8]]
            if n < 3 or r > 2.5:
                continue
            x1, y1 = r1 * math.cos(b1), r1 * math.sin(b1)
            x2, y2 = r2 * math.cos(b2), r2 * math.sin(b2)
            xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            kind = 'BLOCK' if w < 0.45 else 'WIDE'
            if r < 0.35 and abs(b) < 0.45:
                kind = 'NEAR'
            col = (0, 0, 255) if kind == 'NEAR' else ((0, 165, 255) if kind == 'BLOCK' else (150, 150, 150))
            pc = to_px(xc, yc)
            p1, p2 = to_px(x1, y1), to_px(x2, y2)
            cv2.line(vis, p1, p2, col, 2, cv2.LINE_AA)
            cv2.circle(vis, pc, 4, col, 2, cv2.LINE_AA)
            cv2.putText(vis, f'{kind} {r:.2f}m w={w:.2f}', (pc[0] + 5, pc[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
            q1 = bev_to_small(x1, y1)
            q2 = bev_to_small(x2, y2)
            qc = bev_to_small(xc, yc)
            if q1 is not None and q2 is not None:
                cv2.line(small, q1, q2, col, 2, cv2.LINE_AA)
            if qc is not None:
                cv2.circle(small, qc, 5, col, 2, cv2.LINE_AA)
                cv2.putText(small, f'{kind} {r:.2f}m', (qc[0] + 6, qc[1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        for P, Q, col in ((XL, YL, (255, 220, 0)), (XR, YR, (0, 220, 255)), (XC, YC, (255, 255, 255))):
            for x, v in zip(P[::2], Q[::2]):
                cv2.circle(vis, to_px(x, v), 1, col, -1)
        for c, col, wd in ((cL, (255, 160, 0), 1), (cR, (0, 160, 255), 1), (cC, (0, 0, 255), 2)):
            if c is None:
                continue
            pts = [to_px(st[0], st[1]) for st in
                   self.stations(c, float(g('row_x_min')) - 0.08, float(g('row_x_max')) + 0.30, 0.02)]
            if len(pts) > 1:
                cv2.polylines(vis, [np.array(pts, np.int32)], False, col, wd)
        cv2.circle(vis, (int(hy * ppm), 0), 5, (0, 255, 0), -1)
        cv2.putText(vis, f'road thr {thr:.2f}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        st, conf, best, bconf = light
        txt = {0: 'none', 1: 'RED', 2: 'YELLOW', 3: 'GREEN'}.get(int(best), '?')
        col = {0: (200, 200, 200), 1: (0, 0, 255), 2: (0, 220, 255), 3: (0, 220, 0)}[int(best)]
        cv2.putText(small, f'light {txt} {bconf:.2f} -> state {int(st)} {conf:.2f}', (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        vh = int(getattr(self, 'v_horizon', 0))
        cv2.line(small, (0, vh), (small.shape[1], vh), (0, 140, 255), 1)
        if self.light_pos is not None:
            cv2.circle(small, (int(self.light_pos[0]), int(self.light_pos[1])), 8, col, 1)
        h = max(vis.shape[0], small.shape[0])

        def pad(im):
            return cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        canvas = np.hstack([pad(small), pad(vis)])
        out = self.bridge.cv2_to_imgmsg(canvas, 'bgr8')
        out.header.stamp = stamp
        return out

    # ---------------------------------------------------------------- timer
    def on_timer(self):
        # late TF arrival: rebuild the IPM once TF becomes available
        if self.K is not None and not self.have_tf and self.gp('camera_model') != 'fallback':
            try:
                tr = self.tf_buffer.lookup_transform(self.gp('base_frame'), self.gp('camera_frame'),
                                                     rclpy.time.Time())
                if tr is not None:
                    self.setup_ipm(self.K, self.width, self.height)
            except Exception:
                pass


def stopped(e):
    """Ctrl-C / shutdown as seen inside spin(): KeyboardInterrupt, SystemExit, ExternalShutdownException,
    or an rcl error because the context is already down."""
    return isinstance(e, (KeyboardInterrupt, SystemExit, ExternalShutdownException)) or not rclpy.ok()


def main():
    rclpy.init()
    node = Perception()
    try:
        rclpy.spin(node)
    except BaseException as e:                 # Ctrl-C and the shutdown by ros2 launch show up as
        if not stopped(e):                     # different exceptions - all of them end the node here
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)      # a second Ctrl-C must not cut the exit
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
