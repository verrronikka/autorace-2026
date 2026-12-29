#!/usr/bin/env python3
"""Mission: AutoRace 2026 state machine + lane controller.

Input : /perception/* (lane, landmarks, light, obstacles), /odom
Output: /cmd_vel (geometry_msgs/TwistStamped, frame base_link, ROS clock stamp),
        /mission/state, /mission/event (std_msgs/String), /mission/odom_origin

Stations, in regulation order:
  WAIT_GREEN -> ACCEL (stop in the braking zone by odometry, centred on the
  orange zone) -> LANE (yellow on the left / white on the right; construction
  blocks are avoided by lidar) -> PARKING (free cell from the lidar marker,
  spin, drive in, wait 2 s, reverse out, spin back) -> BARRIER (stop at the
  white bar, wait until the red beam leaves the floor, pass) -> FINISH
  (checker band) -> DONE.

Lap progress `s` (odometry path length since the start) only gates WHERE a
detector may fire; the precise moments come from perception, so odometry
drift alone can never trigger a station.
"""
import math
import signal

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

BEST = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=5)
LATCH = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=1,
                   durability=DurabilityPolicy.TRANSIENT_LOCAL)

# landmark vector layout
STOP_X, CHECK_X, BRAKE_X, GAP_LEFT, BLUE_X, BEAM_X = range(6)
# Patch64: extra finish checker metadata appended after the shield fields
FIN_Y, FIN_SLOPE, FIN_SPAN = 10, 11, 12


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class BlockPass:
    """Pass construction blocks through the gap measured beside them.

    Input: /perception/block_sides (distance from a lidar box to the painted lines, read
    directly from the frame) and lidar clusters. The camera lane model is not used: near a
    box it jumped by 0.3 m between frames and sent the robot to the closed side (runs
    164951, 172245). Odometry only carries a box between sightings (a few seconds)."""
    ROAD_W = 0.62          # line to line; used when only one line is seen
    HALF_BODY, HALF_LEN = 0.118, 0.158
    HW = 0.10              # half width of a box
    LOOK = 0.34
    V_REAL = 0.11          # patch60: slowest real speed (run 174425: v=0.06 asked, 0.11 driven)

    def __init__(self):
        self.tr = []
        self.ref = None    # the last measured box: road direction and line position

    @staticmethod
    def to_world(p, x, y):
        c, s = math.cos(p[2]), math.sin(p[2])
        return p[0] + c * x - s * y, p[1] + s * x + c * y

    @staticmethod
    def to_robot(p, x, y):
        c, s = math.cos(p[2]), math.sin(p[2])
        return c * (x - p[0]) + s * (y - p[1]), -s * (x - p[0]) + c * (y - p[1])

    @staticmethod
    def med(a):
        a = sorted(a[-15:])
        return a[len(a) // 2]

    def track(self, x, y, reach):
        k = min(self.tr, key=lambda q: math.hypot(q['x'] - x, q['y'] - y), default=None)
        return k if k is not None and math.hypot(k['x'] - x, k['y'] - y) < reach else None

    def new(self, x, y, t):
        k = {'x': x, 'y': y, 't': t, 'dL': [], 'dR': [], 'th': [], 'side': 0.0, 'logged': None}
        self.tr.append(k)
        return k

    def on_sides(self, t, pose, d):
        """pose: robot pose when the frame was taken."""
        for i in range(1, len(d) - 6, 7):
            x, y, w, dl, dr, al, ar = d[i:i + 7]
            okl = 0.05 <= dl <= 0.60 and abs(al) < 1.1
            okr = 0.05 <= dr <= 0.60 and abs(ar) < 1.1
            if not 0.12 <= w <= 0.32 or not (okl or okr) or (okl and okr and dl + dr < 0.45):
                continue
            wx, wy = self.to_world(pose, x, y)
            k = self.track(wx, wy, 0.22) or self.new(wx, wy, t)
            k['t'] = t
            if okl:
                k['dL'].append(dl)
                k['th'].append(pose[2] + al)
            if okr:
                k['dR'].append(dr)
                k['th'].append(pose[2] + ar)

    def on_lidar(self, t, pose, faces):
        """faces: [((x1, y1), (x2, y2), n)] in the robot frame."""
        for (x1, y1), (x2, y2), n in faces:
            w = math.hypot(x1 - x2, y1 - y2)
            x, y = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if n < 4 or not 0.10 <= w <= 0.32 or not 0.25 < x < 1.15 or abs(y) > 0.70:
                continue
            wx, wy = self.to_world(pose, x, y)
            k = self.track(wx, wy, 0.18)
            if k is not None:
                k['x'] += 0.5 * (wx - k['x'])
                k['y'] += 0.5 * (wy - k['y'])
                k['t'] = t
            elif self.ref is not None and w >= 0.14:
                # next box of the row: its place against the road of the previous one
                th = self.ref['thm']
                dx, dy = wx - self.ref['x'], wy - self.ref['y']
                if 0.25 < dx * math.cos(th) + dy * math.sin(th) < 1.0 \
                        and abs(-dx * math.sin(th) + dy * math.cos(th)) < 0.45:
                    self.new(wx, wy, t)

    def decide(self, k, rx, pose):
        dl = self.med(k['dL']) if len(k['dL']) >= 3 else None
        dr = self.med(k['dR']) if len(k['dR']) >= 3 else None
        if dl is not None or dr is not None:
            a = k['th'][-15:]
            th = k['thm'] = math.atan2(sum(map(math.sin, a)), sum(map(math.cos, a)))
            # patch61: only one line seen, and it lies between the robot and the object:
            # the object stands outside the road (feet, chairs)
            off = -(pose[0] - k['x']) * math.sin(th) + (pose[1] - k['y']) * math.cos(th)
            if (dr is None and off > dl + 0.10) or (dl is None and -off > dr + 0.10):
                return False
            src = 'camera'
        elif self.ref is not None and self.ref is not k:
            th = k['thm'] = self.ref['thm']
            dr = self.ref['DR'] - (k['x'] - self.ref['x']) * math.sin(th) \
                + (k['y'] - self.ref['y']) * math.cos(th)
            ahead = (k['x'] - self.ref['x']) * math.cos(th) + (k['y'] - self.ref['y']) * math.sin(th)
            if not 0.05 < dr < self.ROAD_W - 0.05 or not 0.25 < ahead < 1.0:
                return False       # patch60/61: beside the road or not in this row (run 180907: spectator)
            src = 'row'
        else:
            return False
        k['DL'] = dl if dl is not None else self.ROAD_W - dr
        k['DR'] = dr if dr is not None else self.ROAD_W - dl
        diff = k['DL'] - k['DR']
        if k['side'] == 0.0:
            k['side'] = 1.0 if diff > 0 else -1.0
        elif diff * k['side'] < -0.08 and rx > 0.45:
            k['side'] = -k['side']
        k['src'] = src
        gap = (k['DL'] if k['side'] > 0 else k['DR']) - self.HW
        k['gap'] = gap
        k['lat'] = self.HW + max(0.14, min(0.5 * gap + 0.01, 0.20))
        return True

    def plan(self, t, pose, lane_ok, lane_k=0.0):
        """Target point in the robot frame or None: (tx, ty, box, finished)."""
        live, done = [], False
        for k in list(self.tr):
            rx, ry = self.to_robot(pose, k['x'], k['y'])
            if not self.decide(k, rx, pose):
                if t - k['t'] > 1.5:
                    self.tr.remove(k)
                continue
            c, s = math.cos(k['thm']), math.sin(k['thm'])
            pr = (pose[0] - k['x']) * c + (pose[1] - k['y']) * s
            if (pr > 0.36 and (lane_ok or pr > 0.75)) or pr > 1.2 \
                    or (rx > 0.35 and t - k['t'] > 1.5):
                if pr > 0:
                    self.ref = k
                    done = True
                self.tr.remove(k)
                continue
            if k['src'] == 'camera' and self.ref is None:
                self.ref = k
            live.append((pr, k))
        if not live:
            return None, done
        live.sort(key=lambda q: -q[0])                 # the box we are closest to passing first
        pts = []
        for i, (_, k) in enumerate(live):
            c, s = math.cos(k['thm']), math.sin(k['thm'])
            ox, oy = k['x'] - k['side'] * k['lat'] * s, k['y'] + k['side'] * k['lat'] * c
            if i + 1 < len(live):
                pts += [(ox - 0.14 * c, oy - 0.14 * s),
                        (ox + 0.16 * c, oy + 0.16 * s)]
                continue
            # Patch69: the last box can be at the end of the construction row and
            # the road immediately bends. Do not extrapolate a 1 m straight past
            # it along the old box direction: bend the look-ahead path along the
            # measured camera lane curvature when the lane shows a curve, and
            # otherwise stop the path shortly after the box (hand-over to lane
            # following follows as soon as the box is behind).
            kk = float(lane_k)
            if lane_ok and 0.15 <= abs(kk) <= 1.5:
                th0 = k['thm']
                pt0 = (ox - 0.10 * c, oy - 0.10 * s)
                d = 0.55 if abs(kk) < 1.0 else 0.45
                pts.append(pt0)
                for j in range(1, 5):
                    t_arc = d * j / 4.0
                    th = th0 + kk * t_arc
                    px = pt0[0] + (math.sin(th) - math.sin(th0)) / kk
                    py = pt0[1] + (-math.cos(th) + math.cos(th0)) / kk
                    pts.append((px, py))
            else:
                pts += [(ox - 0.14 * c, oy - 0.14 * s),
                        (ox + 0.26 * c, oy + 0.26 * s)]
        best = None
        for i in range(len(pts) - 1):                  # nearest point of the path
            (ax, ay), (bx, by) = pts[i], pts[i + 1]
            L2 = (bx - ax) ** 2 + (by - ay) ** 2
            u = max(0.0, min(1.0, ((pose[0] - ax) * (bx - ax) + (pose[1] - ay) * (by - ay)) / max(L2, 1e-6)))
            qx, qy = ax + u * (bx - ax), ay + u * (by - ay)
            d = math.hypot(pose[0] - qx, pose[1] - qy)
            if best is None or d < best[0] - 1e-6:
                best = (d, i, qx, qy)
        d, i, qx, qy = best
        left = self.LOOK - d
        while left > 0 and i + 1 < len(pts):
            bx, by = pts[i + 1]
            seg = math.hypot(bx - qx, by - qy)
            if seg >= left:
                qx, qy = qx + (bx - qx) * left / seg, qy + (by - qy) * left / seg
                left = 0.0
                break
            left -= seg
            qx, qy, i = bx, by, i + 1
        if left > 1e-6 and len(pts) >= 2:
            # Patch70: the nearest point is near the end of the short last-box
            # path. Continue the preview along the last segment so it stays at
            # the normal look-ahead distance instead of collapsing under the
            # robot (run 122751: target x=-0.10 -> w=-0.8 sharp turn after boxes).
            ax, ay = pts[-2]
            bx, by = pts[-1]
            seg = math.hypot(bx - ax, by - ay)
            if seg > 1e-6:
                qx, qy = bx + (bx - ax) * left / seg, by + (by - ay) * left / seg
        tx, ty = self.to_robot(pose, qx, qy)
        return (tx, ty, live[0][1]), done

    def hits(self, v, w, pts):
        """Would the body touch a lidar point on the arc within the stopping distance?"""
        def inside(x, y, th):
            c, s = math.cos(th), math.sin(th)
            return [abs(c * (px - x) + s * (py - y)) < self.HALF_LEN
                    and abs(-s * (px - x) + c * (py - y)) < self.HALF_BODY for px, py in pts]
        old = inside(0.0, 0.0, 0.0)                    # already "inside": own return, not a box
        x = y = th = 0.0
        n = int(math.ceil((0.07 + 0.25 * v) / 0.02))
        for _ in range(n):
            th += w / v * 0.02
            x, y = x + 0.02 * math.cos(th), y + 0.02 * math.sin(th)
            if any(h and not o for h, o in zip(inside(x, y, th), old)):
                return True
        return False

    def steer(self, tx, ty, faces):
        """(v, w) towards the target; (0, 0) when every arc touches a box."""
        al = math.atan2(ty, tx)
        v = 0.12 if abs(al) < 0.6 else (0.09 if abs(al) < 1.1 else 0.06)
        vr = max(v, self.V_REAL)
        w = 2.0 * vr * math.sin(max(-1.5, min(1.5, al))) / max(0.20, math.hypot(tx, ty))
        w = max(-0.8, min(0.8, w))
        pts = []
        for (x1, y1), (x2, y2), n in faces:
            if n < 3 or math.hypot(x1 - x2, y1 - y2) < 0.04 or min(math.hypot(x1, y1), math.hypot(x2, y2)) > 0.6:
                continue
            pts += [(x1 + (x2 - x1) * j / 6.0, y1 + (y2 - y1) * j / 6.0) for j in range(7)]
        if not self.hits(vr, w, pts):
            return v, w
        for dw in (0.15, 0.3, 0.45, 0.6, 0.8, 1.0):
            for q in sorted((w - dw, w + dw), key=lambda z: abs(z - math.copysign(1.0, al))):
                if abs(q) <= 0.9 and not self.hits(self.V_REAL, q, pts):
                    return 0.07, q
        return 0.0, 0.0


def arc_at(c, d):
    """point of lane circle c = (cx, cy, r) at (chord) distance d from the robot
    origin, with its forward tangent and left normal: (px, py, tx, ty, nx, ny)."""
    cx, cy, r = c
    dist = math.hypot(cx, cy)
    if dist < 1e-9:
        return (d, 0.0, 1.0, 0.0, 0.0, 1.0)
    ux, uy = -cx / dist, -cy / dist
    a = (r * r - d * d + dist * dist) / (2.0 * dist)
    h2 = r * r - a * a
    if h2 < 0.0:
        return None
    h = math.sqrt(h2)
    mx, my = cx + a * ux, cy + a * uy
    left = cy > 0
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
    ux2, uy2 = (px - cx) / r, (py - cy) / r
    tx, ty = (-uy2, ux2) if left else (uy2, -ux2)
    return (px, py, tx, ty, -ty, tx)


class Mission(Node):

    def __init__(self):
        super().__init__('mission')
        self.declare_parameters('', [
            ('cmd_topic', '/cmd_vel'), ('odom_topic', '/odom'),
            ('start_mode', 'auto'), ('autostart_delay_s', 3.0),
            # green light is already confirmed in perception (light_frames); the
            # mission only needs a short debounce before ACCEL (start timer counts
            # from the green light, so keep this small)
            ('green_confirm_s', 0.25),
            ('s_start', 0.0),                 # tests: begin as if start_s m were already driven
            # mid-course obstacle test: panel START puts mission directly into
            # LANE at test_start_s (web_robot overwrites s_start, so use own param)
            ('test_start_lane', False), ('test_start_s', 0.0),
            ('test_start_e_clip', 0.25),
            ('v_max', 0.40), ('w_max', 1.8), ('a_lat', 0.30),
            ('v_cruise', 0.28), ('v_zigzag', 0.17), ('v_blocks', 0.12), ('v_hairpin', 0.17),
            ('v_hairpin2', 0.14), ('v_parking', 0.10), ('v_barrier', 0.12), ('v_bar_approach', 0.18),
            ('v_finish', 0.18), ('v_accel', 0.32),
            ('brake_target_s', 2.80), ('brake_dec', 0.55), ('brake_hold_s', 1.0),
            # Start/stop patch: stop INSIDE the yellow cell, hold after the robot
            # has really stopped.  Camera landmark BRAKE_X assists the odometry
            # distance when both agree; the final stop is an active reverse
            # command until the measured speed is ~0 (command 0 alone lets the
            # robot coast 0.25-0.35 m past the cell in the real logs).
            ('brake_lead_m', 0.28), ('brake_brake_speed', 0.10),
            ('brake_stop_v', 0.025), ('brake_stop_frames', 2),
            ('brake_max_s', 5.0), ('brake_use_cam', True),
            ('brake_cam_offset_m', 0.08), ('brake_cam_tolerance_m', 0.60),
            # extra feed-forward drive input only in ACCEL: the real drive has
            # a dead band (~0.8) and the PI alone needs ~2 s to ramp the start
            # from zero; this saves ~1 s in the 12 s start limit.
            ('accel_speed_bias', 0.0),
            ('look_k', 0.85), ('look_x0', 0.22), ('look_min', 0.28), ('look_max', 0.60),
            ('lane_lost_slow_s', 0.5), ('lane_lost_stop_s', 2.5), ('conf_slow', 0.35),
            # Short visual dropouts: follow the odometry-carried lane at a
            # moderate speed instead of freezing at a 0.07 m/s crawl.
            ('lane_hold_speed', 0.14), ('lane_hold_max_s', 2.0),
            ('avoid_offset', 0.09), ('offset_rate', 0.03),
            ('avoid_offset_max', 0.15), ('avoid_offset_rate', 0.008),
            ('avoid_clearance_on', True),
            ('avoid_direct_on', True),
            ('avoid_stop_reserve_m', 0.10),   # run 164951: ~0.068 m after zero command
            ('avoid_reaction_s', 0.25),
            ('block_lidar_priority', False),
            ('block_pass_dist', 0.34),           # robot centre to block centre at pass
            ('block_min_width', 0.06), ('block_min_points', 4),
            ('block_effective_width_min', 0.18),
            # real block footprint 18 x 9 cm (height 20): half-diagonal ~10 cm
            # conservatively covers any orientation; gaps are planned between rows
            ('block_half_width', 0.095), ('block_row_tol', 0.36),
            ('block_merge_ds', 0.12), ('block_merge_deta', 0.08),
            ('block_max_width', 0.75), ('slalom_stall_s', 1.5),
            ('robot_length', 0.30),
            # construction blocks: the reference path is the lane centre shifted away
            # from every tracked block (cosine blends), followed with a short look-ahead.
            # Approach/lead/carry are as in colleagues' course/boxes07.py: the offset
            # starts ~approach+lead before a face and reaches the full value lead before
            # the axle is at the face (the nose is ahead of the axle).
            ('look_blocks', 0.20), ('block_r0', 0.05), ('block_r1', -0.10),
            ('block_enter', 0.30), ('block_exit', 0.45), ('block_keep_s', 4.0),
            ('block_approach', 0.95), ('block_lead', 0.20), ('block_carry', 0.10),
            # arc-length windows along the lane centre (m), from track2026.yaml
            # (wheel odometry drifts by up to ~0.6 m a lap in the simulator, so the
            #  windows are wide; the precise moment always comes from perception)
            # The two wooden speed bumps after the brake zone: lane edges are often
            # hidden by the bumps/people in the short BEV window. Cross them slowly
            # on odometry heading hold (using the last good lane heading), then hand
            # control back to the camera lane after the bump window.
            # Disabled: holding heading on odometry without seeing the left bend
            # made the robot U-turn; the first bend is followed with the outer-rim
            # arc geometry (outer_arc_bev / rim fields) instead.
            ('bump_odom_on', False), ('s_bumps', [3.0, 6.2]), ('v_bumps', 0.12),
            ('s_zigzag', [6.8, 8.8]), ('s_construction', [7.5, 11.5]),
            ('s_hairpin1', [10.2, 12.6]), ('s_hairpin2', [14.3, 16.5]),
            ('s_park', [11.4, 14.0]), ('park_lat_offset', -0.04),
            ('park_enter_dist', 0.75), ('park_exit_dist', 0.75), ('park_wait_s', 2.0),
            ('park_spin_rate', 0.55), ('park_speed', 0.08), ('park_cell_dx', 0.548),
            ('park_marker_split', 0.50),      # marker ahead of the robot when first seen: cell 1 / cell 2
            ('park_timeout_s', 12.0),
            ('park_enabled', True),
            # the ladder (docs/лестница_баллов.md): 0 = stop in the braking zone, 1 = on to the
            # first construction block, 2 = through the blocks, 3 = + parking (stays in the cell),
            # 4 = the full lap. level_block_x: level 1 stops when the first block is this
            # close to the lidar. level_s_end = path length where levels 1 and 2 stop if the
            # lidar saw no block (the path count runs a little long when the robot weaves).
            ('level', 4), ('level_block_x', 0.37), ('level_s_end', [0.0, 8.5, 11.0]),
            ('s_barrier', 16.4), ('barrier_on', False), ('barrier_stop_margin', 0.26),
            ('barrier_wait_min_s', 1.5), ('barrier_wait_max_s', 30.0),
            ('barrier_pass_dist', 0.90), ('barrier_open_confirm_s', 0.40),
            ('barrier_unseen_pass', True), ('barrier_unseen_wait_s', 2.0),
            ('barrier_guard_range', 1.0),
            ('s_stop_bar', 17.45), ('s_finish', 20.0), ('finish_overshoot', 0.30),
            # Finish tracking (patch 4): a checker candidate must be confirmed and
            # then approach the robot continuously; the lap ends only after the
            # band is under the nose and a short crossing distance is driven.
            ('finish_confirm_frames', 3), ('finish_near_m', 0.25),
            ('finish_lost_s', 0.8), ('finish_after_m', 0.20),
            ('finish_done_timeout_s', 1.5), ('finish_odom_fallback_s', 25.0),
            # a real lap cannot finish before the finish zone (inner/parking
            # checker-like patterns at s~18 are rejected). 124122: false checker
            # triggers at s=11.6/13.1 and on the second-lap blocks at s=30.9, while
            # the real finish (~s=22-24) was missed. Keep the visual finish inside
            # [finish_min_s, finish_max_s]; enable the guarded odometry fallback
            # only after finish_odom_fallback_s.
            ('finish_min_s', 20.5), ('finish_max_s', 27.0),
            ('finish_fallback_odom', True),
            ('finish_min_first_m', 0.45), ('finish_track_min_s', 1.0),
            ('finish_solid_age_s', 2.5), ('finish_abandon_s', 1.2),
            # patch67: require consecutive frames before LANE->FINISH; after
            # entering FINISH keep following the (possibly one-edge) camera lane
            # and wait for the band to reappear instead of dropping out in 1.2 s
            ('finish_enter_frames', 2), ('finish_reacquire_s', 4.0),
            # patch73: verify a checker candidate by persistence + closing
            # distance before entering FINISH; single-edge lane is allowed.
            ('finish_verify_frames', 3), ('finish_verify_min_s', 0.45),
            ('finish_verify_close_m', 0.05), ('finish_verify_gap_s', 0.30),
            # patch77: a last good camera lane counts for this long when a candidate starts
            ('finish_lane_hold_s', 1.0),
            ('finish_verify_jump_m', 0.45),
            # patch64: steer across the checker band by its centre/orientation
            # and hold the heading on a short dropout instead of trusting a
            # one-edge lane fit at the finish paint
            ('finish_w_max', 0.40), ('finish_heading_gain', 0.9),
            ('finish_aim_gain', 0.8), ('finish_slope_deadband', 0.08),
            # a real lap takes well over a minute: coarse sanity time guard only
            ('finish_min_time_s', 60.0),
            ('use_outer_rim_arc', False),
            # ACCEL follows the camera lane centre (not a fixed initial heading)
            ('start_follow_cam', True), ('start_lane_min_conf', 0.35),
            ('start_lane_max_age_s', 0.8), ('start_lane_hold_speed', 0.05),
            ('start_lane_lost_stop_s', 1.5), ('accel_steer_limit', 0.30), ('phantom_e_max', 0.40), ('phantom_k_max', 0.60), ('phantom_w_cap', 0.10),
            # A predicted / odometry-carried lane (quality 0.3..0.5) is good
            # enough to keep steering in ACCEL at reduced speed; stop only when
            # no lane geometry exists at all (never seen -> 1.5 s, seen before
            # -> start_lane_lost_stop_s after the odometry carry ends).
            ('start_lane_soft_speed', 0.16), ('start_lane_never_seen_stop_s', 1.5),
            # A sustained one-edge bend is real (the first left turn has k=+0.80
            # with only one edge visible for seconds); cap only the transient
            # phantom fit. Confirmed bends are followed at normal lane speed.
            # 124122 still crawled ~10 s before the +0.80 bend confirmed (0.6 s
            # plus flipped edge/sign keys); 0.40 s and a 0.8 s gap tolerance.
            ('single_bend_confirm_s', 0.40), ('single_bend_gap_s', 0.80),
            ('single_bend_k_max', 0.95),
            # patch74: bounded cross-track/heading assist on a saturated
            # single-edge/carried bend; keeps the centre without raising the
            # global one-edge curvature limits that broke the zigzag/boxes.
            ('turn_assist_k_on', 0.75), ('turn_assist_e_gain', 0.45),
            ('turn_assist_psi_gain', 0.35), ('turn_assist_w_max', 0.20),
            # patch76: one boundary at the curvature clamp (perception one_edge_k_max 0.80)
            # and no block ahead in the lidar: add a fixed turn rate in the bend direction.
            # Run 155352: the right bend after the third block (k=-0.80, e=-0.2) was
            # steered with 0.07-0.14 rad/s only and the robot left the lane.
            ('zigzag_assist_on', True), ('zigzag_k_clamp', 0.78), ('zigzag_w_add', 0.22),
            ('zigzag_e_max', 0.40), ('zigzag_block_x', 1.00),
            # start straight: centre on the camera lane using e/psi only; do not
            # follow a single-edge false curvature at launch (it swerved left)
            ('start_use_curvature', False), ('start_e_clip', 0.15),
            # the yellow-cell stop needs camera evidence: the yellow-cell landmark
            # or a recent solid lane with both boundaries; odometry alone must not
            # stop the robot somewhere off the road.
            ('brake_require_vision', True), ('brake_visual_max_age_s', 2.0),
            ('brake_visual_max_e', 0.32), ('brake_wait_speed', 0.08),
            ('brake_confirm_timeout_s', 3.0),
            # lane search: only accept a solid lane for several consecutive frames
            ('search_solid_frames', 6), ('lane_confirm_frames', 3),
            # the real Rover does not yaw at zero linear speed: search on a
            # slow arc so the lane search actually turns
            ('lane_search_speed', 0.05),
            # the drive dead band needs a feed-forward during the search arc
            ('lane_search_bias', 0.72),
            # prefer the last seen lane heading (psi) over a stale last curvature
            ('lane_search_psi_min', 0.15),
            # after the active stop in the yellow cell the camera may not see the
            # lane at once (the old coasting used to carry the robot past it):
            # roll straight ahead on the stop heading for a short distance
            ('after_stop_clear_m', 0.35), ('after_stop_timeout_s', 3.5),
            ('emergency_range', 0.20), ('emergency_bearing', 0.20),
            ('emergency_half_width', 0.15), ('emergency_min_width', 0.04),
            ('stall_s', 4.5), ('stall_v_meas', 0.015),
            # STALL / blocked path: never drop into IDLE forever. A recognised
            # striped barrier shield is the only obstacle we have no right to pass:
            # it is waited out (no detour). Any other obstacle (blocks etc.) is
            # passed after a short settle, a small back-off and a lateral detour.
            ('obstacle_wait_s', 0.40), ('obstacle_avoid_on', True),
            ('obstacle_offset', 0.28), ('obstacle_back_m', 0.16),
            ('obstacle_back_speed', 0.08), ('obstacle_back_max_s', 3.0),
            # Patch50: when a block is very close and the pass side/clearance
            # is still ambiguous, reverse straight to gain room and re-evaluate
            # instead of pushing into the block.
            ('avoid_reverse_on', True), ('avoid_forward_bypass', True),
            ('avoid_forward_speed', 0.08), ('avoid_reverse_close_m', 0.42),
            ('avoid_reverse_speed', 0.07), ('avoid_reverse_max_m', 0.50),
            ('avoid_reverse_max_s', 6.0), ('avoid_reverse_settle_s', 0.15),
            ('avoid_side_confirm_s', 0.50), ('avoid_side_hyst', 0.10),
            ('avoid_reverse_rear_margin', 0.05),
            ('avoid_reverse_lost_confirm_s', 0.40),
            ('avoid_reverse_stall_s', 1.20),
            ('avoid_reverse_min_progress_m', 0.02),
            ('avoid_reverse_min_back_m', 0.10),
            ('avoid_scan_max_age_s', 0.25),
            # Patch51: turn in place when a close block leaves no clear side
            ('avoid_pivot_on', True), ('avoid_pivot_angle', 0.65),
            ('avoid_pivot_rate', 0.55), ('avoid_pivot_max_s', 3.0),
            ('avoid_pivot_stall_s', 0.80), ('avoid_pivot_min_progress', 0.15),
            ('avoid_pivot_clearance_m', 0.23),
            ('avoid_pivot_max_yaw_rate', 2.5),
            ('obstacle_detour_timeout_s', 15.0),
            # Second patch: pass obstacles by their measured size.  The lidar gives
            # the visible cluster width (noisy on a single scan: 0.04..0.28 m for a
            # 0.18 m block), smoothed across scans; the pass offset is the obstacle
            # edge + robot half-width + margin, clamped inside the lane.  The detour
            # starts early (obstacle_plan_range) while the obstacle is still ahead;
            # HELD stays as the fallback when the robot is already stuck.
            ('obstacle_plan_on', True),
            ('obstacle_plan_x_min', 0.25), ('obstacle_plan_range', 0.95),
            ('obstacle_min_width', 0.035), ('obstacle_max_width', 0.45),
            ('obstacle_width_min', 0.12), ('obstacle_width_max', 0.26),
            ('obstacle_width_default', 0.18), ('obstacle_width_alpha', 0.35),
            ('obstacle_off_alpha', 0.30),
            ('robot_half_width', 0.11), ('obstacle_margin', 0.03),
            ('obstacle_lane_margin', 0.025), ('obstacle_max_offset', 0.22),
            ('obstacle_lane_width_fallback', 0.68),
            # lane gating for lidar obstacles: a narrow fixture beside the lane
            # (barrier stand, wooden leg) is ignored while the lane frame is known
            ('obstacle_lane_gate_on', True),
            ('obstacle_lane_gate_margin', 0.02),
            ('obstacle_lane_gate_age_s', 2.0),
            ('obstacle_lane_gate_max_e', 0.45),
            ('held_loop_limit', 4),
            ('bump_boost_speed', 0.20), ('bump_boost_delay_s', 0.35),
            # closed-loop speed for the real drive (0 = off, the simulator tracks the
            # wanted speed itself).  /ap/cmd_vel linear.x is the desired speed in m/s:
            # u_ff = speed_u_bias + speed_u_gain * |v| (defaults: direct v_cmd),
            # PI trims residual and the motor dead band.
            ('speed_loop', 0), ('speed_kp', 0.8), ('speed_ki', 0.6),
            ('speed_u_bias', 0.0), ('speed_u_gain', 1.0),
            ('speed_u_max', 1.0), ('speed_u_int_limit', 0.50),
            ('speed_meas_dt', 0.22),
            # A lane measurement is used only if it agrees with the lane seen
            # lane_gate_lag_s ago once that one is carried along the odometry (the lane
            # does not move in the world; a lane that turns with the robot is a false one).
            ('lane_gate_psi', 0.35), ('lane_gate_e', 0.20), ('lane_gate_lag_s', 0.6),
            ('lane_gate_hold_s', 1.0), ('lane_gate_conf', 0.40),
            # The straight before the construction blocks: once the camera sees the lane
            # straight and steady in this window, its line is fixed in the odometry frame
            # and followed through the blocks (with the block profile); the camera lane is
            # not used until the blocks are passed.
            ('slalom_on', 1), ('s_slalom_lo', 8.2), ('s_slalom_hi', 10.2),
            ('slalom_straight_s', 0.25), ('slalom_tail_m', 0.45),
            # Keep the fixed slalom line active well past the last confirmed block:
            # a further block can appear later (124122: blocks at 8.7/9.4 fixed
            # s_end=10.14, the third at 10.7 was left to generic HELD and hit).
            ('slalom_end_margin', 1.55),
            # The fixed slalom line may be taken once the camera lane is straight;
            # the old 0.35 rad tolerance to top_road_yaw delayed the fix until the
            # robot was 0.3 m from the first block (114608). Keep it wide enough
            # for odometry drift but still reject a spun robot (110013, ~1.4 rad).
            ('slalom_heading_tol', 0.90),
            ('block_merge_dist', 0.14),
            # Blocks / construction slalom can be switched off for a pure lane lap.
            ('blocks_on', 1),
            # If the lane is lost, turn in place to look for it before giving up.
            ('lane_search_rate', 0.30), ('lane_search_sweep', 1.20),
            ('lane_search_wait', 0.40),
            ('lane_lost_confirm_s', 0.35), ('lane_search_turn_timeout_s', 15.0),
            ('lane_search_stall_s', 3.0), ('lane_search_pre_k_turn_rad', 0.60),
            ('top_road_guard_on', False),
            # Road direction of the far construction straight in the raw odometry
            # frame, for a mid-course resume test; -99 = start course + pi.
            ('road_yaw', -99.0),
            # the parking entrance is taken only when the robot has been driving along a
            # straight lane for a while and is not turning (in the hairpin before the
            # parking the marker is visible too, from behind and from the side)
            ('park_straight_s', 0.6), ('park_turn_rate', 0.12),
            # the lane lost for good: instead of standing forever, a step back while
            # turning towards the side where the lane was last seen, then a pause
            ('recover_tries', 3), ('recover_back_m', 0.20), ('recover_speed', 0.05),
            ('recover_turn', 0.25), ('recover_wait_s', 1.5),
        ])
        gp = lambda k: self.get_parameter(k).value
        self.gp = gp
        self.pub_cmd = self.create_publisher(TwistStamped, gp('cmd_topic'), 5)
        self.pub_state = self.create_publisher(String, '/mission/state', LATCH)
        self.pub_event = self.create_publisher(String, '/mission/event', 20)
        self.pub_origin = self.create_publisher(Float64MultiArray, '/mission/odom_origin', LATCH)
        self.srv_enable = self.create_service(SetBool, '/mission/enable', self.on_enable)
        self.srv_ready = self.create_service(Trigger, '/mission/ready', self.on_ready)
        self.create_subscription(Float64MultiArray, '/perception/lane', self.on_lane, 5)
        self.create_subscription(Float64MultiArray, '/perception/landmarks', self.on_land, 5)
        self.create_subscription(Float64MultiArray, '/perception/light', self.on_light, 5)
        self.create_subscription(Float64MultiArray, '/perception/obstacles', self.on_obs, 5)
        self.create_subscription(Float64MultiArray, '/perception/block_sides', self.on_sides, 5)
        self.create_subscription(Odometry, gp('odom_topic'), self.on_odom, BEST)
        self.create_timer(0.05, self.step)

        self.lane = None
        self.land = None
        self.light = [0.0, 0.0]
        self.obs = []
        self.obs_mid = []
        self.obs_n = 0
        self.obs_rx_t = 0.0
        self.obs_trk = None                         # smoothed obstacle estimate (x, y, w)
        self.lane_odom = None                       # lane direction + a centre point in the odometry frame (smoothed)
        self.lane_odom_t = -1.0                     # when lane_odom was last updated from a valid lane
        self.lane_hist = []                         # accepted lanes as circles in the odometry frame
        self.lane_rej_t = 0.0                       # start of the current run of rejected measurements
        self.lane_rel = []                          # times the gate was released
        self.slalom = None                          # the fixed lane line through the construction blocks
        self.slalom_live = False                    # patch47: follow live camera lane in slalom
        self.straight_t = 0.0                       # how long the lane has been seen straight and steady
        self.straight_last = -1.0
        self.rec = {'phase': None, 'n': 0, 'p0': None, 't': 0.0, 'w': 0.0}   # lane lost recovery
        self.e_last = 0.0                          # lateral offset of the last lane seen
        self.yaw_ref = None                        # odometry course at the start
        self.park_straight_t = 0.0                 # how long the lane has been seen straight (parking entry)
        self.blocks_trk = []                      # construction blocks: {'s', 'side' (0 = unknown), 't'}
        self.need_lane_confirm = False            # after LANE_LOST: wait for a solid lane before moving
        self.raw_good_n = 0
        self.search = None                        # lane-lost turn search: {dir, acc, phase, yaw0, pre_k}
        self.after_stop = None                    # short roll-out after the yellow stop
        self.last_good_k = 0.0
        self.last_visible_psi = 0.0               # heading of the last visually seen lane
        self.cam_both_t = -1e9                    # last camera frame with both lane boundaries
        self.cam_visual_t = -1e9                  # last visual lane frame (quality>=0.6, an edge)
        self.brake_done = False                   # yellow stop done in this run
        self.brake_wait_logged = False
        self.accel_lost_t0 = None
        self.accel_lost_logged = False
        self.block_layout = None                  # 'alt' / 'rll', fixed by the first block's side
        self.block_s0 = None                      # s of the first block when the layout was fixed
        self.lane_t = -1.0
        self.odom_t = -1.0
        self.odom = None                    # (stamp, x, y, yaw)
        self.hist = []                      # (stamp, x, y, yaw) ring for latency compensation
        self.yaw_un = 0.0
        self.prev_yaw = None
        self.state = 'IDLE'
        self.t_state = 0.0
        self.armed = False
        self.start_pose = None
        self.last_xy = None
        self.s = 0.0
        self.v_cmd = 0.0
        self.w_cmd = 0.0
        self.v_meas = 0.0                 # speed from odometry (low-pass), for the speed loop
        self.u_i = 0.0
        self.u_t = None
        self.offset = 0.0
        self.lost_t = 0.0
        self.lost_reported = False
        self.notarget_reported = False
        self.green_t = 0.0
        self.park = {}
        self.park_done = False
        self.bump_mode = False
        self.bump_yaw = None
        self.bump_t0 = None
        self.held = {}                      # STALL/blocked hold: waiting/backing off
        self.lane_ref = None                # last reliable lane frame (t, e, psi, width)
        self.held_loop = {'n': 0, 's': None, 'side': 0.0, 't': 0.0}
        self.detour = None                  # active lateral detour around an obstacle
        self.obs_rev = None                 # active straight reverse while avoiding
        self.obs_pivot = None               # active in-place turn while avoiding
        self.obs_pivot_failed = False
        self.obs_unresolved = None          # held after reverse found no stable pass side
        self.obs_reverse_req = None
        self.obs_eval_valid = False
        self.obs_plan_ok = False
        self.obs_plan_side = 0.0
        self.obs_plan_since = None
        self.obs_block_close = False
        self.obs_block_present = False
        self.obs_new_scan = False
        self._obs_eval_n = -1
        self._obs_eval_t = None
        self.obs_pass_side = 0.0
        self.obs_hold_off = 0.0
        self.obs_face_seen = None
        self.obs_face_world = None
        self.reset_pass()
        self.obs_avoid = None
        self.obs_avoid_logged = None
        self.blocked_t0 = None
        self.blue_ref = None                # ((x, y), blue edge distance) first sighting
        self.bar = {}
        self.fin = {}
        self.brake = {}                     # BRAKE_HOLD: active stop then timed hold
        self.origin_sent = False
        self.emergency_reported = False
        self.t_launch = self.now()
        self.t_run = self.t_launch             # start of the current run (reset on START)
        self.brake_wait_t0 = None
        self.brake_timeout_logged = False
        self.lane_bad_t0 = None
        self.get_logger().info(f"mission: start_mode={gp('start_mode')}, services /mission/enable /mission/ready")

    # ---------------------------------------------------------------- utils
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def log(self, msg):
        self.get_logger().info(msg)
        m = String()
        m.data = msg
        self.pub_event.publish(m)

    def set_state(self, st):
        self.log(f'{self.state} -> {st}  (s={self.s:.2f} m, t={self.now() - self.t_launch:.1f} s)')
        self.state = st
        self.t_state = self.now()
        self.offset = 0.0
        if st != 'LANE':
            if getattr(self, 'obs_rev', None) is not None:
                self.obs_rev = None
            if getattr(self, 'obs_unresolved', None) is not None:
                self.obs_unresolved = None
        if st not in ('LANE', 'HELD') and getattr(self, 'obs_pivot', None) is not None:
            self.obs_pivot = None
        m = String()
        m.data = st
        self.pub_state.publish(m)

    def in_win(self, name):
        lo, hi = self.gp(name)
        return lo <= self.s <= hi

    def dist_from(self, p):
        return math.hypot(self.odom[1] - p[1], self.odom[2] - p[2])

    def arm(self):
        if self.armed:
            return
        self.armed = True
        self.search = None
        self.raw_good_n = 0
        self.need_lane_confirm = False
        self.last_good_k = 0.0
        # the robot stands on the start line now: odometry origin of the run
        if self.odom is not None:
            self.start_pose = self.odom
            self.last_xy = (self.odom[1], self.odom[2])
            self.s = 0.0
        self.brake_done = False
        self.brake_wait_logged = False
        self.last_visible_psi = 0.0
        self.cam_both_t = -1e9
        self.cam_visual_t = -1e9
        self.accel_lost_t0 = None
        self.accel_lost_logged = False
        self.accel_soft_t0 = None
        self.accel_soft_logged = False
        self.accel_lane_seen = False
        self.accel_state_t = None
        self.obs_rev = None
        self.obs_unresolved = None
        self.obs_reverse_req = None
        self.obs_eval_valid = False
        self.obs_plan_ok = False
        self.obs_plan_side = 0.0
        self.obs_plan_since = None
        self.obs_block_close = False
        self.obs_block_present = False
        self.obs_new_scan = False
        self._obs_eval_n = -1
        self._obs_eval_t = None
        self.obs_pass_side = 0.0
        self.obs_hold_off = 0.0
        self.obs_face_seen = None
        self.obs_face_world = None
        self.reset_pass()
        self.obs_avoid = None
        self.obs_avoid_logged = None
        self.set_state('WAIT_GREEN')
        self.green_t = 0.0

    def on_enable(self, req, resp):
        if req.data:
            self.arm()
            resp.message = 'mission armed'
        else:
            self.armed = False
            self.search = None
            self.raw_good_n = 0
            self.stop()
            if self.state != 'IDLE':
                self.set_state('IDLE')
            resp.message = 'mission disarmed'
        resp.success = True
        return resp

    def on_ready(self, req, resp):
        t = self.now()
        ok = (self.odom is not None and t - self.odom_t < 0.5
              and self.lane is not None and t - self.lane_t < 1.0)
        resp.success = bool(ok)
        resp.message = f'odom age {t - self.odom_t:.2f}s, lane age {t - self.lane_t:.2f}s'
        return resp

    # ---------------------------------------------------------------- inputs
    def on_lane(self, m):
        if len(m.data) >= 13:
            raw = list(m.data)
            now = self.now()
            stamp = raw[12]
            if self.search is not None and self.search['phase'] == 'hold':
                return
            # Colleagues' first-left outer-rim geometry (same frame, after the
            # timestamp at index 12). Use it during the first bend after braking
            # when the main solver has lost confidence / the inner line: the right
            # white rim/foor border arc gives the turn instead of driving straight.
            rim = raw[13:25] if len(raw) >= 25 else None
            if rim is not None and all(math.isfinite(x) for x in rim) and rim[0] >= .5 \
                    and bool(self.gp('use_outer_rim_arc')):
                main = raw[:13]
                first_left = (self.state in ('BRAKE_HOLD', 'LANE')
                              and 2.45 <= self.s <= 5.20 and not self.blocks_trk
                              and not (main[0] >= .5 and main[7] >= .5 and main[8] >= .5
                                       and main[4] > 0.3))
                weak_main = (not main[0] >= .5 or main[5] < .5 or main[1] < 0.35
                             or abs(main[4]) < 0.15)
                if first_left and weak_main:
                    raw = rim + [stamp]
                    if not getattr(self, 'rim_active', False):
                        self.rim_active = True
                        self.log(f'BEND: outer rim arc s={self.s:.2f} e={raw[2]:+.2f} '
                                 f'psi={raw[3]:+.2f} r={raw[11]:.2f}')
                else:
                    self.rim_active = False
            else:
                self.rim_active = False
            # Camera transport + perception latency on the Orange Pi is ~0.6-0.8 s
            # (measured at the brake zone: stamp age 0.71 s). The old 0.5 s limit
            # silently rejected every frame, leaving the robot stopped while the
            # lane was perfectly visible. Freshness is still enforced by the
            # monotonic stamp and by lane_t (receipt time) in lane_follow.
            if not (all(math.isfinite(x) for x in raw[:13]) and 0 < stamp and -.10 <= now - stamp <= 1.5):
                self.lane = None
                self.raw_good_n = 0
                self.bump_t0 = None
                return
            if stamp <= getattr(self, 'last_image_stamp', -1.0):
                return
            if now - self.lane_t > .5:
                self.raw_good_n = 0
            self.last_image_stamp = stamp
            # In the construction stretch the road runs opposite to the start.
            # If the robot has turned far away from that direction, a lane fitted
            # to the white floor / furniture is false; reject it instead of driving
            # away from the track on it.
            # This guard assumes the far straight is start+pi; on this course the
            # measured difference is ~0.7 rad, so it zeroed perfectly valid lane
            # frames in the zigzag/construction window and blocked search
            # acquisition (182804/184117: LANE_LOST exactly at s=8.41/8.44).
            # Kept behind an explicit opt-in flag; disabled for this course.
            if (bool(self.gp('top_road_guard_on')) and int(self.gp('blocks_on'))
                    and self.slalom is None
                    and self.odom is not None and self.start_pose is not None
                    and self.in_win('s_construction')
                    and self.s >= max(8.4, float(self.gp('s_slalom_lo')))
                    and abs(wrap(self.odom[3] - self.top_road_yaw())) > 0.90):
                raw[0] = 0.0
                raw[5] = 0.0
            # After a real lane loss (the 16:11 run at s=7.12: conf fell to 0,
            # okL=okR=0, then a one-edge false lane with k=-1 turned the robot off
            # the track) require a solid lane again: both edges or very high
            # confidence, for 3 frames in a row. Frames below that threshold are
            # fed as "no lane" so the gate cannot lock onto them.
            if self.slalom is None and self.search is not None:
                # While turning to look for the lane accept either both edges or a
                # one-edge fit with decent confidence, but not a one-edge fit that
                # turns the opposite way to the bend we lost (the 16:11 failure).
                single = (raw[7] >= .5) != (raw[8] >= .5)
                pre_k = self.search.get('pre_k', 0.0)
                # A search acquisition must be a real lane, not a single floor
                # edge or a held prediction: quality>=0.6 (not hold 0.5), an edge
                # present, and both boundaries or very high confidence.
                # Patch 36: a single boundary with decent confidence/quality is a
                # real lane (the yellow/white edge is often the only visible one in
                # the zigzag: L1 R0 q=0.6 conf=0.55). Before this the search required
                # both edges or conf>=0.85, so it never accepted the visible lane,
                # turned past it right+left and ended facing backwards.
                solid = (raw[0] >= .5 and raw[5] >= .6 and raw[1] >= .50
                         and (raw[7] >= .5 or raw[8] >= .5))
                if solid and single:
                    # keep the old guard against a one-edge fit turning opposite
                    # to the bend we lost, and reject a strong curve against the
                    # direction we are searching in. The old pre_k expires after
                    # a real rotation (S-turn: the old sign is stale after crossing
                    # the straight).
                    turned = self.search.get('max_turn', 0.0)
                    if (abs(pre_k) >= .45 and raw[4] * pre_k < -0.05
                            and raw[1] < .85
                            and turned < float(self.gp('lane_search_pre_k_turn_rad'))):
                        solid = False
                    d = float(self.search.get('dir', 0.0))
                    if solid and abs(raw[4]) >= .30 and d != 0.0 and raw[4] * d < -0.05:
                        solid = False
                if solid:
                    self.raw_good_n += 1
                    need_n = max(1, int(self.gp('search_solid_frames')))
                    if self.raw_good_n >= need_n:
                        turned = self.yaw_un - self.search['yaw_start']
                        self.log(f'LANE_SEARCH: lane found after turning {turned:+.2f} rad '
                                 f'(s={self.s:.2f} m)')
                        self.search = None
                        self.need_lane_confirm = False
                        self.raw_good_n = 0
                        self.lane_hist = []
                        self.lane_rej_t = 0.0
                        self.lane_rel = []
                    else:
                        raw[0] = 0.0
                        raw[5] = 0.0
                else:
                    self.raw_good_n = 0
                    raw[0] = 0.0
                    raw[5] = 0.0
            elif self.slalom is None and self.need_lane_confirm:
                solid = (raw[0] >= .5 and raw[5] >= .6 and raw[1] >= .55
                         and ((raw[7] >= .5 and raw[8] >= .5) or raw[1] >= .85))
                if solid:
                    self.raw_good_n += 1
                    if self.raw_good_n >= max(1, int(self.gp('lane_confirm_frames'))):
                        self.need_lane_confirm = False
                        self.raw_good_n = 0
                        self.lane_hist = []
                        self.lane_rej_t = 0.0
                        self.lane_rel = []
                    else:
                        raw[0] = 0.0
                        raw[5] = 0.0
                else:
                    self.raw_good_n = 0
                    raw[0] = 0.0
                    raw[5] = 0.0
            # A frame counts as a visual sighting only with real confidence and
            # at least one fitted boundary. Previously conf=0 / okL=okR=0 frames
            # (quality 0.5) refreshed last_visual_t and hid the lane loss.
            raw_visible = (raw[0] >= .5 and raw[5] >= .6 and raw[1] >= 0.35
                           and (raw[7] >= .5 or raw[8] >= .5))
            if raw_visible:
                self.cam_visual_t = now
                self.last_visible_psi = float(raw[3])
            if raw_visible and raw[7] >= .5 and raw[8] >= .5 and raw[1] >= 0.50:
                self.cam_both_t = now
            self.lane = self.lane_gated(raw)
            self.lane_t = now
            # A gate rejection carries the old lane with quality 0.3, but the camera
            # still sees a valid lane: count visual time from the RAW message, or a
            # few centimetres of lane jump would freeze last_visual_t for tens of
            # seconds and hold the robot at the first corner.
            if self.slalom is None and raw_visible:
                # Freshness for lost_t/slow must use the RECEPTION time: the
                # camera capture stamp is ~0.6-0.8 s old on the Orange Pi, so
                # lost_t was always > slow_s (0.4 s) even with a just-arrived
                # valid lane -> reliable=false -> v_des capped at 0.07 m/s.
                self.last_visual_t = now
                self.last_visual_stamp = stamp
            else:
                self.bump_t0 = None
            self.update_lane_frame()

    def lane_gated(self, lane):
        """A measured lane is used only if it agrees with a lane accepted before, carried
        along by the odometry as an arc: the lane does not move in the world, so a lane
        that turns with the robot or jumps aside is a false one (fitted to a box, to the
        floor beyond the tape). The check is made against the lane seen lane_gate_lag_s
        ago. While a measurement is rejected the last accepted lane is carried; a
        rejection that lasts releases the gate (the carried lane can be the wrong one,
        e.g. after the parking), and repeated releases mean the lane is not really seen.

        Through the construction blocks the camera lane is not used at all: the lane line
        fixed just before the blocks (slalom_try) plus the block profile is followed in
        the odometry frame."""
        g = self.gp
        if self.odom is None:
            return lane
        t = self.now()
        pose = self.pose_at(lane[12]) if lane[12] > 0 else None
        x, y, yaw = (pose[1], pose[2], pose[3]) if pose is not None else self.odom[1:4]
        if self.slalom is not None:
            if self.box_station() <= self.slalom['s_end']:
                # Patch47: the construction lane can curve (run 125936 showed
                # k=+0.80 while the fixed straight line went off the mat). When
                # the camera lane is measured, follow it and plan block offsets
                # in that live lane (block_profile_live); the fixed slalom line
                # is only the fallback when the camera lane is lost/occluded.
                cam_ok = (lane[0] >= .5 and lane[5] >= .5
                          and 0.40 <= float(lane[6]) <= 1.10
                          and abs(float(lane[4])) <= 1.2
                          and abs(float(lane[3])) <= 0.9
                          and (lane[5] < .6 or lane[7] >= .5 or lane[8] >= .5))
                if cam_ok:
                    self.slalom_live = True
                    return lane
                self.slalom_live = False
                e, psi, k = self.lane_carried(self.slalom, x, y, yaw)
                return self.lane_held(lane, e, psi, k, 0.6, ok=True)
            self.slalom_live = False
            self.log(f'SLALOM: back to the camera lane at s={self.s:.2f} m')
            self.slalom = None
            self.blocks_trk = []
            self.block_layout = None
            self.block_s0 = None
            self.lane_hist = []
            self.lane_rej_t = 0.0
        if lane[0] < 0.5:
            # Perception lost the lane completely (not even its q=0.5 hold).
            # Short camera dropouts should not freeze the robot: carry the last
            # accepted lane in the odometry frame for lane_hold_max_s; the speed
            # is capped in lane_follow (lane_hold_speed) because quality=0.3 is
            # not a fresh measurement. After the grace the old invalid path is
            # used (lane_follow stops / starts the search).
            if (self.lane_hist and self.odom is not None
                    and t - self.lane_hist[-1]['t'] <= float(g('lane_hold_max_s'))):
                h = self.lane_hist[-1]
                e, psi, k = self.lane_carried(h, x, y, yaw)
                hl = self.lane_held(lane, e, psi, k, float(g('lane_gate_conf')))
                hl[0] = 1.0
                hl[1] = float(g('lane_gate_conf'))
                hl[5] = 0.3
                return hl
            self.lane_hist = []
            self.lane_rej_t = 0.0
            self.straight_t = 0.0
            return lane
        if lane[5] < .5:
            # Never refresh the reference with a prediction stamped as a new frame.
            if not self.lane_hist:
                lane[0] = 0.0
                return lane
            e, psi, k = self.lane_carried(self.lane_hist[-1], x, y, yaw)
            return self.lane_held(lane, e, psi, k, lane[1])
        e, psi, kappa = lane[2], lane[3], lane[4]
        th = wrap(yaw + psi)
        cand = {'t': t, 'px': x - e * math.sin(th), 'py': y + e * math.cos(th), 'th': th, 'k': kappa}
        ref = None
        for h in self.lane_hist:                    # the newest entry at least lag old
            if t - h['t'] >= float(g('lane_gate_lag_s')):
                ref = h
        if ref is None:                             # too short a memory: nothing to check against
            self.lane_hist.append(cand)
            self.slalom_try(cand, lane, t)
            return lane
        e_new, psi_new, k_new = self.lane_carried(self.lane_hist[-1], x, y, yaw)
        e_ref, psi_ref, _ = self.lane_carried(ref, x, y, yaw)
        d_psi, d_e = wrap(psi - psi_ref), e - e_ref
        # A single fitted edge that suddenly turns the OPPOSITE way to the bend we
        # were already following is the white floor / outer edge, not the lane:
        # the 16:11 run lost both edges at the top corner (k=+1.0) and the next
        # right-edge fit had k=-0.8..-1.0, turning the robot off the track.
        single = (lane[7] >= .5) != (lane[8] >= .5)
        prev_k = self.lane_hist[-1]['k'] if self.lane_hist else 0.0
        if single and abs(prev_k) >= .45 and kappa * prev_k < -0.05 and lane[1] < .85:
            self.lane_hist = []
            self.lane_rej_t = 0.0
            self.straight_t = 0.0
            lane[0] = 0.0
            self.log(f'LANE: one-edge fit turns the opposite way '
                     f'(k={kappa:+.2f}, previous {prev_k:+.2f}) - holding')
            return lane
        if abs(d_psi) <= float(g('lane_gate_psi')) and abs(d_e) <= float(g('lane_gate_e')):
            self.lane_hist.append(cand)
            del self.lane_hist[:-60]
            self.lane_rej_t = 0.0
            self.lane_rel = [tr for tr in self.lane_rel if t - tr < 3.0]
            self.slalom_try(cand, lane, t)
            return lane
        self.straight_t = 0.0
        if self.lane_rej_t <= 0.0:
            self.lane_rej_t = t
            self.log(f'LANE: measurement rejected (d_psi={d_psi:+.2f} rad, d_e={d_e:+.2f} m), carrying the lane')
        if t - self.lane_rej_t < float(g('lane_gate_hold_s')):
            return self.lane_held(lane, e_new, psi_new, k_new, float(g('lane_gate_conf')))
        self.lane_hist = [cand]                     # released: the carried lane was the wrong one
        self.lane_rej_t = 0.0
        self.lane_rel.append(t)
        self.log(f'LANE: gate released (d_psi={d_psi:+.2f} rad, d_e={d_e:+.2f} m)')
        if len(self.lane_rel) >= 4:
            lane[0] = 0.0
            self.log(f'LANE_LOST at s={self.s:.2f} m, holding (lane not consistent with the odometry)')
        return lane

    def slalom_try(self, cand, lane, t):
        """The straight before the construction blocks is straight: once the camera sees
        the lane straight and steady there for slalom_straight_s, its line is fixed in
        the odometry frame and followed through the blocks, shifted by the block profile.
        The boxes hide the lane's edges, and a lane fitted to what is left turned with
        the robot in the early runs.

        The construction straight runs opposite to the start course (as in
        colleagues' course.py): a candidate lane whose tangent is far from that known
        direction is not the construction lane (in the 14:50 run a spun robot fixed a
        line almost perpendicular to the road and then drove off the track)."""
        g = self.gp
        if self.slalom is not None or not int(g('slalom_on')) or not self.blocks_trk \
                or not float(g('s_slalom_lo')) <= self.s <= float(g('s_slalom_hi')):
            self.straight_t = 0.0
            return
        expected = self.top_road_yaw()
        if abs(wrap(cand['th'] - expected)) > float(g('slalom_heading_tol')):
            self.straight_t = 0.0
            return
        dt = min(0.2, t - self.straight_last) if 0.0 <= t - self.straight_last < 0.3 else 0.0
        self.straight_last = t
        if abs(cand['k']) < 0.35 and abs(lane[3]) < 0.45 and lane[5] >= 0.5:
            self.straight_t += dt
        else:
            self.straight_t = 0.0
        if self.straight_t >= float(g('slalom_straight_s')):
            bs = self.box_station()
            ahead = [k['s'] for k in self.blocks_trk if k['s'] > bs - 0.10]
            s_first = min(ahead) if ahead else min(k['s'] for k in self.blocks_trk)
            s_last = max(ahead) if ahead else s_first
            tangent = wrap(expected + 0.45 * wrap(cand['th'] - expected))
            _, ox, oy, _ = self.odom
            e = lane[2]
            px = ox - e * math.sin(tangent)
            py = oy + e * math.cos(tangent)
            self.slalom = dict(cand, px=px, py=py, th=tangent, k=0.0,
                               x0=ox, y0=oy, s0=self.s,
                               s_end=max(s_first + 1.0, s_last)
                  + max(float(g('slalom_tail_m')), float(g('slalom_end_margin'))))
            self.log(f'SLALOM: lane line fixed at s={self.s:.2f} m (first block s={s_first:.2f} m), '
                     f'followed to s={self.slalom["s_end"]:.2f} m')

    def lane_carried(self, h, x, y, yaw):
        """the accepted lane `h` (a circle in the odometry frame) seen from the robot pose
        (x, y, yaw): its lateral offset e, heading psi and curvature in that robot frame."""
        k = h['k']
        r = 1.0 / abs(k) if abs(k) > 1e-3 else 60.0
        s = 1.0 if k >= 0.0 else -1.0                # the centre is on the left (+) or on the right (-)
        nx, ny = -math.sin(h['th']), math.cos(h['th'])
        cx, cy = h['px'] + s * r * nx, h['py'] + s * r * ny
        ux, uy = x - cx, y - cy
        rho = math.hypot(ux, uy)
        if rho < 1e-6:
            ux, uy, rho = -nx, -ny, 1.0
        ux, uy = ux / rho, uy / rho                  # from the centre towards the robot
        th = math.atan2(ux, -uy) if s > 0 else math.atan2(-ux, uy)
        return s * (rho - r), wrap(th - yaw), k

    def lane_held(self, lane, e, psi, kappa, conf, ok=False):
        """the measured lane replaced by the carried one (e, psi, kappa): its circle in
        the robot frame; `ok` = the lane counts as seen (the fixed line of the slalom)."""
        r = 1.0 / abs(kappa) if abs(kappa) > 1e-3 else 60.0
        s = 1.0 if kappa >= 0.0 else -1.0
        held = list(lane)
        if ok:
            held[0] = 1.0
            held[1] = conf
        else:
            held[1] = min(held[1], conf)
            held[5] = min(held[5], 0.3)
        held[2], held[3], held[4] = e, psi, kappa
        held[9], held[10], held[11] = -(e + r*s) * math.sin(psi), (e + r*s) * math.cos(psi), r
        return held

    def on_land(self, m):
        self.land = list(m.data) if len(m.data) >= 6 else None
        self.land_n = getattr(self, 'land_n', 0) + 1       # landmarks are counted per frame: a stop or a
                                                           # finish needs two different frames, not two ticks

    def on_light(self, m):
        if len(m.data) >= 2:
            self.light = list(m.data)

    def on_obs(self, m):
        d = m.data
        self.obs = [d[i:i + 4] for i in range(0, len(d) - 3, 8)]          # nearest point of a cluster
        self.obs_mid = [d[i + 4:i + 8] for i in range(0, len(d) - 7, 8)]   # both ends (a box face)
        self.obs_n = getattr(self, 'obs_n', 0) + 1
        self.obs_rx_t = self.now()
        if self.odom is not None and self.state == 'LANE':
            self.bp.on_lidar(self.obs_rx_t, self.dr_at(), self.pass_faces())
        self.track_blocks()

    def on_sides(self, m):
        d = list(m.data)
        if len(d) < 8 or self.odom is None or self.state != 'LANE':
            return
        self.bp.on_sides(self.now(), self.dr_at(d[0]), d)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        x, y = m.pose.pose.position.x, m.pose.pose.position.y
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if stamp <= 0:
            stamp = self.now()
        if self.prev_yaw is not None:
            self.yaw_un += wrap(yaw - self.prev_yaw)
        self.prev_yaw = yaw
        self.odom = (stamp, x, y, yaw)
        self.odom_t = self.now()
        self.dr_update(stamp, m.twist.twist.linear.x, m.twist.twist.angular.z)
        # Simulation: credit forward movement only, always rebase across
        # pauses, parking and recovery to avoid adding it on the next step.
        advancing = self.state in ('ACCEL', 'LANE', 'BAR_APPROACH', 'BAR_PASS', 'FINISH')
        if (self.start_pose is not None and self.last_xy is not None and advancing
                and self.rec['phase'] is None and self.v_cmd > 0.001 and self.hist):
            dt = stamp - self.hist[-1][0]
            dx, dy = x - self.last_xy[0], y - self.last_xy[1]
            ds = math.hypot(dx, dy)
            forward = dx * math.cos(yaw) + dy * math.sin(yaw)
            if 0 < dt <= 0.35 and forward > 0 and ds <= 0.004 + 1.5 * float(self.gp('v_max')) * dt:
                self.s += ds
        self.last_xy = (x, y)
        self.hist.append(self.odom)
        if len(self.hist) > 600:
            self.hist = self.hist[-600:]
        ref_dt = float(self.gp('speed_meas_dt'))
        for rec in reversed(self.hist):            # signed forward speed over the last ref_dt seconds
            if stamp - rec[0] >= ref_dt:
                dt = stamp - rec[0]
                # project the displacement on the mean heading so reverse is negative
                mid = rec[3] + 0.5 * wrap(yaw - rec[3])
                v = ((x - rec[1]) * math.cos(mid) + (y - rec[2]) * math.sin(mid)) / max(1e-3, dt)
                self.v_meas = 0.6 * self.v_meas + 0.4 * v
                break

    def pose_at(self, t):
        best = None
        for rec in self.hist:
            if rec[0] <= t:
                best = rec
            else:
                break
        return best

    def to_current_frame(self, x, y, stamp):
        """point measured at `stamp` in the robot frame of that moment -> frame now."""
        if not stamp or stamp <= 0 or self.odom is None:
            return x, y
        p0 = self.pose_at(stamp)
        if p0 is None:
            return x, y
        p1 = self.odom
        c, s_ = math.cos(p0[3]), math.sin(p0[3])
        gx, gy = p0[1] + c * x - s_ * y, p0[2] + s_ * x + c * y
        dx, dy = gx - p1[1], gy - p1[2]
        c1, s1 = math.cos(p1[3]), math.sin(p1[3])
        return c1 * dx + s1 * dy, -s1 * dx + c1 * dy

    # ---------------------------------------------------------------- output
    def publish(self, v, w):
        v = float(max(-self.gp('v_max'), min(self.gp('v_max'), v)))
        w = float(max(-self.gp('w_max'), min(self.gp('w_max'), w)))
        out = self.v_cmd
        if abs(v) < 1e-9:
            # Zero forward speed (real stop or in-place LANE_SEARCH): do not
            # slew through a residual forward command, and never let the speed
            # loop's feed-forward bias (lane_search_bias) push the robot ahead
            # while it is supposed to turn in place.
            self.v_cmd = 0.0
            self.u_i = 0.0
            self.u_t = None
            out = 0.0
            if abs(w) < 1e-9:
                self.w_cmd = 0.0
            else:
                self.w_cmd += max(-0.25, min(0.25, w - self.w_cmd))
        else:
            if self.v_cmd * v < 0.0 and abs(v) > 1e-9:
                # Reversal / active braking: drop the opposite command at once
                # instead of ramping through zero.
                self.v_cmd = 0.0
                self.u_i = 0.0
            dv_max = 0.10 if v > self.v_cmd else 0.15          # per 50 ms tick
            dw_max = 0.25
            if self.state == 'ACCEL' and v > self.v_cmd and v > 0.0:
                # launch: apply the start speed at once (the runtime guard still
                # limits the drive slew); saves ~0.2 s in the 12 s green limit
                self.v_cmd = v
            else:
                self.v_cmd += max(-dv_max, min(dv_max, v - self.v_cmd))
            self.w_cmd += max(-dw_max, min(dw_max, w - self.w_cmd))
            out = self.v_cmd
            if int(self.gp('speed_loop')):
                # Real drive input is not speed: it has a dead band and is saturated
                # near 1.0.  Use a calibrated feed-forward plus a small PI trim.
                t = self.now()
                dt = 0.05 if self.u_t is None else max(1e-3, min(0.2, t - self.u_t))
                self.u_t = t
                u_max = float(self.gp('speed_u_max'))
                u_lim = float(self.gp('speed_u_int_limit'))
                if abs(self.v_cmd) < 0.01:
                    self.u_i = 0.0
                    out = 0.0
                else:
                    direction = 1.0 if self.v_cmd >= 0.0 else -1.0
                    mag_cmd = abs(self.v_cmd)
                    mag_meas = direction * self.v_meas
                    err = mag_cmd - mag_meas
                    u_bias = float(self.gp('speed_u_bias'))
                    if self.state == 'ACCEL' and self.v_cmd > 0.0:
                        u_bias += float(self.gp('accel_speed_bias'))
                    elif self.search is not None and self.v_cmd > 0.0:
                        u_bias += float(self.gp('lane_search_bias'))
                    u_ff = u_bias + float(self.gp('speed_u_gain')) * mag_cmd
                    trial_i = max(-u_lim, min(u_lim,
                                  self.u_i + float(self.gp('speed_ki')) * err * dt))
                    trial = u_ff + float(self.gp('speed_kp')) * err + trial_i
                    # conditional integration (anti-windup at 0 and u_max)
                    if (0.0 < trial < u_max) or (trial >= u_max and err < 0.0) \
                            or (trial <= 0.0 and err > 0.0):
                        self.u_i = trial_i
                    out_mag = u_ff + float(self.gp('speed_kp')) * err + self.u_i
                    out_mag = max(0.0, min(u_max, out_mag))
                    out = math.copysign(out_mag, self.v_cmd)
        m = TwistStamped()
        m.header.frame_id = 'base_link'
        m.header.stamp = self.get_clock().now().to_msg()
        m.twist.linear.x = out
        m.twist.angular.z = self.w_cmd
        self.pub_cmd.publish(m)

    def stop(self):
        self.bump_t0 = None
        self.stall_t0 = None
        self.publish(0.0, 0.0)

    def lane_gate_frame(self):
        """Reliable lane frame (e, psi, width) for lidar obstacle classification,
        from the current measurement or a recent one while the lane is briefly lost.
        Returns None (no gating, old behaviour) when no trustworthy lane is known."""
        g = self.gp
        if not bool(g('obstacle_lane_gate_on')):
            return None
        t = self.now()
        lane = self.lane
        ok = (lane is not None and len(lane) >= 7 and lane[0] >= 0.5
              and lane[5] >= 0.5 and 0.40 <= float(lane[6]) <= 1.10
              and float(lane[1]) >= 0.35)
        if ok:
            ref = (t, float(lane[2]), float(lane[3]), float(lane[6]))
            self.lane_ref = ref
        else:
            ref = self.lane_ref
            if ref is None or t - ref[0] > float(g('obstacle_lane_gate_age_s')):
                return None
        if abs(float(ref[1])) > float(g('obstacle_lane_gate_max_e')):
            return None
        return float(ref[1]), float(ref[2]), float(ref[3])

    def in_lane_path(self, x, y, w):
        """True when the lidar cluster at (x, y), width w intersects the robot's
        swept path along the lane. A fixture outside the lane corridor (barrier
        stand, wooden leg) is not a stop reason."""
        frame = self.lane_gate_frame()
        if frame is None:
            return True
        e_lane, psi, _width = frame
        yl = y - (e_lane + psi * x)
        limit = (float(self.gp('emergency_half_width'))
                 + float(self.gp('obstacle_lane_gate_margin'))
                 + 0.5 * min(float(w), 0.40))
        return abs(yl) < limit

    def front_blocked(self):
        """Close obstacle in the robot's footprint corridor, not only in a narrow
        bearing cone: an obstacle 0.1-0.2 m ahead but slightly off-centre can still be
        hit by the 0.216 m wide chassis. Only obstacles crossing the lane path count:
        side furniture seen by the lidar must not freeze the robot."""
        rng = float(self.gp('emergency_range'))
        hw = float(self.gp('emergency_half_width'))
        min_w = float(self.gp('emergency_min_width'))
        for b, r, w, n in self.obs:
            if r >= rng:
                continue
            # A 2-3 cm wide 7-point cluster 18 cm ahead is sensor noise / a mat seam,
            # not an obstacle: it froze the robot in ACCEL at the start line.
            if float(w) < min_w:
                continue
            # In the bump window the wooden planks across the lane are 0.3-0.5 m
            # wide and the lidar sees them as a block right in front; they are the
            # lane furniture we deliberately cross, not an obstacle to stop for.
            if getattr(self, 'bump_mode', False) and float(w) >= 0.30:
                continue
            x, y = r * math.cos(b), r * math.sin(b)
            if not self.in_lane_path(x, y, w):
                continue
            if abs(b) < float(self.gp('emergency_bearing')):
                return True
            if x > 0.0 and abs(y) < hw + 0.5 * min(float(w), 0.40):
                return True
        return False

    def marker_cluster(self):
        """parking marker: narrow box on the left, seen by the lidar, beside the robot or
        a little ahead of the axle (one seen from behind belongs to the hairpin before
        the parking, not to its entrance)."""
        best = None
        for (b, r, w, n), (b1, r1, b2, r2) in zip(self.obs, self.obs_mid):
            if 0.75 <= b <= 1.45 and 0.30 <= r <= 1.35 and 0.12 < w < 0.32 and n >= 3:
                # x of the box centre along the lane: the middle of its two lidar end points
                # (the nearest point alone is a corner, ~0.15 m short of the centre)
                xm = 0.5 * (r1 * math.cos(b1) + r2 * math.cos(b2))
                if -0.05 <= xm <= 1.2 and (best is None or r < best[1]):
                    best = (b, r, xm)
        return best

    def marker_search(self):
        """parking marker while the mission is already looking for it (parking stretch, blue
        floor seen): anything box-sized and narrow at the marker's distance on the left.
        Next to the box the lidar often shows only its near face (width ~0.05 m) and its
        bearing passes 1.45 rad within half a metre, so the strict test of marker_cluster()
        can hold for a single scan; that cost the parking in 2 of 4 laps."""
        best = None
        for (b, r, w, n), (b1, r1, b2, r2) in zip(self.obs, self.obs_mid):
            if 0.70 <= b <= 1.75 and 0.55 <= r <= 1.15 and 0.03 < w < 0.32 and n >= 3:
                xm = 0.5 * (r1 * math.cos(b1) + r2 * math.cos(b2))
                if w < 0.10:
                    xm += 0.06                     # near face only: the centre of the box is half its width further
                if -0.10 <= xm <= 1.2 and (best is None or r < best[1]):
                    best = (b, r, xm)
        return best

    def nearest_block(self):
        """nearest narrow lidar cluster ahead of the axle (a construction block)."""
        cands = [(b, r) for b, r, w, n in self.obs
                 if abs(b) < 1.2 and n >= 3 and w < 0.45 and -0.06 <= r * math.cos(b) <= 1.1]
        return min(cands, key=lambda o: o[1] * math.cos(o[0])) if cands else None

    # ---------------------------------------------------------------- construction blocks
    def update_lane_frame(self):
        """lane direction th and a point (px, py) of the lane centre in the odometry frame,
        smoothed (0.4 s). On a straight both are constant there whatever the robot's
        heading does: blocks are classified in this frame."""
        ok, conf, e, psi, kappa = self.lane[0], self.lane[1], self.lane[2], self.lane[3], self.lane[4]
        if self.odom is None or ok < 0.5 or self.lane[5] < .5 or conf < 0.4 or abs(kappa) > 0.6:
            self.lane_odom = None
            return
        _, ox, oy, _ = self.odom
        th = wrap(self.yaw_un + psi)
        px, py = ox - e * math.sin(th), oy + e * math.cos(th)
        if self.lane_odom is None:
            self.lane_odom = {'th': th, 'px': px, 'py': py}
        else:
            L = self.lane_odom
            L['th'] = wrap(L['th'] + 0.15 * wrap(th - L['th']))
            L['px'] += 0.15 * (px - L['px'])
            L['py'] += 0.15 * (py - L['py'])
        self.lane_odom_t = self.now()

    def box_station(self):
        """Distance along the fixed construction line (projected odometry), or the
        path length before the line is fixed. Unlike the unsigned path length `s`
        it does not grow while the robot weaves or spins in place."""
        ref = self.slalom
        if not ref or self.odom is None:
            return self.s
        dx, dy = self.odom[1] - ref['x0'], self.odom[2] - ref['y0']
        return ref['s0'] + dx * math.cos(ref['th']) + dy * math.sin(ref['th'])

    def top_road_yaw(self):
        """Direction of the far construction straight in the raw odometry frame.
        On the full course it is the start course turned by pi (the far straight
        runs opposite to the start straight). `road_yaw` can override it for a
        mid-course resume test."""
        r = float(self.gp('road_yaw'))
        if r > -50.0:
            return wrap(r)
        if bool(self.gp('test_start_lane')) and float(self.gp('test_start_s')) > 0.0:
            # mid-course test: robot is placed already facing along the road
            if self.start_pose is not None:
                return wrap(self.start_pose[3])
        if self.start_pose is not None:
            return wrap(self.start_pose[3] + math.pi)
        return math.pi

    @staticmethod
    def vote_block_side(track, eta, stamp):
        """Remember independent, recent observations in the straight lane frame."""
        votes = track.setdefault('near_votes', [])
        votes[:] = [(t, e) for t, e in votes if 0 <= stamp - t <= 0.55]
        if votes and stamp - votes[-1][0] < 0.07:
            return
        if not 0.045 <= abs(eta) <= 0.42:
            return
        votes.append((stamp, eta))
        recent = [e for _, e in votes[-3:]]
        if len(recent) == 3 and all(e * eta > 0 for e in recent):
            track['near_eta'] = sorted(recent)[1]

    def track_blocks(self):
        """lidar clusters -> block tracks in the construction road frame (s of the
        block centre, side). A block is a narrow box near the lane, ahead of or beside
        the axle; its position is kept in the odometry frame so a yawing robot does
        not move it. The tracks stay until the manoeuvre is over.

        The road frame is the fixed slalom line, else the smoothed lane, else - on
        the far straight which runs opposite to the start course - the known road
        direction with the current lane centre. The last fallback matters: in the
        14:50 run lane_odom was cleared by every low-confidence / curved frame of
        the zigzag exit, so the first block was not tracked at all and the robot
        drove into it instead of steering around it."""
        adaptive = bool(self.gp('block_lidar_priority'))
        g = self.gp
        t = self.now()
        if not int(g('blocks_on')):
            self.blocks_trk = []
            return
        if not ((self.in_win('s_construction') or bool(g('test_start_lane'))
                 or self.blocks_trk)
                and self.odom is not None and t - self.odom_t < 0.5):
            return
        along = self.box_station()
        self.blocks_trk = [k for k in self.blocks_trk
                           if t - k['t'] < float(g('block_keep_s')) and k['s'] > along - 0.6]
        ref = self.slalom
        if (ref is None and self.lane_odom is not None
                and t - getattr(self, 'lane_odom_t', -1e9) < 2.5):
            ref = self.lane_odom
        if (ref is None and self.lane is not None and self.lane[0] >= .5
                and self.start_pose is not None
                and abs(wrap(self.odom[3] - self.top_road_yaw())) < 0.70):
            th = self.top_road_yaw()
            e = self.lane[2] if self.lane[5] >= .5 else 0.0
            _, ox, oy, _ = self.odom
            ref = {'th': th,
                   'px': ox - e * math.sin(th), 'py': oy + e * math.cos(th)}
        if ref is None:
            return
        _, ox, oy, yaw = self.odom
        cy, sy = math.cos(yaw), math.sin(yaw)
        th = ref['th']
        fx, fy, nx, ny = math.cos(th), math.sin(th), -math.sin(th), math.cos(th)

        def _road_of(bx, by):
            # Same station definition as the raw measurement below:
            # sc = along + xi (xi = projection from the robot pose), while the
            # lateral eta is measured from the lane-centre point ref. The old
            # ref-origin projection lost `along` (~8 m), so old tracks never
            # matched new scans and a new track was born every frame (124122).
            s_ = along + (bx - ox) * fx + (by - oy) * fy
            eta_ = (bx - ref['px']) * nx + (by - ref['py']) * ny
            return s_, eta_

        if adaptive:
            # Tracks live in the odometry (world) frame; re-project them into the
            # current road frame every scan. When the slalom line is fixed its
            # heading jumps from the moving camera-lane frame, and tracks kept in
            # the old frame appeared twice at the same station (114608: eta -0.24
            # and -0.02 for the same first block -> "no safe gap").
            for k in self.blocks_trk:
                if 'gx' in k:
                    ks, ke = _road_of(k['gx'], k['gy'])
                    k['s'], k['origin_s'], k['eta_road'] = ks, ks, ke
        used_tracks = set()          # one lidar cluster per track per scan
        for (b, r, w, n), (b1, r1, b2, r2) in zip(self.obs, self.obs_mid):
            x = 0.5 * (r1 * math.cos(b1) + r2 * math.cos(b2))      # centre of the box face
            y = 0.5 * (r1 * math.sin(b1) + r2 * math.sin(b2))
            bx, by = ox + x * cy - y * sy, oy + x * sy + y * cy    # in the odometry frame
            xi = (bx - ox) * fx + (by - oy) * fy                   # along the road
            lateral = (bx - ref['px']) * nx + (by - ref['py']) * ny
            e_la = self.lane[2] if self.lane else 0.0
            psi = self.lane[3] if self.lane else 0.0
            calm = self.lane is not None and abs(psi) < 0.3
            eta = y - (e_la + psi * x)
            eta_ok = abs(eta) <= 0.45 if self.block_layout else 0.08 <= abs(eta) <= 0.40
            half_new = float(g('block_half_width'))
            if adaptive:
                eta = lateral
                # Construction blocks have any size/config (18 cm slalom boxes and
                # a much wider white parking obstacle): use the face end points to
                # get the lateral interval in the road frame and keep every cluster
                # that overlaps the lane corridor, not only narrow boxes.
                def _lat_of(rb, bb):
                    px, py = rb * math.cos(bb), rb * math.sin(bb)
                    bxp, byp = ox + px * cy - py * sy, oy + px * sy + py * cy
                    return (bxp - ref['px']) * nx + (byp - ref['py']) * ny
                l1, l2 = _lat_of(r1, b1), _lat_of(r2, b2)
                ext_lo, ext_hi = min(l1, l2), max(l1, l2)
                half_lane = self.lane_half_width()
                half_new = max(float(g('block_half_width')),
                               0.5 * max(float(w), ext_hi - ext_lo))
                eta_ok = (ext_hi >= -half_lane - 0.12 and ext_lo <= half_lane + 0.12
                          and abs(eta) <= half_lane + 0.30
                          and float(g('block_min_width')) <= w <= float(g('block_max_width')))
            if n >= int(g('block_min_points')) and w < float(g('block_max_width')) and -0.25 <= xi <= 1.6 and eta_ok:
                sc = along + xi
                candidates = [k for k in self.blocks_trk
                              if abs(k['s'] - sc) < 0.20 and id(k) not in used_tracks]
                if adaptive:
                    hit = min((k for k in candidates if abs(k['origin_s'] - sc) < 0.19
                               and abs(k.get('eta_road', k['eta']) - eta) < 0.15),
                              key=lambda k: abs(k['s'] - sc), default=None)
                    if hit is None and candidates:
                        # Fallback only for a close continuation of the same face;
                        # a loose fallback used to let one block's cluster overwrite
                        # another block's track before _merge_blocks.
                        hit = min(candidates, key=lambda k: abs(k['s'] - sc))
                        de = abs(float(hit.get('eta_road', hit['eta'])) - eta)
                        opp = (hit.get('side', 0.0) != 0.0
                               and hit.get('side', 0.0) * (1.0 if eta >= 0 else -1.0) < 0.0)
                        if de > 0.15 or opp:
                            hit = None
                    if hit is None and xi < 0.18:
                        continue
                    if hit is not None:
                        used_tracks.add(id(hit))
                else:
                    hit = next(iter(candidates), None)
                if hit is None:
                    hit = {'s': sc, 'origin_s': sc, 'side': 0.0, 'eta': 0.0, 'w': 0.0,
                           'bw': float(w), 't': t}
                    if adaptive:
                        hit['eta_road'] = eta
                        hit['half'] = half_new
                        hit['gx'], hit['gy'] = bx, by
                    self.blocks_trk.append(hit)
                    self.log(f'BLOCK: tracked at s={sc:.2f} m (xi={xi:.2f} eta={eta:+.2f} w={w:.2f}, '
                             f'robot s={self.s:.2f})')
                else:
                    hit['bw'] = 0.8 * hit.get('bw', w) + 0.2 * float(w)
                    if adaptive:
                        gx = 0.5 * float(hit.get('gx', bx)) + 0.5 * bx
                        gy = 0.5 * float(hit.get('gy', by)) + 0.5 * by
                        hit['gx'], hit['gy'] = gx, gy
                        hs, he = _road_of(gx, gy)
                        hit['s'], hit['origin_s'], hit['eta_road'] = hs, hs, he
                        hit['half'] = max(float(g('block_half_width')),
                                          0.7 * hit.get('half', half_new) + 0.3 * half_new)
                    else:
                        hit['s'] = 0.5 * hit['s'] + 0.5 * sc
                if adaptive:
                    if self.slalom is not None and 0.05 <= xi <= 1.15:
                        # Use the measured separation of both rows when the lane
                        # heading drifts along the slalom.
                        centres = [k['eta'] for k in self.blocks_trk if k['side']]
                        left, right = max(centres + [eta]), min(centres + [eta])
                        mid = 0.5 * (left + right) if 0.21 <= left - right <= 0.48 else 0.
                        self.vote_block_side(hit, eta - mid, t)
                        if 'near_eta' in hit and hit['near_votes'] and hit['near_votes'][-1][0] == t:
                            side = math.copysign(1., hit['near_eta'])
                            if hit['side'] != side:
                                self.log(f"BLOCK: measured s={sc:.2f} side={side:+.0f} eta={hit['near_eta']:+.2f}")
                            hit['side'] = side
                            hit['eta'] = (0.85 * hit['eta'] + 0.15 * eta) if hit['w'] else eta
                            hit['w'] = 1.0
                            self._note_first_block(hit)
                    elif 0.05 <= xi <= 1.05 and 0.045 <= abs(lateral) <= 0.42:
                        # Before the fixed line: take the side from the road frame
                        # as soon as the block is seen from far enough.
                        self.vote_block_side(hit, lateral, t)
                        if 'near_eta' in hit and hit['near_votes'] and hit['near_votes'][-1][0] == t:
                            side = math.copysign(1., hit['near_eta'])
                            if hit['side'] != side:
                                self.log(f"BLOCK: measured s={sc:.2f} side={side:+.0f} eta={hit['near_eta']:+.2f}")
                            hit['side'] = side
                            hit['eta'] = (0.85 * hit['eta'] + 0.15 * lateral) if hit['w'] else lateral
                            hit['w'] = 1.0
                            self._note_first_block(hit)
                    hit['t'] = t
                    continue
                if xi <= 1.3 and calm and (self.slalom is not None or xi <= 0.5):   # a vote of the calm,
                    wt = 1.0 / (xi + 0.3) ** 2  # a close one counts much more (far: the lane heading matters)
                    hit['eta'] = (hit['eta'] * hit['w'] + eta * wt) / (hit['w'] + wt)
                    hit['w'] += wt
                    hit['side'] = math.copysign(1.0, hit['eta']) if abs(hit['eta']) >= 0.08 else 0.0
                hit['t'] = t
        self.blocks_trk = [k for k in self.blocks_trk
                           if t - k['t'] < float(g('block_keep_s')) and k['s'] > along - 0.6]
        if adaptive:
            self._merge_blocks()
            self._note_first_block()
            return  # each side was measured separately in the straight road frame
        # The rules allow two layouts: alt = left-right-left and rll = right-left-left in
        # driving direction. Once the side of the first block is sure, the layout is fixed
        # and with it the sides of the other two (the blocks are 0.5 m apart); their own
        # sightings only confirm.
        trk = sorted(self.blocks_trk, key=lambda k: k['s'])
        if trk and self.block_layout is None and abs(trk[0]['side']) > 0.5 \
                and abs(trk[0]['eta']) >= 0.12 and trk[0]['w'] >= 1.4:
            self.block_layout = 'alt' if trk[0]['side'] > 0 else 'rll'
            self.block_s0 = trk[0]['s']
            self.log(f'BLOCK: layout {self.block_layout} (first block on the '
                     f'{"left" if trk[0]["side"] > 0 else "right"})')
        if self.block_layout:
            pat = (1.0, -1.0, 1.0) if self.block_layout == 'alt' else (-1.0, 1.0, 1.0)
            s0 = self.block_s0 if self.block_s0 is not None else (trk[0]['s'] if trk else 0.0)
            for k in trk:                          # by its place among the three (0.5 m apart): a block
                idx = int(min(2, max(0, round((k['s'] - s0) / 0.5))))   # already passed drops out of the list
                k['side'] = pat[idx]

    def _merge_blocks(self):
        """Merge duplicate lidar tracks of the SAME box face seen frame to frame.
        Must be very strict: two distinct slalom blocks standing diagonally
        (e.g. left block at s=9.6, right block at s=9.95, eta +0.08 / -0.11)
        were merged into one fake obstacle in the middle; the gap planner then
        chose the wrong side and the robot rammed the brown block. Never merge
        tracks with opposite measured sides, and require almost equal s and eta."""
        g = self.gp
        merge_ds = float(g('block_merge_ds'))
        merge_deta = float(g('block_merge_deta'))
        merge_dist = float(g('block_merge_dist'))
        trk = sorted(self.blocks_trk, key=lambda k: k['s'])
        out = []
        for k in trk:
            ek = float(k.get('eta_road', k.get('eta', 0.0)))
            merged = False
            if out:
                a = out[-1]
                ea = float(a.get('eta_road', a.get('eta', 0.0)))
                sa, sk = a.get('side', 0.0), k.get('side', 0.0)
                opposite = (sa != 0.0 and sk != 0.0 and sa * sk < 0.0)
                same_world = False
                if 'gx' in a and 'gx' in k:
                    dg = math.hypot(float(a['gx']) - float(k['gx']),
                                    float(a['gy']) - float(k['gy']))
                    same_world = dg < merge_dist
                if (not opposite) and (same_world
                        or (abs(k['s'] - a['s']) < merge_ds
                            and abs(ek - ea) < merge_deta)):
                    a['s'] = 0.5 * (a['s'] + k['s'])
                    a['eta'] = 0.5 * (a['eta'] + k['eta'])
                    if 'eta_road' in a or 'eta_road' in k:
                        a['eta_road'] = 0.5 * (float(a.get('eta_road', a['eta']))
                                               + float(k.get('eta_road', k['eta'])))
                    if 'gx' in a and 'gx' in k:
                        a['gx'] = 0.5 * (float(a['gx']) + float(k['gx']))
                        a['gy'] = 0.5 * (float(a['gy']) + float(k['gy']))
                    a['half'] = max(float(a.get('half', 0.0)), float(k.get('half', 0.0)))
                    a['bw'] = max(float(a.get('bw', 0.0)), float(k.get('bw', 0.0)))
                    a['t'] = max(float(a.get('t', 0.0)), float(k.get('t', 0.0)))
                    if a.get('side', 0.0) == 0.0:
                        a['side'] = sk
                    merged = True
            if not merged:
                out.append(dict(k))
        self.blocks_trk = out

    def _note_first_block(self, hit=None):
        """Extend the fixed slalom line while blocks are still ahead. No longer
        gated on `side` (124122: side stayed +0 while tracks were re-created, so
        s_end never grew and the third block fell outside the slalom)."""
        if self.slalom is None:
            return
        g = self.gp
        s0 = float(self.slalom.get('s0', 0.0))
        ss = [float(k['s']) for k in self.blocks_trk if float(k['s']) > s0 + 0.10]
        if hit is not None and float(hit.get('s', -1e9)) > s0 + 0.10:
            ss.append(float(hit['s']))
        if not ss:
            return
        s_first = min(ss)
        s_max = max(ss)
        margin = max(float(g('slalom_tail_m')), float(g('slalom_end_margin')))
        s_end = min(max(s_first + 1.0, s_max) + margin, s0 + 5.5)
        old = float(self.slalom.get('s_end', 0.0))
        if s_end > old + 0.02:
            self.slalom['s_end'] = s_end
            self.slalom['s_first'] = s_first
            self.slalom['s_max'] = s_max
            self.log(f'SLALOM: end set to s={s_end:.2f} m '
                     f'(first block s={s_first:.2f}, last s={s_max:.2f})')

    def block_offset(self, track, nominal, distance):
        """Lateral target (lane frame, + left) to pass this block on its free side.

        As in colleagues' course/boxes07.py: if the robot on the lane centre already
        clears the block by the nominal gap, only stay a touch further away; if the
        block intrudes into the gap, shift to the other side and clamp the target so
        the robot stays inside the lane (robot half-width + margin to the tape)."""
        side = track['side']
        if not self.gp('block_lidar_priority'):
            return -side * nominal if track['w'] < 0.5 else track['eta'] - side * distance
        rel = track['eta']
        min_w = float(self.gp('block_effective_width_min'))
        width = max(min_w, float(track.get('bw', min_w)))
        gap = distance + max(0., width - min_w) * 0.5
        shift = max(0., gap - side * rel)
        lim = max(0.05, min(0.18, self.lane_half_width()
                            - float(self.gp('robot_half_width'))
                            - float(self.gp('obstacle_lane_margin'))))
        return -side * min(shift + 0.012, lim)

    def step_bump_odom(self):
        """Cross the two speed bumps in the odometry frame.

        The camera BEV sees only 0.3-1.0 m ahead and the wooden bumps / people
        standing next to the lane hide the tapes, so the lane appears and
        disappears. Follow the camera lane while it is fresh; when it is not, creep
        straight without any odometry heading (odometry drifts), boost torque if the
        wheels stop on a bump, and return to camera following after the bump window."""
        g = self.gp
        t = self.now()
        self.bump_mode = True
        if self.odom is None:
            self.stop()
            return
        xl = getattr(self, 'lane_t', -1e9)
        fresh = (self.lane is not None and self.lane[0] >= .5 and self.lane[5] >= .5
                 and t - xl <= .5 and self.lane[1] >= float(g('conf_slow'))
                 and abs(self.lane[4]) < 0.60)
        v_cmd = float(g('v_bumps'))
        if fresh:
            self.lane_follow(v_cmd)
            return
        # No fresh camera lane: hold the last good heading on odometry.
        if self.v_meas < 0.02:
            if self.bump_t0 is None:
                self.bump_t0 = t
            elif t - self.bump_t0 >= float(g('bump_boost_delay_s')):
                v_cmd = max(v_cmd, float(g('bump_boost_speed')))
        else:
            self.bump_t0 = None
        if self.front_blocked():
            self.stop()
            if not self.emergency_reported:
                self.emergency_reported = True
                self.log(f'OBSTACLE_AHEAD at s={self.s:.2f} m (bump window)')
            self.enter_held()
            return
        self.emergency_reported = False
        # No odometry heading hold: the wheel/IMU yaw drifts and the bump-odometry
        # target followed it (run 110013). Without a lane the robot creeps straight.
        w = 0.0
        if v_cmd > 0.05 and self.v_meas < float(g('stall_v_meas')):
            if getattr(self, 'stall_t0', None) is None:
                self.stall_t0 = t
            elif t - self.stall_t0 >= float(g('stall_s')):
                self.stall_t0 = None
                self.stop()
                self.log(f'STALL at s={self.s:.2f} m (BUMP): measured {self.v_meas:.2f} - holding')
                self.enter_held()
                return
        else:
            self.stall_t0 = None
        self.publish(v_cmd, w)

    def gap_target(self, etas, prev_y=0.0):
        """Best lateral offset (lane frame, + left) for a row of obstacles.
        Each item is an eta or an (eta, half_width) pair; obstacles are expanded
        by their half width + robot_half_width + margin. The robot chooses the
        centre of a free gap between obstacles / lane edges, preferring wider
        gaps and, on ties, the one closest to prev_y. None = no safe gap."""
        g = self.gp
        rh = float(g('robot_half_width'))
        bh = float(g('block_half_width'))
        margin = float(g('obstacle_margin'))
        lim = max(0.05, min(float(g('obstacle_max_offset')),
                            self.lane_half_width() - rh
                            - float(g('obstacle_lane_margin'))))
        obs = []
        for item in etas:
            if isinstance(item, (tuple, list)):
                e, h = float(item[0]), max(bh, float(item[1]))
            else:
                e, h = float(item), bh
            obs.append((e, h))
        free = [(-lim, lim)]
        for eta, hw in sorted(obs):
            r_forb = hw + rh + margin
            a, b = eta - r_forb, eta + r_forb
            nxt = []
            for lo, hi in free:
                if b <= lo or a >= hi:
                    nxt.append((lo, hi))
                else:
                    if a > lo:
                        nxt.append((lo, min(hi, a)))
                    if b < hi:
                        nxt.append((max(lo, b), hi))
            free = nxt
        if free:
            def score(iv):
                c = 0.5 * (iv[0] + iv[1])
                return (round(iv[1] - iv[0], 3), -abs(c - prev_y))
            best = max(free, key=score)
            return 0.5 * (best[0] + best[1])
        return None

    def block_profile(self, s_la):
        """Lateral offset of the local reference curve at station s_la.
        Obstacles (any width, any layout) are grouped into rows by longitudinal
        station; each row is a gate with one or more obstacle intervals, and the
        path goes through the centre of a free gap between the expanded obstacles
        and the lane edges. Cosine blending between row gaps gives a smooth local
        curve, re-planned from the current lidar tracks every cycle. Returns None
        when no safe gap remains (the caller stops instead of hitting/leaving the
        lane)."""
        g = self.gp
        bh = float(g('block_half_width'))
        trk = sorted(self.blocks_trk, key=lambda k: k['s'])
        if not trk:
            return 0.0
        tol = float(g('block_row_tol'))
        rows = []
        for k in trk:
            ob = (float(k.get('eta_road', k.get('eta', 0.0))),
                  float(k.get('half', bh)))
            # Anchor the row on its first block, not its last one: chaining by
            # the previous block stretched a row across several spaced blocks.
            if rows and abs(float(k['s']) - rows[-1]['s0']) < tol:
                rows[-1]['ss'].append(float(k['s']))
                rows[-1]['obs'].append(ob)
            else:
                rows.append({'ss': [float(k['s'])], 'obs': [ob],
                             's0': float(k['s'])})
        self.slalom_gap_info = None
        row_list = []
        prev_y = 0.0
        for r in rows:
            s_row = sum(r['ss']) / len(r['ss'])
            tgt = self.gap_target(r['obs'], prev_y)
            if tgt is None:
                self.slalom_blocked = True
                self.slalom_gap_info = (
                    round(s_row, 2),
                    [(round(e, 2), round(h, 2)) for e, h in r['obs']])
                return None
            row_list.append((s_row, tgt))
            prev_y = tgt
        self.slalom_blocked = False
        approach = float(g('block_approach'))
        lead = float(g('block_lead'))
        carry = float(g('block_carry'))
        exit_d = float(g('block_exit'))
        at = s_la + lead
        previous, y = row_list[0][0] - approach, 0.0
        for x, target in row_list:
            if at < x:
                if x - previous > approach + 0.34:
                    if at < previous + 0.34:
                        return y * (0.5 + 0.5 * math.cos(math.pi * (at - previous) / 0.34))
                    previous, y = x - approach, 0.0
                u = max(0.0, min(1.0, (at - previous) / max(0.01, x - previous)))
                return y + (target - y) * (0.5 - 0.5 * math.cos(math.pi * u))
            previous, y = x + lead + carry, target
            if at <= previous:
                return y
        if at < previous + exit_d:
            u = (at - previous) / max(0.01, exit_d)
            return y * (0.5 + 0.5 * math.cos(math.pi * min(1.0, max(0.0, u))))
        return 0.0

    def block_profile_live(self, s_la):
        """Like block_profile but with each block positioned relative to the CURRENT
        camera lane centreline (circle in the robot frame at capture time). Used
        while the camera lane is measured during the slalom so a curved
        construction lane is followed instead of the old fixed straight line."""
        g = self.gp
        if self.lane is None or len(self.lane) < 13 or self.odom is None or not self.blocks_trk:
            return 0.0
        ok, conf, e, psi, k = self.lane[:5]
        if ok < .5:
            return 0.0
        ox, oy, yaw = self.odom[1:4]
        img_t = self.lane[12]
        pose = self.pose_at(img_t) if img_t > 0 else None
        px0, py0, yaw0 = (pose[1], pose[2], pose[3]) if pose is not None else (ox, oy, yaw)
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        circle = (self.lane[9], self.lane[10], self.lane[11])
        bh = float(g('block_half_width'))
        items = []
        for trk in self.blocks_trk:
            if 'gx' not in trk:
                continue
            dx, dy = float(trk['gx']) - px0, float(trk['gy']) - py0
            xb = c0 * dx + s0 * dy                 # forward in the capture robot frame
            yb = -s0 * dx + c0 * dy                # left in the capture robot frame
            if xb <= 0.05 or xb > 1.9:
                continue
            st = arc_at(circle, xb) if circle[2] > 0.05 else None
            if st is not None:
                y_lane = st[1]
                x_rel = st[0]
            else:
                y_lane = e + math.tan(psi) * xb + 0.5 * k * xb * xb
                x_rel = xb
            eta = yb - y_lane
            if abs(eta) > self.lane_half_width() + 0.35:
                continue
            items.append((self.s + max(0.05, x_rel), eta, float(trk.get('half', bh))))
        if not items:
            return 0.0
        tol = float(g('block_row_tol'))
        items.sort(key=lambda it: it[0])
        rows = []
        for st_s, eta, half in items:
            if rows and abs(st_s - rows[-1]['s0']) < tol:
                rows[-1]['ss'].append(st_s)
                rows[-1]['obs'].append((eta, half))
            else:
                rows.append({'ss': [st_s], 'obs': [(eta, half)], 's0': st_s})
        self.slalom_gap_info = None
        row_list = []
        prev_y = 0.0
        for r in rows:
            s_row = sum(r['ss']) / len(r['ss'])
            tgt = self.gap_target(r['obs'], prev_y)
            if tgt is None:
                self.slalom_blocked = True
                self.slalom_gap_info = (
                    round(s_row - self.s, 2),
                    [(round(e_, 2), round(h_, 2)) for e_, h_ in r['obs']])
                return None
            row_list.append((s_row, tgt))
            prev_y = tgt
        self.slalom_blocked = False
        approach = float(g('block_approach'))
        lead = float(g('block_lead'))
        carry = float(g('block_carry'))
        exit_d = float(g('block_exit'))
        at = s_la + lead
        previous, y = row_list[0][0] - approach, 0.0
        for x, target in row_list:
            if at < x:
                if x - previous > approach + 0.34:
                    if at < previous + 0.34:
                        return y * (0.5 + 0.5 * math.cos(math.pi * (at - previous) / 0.34))
                    previous, y = x - approach, 0.0
                u = max(0.0, min(1.0, (at - previous) / max(0.01, x - previous)))
                return y + (target - y) * (0.5 - 0.5 * math.cos(math.pi * u))
            previous, y = x + lead + carry, target
            if at <= previous:
                return y
        if at < previous + exit_d:
            u = (at - previous) / max(0.01, exit_d)
            return y * (0.5 + 0.5 * math.cos(math.pi * min(1.0, max(0.0, u))))
        return 0.0

    def search_direction(self):
        """Which way to turn after LANE_LOST: a clearly measured curvature is
        the most reliable sign (a circle fitted to a bend ahead can extrapolate
        to an opposite heading psi at the robot: at the zigzag it turned the
        search right on a left bend, then drove off). Then the heading psi,
        then the last lateral offset."""
        g = self.gp
        k = self.last_good_k
        psi = float(getattr(self, 'last_visible_psi', 0.0))
        if abs(k) >= 0.25:
            return 1 if k > 0 else -1
        if abs(psi) >= float(g('lane_search_psi_min')):
            return 1 if psi > 0 else -1
        if abs(k) >= .08:
            return 1 if k > 0 else -1
        if self.lane is not None and abs(self.lane[3]) > .10:
            return 1 if self.lane[3] > 0 else -1
        if abs(getattr(self, 'e_last', 0.0)) > .05:
            return 1 if self.e_last > 0 else -1
        return 1 if self.w_cmd >= 0 else -1

    def start_search(self, t):
        """Lane lost: instead of standing still forever, turn in place towards the
        bend we were following to look for the lane again. Returns True while a
        search is active (the caller must not publish another command)."""
        if self.slalom is not None:
            return False
        if self.search is None and getattr(self, 'obs_avoid', None) is not None:
            # A block is in the pass zone: a search turn sweeps the robot towards
            # the blocks (run 154554). Stand still until the lane or the block is seen.
            self.stop()
            if t - getattr(self, 'search_block_log_t', -1e9) >= 2.0:
                self.search_block_log_t = t
                self.log(f'LANE_LOST near block at x={self.obs_avoid[0]:.2f} m - holding, '
                         f'no search turn')
            return True
        if self.search is None:
            rate = float(self.gp('lane_search_rate'))
            sweep = float(self.gp('lane_search_sweep'))
            if rate <= 0.01 or sweep <= 0.01:
                if not self.need_lane_confirm:
                    self.need_lane_confirm = True
                    self.raw_good_n = 0
                return False
            k = self.last_good_k
            d = self.search_direction()
            self.search = {'dir': d, 'dir0': d, 'acc': 0.0, 'signed': 0.0,
                           't': t, 'phase': 'turn',
                           'yaw0': float(self.yaw_un), 'yaw_start': float(self.yaw_un),
                           'turn_yaw0': float(self.yaw_un), 'turn_t0': t,
                           'pre_k': k, 'wait_until': 0.0, 'reversed': False,
                           'logged': False}
            self.need_lane_confirm = False
            self.raw_good_n = 0
            self.lane_hist = []
            self.lane_rej_t = 0.0
            self.lane_rel = []
            self.log(f'LANE_SEARCH: turning {"left" if d > 0 else "right"} to find the lane '
                     f'(s={self.s:.2f} m, k_last={k:+.2f})')
        self.search_step(t)
        return True

    def search_step(self, t):
        s = self.search
        if s is None:
            return
        if s['phase'] == 'hold':
            self.stop()
            return
        if self.lane is None or t - self.lane_t > .5:
            self.hold_search('camera stale')
            return
        s['t'] = t
        rate = float(self.gp('lane_search_rate'))
        sweep = float(self.gp('lane_search_sweep'))
        if s['phase'] == 'turn':
            w = s['dir'] * rate
            # Signed progress from the ORIGINAL search heading (bounded ±sweep).
            # abs() of the per-turn yaw counted rotation against the command and
            # allowed endless back-and-forth; the actual odometry yaw is used.
            yaw_now = float(self.yaw_un)
            dir0 = float(s.get('dir0', s['dir']))
            signed = wrap(yaw_now - float(s.get('yaw_start', s['yaw0']))) * dir0
            cmd_prog = float(s['dir']) * wrap(yaw_now - float(s.get('turn_yaw0', s['yaw0'])))
            s['max_turn'] = max(abs(signed), s.get('max_turn', 0.0))
            s['signed'] = signed
            s['acc'] = abs(signed)
            reached = ((s['dir'] == dir0 and signed >= sweep)
                       or (s['dir'] != dir0 and signed <= -sweep))
            dt_turn = t - float(s.get('turn_t0', s['t']))
            # Require continuing progress, including after a good initial turn.
            if cmd_prog >= s.get('progress', 0.0) + 0.05:
                s.update(progress=cmd_prog, progress_t=t)
            stall = t - s.get('progress_t', s['turn_t0']) >= float(self.gp('lane_search_stall_s'))
            timeout = dt_turn >= float(self.gp('lane_search_turn_timeout_s'))
            if reached:
                s['phase'] = 'wait'
                s['wait_until'] = t + float(self.gp('lane_search_wait'))
                self.stop()
                self.log(f'LANE_SEARCH: turned {signed:+.2f} rad from start (odom), waiting for lane')
            elif stall or timeout:
                why = 'no rotation progress' if stall else 'rotation timeout'
                self.hold_search(f'{why} (cmd={w:+.2f}, progress={cmd_prog:+.2f}, dt={dt_turn:.1f})')
            else:
                self.publish(float(self.gp('lane_search_speed')), w)
        else:
            self.stop()
            if t >= s['wait_until']:
                if not s['reversed']:
                    s['reversed'] = True
                    s['dir'] = -s['dir']
                    s.update(progress=0.0, progress_t=t)
                    self.raw_good_n = 0
                    s['turn_yaw0'] = float(self.yaw_un)
                    s['turn_t0'] = t
                    s['phase'] = 'turn'
                    self.log(f'LANE_SEARCH: trying {"left" if s["dir"] > 0 else "right"}')
                elif not s['logged']:
                    self.hold_search(f'lane not found at s={self.s:.2f} m')

    def hold_search(self, reason):
        self.search['phase'] = 'hold'
        self.raw_good_n = 0
        self.stop()
        self.log(f'LANE_SEARCH: {reason} - holding until disarm and new start')

    # ---------------------------------------------------------------- lane following
    def lane_follow(self, v_des, offset=0.0, allow_lost=True, look=None, profile=None):
        """pure pursuit on the lane centre; returns nothing (publishes cmd).
        offset: lateral offset of the target, ramped; profile(s_la): offset taken
        from a function of the look-ahead lane coordinate (construction blocks);
        look: a shorter look-ahead for tight manoeuvres."""
        t = self.now()
        if self.slalom is None and self.search is not None:
            self.search_step(t)
            return
        if self.lane is None or t - self.lane_t > .5:
            # Missing input is not evidence that the road has turned.
            self.raw_good_n = 0
            self.stop()
            return
        ok, conf = self.lane[:2]
        kappa = abs(self.lane[4])
        img_t = self.lane[12]
        slalom = self.slalom is not None
        measured = (not slalom and ok >= .5 and self.lane[5] >= .6
                    and (self.lane[7] >= .5 or self.lane[8] >= .5))
        # One boundary alone is a poor fit: far off (|e|) or strongly bent (|k|) it is
        # an extrapolated phantom lane (run 110013: e=+0.8, k=+0.8 with L0 R1 made the
        # robot cut the corner). Do not steer on it; crawl straight from the camera only.
        single = (self.lane[7] >= .5) != (self.lane[8] >= .5)
        e_lane = float(self.lane[2])
        k_lane = float(self.lane[4])
        # A one-edge fit with a real curve is clamped by perception to
        # one_edge_k_max=0.80 (the first left turn after the stop cell). The old
        # phantom rule capped every |k|>0.60 frame to 0.10 rad/s and crawl, so the
        # robot understeered off the road for ~35 s (114608). Confirm a bend only
        # when the same edge and curvature sign persist; a short jump/nonsense fit
        # (e > phantom_e_max) stays capped.
        sustained_bend = False
        if (not slalom and single and abs(e_lane) <= float(self.gp('phantom_e_max'))
                and abs(k_lane) > float(self.gp('phantom_k_max'))
                and abs(k_lane) <= float(self.gp('single_bend_k_max'))):
            sb = getattr(self, 'single_bend', None)
            key = (1 if self.lane[7] >= .5 else -1, 1 if k_lane >= 0.0 else -1)
            if sb is None or sb.get('key') != key or t - sb.get('last', -1e9) > float(self.gp('single_bend_gap_s')):
                sb = {'key': key, 't0': t, 'last': t, 'logged': False}
            else:
                sb['last'] = t
            self.single_bend = sb
            if t - sb['t0'] >= float(self.gp('single_bend_confirm_s')):
                sustained_bend = True
                if not sb['logged']:
                    sb['logged'] = True
                    self.log(f'LANE: single boundary bend confirmed e={e_lane:+.2f} '
                             f'k={k_lane:+.2f} - following at lane speed')
        else:
            self.single_bend = None
        phantom = (not slalom and single and not sustained_bend
                   and (abs(e_lane) > float(self.gp('phantom_e_max'))
                        or abs(k_lane) > float(self.gp('phantom_k_max'))))
        if phantom:
            measured = False
        slow_s = float(self.gp('lane_lost_slow_s'))
        stop_s = float(self.gp('lane_lost_stop_s'))
        self.lost_t = 0.0 if slalom else max(0., t - getattr(self, 'last_visual_t', -math.inf))
        bad_lane = (ok < .5 or self.lane[11] <= 0)
        if bad_lane or self.lost_t >= stop_s:
            if bad_lane:
                if self.lane_bad_t0 is None:
                    self.lane_bad_t0 = t
                bad_s = t - self.lane_bad_t0
            else:
                bad_s = self.lost_t
            # A single bad/odd frame must not start an in-place spin: stop and
            # require the bad state to persist `lane_lost_confirm_s` first.
            if (not slalom and bad_lane and bad_s < float(self.gp('lane_lost_confirm_s'))
                    and self.lost_t < stop_s):
                self.stop()
                return
            if not slalom:
                if not self.lost_reported:
                    self.lost_reported = True
                    Lr = '1' if self.lane[7] >= .5 else '0'
                    Rr = '1' if self.lane[8] >= .5 else '0'
                    self.log(f'LANE_LOST at s={self.s:.2f} m, searching '
                             f'(branch={"bad" if bad_lane else "lost_t"}, ok={ok:.2f}, '
                             f'conf={conf:.2f}, q={self.lane[5]:.2f}, L{Lr} R{Rr}, '
                             f'k={self.lane[4]:+.2f}, r={self.lane[11]:.2f}, '
                             f'lost_t={self.lost_t:.2f}, bad_s={bad_s:.2f})')
                if self.start_search(t):
                    return
            self.stop()
            if not self.lost_reported:
                self.lost_reported = True
                self.log(f'LANE_LOST at s={self.s:.2f} m, holding')
            return
        self.lane_bad_t0 = None
        if measured:
            self.lost_reported = False
            self.e_last = self.lane[2]
            if abs(self.lane[4]) >= .08:
                self.last_good_k = self.lane[4]
        reliable = (measured and self.lost_t <= slow_s and conf >= float(self.gp('conf_slow')))
        if not slalom and not reliable:
            # A carried lane (ok=1, quality 0.3) is still geometrically coherent
            # with odometry: slow to lane_hold_speed instead of a 0.07 m/s crawl
            # so a brief camera dropout does not turn into a stop.
            if ok >= .5 and self.lane is not None and len(self.lane) >= 13:
                v_des = min(v_des, float(self.gp('lane_hold_speed')))
            else:
                v_des = min(v_des, .07)
        if not allow_lost and not (measured or slalom):
            self.stop()
            return
        if kappa > 0.5:
            v_des = min(v_des, math.sqrt(float(self.gp('a_lat')) / kappa))
        # A tall narrow speed bump can stop the wheels briefly. With a low speed
        # target the PI trim needs seconds to build torque, so boost the target for
        # a moment before the stall guard may declare a real block.
        if (reliable and self.state == 'LANE' and profile is None and kappa < .5
                and not self.obs_block_present and v_des > .05
                and -.03 <= self.v_meas < .02 and not self.front_blocked()):
            if getattr(self, 'bump_t0', None) is None:
                self.bump_t0 = t
            elif t - self.bump_t0 >= float(self.gp('bump_boost_delay_s')):
                v_des = max(v_des, min(float(self.gp('v_cruise')), float(self.gp('bump_boost_speed'))))
        else:
            self.bump_t0 = None
        v = max(0.05, v_des)
        rate = float(self.gp('avoid_offset_rate'))
        if profile is None:
            self.offset += max(-rate, min(rate, offset - self.offset))
        xl = float(self.gp('look_x0')) + float(self.gp('look_k')) * v
        xl = min(float(self.gp('look_max')), max(float(self.gp('look_min')), xl))
        if look is not None:                      # a manoeuvre with its own short look-ahead
            xl = min(xl, float(look))
        # in a tight bend the look-ahead point must stay on the first quarter of
        # the arc: the chord cannot exceed the diameter
        r_lane = abs(self.lane[11])
        if r_lane < 1.0:
            xl = max(0.20, min(xl, 1.2 * r_lane))
        # pure pursuit target: the lane centre circle at the look-ahead distance
        st = arc_at((self.lane[9], self.lane[10], self.lane[11]), xl)
        if st is None:
            st = arc_at((self.lane[9], self.lane[10], self.lane[11]), 0.6 * xl)
        if st is None and abs(self.lane[2]) > xl:      # the lane is further aside than the look-ahead
            xl = min(0.8, abs(self.lane[2]) + 0.08)
            st = arc_at((self.lane[9], self.lane[10], self.lane[11]), xl)
        if st is None:
            self.stop()                           # the lane is further away than the look-ahead
            if not self.notarget_reported:
                self.notarget_reported = True
                self.log(f'NO_TARGET at s={self.s:.2f} m (lane e={self.lane[2]:+.2f} '
                         f'psi={self.lane[3]:+.2f} k={self.lane[4]:+.2f} r={self.lane[11]:.2f})')
            return
        px, py, tx, ty, nx, ny = st
        base_s = self.box_station() if (self.slalom is not None and not getattr(self, 'slalom_live', False)) else self.s
        if profile is None:
            off = self.offset
        else:
            off = profile(base_s + xl)
            if off is None:
                # No free gap between the expanded obstacles and lane edges:
                # stop instead of pushing a block or leaving the track.
                self.stop()
                if not getattr(self, 'slalom_blocked_reported', False):
                    self.slalom_blocked_reported = True
                    self.log(f'SLALOM: no safe gap at s={self.s:.2f} m '
                             f'row/gaps={getattr(self, "slalom_gap_info", None)} - holding')
                return
            self.slalom_blocked_reported = False
        x, y = self.to_current_frame(px + off * nx, py + off * ny, img_t)
        if profile is not None and self.slalom is not None \
                and not getattr(self, 'slalom_live', False) and self.gp('block_lidar_priority'):
            # Lidar tracks are relative to the current axle. Avoid applying
            # camera transport delay a second time to a fixed odometry line.
            _, ox, oy, yaw = self.odom
            f = self.slalom
            dx, dy = ox - f['px'], oy - f['py']
            lateral = -dx * math.sin(f['th']) + dy * math.cos(f['th'])
            theta = f['th'] - yaw
            x = xl * math.cos(theta) - (off - lateral) * math.sin(theta)
            y = xl * math.sin(theta) + (off - lateral) * math.cos(theta)
        L = math.hypot(x, y)
        if L < 1e-3:
            self.stop()
            return
        alpha = math.atan2(y, x)
        # Consistency guard: a circle fitted to a sharp bend seen ahead can be
        # extrapolated backwards to a robot standing on the straight before it,
        # giving a heading opposite to the bend (at the yellow stop cell a left
        # bend produced alpha<0 -> the robot turned right off the track). Do not
        # steer against a strong curvature; instead follow the curve itself.
        if profile is None and self.slalom is None:
            k_lane = float(self.lane[4])
            if abs(k_lane) > 0.25 and alpha * k_lane < 0.0:
                alpha = math.atan2(0.5 * k_lane * xl * xl, max(0.05, xl))
        # Steer on the commanded speed, not on the measured one. Right after the
        # braking-zone stop v_meas is ~0 for several frames; scaling steering with
        # it (and halving it again on low confidence / quality in dim light) made
        # the robot drive straight through the first corner instead of turning.
        # Run the pure-pursuit turn as soon as a lane target exists.
        w = 2.0 * v * math.sin(alpha) / L
        # Patch74: a single-edge fit (or a short odometry-carried hold) has its
        # curvature clamped by perception (one_edge_k_max=0.80). On a sustained
        # sharp bend that cap makes the robot run wide. Add a bounded lateral /
        # heading correction to stay on the lane centre; the global curvature
        # limits stay untouched (raising them broke the zigzag/boxes).
        ta_on = False
        if (not slalom and profile is None and not phantom
                and abs(float(self.lane[4])) >= float(self.gp('turn_assist_k_on'))
                and abs(e_lane) <= float(self.gp('phantom_e_max'))
                and (single or (not measured and self.lane[5] >= 0.25))):
            w_corr = (float(self.gp('turn_assist_e_gain')) * e_lane
                      + float(self.gp('turn_assist_psi_gain')) * float(self.lane[3]))
            w_cap = float(self.gp('turn_assist_w_max'))
            w_corr = max(-w_cap, min(w_cap, w_corr))
            w += w_corr
            ta_on = True
            if t - getattr(self, 'ta_log_t', -1e9) >= 1.0:
                self.ta_log_t = t
                self.log(f'LANE: turn assist k={float(self.lane[4]):+.2f} '
                         f'e={e_lane:+.2f} psi={float(self.lane[3]):+.2f} '
                         f'w_corr={w_corr:+.2f}')
        if (bool(self.gp('zigzag_assist_on')) and not slalom and profile is None
                and not phantom and single and not ta_on
                and abs(float(self.lane[4])) >= float(self.gp('zigzag_k_clamp'))
                and abs(e_lane) <= float(self.gp('zigzag_e_max'))
                and not self.lidar_block_ahead(float(self.gp('zigzag_block_x')))):
            w_add = math.copysign(float(self.gp('zigzag_w_add')), float(self.lane[4]))
            w_lim = float(self.gp('w_max'))
            w = max(-w_lim, min(w_lim, w + w_add))
            if t - getattr(self, 'zz_log_t', -1e9) >= 1.0:
                self.zz_log_t = t
                self.log(f'LANE: zigzag assist k={float(self.lane[4]):+.2f} '
                         f'e={e_lane:+.2f} w_add={w_add:+.2f}')
        if phantom:
            cap = float(self.gp('phantom_w_cap'))
            w = max(-cap, min(cap, w))
            self.phantom_n = getattr(self, 'phantom_n', 0) + 1
            if self.phantom_n % 10 == 1:
                self.log(f'LANE: single boundary e={self.lane[2]:+.2f} k={self.lane[4]:+.2f} '
                         f'- steering capped to {cap:.2f} rad/s, crawl')
        else:
            self.phantom_n = 0
        if profile is not None:
            self.prof_n = getattr(self, 'prof_n', 0) + 1
            if self.prof_n % 8 == 0:               # the slalom, step by step (twice a second)
                self.log(f'SLALOM s={self.s:.2f} trk=' + ' '.join(f'({k["s"]:.2f},{k["side"]:+.0f},eta{k.get("eta_road", k["eta"]):+.2f},'
                                                                 f'h{k.get("half", 0.10):.2f},{t - k["t"]:.1f}s)' for k in self.blocks_trk)
                         + f' off={off:+.3f} e={self.lane[2]:+.2f} psi={self.lane[3]:+.2f} '
                           f'tgt=({x:+.2f},{y:+.2f}) alpha={alpha:+.2f} w={w:+.2f}')
        shield = self.land[BEAM_X] if self.land else -1.0
        # patch77: a checker band nearer than the shield is the finish, not the barrier:
        # a running finish check must not be turned into HELD by the shield guard.
        cx_f = self.finish_band()[0]
        finish_first = (cx_f > 0.0 and cx_f < shield - 0.05
                        and (getattr(self, 'fin_enter', None) is not None or self.state == 'FINISH'))
        if (self.state in ('LANE', 'FINISH') and 0.0 < shield < float(self.gp('barrier_guard_range'))
                and not finish_first):
            # Even when the barrier station is skipped (barrier_on=false), a closed
            # barrier recognised by its striped panel must not be driven around/through.
            self.stop()
            self.log(f'BARRIER: confirmed striped shield at ~{shield:.2f} m - holding, no bypass')
            self.enter_held()
            return
        if self.front_blocked():
            self.stop()
            if profile is not None:
                # In the slalom the gap planner owns the path; the generic HELD
                # detour/back-off ignores the slalom row and used to loop
                # LANE->HELD->LANE forever (114608). Hold here until the gap
                # planner has a valid side; never start the old bypass loop.
                if not getattr(self, 'slalom_close_reported', False):
                    self.slalom_close_reported = True
                    self.log(f'SLALOM: obstacle too close at s={self.s:.2f} m - holding '
                             f'(no HELD bypass)')
                return
            self.slalom_close_reported = False
            if not self.emergency_reported:
                self.emergency_reported = True
                self.log(f'OBSTACLE_AHEAD at s={self.s:.2f} m')
            # No extra wait here: step_held() decides. A recognised barrier shield
            # is waited out; any other obstacle is passed after backing off.
            if self.state in ('LANE', 'BAR_APPROACH', 'BAR_PASS', 'FINISH'):
                self.enter_held()
            return
        self.slalom_close_reported = False
        self.emergency_reported = False
        self.blocked_t0 = None
        # Stall guard: command asks to go but the odometry shows the robot is not moving
        # (blocked wheel, obstacle or furniture). Stop instead of pushing forever and
        # winding the speed loop up. Do NOT drop into IDLE: hold/reassess (a recognised
        # barrier is waited out; any movable obstacle is passed) - see step_held().
        if v_des > 0.05 and self.v_meas < float(self.gp('stall_v_meas')) \
                and self.state in ('LANE', 'BAR_APPROACH', 'BAR_PASS', 'FINISH'):
            if getattr(self, 'stall_t0', None) is None:
                self.stall_t0 = t
            elif t - self.stall_t0 >= (float(self.gp('slalom_stall_s'))
                                       if profile is not None
                                       else float(self.gp('stall_s'))):
                self.stall_t0 = None
                self.stop()
                if profile is not None:
                    self.log(f'SLALOM: STALL at s={self.s:.2f} m: command v={v_des:.2f}, '
                             f'measured {self.v_meas:.2f} - holding (no HELD bypass)')
                    return
                self.log(f'STALL at s={self.s:.2f} m ({self.state}): command v={v_des:.2f}, '
                         f'measured {self.v_meas:.2f} - holding')
                self.enter_held()
                return
        else:
            self.stall_t0 = None
        self.publish(v, w)

    def recover(self):
        """The lane is lost and the robot has stopped. Standing still never brings the
        lane back, so: a step back (recover_back_m) while turning towards the side where
        the lane was last seen, then a pause for the camera; up to recover_tries times.
        Returns True while a step is under way (the command is published here)."""
        g = self.gp
        r = self.rec
        t = self.now()
        if self.odom is None:
            return False
        if r['phase'] is None:
            if r['n'] >= int(g('recover_tries')):
                return False
            r['phase'] = 'back'
            r['n'] += 1
            r['t'] = t
            r['p0'] = (self.odom[1], self.odom[2])
            r['w'] = float(g('recover_turn')) * (1.0 if self.e_last >= 0.0 else -1.0)
            self.log(f'LANE_LOST recovery {r["n"]}: back {float(g("recover_back_m")):.2f} m, turning '
                     f'towards the lane last seen (e={self.e_last:+.2f})')
        if r['phase'] == 'back':
            moved = math.hypot(self.odom[1] - r['p0'][0], self.odom[2] - r['p0'][1])
            if moved < float(g('recover_back_m')) and t - r['t'] < 6.0:
                self.publish(-float(g('recover_speed')), r['w'])
                return True
            r['phase'] = 'wait'
            r['t'] = t
        self.stop()                                  # standing still: let the camera look
        if t - r['t'] < float(g('recover_wait_s')):
            return True
        r['phase'] = None
        return True

    def quiet(self, dt=0.5):
        """the robot is not turning: the odometry course changed by less than
        park_turn_rate * dt over the last dt seconds."""
        if self.odom is None:
            return False
        yaw0 = None
        for rec in reversed(self.hist):
            if rec[0] <= self.odom[0] - dt:
                yaw0 = rec[3]
                break
        return yaw0 is not None and abs(wrap(self.odom[3] - yaw0)) < float(self.gp('park_turn_rate')) * dt

    def heading(self):
        """course from the odometry relative to the course at the start: 0 = along the
        start lane (the robot starts facing along it)."""
        return wrap(self.yaw_un - (self.yaw_ref or 0.0))

    # ---------------------------------------------------------------- main step
    def step(self):
        t = self.now()
        if self.search is not None:
            if self.search['phase'] == 'hold':
                self.stop()
                return
            if self.odom is None or t - self.odom_t > 0.6:
                self.hold_search('odometry stale')
                return
        if self.odom is None or t - self.odom_t > 0.6:
            self.stop()
            return
        if not self.armed:
            self.stop()
            if self.gp('start_mode') == 'auto' and t - self.t_launch >= float(self.gp('autostart_delay_s')):
                self.arm()
            return
        if self.start_pose is not None and not self.origin_sent:
            m = Float64MultiArray()
            m.data = [float(self.start_pose[1]), float(self.start_pose[2]), float(self.start_pose[3])]
            self.pub_origin.publish(m)
            self.origin_sent = True
        if self.state == 'WAIT_GREEN':
            self.stop()
            green_now = bool(self.light[0] == 3.0 and self.light[1] > 0.25)
            if green_now:
                self.green_t += 0.05
            else:
                self.green_t = 0.0
            # green_confirm_s=0.0 must still mean "wait for a confirmed green",
            # not "start while the light is red/off" (13:43 run bug).
            green_ok = green_now and self.green_t >= max(0.05, float(self.gp('green_confirm_s')))
            test_lane = (bool(self.gp('test_start_lane'))
                         and float(self.gp('test_start_s')) > 0.0)
            if green_ok or float(self.gp('s_start')) > 0.0 or test_lane:     # a zone test starts at once
                self.start_pose = self.odom
                self.last_xy = (self.odom[1], self.odom[2])
                self.yaw_ref = self.yaw_un
                self.last_visible_psi = 0.0
                self.t_run = self.now()
                self.brake_wait_t0 = None
                self.brake_timeout_logged = False
                self.lane_bad_t0 = None
                if test_lane:
                    self.s = float(self.gp('test_start_s'))
                    self.brake_done = True
                    # Fix the construction straight line immediately from the
                    # placement pose + initial camera lane offset. Obstacles hide
                    # the side lines, so the slalom must not depend on re-fitting
                    # the lane behind them (that caused LANE_LOST / wrong side).
                    _, ox, oy, yaw = self.odom
                    e0 = psi0 = 0.0
                    if (self.lane is not None and len(self.lane) >= 9
                            and self.lane[0] >= .5 and self.lane[5] >= .6
                            and self.lane[1] >= .35
                            and (self.lane[7] >= .5 or self.lane[8] >= .5)):
                        ec = float(self.gp('test_start_e_clip'))
                        e0 = max(-ec, min(ec, float(self.lane[2])))
                        # Use the real lane heading (yaw + psi), not the raw
                        # placement yaw: a hand-placed robot can be rotated ~0.2-0.4 rad
                        psi0 = float(self.lane[3])
                    th = wrap(yaw + psi0)
                    px = ox - e0 * math.sin(th)
                    py = oy + e0 * math.cos(th)
                    # Initial generous end; once the first block is confirmed the
                    # exact end is set to first_block + 1.0 + tail.
                    s_end = self.s + 6.0
                    self.slalom = {'t': self.now(), 'px': px, 'py': py,
                                   'th': th, 'k': 0.0, 'x0': ox, 'y0': oy,
                                   's0': self.s, 's_end': s_end}
                    self.block_layout = None
                    self.block_s0 = None
                    self.log(f'SLALOM: test line fixed at s={self.s:.2f} m '
                             f'(e0={e0:+.2f}, psi0={psi0:+.2f}, th={th:+.2f}) '
                             f'to s={s_end:.2f} m')
                    self.set_state('LANE')
                else:
                    self.s = float(self.gp('s_start'))
                    self.set_state('ACCEL')
        elif self.state == 'ACCEL':
            self.step_accel()
        elif self.state == 'BRAKE_HOLD':
            self.step_brake_hold()
        elif self.state == 'LANE':
            if self.level_end():
                self.stop()
                self.set_state('DONE')
            else:
                self.step_lane()
        elif self.state.startswith('PARK'):
            self.step_park()
        elif self.state.startswith('BAR'):
            self.step_barrier()
        elif self.state == 'FINISH':
            self.step_finish()
        elif self.state == 'HELD':
            self.step_held()
        elif self.state == 'DONE':
            self.stop()

    def straight_s(self):
        """Forward distance from the start pose along the initial heading (m),
        for logging where the robot really stopped in the brake zone."""
        if self.start_pose is None or self.odom is None:
            return self.s
        _, x0, y0, yaw0 = self.start_pose
        _, x, y, _ = self.odom
        return float((x - x0) * math.cos(yaw0) + (y - y0) * math.sin(yaw0))

    def camera_lane_ready(self, min_conf=None):
        """A real, fresh camera lane suitable for steering: quality >= 0.6
        (not the quality=0.5 held/stale prediction), at least one fitted
        boundary, plausible width."""
        g = self.gp
        lane = self.lane
        if lane is None or len(lane) < 13:
            return False
        if self.now() - self.lane_t > float(g('start_lane_max_age_s')):
            return False
        ok, conf, e, psi, k, q, width, okL, okR = lane[:9]
        if ok < .5 or q < .6 or (okL < .5 and okR < .5):
            return False
        lim = float(g('start_lane_min_conf')) if min_conf is None else float(min_conf)
        if conf < lim:
            return False
        if not (0.40 <= float(width) <= 1.10):
            return False
        return True

    def camera_lane_usable(self):
        """A fresh lane geometry good enough to steer in ACCEL without demanding
        a full q>=0.6 measurement every frame: either a q>=0.6 lane with a real
        boundary, or a q=0.5 prediction / odometry-carried lane (quality 0.3)."""
        g = self.gp
        lane = self.lane
        if lane is None or len(lane) < 13:
            return False
        if self.now() - self.lane_t > float(g('start_lane_max_age_s')):
            return False
        ok, conf, e, psi, k, q, width, okL, okR = lane[:9]
        if ok < .5:
            return False
        if not (0.40 <= float(width) <= 1.10):
            return False
        if q >= .6 and okL < .5 and okR < .5:
            return False
        if q < .3:
            return False
        return True

    def camera_pure_pursuit_w(self, v, look=None, use_curvature=True):
        """Steering toward the camera lane centre or None. use_curvature=False:
        start straight and centre only using the lane offset e and heading psi
        (no curvature), so a false single-edge curve at launch cannot swerve."""
        g = self.gp
        lane = self.lane
        if lane is None or len(lane) < 13:
            return None
        xl = float(g('look_x0')) + float(g('look_k')) * max(float(v), 0.05)
        xl = min(float(g('look_max')), max(float(g('look_min')), xl))
        if look is not None:
            xl = min(xl, float(look))
        if not use_curvature:
            e = float(lane[2])
            clip = float(g('start_e_clip'))
            if clip > 0.0:
                e = max(-clip, min(clip, e))
            # heading from a single boundary is unreliable at launch (run 110013 started
            # with psi +0.2 from one edge and turned 0.4 rad left before the stop cell)
            psi = float(lane[3]) if (lane[7] >= .5 and lane[8] >= .5) else 0.0
            y = e + psi * xl
            L = math.hypot(xl, y)
            if L < 1e-3:
                return None
            return 2.0 * max(float(v), 0.05) * math.sin(math.atan2(y, xl)) / L
        r_lane = abs(float(lane[11]))
        if r_lane < 1.0:
            xl = max(0.20, min(xl, 1.2 * r_lane))
        st = arc_at((lane[9], lane[10], lane[11]), xl)
        if st is None:
            st = arc_at((lane[9], lane[10], lane[11]), 0.6 * xl)
        if st is None:
            return None
        px, py, tx, ty, nx, ny = st
        x, y = self.to_current_frame(px, py, lane[12])
        L = math.hypot(x, y)
        if L < 1e-3:
            return None
        alpha = math.atan2(y, x)
        # Same guard as in lane_follow: never steer against a sharp bend when
        # the fitted circle is extrapolated back to the robot (after-stop
        # rollout at the yellow cell used to swerve right on a left bend).
        k_lane = float(lane[4])
        if abs(k_lane) > 0.25 and alpha * k_lane < 0.0:
            alpha = math.atan2(0.5 * k_lane * xl * xl, max(0.05, xl))
        return 2.0 * max(float(v), 0.05) * math.sin(alpha) / L

    def brake_visual_ok(self, d_cam):
        """Camera confirmation for the yellow-cell stop: either the yellow
        brake-zone landmark is seen or a solid lane with both boundaries was
        seen recently and the robot is close to its centre."""
        g = self.gp
        if d_cam > 0.0 and self.camera_lane_ready(min_conf=0.30):
            return True
        if self.now() - self.cam_both_t > float(g('brake_visual_max_age_s')):
            return False
        lane = self.lane
        if lane is None or len(lane) < 13 or self.now() - self.lane_t > 0.8:
            return False
        if lane[0] < .5 or (lane[7] < .5 and lane[8] < .5):
            return False
        return abs(float(lane[2])) <= float(g('brake_visual_max_e'))

    def solid_lane_recent(self, max_age):
        return (self.now() - self.cam_both_t) <= float(max_age)

    def enter_brake(self, rem, cam):
        t = self.now()
        self.brake = {'phase': 'brake', 't0': t, 'stop_n': 0, 't_hold': None,
                      's_trig': self.s, 'rem': rem, 'cam': cam,
                      'v_trig': self.v_meas}
        self.log(f'BRAKE: stop trigger at s={self.s:.2f} m (rem={rem:.2f} m, '
                 f'v={self.v_meas:.2f} m/s, cam={cam:.2f} m)')
        self.set_state('BRAKE_HOLD')

    def step_brake_hold(self):
        """Active stop in the yellow brake cell, then hold for brake_hold_s after
        the robot has really stopped (command 0 alone only slows it down)."""
        g = self.gp
        t = self.now()
        b = self.brake
        if not b:
            b = {'phase': 'hold', 't0': t, 't_hold': t}
            self.brake = b
        if b.get('phase') != 'hold':
            v = float(self.v_meas)
            # v_meas is a low-pass estimate; negative means the active brake has
            # already reversed the residual forward speed.
            if v <= float(g('brake_stop_v')):
                b['stop_n'] = b.get('stop_n', 0) + 1
            else:
                b['stop_n'] = 0
            if b.get('stop_n', 0) >= int(g('brake_stop_frames')) \
                    or t - b.get('t0', t) >= float(g('brake_max_s')):
                self.stop()
                b['phase'] = 'hold'
                b['t_hold'] = t
                s_now = self.straight_s()
                s_trig = b.get('s_trig', s_now)
                self.log(f'BRAKE: stopped at odom_s={s_now:.2f} m '
                         f'(trigger s={s_trig:.2f}, moved {s_now - s_trig:+.2f} m, '
                         f'v={v:.3f} m/s, cam={b.get("cam", -1.0):.2f} m)')
                return
            # Active braking: reverse command against the residual forward speed.
            self.publish(-float(g('brake_brake_speed')), 0.0)
            return
        self.stop()
        # Require CONTINUOUS fresh rest during the hold (review §46): signed
        # reverse motion also breaks rest (use abs), and stale/frozen odometry
        # cannot confirm a stop; any violation restarts the hold timer.
        odom_stale = (self.odom is None or self.odom_t is None
                      or self.now() - self.odom_t > 0.30)
        if odom_stale or abs(float(self.v_meas)) > float(g('brake_stop_v')):
            b['t_hold'] = t
            return
        if t - b.get('t_hold', t) >= float(g('brake_hold_s')):
            self.brake = {}
            if int(g('level')) == 0:
                self.log('LEVEL 0: the braking zone is done - end of the level, standing still')
                self.set_state('DONE')
            else:
                self.brake_done = True
                self.after_stop = {'yaw': self.yaw_un, 's0': self.straight_s(), 't0': self.now()}
                self.log(f'LANE: rolling out {float(g("after_stop_clear_m")):.2f} m after the stop')
                self.set_state('LANE')

    def step_accel(self):
        g = self.gp
        # Reset per-ACCEL lane dropout state when this state is entered.
        if getattr(self, 'accel_state_t', None) != self.t_state:
            self.accel_state_t = self.t_state
            self.accel_lane_seen = False
            self.accel_soft_t0 = None
            self.accel_soft_logged = False
            self.accel_lost_t0 = None
            self.accel_lost_logged = False
        d_stop = float(g('brake_target_s'))
        rem_odom = d_stop - self.s
        d_cam = self.land[BRAKE_X] if (self.land and len(self.land) >= 3) else -1.0
        rem = rem_odom
        if bool(g('brake_use_cam')) and 0.0 < d_cam < 1.5 and 0.4 < self.s < 4.0:
            rem_cam = d_cam + float(g('brake_cam_offset_m'))
            if abs(rem_cam - rem_odom) <= float(g('brake_cam_tolerance_m')):
                rem = min(rem, rem_cam)
        v = min(float(g('v_accel')),
                math.sqrt(max(0.0, 2.0 * float(g('brake_dec')) * max(0.0, rem))))
        if rem <= float(g('brake_lead_m')):
            if (not bool(g('brake_require_vision'))) or self.brake_visual_ok(d_cam):
                self.enter_brake(rem, d_cam)
                return
            # Odometry says "yellow cell" but the camera does not confirm a
            # solid lane / yellow zone: never stop blindly off the track.
            v = min(v, float(g('brake_wait_speed')))
            if self.brake_wait_t0 is None:
                self.brake_wait_t0 = self.now()
            if not self.brake_wait_logged:
                self.brake_wait_logged = True
                self.log(f'BRAKE: odom rem={rem:.2f} m but camera has no solid lane/yellow '
                         f'(cam={d_cam:.2f}) - slowing, not stopping blindly')
            if self.now() - self.brake_wait_t0 >= float(g('brake_confirm_timeout_s')):
                # Never wait at the cell forever: stop, report explicitly that E2
                # is not confirmed, and keep the zero command (user can STOP).
                self.stop()
                if not self.brake_timeout_logged:
                    self.brake_timeout_logged = True
                    self.log(f'BRAKE: camera confirmation timeout at s={self.s:.2f} m '
                             f'(cam={d_cam:.2f}) - holding, E2 not confirmed')
                return
        # Patch 10: steer on the camera lane centre (not a fixed initial yaw).
        # Patch45: a short visual dropout must not cause a stop/jerk on the start
        # straight. Use a full q>=0.6 camera lane at full speed, or a predicted /
        # odometry-carried lane at start_lane_soft_speed; only without any lane
        # geometry fall back to heading hold (start_lane_hold_speed) and stop
        # after the timeout. The never-seen guard keeps a wrong start pose safe.
        lane_ready = bool(g('start_follow_cam')) and self.camera_lane_ready()
        lane_usable = (bool(g('start_follow_cam')) and not lane_ready
                       and self.camera_lane_usable())
        w = None
        if lane_ready or lane_usable:
            v_lane = v if lane_ready else min(v, float(g('start_lane_soft_speed')))
            w = self.camera_pure_pursuit_w(
                v_lane, use_curvature=bool(g('start_use_curvature')))
            if w is not None:
                lim = float(g('accel_steer_limit'))
                w = max(-lim, min(lim, w))
                if lane_ready:
                    self.accel_lane_seen = True
                    self.accel_soft_t0 = None
                    self.accel_soft_logged = False
                    self.accel_lost_t0 = None
                    self.accel_lost_logged = False
                else:
                    v = v_lane
                    if not self.accel_soft_logged:
                        self.accel_soft_logged = True
                        self.log(f'ACCEL: predicted/carried lane used '
                                 f'(q={float(self.lane[5]):.1f}, conf={float(self.lane[1]):.2f}) '
                                 f'- steering at {v:.2f} m/s')
        if w is None:
            # No lane geometry at all: keep heading for a short loss if a real
            # lane was seen in this ACCEL, then stop; if never seen, stop after
            # start_lane_never_seen_stop_s (wrong placement / camera missing).
            self.accel_soft_t0 = None
            v = min(v, float(g('start_lane_hold_speed')))
            if self.accel_lost_t0 is None:
                self.accel_lost_t0 = self.now()
            lim_s = (float(g('start_lane_lost_stop_s')) if self.accel_lane_seen
                     else float(g('start_lane_never_seen_stop_s')))
            if self.now() - self.accel_lost_t0 >= lim_s:
                self.stop()
                if not self.accel_lost_logged:
                    self.accel_lost_logged = True
                    self.log('ACCEL: camera lane missing - holding for a visual lane')
                return
            w = -1.2 * self.heading()
        else:
            self.accel_lost_t0 = None
            self.accel_lost_logged = False
        w = max(-float(g('w_max')), min(float(g('w_max')), w))
        if self.front_blocked():
            self.stop()
            if not self.emergency_reported:
                self.emergency_reported = True
                self.log(f'OBSTACLE_AHEAD at s={self.s:.2f} m (accel)')
            self.enter_held()
            return
        self.emergency_reported = False
        self.publish(v, w)

    def obstacle_raw(self, x_lo=0.05, x_hi=1.0, half_y=0.32):
        """Nearest narrow lidar cluster in the lane corridor ahead, measured at the
        centre between its two end points (a box face midpoint): (x, y, width) in
        the robot frame, or None."""
        g = self.gp
        best = None
        for i, (b, r, w, n) in enumerate(self.obs):
            if n < 3 or w >= float(g('obstacle_max_width')) \
                    or w < float(g('obstacle_min_width')):
                continue
            if i < len(self.obs_mid):
                b1, r1, b2, r2 = self.obs_mid[i]
                x = 0.5 * (r1 * math.cos(b1) + r2 * math.cos(b2))
                y = 0.5 * (r1 * math.sin(b1) + r2 * math.sin(b2))
            else:
                x, y = r * math.cos(b), r * math.sin(b)
            if not self.in_lane_path(x, y, w):
                continue
            if x_lo < x < x_hi and abs(y) < half_y:
                if best is None or x < best[0]:
                    best = (x, y, float(w))
        return best

    def obstacle_info(self, x_lo=0.05, x_hi=1.0, half_y=0.32):
        """Lidar obstacle in the corridor with the width and centre smoothed
        across scans: one block gives 0.04..0.28 m width on single scans, too
        noisy to choose the pass offset from one frame.  Returns dict x, y, w."""
        g = self.gp
        raw = self.obstacle_raw(x_lo, x_hi, half_y)
        t = self.now()
        trk = getattr(self, 'obs_trk', None)
        if raw is None:
            if trk is not None and t - trk.get('seen', -1e9) > 0.35:
                self.obs_trk = None
            return None
        w = min(float(g('obstacle_width_max')),
                max(float(g('obstacle_width_min')), raw[2]))
        # Same obstacle only: between scans it moves by the robot step (< 0.05 m);
        # a jump in x or y means another block (blocks stand ~0.5 m apart).
        if (trk is not None and t - trk.get('t', -1e9) < 0.55
                and abs(trk['x'] - raw[0]) < 0.18 and abs(trk['y'] - raw[1]) < 0.15):
            if self.obs_n != trk.get('n'):
                a = float(g('obstacle_width_alpha'))
                trk['x'] = (1.0 - a) * trk['x'] + a * raw[0]
                trk['y'] = (1.0 - a) * trk['y'] + a * raw[1]
                trk['w'] = (1.0 - a) * trk['w'] + a * w
                trk['n'] = self.obs_n
            trk['t'] = t
            trk['seen'] = t
        else:
            trk = {'x': raw[0], 'y': raw[1], 'w': w, 't': t, 'seen': t,
                   'n': self.obs_n}
            self.obs_trk = trk
        return {'x': trk['x'], 'y': trk['y'], 'w': trk['w']}

    def lane_geometry(self):
        """Lane lateral offset e (+ = lane centre left of the robot) and heading
        psi (+ = lane heads left), or (0, 0) when the current lane is not valid."""
        if self.lane is not None and len(self.lane) >= 7 and self.lane[0] >= 0.5 \
                and self.lane[5] >= 0.5:
            return float(self.lane[2]), float(self.lane[3])
        return 0.0, 0.0

    def lane_half_width(self):
        w = float(self.gp('obstacle_lane_width_fallback'))
        if self.lane is not None and len(self.lane) >= 7 \
                and 0.40 <= float(self.lane[6]) <= 1.10:
            w = float(self.lane[6])
        return 0.5 * w

    def lane_y_of(self, o):
        """Obstacle lateral position in the lane frame (+ = left of lane centre)."""
        e_lane, psi = self.lane_geometry()
        return o['y'] - (e_lane + psi * o['x'])

    def obstacle_in_path(self, o):
        g = self.gp
        hw = 0.5 * o['w']
        return abs(self.lane_y_of(o)) - hw < float(g('robot_half_width')) \
            + float(g('obstacle_margin')) + 0.02

    def pass_offset(self, side, o=None):
        """Lateral lane offset (+ left) to pass the obstacle on `side` (+1 left,
        -1 right): obstacle edge + robot half-width + margin, clamped so the
        robot stays inside the lane."""
        g = self.gp
        if o is not None:
            hw = 0.5 * o['w']
            off = self.lane_y_of(o) + side * (hw + float(g('robot_half_width'))
                                              + float(g('obstacle_margin')))
        else:
            # no measurement: assume a centred default-width block
            off = side * (0.5 * float(g('obstacle_width_default'))
                          + float(g('robot_half_width')) + float(g('obstacle_margin')))
        lim = max(0.05, min(float(g('obstacle_max_offset')),
                            self.lane_half_width() - float(g('robot_half_width'))
                            - float(g('obstacle_lane_margin'))))
        if abs(off) > lim:
            off = side * lim
        return off

    def lidar_free_side(self):
        """Side with more free lidar space around the robot when the obstacle
        lateral position is not known: +1 left, -1 right."""
        left = right = 2.0
        for b, r, w, n in self.obs:
            if n < 3 or w >= 0.55:
                continue
            x, y = r * math.cos(b), r * math.sin(b)
            if -0.2 < x < 0.9:
                if y > 0.02:
                    left = min(left, r)
                elif y < -0.02:
                    right = min(right, r)
        return 1.0 if left >= right else -1.0

    def choose_side(self, o=None):
        """Pass side: +1 = left offset, -1 = right offset.  Take the side with
        more free lane space around the obstacle; if the obstacle is (nearly)
        centred or unknown, use the free lidar space."""
        if o is None:
            o = self.obstacle_info(-0.25, 1.0, 0.32)
        if o is not None:
            hw = 0.5 * o['w']
            yl = self.lane_y_of(o)
            half = self.lane_half_width()
            left_free = half - (yl + hw)
            right_free = half + (yl - hw)
            if abs(left_free - right_free) > 0.02:
                return 1.0 if left_free > right_free else -1.0
        return self.lidar_free_side()

    def free_side(self):
        """Side to pass the current obstacle on (+1 left, -1 right)."""
        return self.choose_side()

    def lane_obstacle_info(self, x_lo=0.05, x_hi=1.0):
        """Nearest lidar obstacle in the lane corridor ahead: (x, y, width) with
        the smoothed width; None when the corridor is clear."""
        o = self.obstacle_info(x_lo, x_hi, 0.32)
        return (o['x'], o['y'], o['w']) if o is not None else None

    def lane_obstacle(self):
        o = self.lane_obstacle_info()
        return o[0] if o is not None else None

    def block_face(self, i, b, r, w):
        """Endpoints in base_link. With no face, centre a conservative span on the return."""
        if i < len(self.obs_mid):
            b1, r1, b2, r2 = self.obs_mid[i]
            if min(r1, r2) > 0 and all(map(math.isfinite, (b1, r1, b2, r2))):
                return ((r1 * math.cos(b1), r1 * math.sin(b1)),
                        (r2 * math.cos(b2), r2 * math.sin(b2)))
        x, y = r * math.cos(b), r * math.sin(b)
        return (x, y - w * 0.5), (x, y + w * 0.5)

    def dr_update(self, stamp, vx, wz):
        """patch60: pose for BlockPass from wheel speed and gyro only. The EKF position
        slid by 1-2 m while the robot stood still (runs 174425, 174731)."""
        h = getattr(self, 'dr_hist', None)
        if not h:
            self.dr_hist = [(stamp, 0.0, 0.0, 0.0)]
            return
        t0, x, y, th = h[-1]
        dt = stamp - t0
        if dt <= 0.0:
            return
        if dt <= 0.5 and not (abs(vx) < 0.02 and abs(wz) < 0.10):   # standing: gyro bias only
            mid = th + 0.5 * wz * dt
            x, y, th = x + vx * dt * math.cos(mid), y + vx * dt * math.sin(mid), th + wz * dt
        h.append((stamp, x, y, th))
        del h[:-600]

    def dr_at(self, t=None):
        """(x, y, yaw) at time t, or the latest."""
        if t is not None:
            for rec in reversed(self.dr_hist):
                if rec[0] <= t:
                    return rec[1:4]
        return self.dr_hist[-1][1:4]

    def reset_pass(self):
        self.bp = BlockPass()
        self.pass_on = False
        self.pass_wait = None
        self.pass_stall_t = None
        self.pass_log_t = 0.0

    def pass_faces(self):
        return [self.block_face(i, b, r, w) + (int(n),) for i, (b, r, w, n) in enumerate(self.obs)]

    def step_pass(self):
        """Drive past the construction blocks along the measured gap. True: motion handled.
        A stop here is never latched: the plan is made again from every new reading."""
        t = self.now()
        if self.odom is None:
            return False
        lane_ok = (self.lane is not None and t - self.lane_t < 0.4 and self.lane[0] >= .5
                   and self.lane[5] >= .6)
        # Patch74: never start a fresh obstacle pass while the camera lane is
        # not measured. On the sharp turn after the boxes (142525) a fresh weak
        # block_sides detection (n=3/1, a spectator/chair beside the track) took
        # the steering away from the carried lane and drove the robot off-road.
        # An already running pass may finish on its tracked box.
        if not lane_ok and not self.pass_on:
            return False
        lane_k = 0.0
        if lane_ok and (self.lane[7] >= .5 or self.lane[8] >= .5):
            kk = float(self.lane[4])
            if 0.15 <= abs(kk) <= 1.5:
                lane_k = kk
        res, done = self.bp.plan(t, self.dr_at(), lane_ok, lane_k)
        if done:
            self.log(f'PASS: box behind, lane_ok={int(lane_ok)}')
        if res is None:
            if self.pass_on:
                # back to the camera lane with clean loss timers
                self.pass_on = False
                self.pass_stall_t = None
                self.offset = 0.0
                self.lost_t = 0.0
                self.lane_bad_t0 = None
                self.lost_reported = False
                self.stall_t0 = None
            risk = self.block_brake_risk()
            if risk is None:
                # an unmeasured box: wait where the camera still sees the road before it
                for (x1, y1), (x2, y2), n in self.pass_faces():
                    if n >= 4 and 0.10 <= math.hypot(x1 - x2, y1 - y2) <= 0.32                             and 0.0 < min(x1, x2) < 0.42 and min(y1, y2) < 0.13 and max(y1, y2) > -0.13:
                        risk = (min(x1, x2), 0.42)
                        break
            if risk is None:
                self.pass_wait = None
                return False
            self.stop()
            if self.pass_wait is None or t - self.pass_wait >= 2.0:
                self.pass_wait = t
                self.log(f'PASS: box {risk[0]:.2f} m ahead, road beside it not measured - waiting')
            return True
        self.pass_on = True
        self.search = None
        tx, ty, k = res
        if tx < 0.12 or math.hypot(tx, ty) < 0.20:
            # A preview point behind/under the nose must never spin the robot
            # after a passed box; continue straight until PASS hands over.
            tx, ty = max(0.25, float(self.bp.LOOK)), 0.0
        faces = self.pass_faces()
        if not self.obs_scan_fresh():
            v = w = 0.0
        else:
            v, w = self.bp.steer(tx, ty, faces)
        x, y = self.bp.to_robot(self.dr_at(), k['x'], k['y'])
        if k['logged'] != k['side'] or t - self.pass_log_t >= 1.0:
            k['logged'] = k['side']
            self.pass_log_t = t
            self.log(f'PASS: box x={x:.2f} y={y:+.2f} left={k["DL"]:.2f} right={k["DR"]:.2f} '
                     f'({k["src"]}, n={len(k["dL"])}/{len(k["dR"])}) -> '
                     f'{"left" if k["side"] > 0 else "right"} gap={k["gap"]:.2f} '
                     f'target=({tx:.2f},{ty:+.2f}) v={v:.2f} w={w:+.2f}'
                     + ('' if v > 0 else ' HOLD'))
        if v <= 0.0:
            self.pass_stall_t = None
            self.stop()
            return True
        # wheels commanded but no motion: release the drive instead of pushing
        if self.v_meas < 0.02:
            if self.pass_stall_t is None:
                self.pass_stall_t = t
            elif t - self.pass_stall_t > 4.0:
                if t - self.pass_stall_t < 4.1:
                    self.log('PASS: STALL 4 s - pause 1 s')
                if t - self.pass_stall_t > 5.0:
                    self.pass_stall_t = None
                self.stop()
                return True
        else:
            self.pass_stall_t = None
        self.publish(v, w)
        return True

    def block_brake_risk(self):
        """Independent of visual lane fit. Distances from base_link, not the bumper."""
        g = self.gp
        front = 0.5 * float(g('robot_length'))
        speed = max(0.0, self.v_meas, self.v_cmd)
        stop_x = max(float(g('emergency_range')), front + float(g('avoid_stop_reserve_m'))
                     + speed * float(g('avoid_reaction_s')))
        half = float(g('robot_half_width')) + float(g('obstacle_margin'))
        for i, (b, r, w, n) in enumerate(self.obs):
            if w < float(g('emergency_min_width')) or n < 3:
                continue
            (x1, y1), (x2, y2) = self.block_face(i, b, r, w)
            x, y = r * math.cos(b), r * math.sin(b)
            near = min(x, x1, x2)
            if (max(x, x1, x2) > 0 and near <= stop_x
                    and min(y1, y2, y) <= half and max(y1, y2, y) >= -half):
                return near, stop_x
        return None

    def obstacle_offset_live(self):
        """Plan a lane-normal offset for the closest row of lidar faces."""
        g = self.gp
        t = self.now()
        self.obs_avoid = None
        self.obs_reverse_req = None
        self.obs_eval_valid = False
        self.obs_plan_ok = False
        self.obs_block_close = False
        self.obs_block_present = False
        self.obs_new_scan = False
        if self.lane is None or len(self.lane) < 13 or self.lane[0] < .5 \
                or self.lane[5] < .3 or self.odom is None:
            return 0.0
        obs_rx = getattr(self, 'obs_rx_t', None)
        max_age = float(g('avoid_scan_max_age_s'))
        fresh_obs = obs_rx is None or (t - obs_rx <= max_age)
        self.obs_eval_valid = bool(fresh_obs)
        obs_n = int(getattr(self, 'obs_n', 0))
        new_scan = bool(fresh_obs and obs_n != getattr(self, '_obs_eval_n', -1))
        if new_scan:
            self._obs_eval_n = obs_n
            self._obs_eval_t = t
        self.obs_new_scan = new_scan
        eval_t = getattr(self, '_obs_eval_t', None) if fresh_obs else None
        circle = (self.lane[9], self.lane[10], self.lane[11])
        e, psi = self.lane[2], self.lane[3]

        def lane_eta(x, y):
            # Signed normal displacement from the same circle used by lane_follow.
            # Positive is left. Vehicle-frame y is NOT a lane offset on a bend.
            cx, cy, radius = circle
            if radius > 0.05 and abs(cy) > 1e-6:
                return (1.0 if cy > 0 else -1.0) * (radius - math.hypot(x - cx, y - cy))
            return y * math.cos(psi) - x * math.sin(psi) - e

        items = []
        min_n = int(g('block_min_points'))
        for i, (b, r, w, n) in enumerate(self.obs):
            if int(n) < min_n or not (0.05 <= float(w) <= 0.45):
                continue
            (x1, y1), (x2, y2) = self.block_face(i, b, r, w)
            x, y = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            if not (0.0 < x < 1.15) or abs(y) > 0.60:
                continue
            eta1, eta2 = lane_eta(x1, y1), lane_eta(x2, y2)
            eta_near = lane_eta(r * math.cos(b), r * math.sin(b))
            low, high = min(eta1, eta2, eta_near), max(eta1, eta2, eta_near)
            eta = 0.5 * (low + high)
            hw = max(float(g('block_half_width')), 0.5 * (high - low))
            if abs(eta) - hw > self.lane_half_width():
                continue
            # A wide face can intrude into the lane even if its centre is outside
            # the old straight-ahead gate. Keep the interval actually in our path.
            if not self.in_lane_path(x, y, w) and abs(eta) - hw > float(g('robot_half_width')):
                continue
            items.append((x, y, eta, hw, min(x1, x2, r * math.cos(b))))
        items.sort(key=lambda it: it[0])
        _, ox, oy, yaw = self.odom
        cs, sn = math.cos(yaw), math.sin(yaw)
        prev_side = self.obs_pass_side
        face = self.obs_face_world
        same_block = False
        if prev_side and face is not None:
            # Associate by position, not merely by shrinking range. Do not
            # transfer a locked side to the next box when it comes into view.
            dx, dy = face[0] - ox, face[1] - oy
            pred_x, pred_y = cs * dx + sn * dy, -sn * dx + cs * dy
            match = min(items, key=lambda it: math.hypot(it[0] - pred_x, it[1] - pred_y),
                        default=None)
            if (match is not None and math.hypot(match[0] - pred_x, match[1] - pred_y) <= 0.20
                    and match[0] <= items[0][0] + 0.20):
                same_block = True
                items.remove(match)
                items.insert(0, match)
            elif (pred_x > -(0.5 * float(g('robot_length')) + float(g('block_half_width')))
                  and (pred_x <= float(g('avoid_reverse_close_m')) or t - self.obs_face_seen < 0.35)
                  and (not items or items[0][0] > pred_x + 0.20)):
                # The next row must not pull the rear corner into this box.
                self.obs_block_present = True
                self.obs_avoid = (round(pred_x, 2), 0.0, int(prev_side), self.obs_hold_off)
                self.obs_plan_since = None
                self.obs_plan_side = 0.0
                # A missing return is not proof of an open corridor.
                half_gap = (float(g('robot_half_width')) + float(g('block_half_width'))
                            + float(g('obstacle_margin')))
                if 0 < pred_x <= float(g('avoid_reverse_close_m')) and abs(pred_y) < half_gap:
                    self.obs_reverse_req = (round(pred_x, 2), 0.0, 'clamp')
                return self.obs_hold_off
        if not items:
            self.obs_pass_side = self.obs_hold_off = 0.0
            self.obs_face_seen = self.obs_face_world = None
            self.obs_plan_side = 0.0
            self.obs_plan_since = None
            self.obs_pivot_failed = False
            return 0.0
        xc, yc, eta, hw, near_x = items[0]
        if not same_block:
            self.obs_avoid_logged = None
            self.obs_plan_side = 0.0
            self.obs_plan_since = None
        if new_scan:
            self.obs_face_seen = t
            self.obs_face_world = (ox + cs * xc - sn * yc, oy + sn * xc + cs * yc)
        need = hw + float(g('robot_half_width')) + float(g('obstacle_margin'))
        # Only fall back to nominal width when the measurement is unavailable.
        lim = max(0.0, self.lane_half_width() - float(g('robot_half_width'))
                  - float(g('obstacle_lane_margin')))
        self.obs_block_present = True
        okL, okR = self.lane[7] >= .5, self.lane[8] >= .5
        hyst = float(g('avoid_side_hyst'))
        weak = False
        if same_block:
            side = prev_side
        elif eta > hyst:
            side = -1.0           # block left -> pass right
        elif eta < -hyst:
            side = 1.0            # block right -> pass left
        else:
            side = 0.0
            # missing boundary hints where the block/lane edge is hidden
            if okL and not okR:
                side = 1.0
            elif okR and not okL:
                side = -1.0
            if side == 0.0:
                # No lane hint: take the side from the current lidar scan, never
                # from an earlier block (positions change between runs).
                side = self.lidar_free_side()
                weak = True
        side = 1.0 if side > 0 else -1.0
        desired = eta + side * need
        # Offset is capped well inside the lane (run 154554: +-0.24 pushed the lane
        # boundaries out of the camera view and the lane was lost).
        cap = min(lim, float(g('avoid_offset_max')))
        # If the current side would be clamped while the other side fits,
        # switch instead of preserving a side that geometrically overlaps the
        # block (review §42, eta=+0.05 case).
        other = eta - side * need
        clamped = False
        if abs(desired) > cap + 1e-6:
            if abs(other) <= cap + 1e-6 and not same_block:
                side = -side
                desired = other
            else:
                clamped = True
        # Plan around the nearest row only. A staggered block half a metre
        # farther on needs a different offset later, not one offset for both.
        if bool(g('avoid_clearance_on')):
            row = [(it[2], it[3]) for it in items if abs(it[0] - xc) <= 0.20]
            pick = self.clearance_pick(row, cap, lim, side)
            clamped = pick is None
            # A tentative, bounded target at long range is not a feasible pass.
            off = side * cap if clamped else pick
        else:
            off = side * cap if not clamped else max(-cap, min(cap, desired))
        flipped = same_block and side != prev_side
        self.obs_pass_side = side
        self.obs_hold_off = off
        self.obs_avoid = (round(xc, 2), round(eta, 2), int(side), round(off, 2))
        prev = getattr(self, 'obs_avoid_logged', None)
        if prev is None or abs(xc - prev[0]) > 0.15 or abs(eta - prev[1]) > 0.08 \
                or side != prev[2]:
            self.log(f'AVOID: block ~{xc:.2f} m eta={eta:+.2f} -> pass '
                     f'{"left" if side > 0 else "right"} offset={off:+.2f} '
                     f'near={near_x:.2f} half={hw:.2f} cap={cap:.2f} '
                     f'locked={int(same_block)} fits={int(not clamped)}')
            self.obs_avoid_logged = (xc, eta, side)
        # "Understood how to drive": a feasible side (not clamped) held without
        # flips across distinct lidar scans spanning avoid_side_confirm_s.
        # Repeated ticks on the SAME scan must not advance the confirmation.
        feasible = not clamped
        if new_scan:
            if feasible and not flipped:
                if side != self.obs_plan_side or self.obs_plan_since is None:
                    self.obs_plan_side = side
                    self.obs_plan_since = t
            else:
                self.obs_plan_side = side if feasible else 0.0
                self.obs_plan_since = t if feasible else None
        self.obs_block_close = near_x <= float(g('avoid_reverse_close_m'))
        self.obs_plan_ok = (feasible and not flipped and fresh_obs
                            and eval_t is not None
                            and self.obs_plan_side == side
                            and self.obs_plan_since is not None
                            and (eval_t - self.obs_plan_since)
                            >= float(g('avoid_side_confirm_s')))
        if self.obs_plan_ok:
            self.obs_pivot_failed = False
        if bool(g('avoid_reverse_on')) and self.obs_block_close \
                and not self.obs_plan_ok and fresh_obs:
            why = 'clamp' if clamped else ('flip' if flipped else
                                           ('weak' if weak else 'unstable'))
            self.obs_reverse_req = (round(xc, 2), round(eta, 2), why)
        return off

    def reverse_clearance(self):
        """Free distance (m) behind the chassis rear before a lidar cluster in
        the corridor behind stops a reverse."""
        g = self.gp
        best = 9.99
        hw = float(g('robot_half_width')) + float(g('obstacle_margin')) + 0.02
        rear = (0.5 * float(g('robot_length'))
                + float(g('avoid_reverse_rear_margin')))
        for (b, r, w, n) in self.obs:
            if int(n) < 3 or float(w) < 0.04 or float(w) > 0.55:
                continue
            x, y = float(r) * math.cos(b), float(r) * math.sin(b)
            if x > -0.02:
                continue
            if abs(y) > hw + 0.5 * min(float(w), 0.35):
                continue
            best = min(best, max(0.0, -x - rear))
        return best

    def start_obs_reverse(self, req):
        """Start a smooth straight reverse until a stable pass side is found."""
        g = self.gp
        if not bool(g('avoid_reverse_on')) or self.odom is None:
            return False
        self.obs_rev = {'p0': (self.odom[1], self.odom[2]),
                        'yaw0': float(self.odom[3]),
                        't0': self.now(), 'phase': 'back', 't_settle': 0.0,
                        'no_block_since': None}
        self.obs_unresolved = None
        self.obs_avoid_logged = None
        self.log(f'AVOID: block ~{req[0]:.2f} m eta={req[1]:+.2f} ({req[2]}) close/unsure '
                 f'- rolling back until pass side is clear '
                 f'(max {float(g("avoid_reverse_max_m")):.2f} m)')
        return True

    def step_obs_reverse(self):
        """Keep rolling slowly backward while the pass side stays unclear; stop
        as soon as a stable feasible side appears (or hold if none appears)."""
        g = self.gp
        r = self.obs_rev
        t = self.now()
        if r['phase'] == 'settle':
            if t - r['t_settle'] < float(g('avoid_reverse_settle_s')):
                self.stop()
                return
            self.obs_rev = None
            self.obs_reverse_req = None
            self.obs_avoid_logged = None
            self.log(f'AVOID: pass side decided after backing {r.get("moved", 0.0):.2f} m '
                     f'({r.get("why", "")}) - resuming')
            return
        # Re-evaluate the block every tick while rolling back.
        self.obstacle_offset_live()
        valid = bool(getattr(self, 'obs_eval_valid', False))
        plan_ok = bool(getattr(self, 'obs_plan_ok', False))
        present = bool(getattr(self, 'obs_block_present', False))
        progress = 0.0
        if self.odom is not None:
            dx = self.odom[1] - r['p0'][0]
            dy = self.odom[2] - r['p0'][1]
            yaw0 = float(r.get('yaw0', self.odom[3]))
            # signed backward progress along the initial heading
            progress = -(math.cos(yaw0) * dx + math.sin(yaw0) * dy)
        if valid and plan_ok \
                and max(0.0, progress) >= float(g('avoid_reverse_min_back_m')):
            self.stop()
            r.update(phase='settle', t_settle=t, moved=max(0.0, progress),
                     why='plan ready')
            self.log(f'AVOID: rolled back {max(0.0, progress):.2f} m - pass side stable')
            return
        if valid and not present:
            # One missed/frozen lidar scan must not end the reverse: require
            # distinct absent scans spanning avoid_reverse_lost_confirm_s.
            if getattr(self, 'obs_new_scan', False):
                if r.get('no_block_since') is None:
                    r['no_block_since'] = t
                r['no_block_last_t'] = t
                r['no_block_scans'] = int(r.get('no_block_scans', 0)) + 1
            if (r.get('no_block_since') is not None
                    and int(r.get('no_block_scans', 0)) >= 2
                    and float(r.get('no_block_last_t', t))
                    - float(r['no_block_since'])
                    >= float(g('avoid_reverse_lost_confirm_s'))):
                self.stop()
                r.update(phase='settle', t_settle=t, moved=max(0.0, progress),
                         why='block out of scan')
                self.log(f'AVOID: rolled back {max(0.0, progress):.2f} m - '
                         f'block no longer in scan')
                return
        else:
            r['no_block_since'] = None
            r['no_block_last_t'] = None
            r['no_block_scans'] = 0
        if progress >= float(g('avoid_reverse_max_m')) \
                or t - r['t0'] >= float(g('avoid_reverse_max_s')):
            self.hold_obs_unresolved(t, progress, locked=True)
            av = getattr(self, 'obs_avoid', None)
            self.log(f'AVOID_UNRESOLVED: rolled back {progress:.2f} m in {t - r["t0"]:.1f} s '
                     f'but no stable pass side (x={av[0] if av else -1:.2f} m, '
                     f'eta={av[1] if av else 0.0:+.2f}, side={av[2] if av else 0}) - holding')
            return
        if t - r['t0'] >= float(g('avoid_reverse_stall_s')) \
                and progress < float(g('avoid_reverse_min_progress_m')):
            self.hold_obs_unresolved(t, progress, locked=True)
            self.log(f'AVOID_UNRESOLVED: reverse command gave no backward progress '
                     f'(signed {progress:+.2f} m in {t - r["t0"]:.1f} s) - holding')
            return
        clear = self.reverse_clearance()
        if clear <= 0.03:
            self.hold_obs_unresolved(t, progress, locked=True)
            self.log(f'AVOID_UNRESOLVED: rear blocked (clear {clear:.2f} m) - '
                     f'not reversing, holding')
            return
        if not valid:
            # Lidar/lane not fresh: do not reverse blind, wait at standstill.
            self.stop()
            return
        if getattr(self, 'odom_t', None) is not None and t - self.odom_t > 0.5:
            self.stop()
            return
        self.publish(-abs(float(g('avoid_reverse_speed'))), 0.0)

    def hold_obs_unresolved(self, t, moved, locked=False):
        """Enter a safe standstill and drop any stale pass plan."""
        self.stop()
        self.obs_rev = None
        self.obs_unresolved = {'t': t, 'last_log': t, 'moved': moved,
                               'absent_since': None, 'absent_last_t': None,
                               'absent_scans': 0, 'locked': bool(locked)}
        self.obs_plan_since = None
        self.obs_plan_side = 0.0
        self.obs_plan_ok = False
        self.obs_reverse_req = None

    def forward_bypass_ok(self):
        """Drive forward at crawl speed with the lateral pass offset when the
        block is ahead (not under the nose), the lane is seen and the offset
        moves the robot away from the block side (no in-place turn needed)."""
        g = self.gp
        av = getattr(self, 'obs_avoid', None)
        req = getattr(self, 'obs_reverse_req', None)
        if not bool(g('avoid_forward_bypass')) or av is None or req is None:
            return False
        xc, eta, _side, off = av
        if req[2] == 'clamp' or abs(off) < 0.03 or off * eta >= 0.0:
            return False
        if xc < 0.12 or self.lane is None or self.lane[0] < 0.5:
            return False
        return True

    def clearance_pick(self, faces, cap, lane_limit, side):
        """Choose the largest minimum margin on the selected side of the nearest box.

        All lateral coordinates are distances normal to the lane. Each lidar
        interval is enlarged by the chassis half-width and required separation.
        """
        pad = float(self.gp('robot_half_width')) + float(self.gp('obstacle_margin'))
        intervals = [(eta - half - pad, eta + half + pad) for eta, half in faces]
        lo, hi = intervals[0]
        # Never change an existing side decision in the clearance optimiser.
        a, b = (max(0.0, hi), cap) if side > 0 else (-cap, min(0.0, lo))
        if a > b:
            return None
        bounds = [a, b]
        for low, high in intervals:
            bounds.extend(q for q in (low, high) if a < q < b)
        bounds.sort()
        candidates = bounds + [(u + v) * 0.5 for u, v in zip(bounds, bounds[1:])]
        # Include the optima between a block and the real lane boundary, even
        # when the steering cap lies strictly inside that boundary.
        for low, high in intervals:
            candidates.extend((max(a, min(b, (low - lane_limit) * 0.5)),
                               max(a, min(b, (high + lane_limit) * 0.5))))
        def margin(c):
            return min(lane_limit - abs(c),
                       min(max(low - c, c - high) for low, high in intervals))
        best = max(candidates, key=margin)
        return best if margin(best) >= -1e-9 else None

    def obs_scan_fresh(self):
        rx = getattr(self, 'obs_rx_t', None)
        if rx is None:
            return True
        return (self.now() - rx) <= float(self.gp('avoid_scan_max_age_s'))

    def pivot_clearance(self):
        """Nearest lidar cluster distance (m) from the robot centre; a turn in
        place sweeps a circle of radius ~0.5*diag(robot) so anything closer
        than avoid_pivot_clearance_m must stop the pivot."""
        best = 9.99
        for (b, r, w, n) in self.obs:
            if int(n) < 3 or float(w) < 0.04 or float(w) > 0.55:
                continue
            best = min(best, float(r))
        return best

    def fail_obs_pivot(self, why, hold=False):
        self.stop()
        r = self.obs_pivot
        if r is None:
            return
        self.obs_pivot = None
        if r['src'] == 'held':
            if self.held:
                self.held['pivot_failed'] = True
            self.log(f'HELD: in-place turn stopped ({why}) - holding')
        elif hold:
            self.obs_pivot_failed = True
            self.hold_obs_unresolved(self.now(), 0.0, locked=True)
            self.log(f'AVOID_UNRESOLVED: in-place turn stopped ({why}) - holding')
        else:
            self.obs_pivot_failed = True
            self.hold_obs_unresolved(self.now(), 0.0, locked=True)
            self.log(f'AVOID_UNRESOLVED: in-place turn gave no yaw progress '
                     f'({why}) - holding')

    def start_obs_pivot(self, req, side=None, src='avoid'):
        """Start an in-place turn toward the chosen pass side. Turning in place
        is preferred to reversing when the block is close and the route is
        unclear; yaw progress and the swept-circle clearance are verified."""
        g = self.gp
        if not bool(g('avoid_pivot_on')) or self.odom is None:
            return False
        if src == 'avoid' and getattr(self, 'obs_pivot_failed', False):
            return False
        if not self.obs_scan_fresh():
            self.log('AVOID: in-place turn refused - lidar scan stale')
            if src == 'held' and self.held:
                self.held['pivot_failed'] = True
            else:
                self.obs_pivot_failed = True
            return False
        clear = self.pivot_clearance()
        if clear < float(g('avoid_pivot_clearance_m')):
            self.log(f'AVOID: in-place turn refused - obstacle in sweep '
                     f'(clear {clear:.2f} m < {float(g("avoid_pivot_clearance_m")):.2f} m)')
            if src == 'held' and self.held:
                self.held['pivot_failed'] = True
            elif src == 'avoid':
                self.hold_obs_unresolved(self.now(), 0.0)
            return False
        if side is None:
            side = float(getattr(self, 'obs_pass_side', 0.0) or 0.0)
            if abs(side) < 0.1:
                side = self.lidar_free_side()
        dirn = 1.0 if side > 0 else -1.0
        off = float(getattr(self, 'obs_hold_off', 0.0) or 0.0)
        if abs(off) < 0.05 or off * dirn <= 0.0:
            off = dirn * 0.16
        self.obs_pivot = {'yaw0': float(self.yaw_un), 'dir': dirn,
                          'side': dirn, 'off': off, 't0': self.now(),
                          'src': src, 'angle': float(g('avoid_pivot_angle')),
                          'last_yaw': float(self.yaw_un), 'last_t': self.now(),
                          'best_turned': 0.0, 'req': req}
        self.obs_avoid_logged = None
        self.log(f'AVOID: block ~{req[0]:.2f} m eta={req[1]:+.2f} ({req[2]}) close/unsure '
                 f'- turning in place {"left" if dirn > 0 else "right"} '
                 f'{float(g("avoid_pivot_angle")):.2f} rad')
        return True

    def step_obs_pivot(self):
        g = self.gp
        r = self.obs_pivot
        if r is None:
            return
        t = self.now()
        if self.odom is None or (getattr(self, 'odom_t', None) is not None
                                 and t - self.odom_t > 0.5):
            self.stop()
            return
        if not self.obs_scan_fresh():
            self.fail_obs_pivot('lidar scan stale', hold=True)
            return
        yaw = float(self.yaw_un)
        dyaw = yaw - r['last_yaw']
        dt = max(1e-3, t - r['last_t'])
        r['last_yaw'] = yaw
        r['last_t'] = t
        turned = (yaw - r['yaw0']) * r['dir']
        # Reject yaw jumps and rotation against the commanded direction: they
        # must not be counted as a successful in-place turn.
        if abs(dyaw) > max(0.05, float(g('avoid_pivot_max_yaw_rate')) * dt + 0.02):
            self.fail_obs_pivot(f'yaw jump {dyaw:+.2f} rad in {dt:.2f} s', hold=True)
            return
        if dyaw * r['dir'] < -0.015 or turned < r['best_turned'] - 0.05:
            self.fail_obs_pivot(f'yaw moved against turn direction '
                                f'(dyaw {dyaw:+.3f}, turned {turned:+.2f})', hold=True)
            return
        r['best_turned'] = max(float(r.get('best_turned', 0.0)), turned)
        clear = self.pivot_clearance()
        if clear < float(g('avoid_pivot_clearance_m')):
            self.fail_obs_pivot(f'obstacle in turn sweep (clear {clear:.2f} m)', hold=True)
            return
        if turned >= r['angle']:
            self.stop()
            if self.front_blocked():
                self.fail_obs_pivot('turn done but front path still blocked', hold=True)
                return
            dirn, src, side = r['dir'], r['src'], r['side']
            self.obs_pivot = None
            self.obs_reverse_req = None
            self.obs_pivot_failed = False
            self.log(f'AVOID: turned in place {"left" if dirn > 0 else "right"} '
                     f'{turned:.2f} rad in {t - r["t0"]:.1f} s')
            o = self.obstacle_info(-0.25, 1.0, 0.32)
            off = self.pass_offset(side, o) if o is not None else r['off']
            self.detour = {'side': side, 'off': off, 't': t, 'clear_t': None,
                           'x': o['x'] if o is not None else None}
            if src == 'held':
                self.leave_held(f'in-place turn done - detour '
                                f'{"left" if side > 0 else "right"} (offset {off:+.2f} m)')
            else:
                self.log(f'AVOID: committed detour {"left" if side > 0 else "right"} '
                         f'offset {off:+.2f} m')
            return
        el = t - r['t0']
        minp = float(g('avoid_pivot_min_progress'))
        if (el >= float(g('avoid_pivot_stall_s')) and turned < minp) \
                or el >= float(g('avoid_pivot_max_s')):
            self.fail_obs_pivot(f'{turned:+.2f} rad in {el:.1f} s', hold=False)
            return
        self.publish(0.0, r['dir'] * float(g('avoid_pivot_rate')))

    def step_obs_unresolved(self):
        """Hold after an unsuccessful turn/reverse; resume only when a NEW
        stable pass plan appears across unique scans, or the block stays absent
        on several unique scans. Stay explicit about not knowing."""
        t = self.now()
        u = self.obs_unresolved
        self.obstacle_offset_live()
        self.stop()
        valid = bool(getattr(self, 'obs_eval_valid', False))
        plan_ok = bool(getattr(self, 'obs_plan_ok', False))
        present = bool(getattr(self, 'obs_block_present', False))
        if self.obs_unresolved.get('locked'):
            # Operator decision required after a failed manoeuvre: stay at zero.
            pass
        elif valid and plan_ok:
            self.obs_unresolved = None
            self.obs_reverse_req = None
            self.obs_avoid_logged = None
            self.offset = 0.0
            self.log('AVOID_UNRESOLVED: fresh stable pass plan reached - resuming lane')
            return
        if not self.obs_unresolved.get('locked') and valid and not present:
            if getattr(self, 'obs_new_scan', False):
                if u.get('absent_since') is None:
                    u['absent_since'] = t
                u['absent_last_t'] = t
                u['absent_scans'] = int(u.get('absent_scans', 0)) + 1
            if (u.get('absent_since') is not None
                    and int(u.get('absent_scans', 0)) >= 2
                    and float(u.get('absent_last_t', t)) - float(u['absent_since']) >= 0.4):
                self.obs_unresolved = None
                self.obs_reverse_req = None
                self.obs_avoid_logged = None
                self.offset = 0.0
                self.log('AVOID_UNRESOLVED: block absent on unique scans - resuming lane')
                return
        elif not self.obs_unresolved.get('locked'):
            u['absent_since'] = None
            u['absent_last_t'] = None
            u['absent_scans'] = 0
        if t - u.get('last_log', 0.0) >= 2.0:
            u['last_log'] = t
            av = getattr(self, 'obs_avoid', None)
            self.log(f'AVOID_UNRESOLVED: holding {t - u["t"]:.1f} s at '
                     f'x={av[0] if av else -1:.2f} m eta={av[1] if av else 0.0:+.2f} '
                     f'side={av[2] if av else 0} - no stable pass side')

    def enter_held(self):
        """Robot is stuck / cannot move.  Enter HELD instead of dropping into IDLE:
        wait briefly for a movable obstacle, wait out a recognised barrier (no
        bypass), otherwise back off and pass the obstacle on the free side."""
        self.held = {'prev': self.state, 't0': self.now(), 'phase': 'wait',
                     'p0': None, 't': self.now(), 'side': 0.0,
                     'last_log': self.now()}
        self.stall_t0 = None
        self.blocked_t0 = None
        self.detour = None
        self.set_state('HELD')

    def leave_held(self, why):
        prev = self.held.get('prev', 'LANE')
        self.held = {}
        self.offset = 0.0
        self.lane_hist = []
        self.lane_rej_t = 0.0
        self.log(f'HELD: {why} - resuming {prev}')
        self.set_state(prev)

    def step_held(self):
        g = self.gp
        t = self.now()
        if getattr(self, 'obs_pivot', None) is not None:
            self.step_obs_pivot()
            return
        h = self.held or {}
        if not h:
            self.enter_held()
            h = self.held
        prev = h.get('prev', 'LANE')
        shield = self.land[BEAM_X] if self.land else -1.0
        o = self.lane_obstacle_info(-0.25, 1.0)
        blocked = self.front_blocked() or o is not None
        self.stop()
        # A positively recognised barrier shield (red-white striped panel,
        # confirmed over frames) is the one obstacle we have no right to pass.
        if shield > 0.0:
            h['seen_barrier'] = True
            h['barrier_last_t'] = t
            if t - h.get('last_log', 0.0) >= 5.0:
                h['last_log'] = t
                self.log(f'HELD: barrier shield recognised at ~{shield:.2f} m - waiting, no bypass')
            return
        if h.get('seen_barrier'):
            if t - h.get('barrier_last_t', t) >= float(g('barrier_open_confirm_s')):
                self.leave_held('barrier shield gone')
            return
        if not blocked:
            if t - h['t0'] >= 0.3:
                self.leave_held('way clear')
            return
        if t - h['t0'] < float(g('obstacle_wait_s')):
            return
        if not bool(g('obstacle_avoid_on')):
            if t - h.get('last_log', 0.0) >= 5.0:
                h['last_log'] = t
                self.log('HELD: obstacle still ahead (avoidance off) - waiting')
            return
        if h.get('pivot_failed'):
            if t - h.get('last_log', 0.0) >= 5.0:
                h['last_log'] = t
                self.log(f'HELD: obstacle persists at s={self.s:.2f} m, in-place '
                         f'turn gave no yaw - holding (operator check needed)')
            return
        if bool(g('avoid_pivot_on')):
            o_now = self.obstacle_info(-0.25, 1.0, 0.32)
            side = self.choose_side(o_now) if o_now is not None else self.lidar_free_side()
            off = self.pass_offset(side, o_now) if o_now is not None else side * 0.16
            req = (o_now['x'] if o_now is not None else 0.0,
                   self.lane_y_of(o_now) if o_now is not None else 0.0, 'held')
            if self.start_obs_pivot(req, side=side, src='held'):
                self.obs_pivot['off'] = off
                self.step_obs_pivot()
                return
        if t - h.get('last_log', 0.0) >= 5.0:
            h['last_log'] = t
            self.log('HELD: obstacle still ahead - pivot unavailable, holding')

    def detour_offset(self):
        """Lateral lane offset (+ left) while passing an obstacle, 0 otherwise.
        In the second patch the detour is planned early from the measured obstacle
        centre and smoothed width (obstacle_plan_on); an existing HELD detour is
        kept and its offset refined while the obstacle is seen."""
        g = self.gp
        d = self.detour
        t = self.now()
        if d is None:
            if not bool(g('obstacle_plan_on')):
                return 0.0
            o = self.obstacle_info(float(g('obstacle_plan_x_min')),
                                   float(g('obstacle_plan_range')), 0.32)
            if o is None or not self.obstacle_in_path(o):
                return 0.0
            side = self.choose_side(o)
            off = self.pass_offset(side, o)
            self.detour = {'side': side, 'off': off, 't': t, 'clear_t': None,
                           'x': o['x']}
            self.log(f'DETOUR: obstacle ~{o["x"]:.2f} m ahead '
                     f'(w {o["w"]:.2f} m, lane y {self.lane_y_of(o):+.2f} m) - '
                     f'passing {"left" if side > 0 else "right"} at offset {off:+.2f} m')
            d = self.detour
        o = self.obstacle_info(-0.30, float(g('obstacle_plan_range')), 0.36)
        if o is not None and abs(o['x'] - d.get('x', o['x'])) > 0.38:
            # The tracked obstacle dropped out and another one showed up in the
            # corridor: the old manoeuvre is over, plan the next one from scratch.
            self.log(f'DETOUR: target changed (~{o["x"]:.2f} m) - finishing old manoeuvre')
            self.detour = None
            return 0.0
        if o is not None:
            d['clear_t'] = None
            d['x'] = o['x']
            off = self.pass_offset(d['side'], o)
            a = float(g('obstacle_off_alpha'))
            d['off'] = (1.0 - a) * d.get('off', off) + a * off
            d['w'] = o['w']
        elif d.get('clear_t') is None:
            d['clear_t'] = t
        cleared = (d.get('clear_t') is not None and t - d['clear_t'] >= 0.5
                   and t - d['t'] >= 0.8)
        if cleared or t - d['t'] >= float(g('obstacle_detour_timeout_s')):
            self.log(f'DETOUR: finished after {t - d["t"]:.1f} s')
            self.detour = None
            return 0.0
        return d.get('off', d['side'] * float(g('obstacle_offset')))

    def zone_speed(self):
        """Speed from the situation the sensors report right now, not from fixed lap
        windows: the construction/zigzag place can be moved and odometry path length
        drifts.  Real lane curvature (camera) and real obstacles in the lane (lidar)
        slow the robot; otherwise it cruises."""
        g = self.gp
        v = float(g('v_cruise'))
        # Real bend seen by the camera lane fit (kappa, 1/m). The
        # curvature term in lane_follow only acts above 0.5 1/m and a_lat is small,
        # so the tight bends get their own tiers here.
        if self.lane is not None and self.lane[0] >= .5 and self.lane[5] >= .5:
            kappa = abs(self.lane[4])
            if kappa >= 0.85:
                v = min(v, float(g('v_hairpin2')))
            elif kappa >= 0.50:
                v = min(v, float(g('v_hairpin')))
            elif kappa >= 0.30:
                v = min(v, float(g('v_zigzag')))
        # Real obstacle in the lane ahead (lidar), closer = slower. The close
        # emergency stop and the stall guard remain in lane_follow.
        d = self.lane_obstacle()
        if d is not None:
            if d < 0.55:
                v = min(v, float(g('v_blocks')))
            elif d < 0.95:
                v = min(v, float(g('v_zigzag')))
        return v

    def lidar_block_ahead(self, x_max):
        """a box-sized lidar cluster in front of the robot, inside the lane (patch76)"""
        for b, r, w, n in self.obs:
            x, y = r * math.cos(b), r * math.sin(b)
            if 0.05 < x < x_max and abs(y) < 0.35 and 0.10 <= w <= 0.32 and n >= 3:
                return True
        return False

    def block_ahead(self, r_max):
        """the nearest narrow lidar cluster (a construction block, or anything else standing
        in the way) less than r_max ahead of the robot: (bearing, range, width), or None"""
        c = [(b, r, w) for b, r, w, n in self.obs if r < r_max and abs(b) < 1.0 and w < 0.45]
        return min(c, key=lambda k: k[1]) if c else None

    def level_end(self):
        """the ladder (docs/лестница_баллов.md): a level below 4 ends the mission standing
        still once the stations of that level are done"""
        g = self.gp
        lv = int(g('level'))
        if lv == 1:
            c = self.block_ahead(float(g('level_block_x')))
            if c is not None:
                self.log(f'LEVEL 1: a block {c[1]:.2f} m ahead of the lidar (bearing {c[0]:+.2f} rad, '
                         f'width {c[2]:.2f} m) at s={self.s:.2f} m - end of the level, standing still')
                return True
        if lv == 2 and self.blocks_trk and all(k['s'] <= self.s - 0.3 for k in self.blocks_trk) \
                and not self.block_ahead(0.5):
            self.log('LEVEL 2: the three blocks are behind - end of the level, standing still')
            return True
        if lv in (1, 2) and self.s >= float(g('level_s_end')[lv]):
            self.log(f'LEVEL {lv}: s={self.s:.2f} m - end of the level, standing still')
            return True
        return False

    def step_lane(self):
        s = self.s
        g = self.gp
        offset = 0.0
        a = getattr(self, 'after_stop', None)
        if a is not None:
            if self.straight_s() - a['s0'] < float(g('after_stop_clear_m')) \
                    and self.now() - a['t0'] < float(g('after_stop_timeout_s')):
                v = float(g('v_zigzag'))
                w = None
                if self.camera_lane_ready(min_conf=0.30):
                    w = self.camera_pure_pursuit_w(v, look=0.45)
                if w is None:
                    w = 1.2 * wrap(a['yaw'] - self.yaw_un)
                w = max(-float(g('w_max')), min(float(g('w_max')), w))
                self.publish(v, w)
                return
            self.after_stop = None
        # parking entry: blue floor and/or the marker, only in this stretch and driving straight
        straight = (self.lane is not None and self.lane[0] >= .5 and self.lane[5] >= .5
                    and self.now() - self.lane[12] <= .3 and abs(self.lane[4]) < .4 and abs(self.lane[3]) < .3)
        if straight and self.lane is not None and self.now() - self.lane_t < 0.3:
            self.park_straight_t = min(2.0, self.park_straight_t + 0.05)
        else:
            self.park_straight_t = 0.0
        if bool(g('park_enabled')) and int(g('level')) >= 3 and not self.park_done and self.in_win('s_park') and abs(self.heading()) < 0.85 and straight \
                and self.park_straight_t >= float(g('park_straight_s')) and self.quiet():
            blue = self.land[BLUE_X] > 0.0 if self.land else False
            if blue and self.blue_ref is None:
                self.blue_ref = ((self.odom[1], self.odom[2]), self.land[BLUE_X])
            marker = self.marker_cluster()
            if blue or marker is not None:
                self.park = {'cls': []}
                self.log('PARK: parking entrance seen (%s)' % ('blue floor' if blue else 'marker'))
                self.set_state('PARK_SEARCH')
                self.stop()
                return
        # Speed bumps after the brake zone: cross on odometry heading hold when
        # the camera lane is hidden by the bumps/people; use the lane when fresh.
        if bool(g('bump_odom_on')) and self.in_win('s_bumps'):
            self.step_bump_odom()
            return
        self.bump_mode = False
        self.bump_yaw = None
        if bool(g('avoid_direct_on')) and self.slalom is None:
            if self.step_pass():
                return
        # Active obstacle reverse / pivot / post-manoeuvre hold own the motion.
        if getattr(self, 'obs_pivot', None) is not None:
            self.step_obs_pivot()
            return
        if getattr(self, 'obs_rev', None) is not None:
            self.step_obs_reverse()
            return
        if getattr(self, 'obs_unresolved', None) is not None:
            if not self.obs_unresolved.get('locked') and self.forward_bypass_ok():
                self.obs_unresolved = None
            else:
                self.step_obs_unresolved()
                return
        # Patch 10: no LANE -> FINISH transition by odometry path length. The
        # finish state is entered only when the camera actually sees a checker
        # band ahead in a solid lane (see below).
        # Obstacle profile is only used once the fixed slalom line exists (or in
        # the test-start slalom). Before that the normal camera lane stays in
        # charge: stray lidar tracks in the zigzag must not hijack lane following
        # or fight the camera fit (consistency between lane and obstacle modes).
        if int(g('blocks_on')) and self.slalom is not None and self.blocks_trk:
            prof = self.block_profile_live if getattr(self, 'slalom_live', False) else self.block_profile
            self.lane_follow(self.zone_speed(), look=float(g('look_blocks')), profile=prof)
            return
        # Finish is visual: enter FINISH only when a checker band is seen ahead
        # on consecutive frames in a fresh camera lane (patch67: one-edge lane
        # is allowed at the finish after the turn; a single false band frame
        # must not switch the state).
        cx, fy, fslope, fspan = self.finish_band()
        time_ok = (self.now() - self.t_run) >= float(g('finish_min_time_s'))
        # Camera-only finish (patch47): no dependence on odometry/map distance.
        # patch77: the camera lane drops out at the checker. A last good reading counts for
        # finish_lane_hold_s, and a running candidate keeps verifying on checker frames alone,
        # so a lane rejection no longer resets it (its reset is the checker gap below).
        if self.camera_lane_ready(min_conf=0.30):
            self.fin_lane_t = self.now()
        lane_recent = (self.now() - getattr(self, 'fin_lane_t', -1e9)) <= float(g('finish_lane_hold_s'))
        base_ok = (int(g('level')) >= 4 and self.brake_done and time_ok
                   and not bool(g('test_start_lane'))
                   and (lane_recent or getattr(self, 'fin_enter', None) is not None))
        # patch73: do not enter FINISH on the first two detections of a
        # checker-like pattern. Keep following the normal lane and require the
        # candidate to persist across several frames while actually closing in
        # (cx decreasing by finish_verify_close_m). False bands from paint /
        # lane markings last ~1 s or drift away; the real checker approaches
        # steadily, including when only one lane edge is visible.
        fe = getattr(self, 'fin_enter', None)
        if not base_ok:
            if fe and (self.now() - float(fe.get('last_t', self.now()))) > float(g('finish_verify_gap_s')):
                self.fin_enter = None
            fe = getattr(self, 'fin_enter', None)
        elif cx > 0.0 and (fe is None or fe.get('n_land') != self.land_n):
            now = self.now()
            if fe is not None and cx > float(fe.get('last_cx', cx)) + float(g('finish_verify_jump_m')):
                self.fin_enter = None
                fe = None
            if fe is None:
                if cx >= float(g('finish_min_first_m')):
                    self.fin_enter = {
                        'seen': 1, 'n_land': self.land_n,
                        'first_cx': cx, 'last_cx': cx,
                        'first_t': now, 'last_t': now,
                        'y': fy, 'slope': fslope, 'span': fspan}
                    self.log(f'FINISH: checker candidate {cx:.2f} m ahead - verifying '
                             f'(y={fy:+.2f} slope={fslope:+.2f} span={fspan:.2f})')
            else:
                fe['seen'] = int(fe.get('seen', 0)) + 1
                fe['n_land'] = self.land_n
                fe['last_cx'] = cx
                fe['last_t'] = now
                fe['y'], fe['slope'], fe['span'] = fy, fslope, fspan
                close = float(fe.get('first_cx', cx)) - cx
                held = now - float(fe.get('first_t', now))
                if (fe['seen'] >= int(g('finish_verify_frames'))
                        and held >= float(g('finish_verify_min_s'))
                        and close >= float(g('finish_verify_close_m'))):
                    self.fin = {'t0': now, 'seen': 1, 'n_land': self.land_n,
                                'last_cx': cx, 'last_seen_t': now, 'track_t0': now,
                                'near': cx <= float(g('finish_near_m')),
                                'verify_seen': fe['seen'],
                                'verify_first_cx': fe.get('first_cx', cx)}
                    self.log(f'FINISH: checker band {cx:.2f} m ahead confirmed '
                             f'(from {fe.get("first_cx", cx):.2f} m, '
                             f'{fe["seen"]} frames in {held:.2f} s) - starting approach')
                    self.fin_enter = None
                    self.set_state('FINISH')
                    return
        elif fe is not None and (self.now() - float(fe.get('last_t', self.now()))) > float(g('finish_verify_gap_s')):
            self.fin_enter = None
        if bool(g('avoid_direct_on')):
            speed = self.zone_speed()
            if any(0.10 <= w <= 0.32 and 0 < r * math.cos(b) < 1.15 and abs(r * math.sin(b)) < 0.35
                   for b, r, w, n in self.obs):
                speed = min(speed, float(g('v_blocks')))      # time to measure the road beside it
            self.lane_follow(speed, offset=self.detour_offset())
            return
        risk = self.block_brake_risk()
        if risk is not None:
            self.hold_obs_unresolved(self.now(), 0.0, locked=True)
            self.log(f'AVOID_BRAKE: face at {risk[0]:.2f} m inside body corridor, '
                     f'stop distance {risk[1]:.2f} m')
            return
        if (self.obs_pass_side or self.in_win('s_construction')) and not self.obs_scan_fresh():
            self.obs_plan_since = None
            self.obs_plan_side = 0.0
            self.stop()
            return
        off = self.detour_offset()
        if abs(off) < 1e-6:
            off = self.obstacle_offset_live()
        else:
            self.obs_reverse_req = None
        req = getattr(self, 'obs_reverse_req', None)
        if req is not None and self.detour is None:
            # Start the lateral pass while the block is still >= 0.25 m ahead:
            # front_blocked stops everything inside 0.20 m, so a later start is too late.
            if self.forward_bypass_ok() and float(self.obs_avoid[0]) >= 0.25:
                self.lane_follow(float(g('avoid_forward_speed')), offset=off)
                return
            if (bool(g('avoid_pivot_on'))
                    and not getattr(self, 'obs_pivot_failed', False)
                    and self.start_obs_pivot(req, src='avoid')):
                self.step_obs_pivot()
                return
            if self.forward_bypass_ok():
                self.lane_follow(float(g('avoid_forward_speed')), offset=off)
                return
            # Reverse fallback is deliberately disabled (user decision):
            # without a confirmed turn/pass plan stay at zero for the operator.
            if self.obs_unresolved is None:
                self.hold_obs_unresolved(self.now(), 0.0, locked=True)
                self.log('AVOID_UNRESOLVED: no turn/pass plan available - '
                         'holding at zero (reverse fallback disabled)')
            self.stop()
            return
        speed = self.zone_speed()
        if self.obs_block_present:
            speed = min(speed, float(g('v_blocks')))
        self.lane_follow(speed, offset=off)

    # ---------------------------------------------------------------- parking
    def spin_until(self, yaw_target, rate):
        err = wrap(yaw_target - self.yaw_un)
        if abs(err) < 0.04:
            self.stop()
            return True
        self.publish(0.0, rate if err > 0 else -rate)
        return False

    def drive_straight(self, dist, speed, yaw_target):
        p0 = self.park['p0']
        if self.dist_from(p0) >= dist:
            self.stop()
            return True
        w = 1.5 * wrap(yaw_target - self.yaw_un)     # +: the robot's yaw must grow towards the target
        self.publish(speed, w)
        return False

    def step_park(self):
        g = self.gp
        t = self.now()
        if t - self.t_state > float(g('park_timeout_s')):
            self.log(f'PARK_TIMEOUT in {self.state}: skipping parking')
            self.park_done = True
            self.set_state('LANE')
            return
        st = self.state
        if st == 'PARK_SEARCH':
            # marker = narrow box on the left at the cells' distance, robot roughly along the road
            if t - self.t_state < 4.0 and t - self.park.get('dbg_t', -9.0) >= 0.5:    # what the lidar shows, first 4 s
                self.park['dbg_t'] = t
                seen = ['%.2f/%.2f/%.2f/%d' % (b, r, w, n) for b, r, w, n in self.obs if b > 0.5]
                self.log('PARK_SEARCH: lidar left, clusters b/r/w/n: ' + (' '.join(seen) or 'nothing'))
            m = self.marker_search()
            if m is not None:
                self.park['cls'] = (self.park['cls'] + [m])[-3:]
                if len(self.park['cls']) == 3:
                    b = sum(c[0] for c in self.park['cls']) / 3.0
                    r = sum(c[1] for c in self.park['cls']) / 3.0
                    xm = sum(c[2] for c in self.park['cls']) / 3.0   # marker centre ahead of the robot, now
                    # The marker stands in the centre of the occupied cell. The lane is
                    # straight again right where the cells begin, so the first cell's
                    # marker is right beside us and the second one a cell further.
                    if xm < float(g('park_marker_split')):
                        free, dxc = 2, float(g('park_cell_dx'))
                        self.log(f'PARK: marker {xm:.2f} m ahead -> occupied cell 1, free cell 2')
                    else:
                        free, dxc = 1, -float(g('park_cell_dx'))
                        self.log(f'PARK: marker {xm:.2f} m ahead -> occupied cell 2, free cell 1')
                    self.park.update(free=free, dx=max(0.03, xm + dxc), p0=self.odom)
                    self.set_state('PARK_ALIGN')
                    return
            else:
                self.park['cls'] = []
            if self.s > float(g('s_park')[1]):
                self.log('PARK: no marker found, skipping')
                self.park_done = True
                self.set_state('LANE')
                return
            self.lane_follow(float(g('v_parking')), float(g('park_lat_offset')))
        elif st == 'PARK_ALIGN':
            if self.dist_from(self.park['p0']) >= self.park['dx']:
                self.stop()
                self.park['yaw0'] = self.yaw_un
                self.set_state('PARK_SPIN_IN')
                return
            self.lane_follow(float(g('v_parking')), float(g('park_lat_offset')))
        elif st == 'PARK_SPIN_IN':
            if self.spin_until(self.park['yaw0'] + math.pi / 2, float(g('park_spin_rate'))):
                self.park['p0'] = self.odom
                self.set_state('PARK_IN')
        elif st == 'PARK_IN':
            if self.front_blocked() or self.drive_straight(float(g('park_enter_dist')), float(g('park_speed')),
                                                           self.park['yaw0'] + math.pi / 2):
                self.log(f'PARK: in cell {self.park.get("free")}')
                self.set_state('PARK_WAIT')
        elif st == 'PARK_WAIT':
            self.stop()
            if t - self.t_state >= float(g('park_wait_s')):
                if int(g('level')) == 3:
                    self.log('PARK: in the cell, staying - end of the level (the robot is put back '
                             'on the lane by hand, as the rules allow)')
                    self.set_state('DONE')
                    return
                self.park['p0'] = self.odom
                self.set_state('PARK_OUT')
        elif st == 'PARK_OUT':
            if self.drive_straight(float(g('park_exit_dist')), -float(g('park_speed')),
                                   self.park['yaw0'] + math.pi / 2):
                self.set_state('PARK_SPIN_OUT')
        elif st == 'PARK_SPIN_OUT':
            if self.spin_until(self.park['yaw0'], float(g('park_spin_rate'))):
                self.park_done = True
                self.log(f'PARK: done, free cell {self.park.get("free")}')
                self.lane_hist = []                   # the lane seen before and during the parking is no reference now
                self.lane_rej_t = 0.0
                self.set_state('LANE')

    # ---------------------------------------------------------------- barrier
    def step_barrier(self):
        g = self.gp
        t = self.now()
        st = self.state
        if st == 'BAR_APPROACH':
            d = self.land[STOP_X] if self.land else -1.0
            # the bar must be seen close in two frames in a row: a single odd frame (glare) is not a stop
            if 0.0 < d <= float(g('barrier_stop_margin')) and self.land_n != self.bar.get('n_land'):
                self.bar['n_land'] = self.land_n
                self.bar['n_close'] = self.bar.get('n_close', 0) + 1
            elif not 0.0 < d <= float(g('barrier_stop_margin')):
                self.bar['n_close'] = 0
            # Odometry fallback only while the stop bar is not seen at all; if the camera
            # has a stop bar in sight, creep up to it instead of stopping on a stale s.
            s_fallback = self.s >= float(g('s_stop_bar')) and not (0.0 < d)
            if self.bar['n_close'] >= 2 or s_fallback:
                self.stop()
                self.bar['s_stop'] = self.s
                self.bar['seen'] = False
                self.bar['shield_last_t'] = 0.0
                self.bar['open_t'] = 0.0
                self.bar['last_log_t'] = 0.0
                self.bar['reappear'] = 0
                self.log(f'BARRIER: stopped at s={self.s:.2f} m, stop bar {d:.2f} m ahead'
                         + (' (odometry fallback)' if s_fallback and self.bar['n_close'] < 2 else ''))
                self.set_state('BAR_WAIT')
                return
            near = (0.0 < d < 0.9) or self.s > float(g('s_stop_bar')) - 0.5
            self.lane_follow(float(g('v_barrier')) if near else float(g('v_bar_approach')),
                             offset=self.detour_offset())
        elif st == 'BAR_WAIT':
            self.stop()
            shield = self.land[BEAM_X] if self.land else -1.0
            if shield > 0.0:
                if not self.bar.get('seen'):
                    self.log(f'BARRIER: striped shield confirmed closed at ~{shield:.2f} m - '
                             f'waiting for the judge to raise it')
                self.bar['seen'] = True
                self.bar['shield_last_t'] = t
                self.bar['open_t'] = 0.0
            else:
                # real time since the shield was last recognised (loop-rate independent)
                self.bar['open_t'] = max(0.0, t - self.bar.get('shield_last_t', t))
            waited = t - self.t_state
            gone = (self.bar.get('seen') and shield <= 0.0
                    and t - self.bar.get('shield_last_t', t) >= float(g('barrier_open_confirm_s')))
            if self.bar.get('seen') and gone and waited >= float(g('barrier_wait_min_s')):
                self.log(f'BARRIER: shield raised/gone, waited {waited:.1f} s')
                self.bar['reappear'] = 0
                self.set_state('BAR_PASS')
            elif not self.bar.get('seen') and bool(g('barrier_unseen_pass')) \
                    and waited >= float(g('barrier_unseen_wait_s')):
                # No striped shield was recognised while standing at the stop bar:
                # the barrier is treated as open (closed would be a visible panel),
                # so we do not wait forever for something that is not there.
                self.log(f'BARRIER: no striped shield recognised after {waited:.1f} s - '
                         f'treating the barrier as open')
                self.bar['reappear'] = 0
                self.set_state('BAR_PASS')
            elif waited >= float(g('barrier_wait_max_s')) \
                    and t - self.bar.get('last_log_t', 0.0) >= float(g('barrier_wait_max_s')):
                self.bar['last_log_t'] = t
                self.log(f'BARRIER: still waiting {waited:.1f} s '
                         f'(striped shield {"confirmed closed" if shield > 0 else "not seen"})')
        elif st == 'BAR_PASS':
            shield = self.land[BEAM_X] if self.land else -1.0
            if shield > 0.0:
                # The shield state is already confirmed over frames by perception.
                self.stop()
                self.log(f'BARRIER: shield reappeared at s={self.s:.2f} m - stopping and waiting')
                self.bar['seen'] = True
                self.bar['shield_last_t'] = t
                self.bar['open_t'] = 0.0
                self.bar['last_log_t'] = 0.0
                self.set_state('BAR_WAIT')
                return
            if self.s - self.bar['s_stop'] >= float(g('barrier_pass_dist')):
                self.fin = {}
                self.set_state('FINISH')
                return
            self.lane_follow(float(g('v_barrier')), allow_lost=False,
                             offset=self.detour_offset())

    # ---------------------------------------------------------------- finish
    def finish_band(self):
        """Patch64: (cx, lateral y, slope, span) of the accepted checker band."""
        if not self.land or len(self.land) < 7:
            return -1.0, 0.0, 0.0, 0.0
        cx = float(self.land[CHECK_X])
        if cx <= 0.0:
            return cx, 0.0, 0.0, 0.0
        if len(self.land) >= 13:
            return (cx, float(self.land[FIN_Y]),
                    float(self.land[FIN_SLOPE]), float(self.land[FIN_SPAN]))
        return cx, 0.0, 0.0, 0.0

    def lane_psi_rel(self):
        """Lane heading relative to the robot (clamped) when a measured lane exists."""
        if self.lane is not None and len(self.lane) >= 13 and self.lane[0] >= 0.5 \
                and self.lane[5] >= 0.6:
            return max(-0.40, min(0.40, float(self.lane[3])))
        return 0.0

    def step_finish(self):
        """Visual finish (patch 10 + patch65): the checker band is confirmed
        over frames while the robot keeps following the camera lane through the
        last turn (patch64 masks the checker paint out of the lane edges).
        When the band is under the nose it drives finish_after_m and stops.
        No odometry/map finish trigger and no band-slope steering."""
        g = self.gp
        t = self.now()
        cx, fy, fslope, fspan = self.finish_band()
        lane_ready = self.camera_lane_ready(min_conf=0.30)
        lane_ok = (not bool(g('test_start_lane'))
                   and lane_ready
                   and (t - self.t_run) >= float(g('finish_min_time_s')))
        if not lane_ok:
            cx, fy, fslope = -1.0, 0.0, 0.0
        if self.fin is None:
            self.fin = {}
        f = self.fin
        if f.get('t0') is None:
            f['t0'] = t
        phase = f.get('phase')
        new = self.land_n != f.get('n_land')
        if phase != 'cross':
            if cx > 0.0 and new:
                f['n_land'] = self.land_n
                if phase is None:
                    # The coarse >= finish_min_first_m gate already happened in
                    # LANE; inside FINISH every accepted band near the nose
                    # counts, so approaching below 0.70 m does not reset seen.
                    if f.get('seen', 0) == 0:
                        f['track_t0'] = t
                    f['seen'] = f.get('seen', 0) + 1
                    f['last_cx'] = cx
                    f['last_seen_t'] = t
                    if cx <= float(g('finish_near_m')):
                        f['near'] = True
                    if f['seen'] >= int(g('finish_confirm_frames')):
                        f['phase'] = 'track'
                        f['t_track'] = t
                        self.log(f'FINISH: checker band {cx:.2f} m ahead - tracking '
                                 f'(y={fy:+.2f} slope={fslope:+.2f})')
                else:
                    last_cx = f.get('last_cx', cx)
                    if cx > last_cx + 0.45:
                        f.update(phase=None, seen=0, t_track=None,
                                 n_land=self.land_n, last_seen_t=t, track_t0=t,
                                 near=False)
                        self.log(f'FINISH: checker candidate lost '
                                 f'(jump {last_cx:.2f}->{cx:.2f}) - continuing lane')
                    else:
                        f['last_cx'] = cx
                        f['last_seen_t'] = t
                        if cx <= float(g('finish_near_m')):
                            f['near'] = True
            phase = f.get('phase')
            if phase == 'track':
                t0 = f.get('track_t0', f.get('t_track', t))
                if cx > 0.0 and cx <= float(g('finish_near_m')) \
                        and new and t - t0 >= float(g('finish_track_min_s')):
                    f['phase'] = 'cross'
                    f['cross_t'] = t
                    f['cross_s'] = self.s
                    f['cross_cx'] = cx
                    f['cross_yaw'] = float(self.yaw_un) + self.lane_psi_rel()
                    self.log(f'FINISH: checker band under the nose ({cx:.2f} m, '
                             f's={self.s:.2f}) - crossing')
                elif cx <= 0.0 and t - f.get('last_seen_t', t) >= float(g('finish_lost_s')):
                    if f.get('last_cx', 9.0) <= float(g('finish_near_m')) + 0.15:
                        # disappeared right under the nose: cross on the lane heading
                        f['phase'] = 'cross'
                        f['cross_t'] = t
                        f['cross_s'] = self.s
                        f['cross_cx'] = f.get('last_cx', -1.0)
                        f['cross_yaw'] = float(self.yaw_un) + self.lane_psi_rel()
                        self.log(f'FINISH: checker band lost under the nose '
                                 f'({f.get("last_cx", -1.0):.2f} m, s={self.s:.2f}) - crossing')
                    else:
                        self.log(f'FINISH: checker candidate lost at '
                                 f'{f.get("last_cx", -1.0):.2f} m - continuing lane')
                        f.update(phase=None, seen=0, last_seen_t=t,
                                 track_t0=t, t_track=None)
            phase = f.get('phase')
            if phase is None:
                # Long re-acquire wait only after the band has actually reached
                # the near zone; a far unconfirmed candidate is dropped quickly.
                wait_s = (float(g('finish_reacquire_s'))
                          if (lane_ready and f.get('near'))
                          else float(g('finish_abandon_s')))
                if cx <= 0.0:
                    last_seen = f.get('last_seen_t')
                    if last_seen is None:
                        last_seen = f['t0']
                    if t - last_seen >= wait_s:
                        self.log('FINISH: no checker band in a solid lane - returning to LANE')
                        self.set_state('LANE')
                        return
                else:
                    t_cand = f.get('track_t0', f['t0'])
                    if t - t_cand >= max(wait_s, 1.8):
                        self.log('FINISH: checker candidate not confirmed - returning to LANE')
                        self.set_state('LANE')
                        return
        if phase == 'cross':
            if self.s - f.get('cross_s', self.s) >= float(g('finish_after_m')) - 1e-6 \
                    or t - f.get('cross_t', t) >= float(g('finish_done_timeout_s')):
                self.stop()
                self.detour = None
                self.log(f'DONE: lap finished, s={self.s:.2f} m, t={self.now() - self.t_launch:.1f} s')
                self.set_state('DONE')
                return
            # Keep rolling across the band onto the green floor: follow the
            # lane centre while the camera still sees a solid lane there, hold
            # the last lane heading when it does not.
            if self.camera_lane_ready(min_conf=0.25):
                f['cross_yaw'] = float(self.yaw_un) + self.lane_psi_rel()
                self.lane_follow(float(g('v_finish')), offset=self.detour_offset())
            else:
                w = 1.2 * wrap(f.get('cross_yaw', self.yaw_un) - self.yaw_un)
                wmax = float(g('finish_w_max'))
                self.publish(float(g('v_finish')), max(-wmax, min(wmax, w)))
            return
        # Patch65: the finish comes right after the final turn. Keep following
        # the camera lane (patch64 masks the checker paint out of the lane
        # edges) until the band is under the nose; do not steer by band slope.
        self.lane_follow(float(g('v_finish')), offset=self.detour_offset())


def stopped(e):
    """Ctrl-C / shutdown as seen inside spin(): KeyboardInterrupt, SystemExit, ExternalShutdownException,
    or an rcl error because the context is already down."""
    return isinstance(e, (KeyboardInterrupt, SystemExit, ExternalShutdownException)) or not rclpy.ok()


def main():
    rclpy.init()
    node = Mission()
    try:
        rclpy.spin(node)
    except BaseException as e:                 # Ctrl-C and the shutdown by ros2 launch show up as
        if not stopped(e):                     # different exceptions - all of them end the node here
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)     # a second Ctrl-C must not cut the stopping
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            node.stop()                                   # the last command to the drive is zero
        except Exception as e:
            print(f'mission: stop on exit failed: {e!r}')
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
