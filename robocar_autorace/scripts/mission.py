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


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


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
            ('s_start', 0.0),                 # tests: begin as if start_s m were already driven
            ('v_max', 0.40), ('w_max', 1.8), ('a_lat', 0.30),
            ('v_cruise', 0.28), ('v_zigzag', 0.17), ('v_blocks', 0.12), ('v_hairpin', 0.17),
            ('v_hairpin2', 0.14), ('v_parking', 0.10), ('v_barrier', 0.12), ('v_bar_approach', 0.18),
            ('v_finish', 0.18), ('v_accel', 0.34),
            ('brake_target_s', 2.80), ('brake_dec', 0.55), ('brake_hold_s', 1.3),
            ('look_k', 0.85), ('look_x0', 0.22), ('look_min', 0.28), ('look_max', 0.60),
            ('lane_lost_slow_s', 0.5), ('lane_lost_stop_s', 2.5), ('conf_slow', 0.35),
            ('avoid_offset', 0.09), ('offset_rate', 0.03),
            ('block_lidar_priority', False),
            ('block_pass_dist', 0.24),           # the robot's centre passes a block this far from its centre
            # construction blocks: the reference path is the lane centre shifted away
            # from every tracked block (cosine blends), followed with a short look-ahead.
            # Tuned offline on the robot footprint (0.216 x 0.284 m + caster): 5 cm to
            # the blocks and 5 cm to the tape for the 0.5 m 'alt' spacing (29 deg heading swing).
            ('look_blocks', 0.18), ('block_r0', 0.04), ('block_r1', -0.08),
            ('block_enter', 0.30), ('block_exit', 0.40), ('block_keep_s', 4.0),
            # arc-length windows along the lane centre (m), from track2026.yaml
            # (wheel odometry drifts by up to ~0.6 m a lap in the simulator, so the
            #  windows are wide; the precise moment always comes from perception)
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
            ('s_barrier', 16.4), ('barrier_stop_margin', 0.26), ('barrier_wait_min_s', 1.5),
            ('barrier_wait_max_s', 30.0), ('barrier_pass_dist', 0.90),
            ('barrier_open_confirm_s', 0.40), ('barrier_unseen_pass', False),
            ('s_stop_bar', 17.45), ('s_finish', 20.0), ('finish_overshoot', 0.30),
            ('emergency_range', 0.20), ('emergency_bearing', 0.20),
            ('emergency_half_width', 0.15),
            ('stall_s', 1.5), ('stall_v_meas', 0.015),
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
            ('slalom_on', 1), ('s_slalom_lo', 8.2), ('s_slalom_hi', 9.4),
            ('slalom_straight_s', 0.25), ('slalom_tail_m', 0.45),
            # the parking entrance is taken only when the robot has been driving along a
            # straight lane for a while and is not turning (in the hairpin before the
            # parking the marker is visible too, from behind and from the side)
            ('park_straight_s', 0.6), ('park_turn_rate', 0.12),
            # the barrier: when its beam was never seen closed, the robot waits this long
            # after the stop and then goes (how the real barrier opens: to be confirmed)
            ('barrier_unseen_wait_s', 6.0),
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
        self.create_subscription(Odometry, gp('odom_topic'), self.on_odom, BEST)
        self.create_timer(0.05, self.step)

        self.lane = None
        self.land = None
        self.light = [0.0, 0.0]
        self.obs = []
        self.obs_mid = []
        self.lane_odom = None                       # lane direction + a centre point in the odometry frame (smoothed)
        self.lane_hist = []                         # accepted lanes as circles in the odometry frame
        self.lane_rej_t = 0.0                       # start of the current run of rejected measurements
        self.lane_rel = []                          # times the gate was released
        self.slalom = None                          # the fixed lane line through the construction blocks
        self.straight_t = 0.0                       # how long the lane has been seen straight and steady
        self.straight_last = -1.0
        self.rec = {'phase': None, 'n': 0, 'p0': None, 't': 0.0, 'w': 0.0}   # lane lost recovery
        self.e_last = 0.0                          # lateral offset of the last lane seen
        self.yaw_ref = None                        # odometry course at the start
        self.park_straight_t = 0.0                 # how long the lane has been seen straight (parking entry)
        self.blocks_trk = []                      # construction blocks: {'s', 'side' (0 = unknown), 't'}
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
        self.blue_ref = None                # ((x, y), blue edge distance) first sighting
        self.bar = {}
        self.fin = {}
        self.origin_sent = False
        self.emergency_reported = False
        self.t_launch = self.now()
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
        # the robot stands on the start line now: odometry origin of the run
        if self.odom is not None:
            self.start_pose = self.odom
            self.last_xy = (self.odom[1], self.odom[2])
            self.s = 0.0
        self.set_state('WAIT_GREEN')
        self.green_t = 0.0

    def on_enable(self, req, resp):
        if req.data:
            self.arm()
            resp.message = 'mission armed'
        else:
            self.armed = False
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
            self.lane = self.lane_gated(list(m.data))   # ok, conf, e, heading, curvature, quality, width, okL, okR, cx, cy, r, stamp
            self.lane_t = self.now()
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
            if self.s <= self.slalom['s_end']:
                e, psi, k = self.lane_carried(self.slalom, x, y, yaw)
                return self.lane_held(lane, e, psi, k, 0.6, ok=True)
            self.log(f'SLALOM: back to the camera lane at s={self.s:.2f} m')
            self.slalom = None
            self.lane_hist = []
            self.lane_rej_t = 0.0
        if lane[0] < 0.5:
            self.lane_hist = []
            self.lane_rej_t = 0.0
            self.straight_t = 0.0
            return lane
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
        the robot in the early runs."""
        g = self.gp
        if self.slalom is not None or not int(g('slalom_on')) or not self.blocks_trk \
                or not float(g('s_slalom_lo')) <= self.s <= float(g('s_slalom_hi')):
            self.straight_t = 0.0
            return
        dt = min(0.2, t - self.straight_last) if 0.0 <= t - self.straight_last < 0.3 else 0.0
        self.straight_last = t
        if abs(cand['k']) < 0.6 and abs(lane[3]) < 0.6 and lane[5] >= 0.4:
            self.straight_t += dt
        else:
            self.straight_t = 0.0
        if self.straight_t >= float(g('slalom_straight_s')):
            s_first = self.block_s0 if self.block_s0 is not None else min(k['s'] for k in self.blocks_trk)
            self.slalom = dict(cand, s_end=s_first + 1.0 + float(g('slalom_tail_m')))   # 3 blocks 0.5 m apart
            if g('block_lidar_priority'):
                # Track and steer in the same straight coordinate frame.
                self.slalom['k'] = 0.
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
        held[9], held[10], held[11] = -r * s * math.sin(psi), e + r * s * math.cos(psi), r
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
        self.track_blocks()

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
        dv_max = 0.10 if v > self.v_cmd else 0.15          # per 50 ms tick
        dw_max = 0.25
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
                u_ff = float(self.gp('speed_u_bias')) + float(self.gp('speed_u_gain')) * mag_cmd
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
        self.publish(0.0, 0.0)

    def front_blocked(self):
        """Close obstacle in the robot's footprint corridor, not only in a narrow
        bearing cone: an obstacle 0.1-0.2 m ahead but slightly off-centre can still be
        hit by the 0.216 m wide chassis."""
        rng = float(self.gp('emergency_range'))
        hw = float(self.gp('emergency_half_width'))
        for b, r, w, n in self.obs:
            if r >= rng:
                continue
            if abs(b) < float(self.gp('emergency_bearing')):
                return True
            x, y = r * math.cos(b), r * math.sin(b)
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
        if self.odom is None or ok < 0.5 or conf < 0.4 or abs(kappa) > 0.6:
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

    @staticmethod
    def vote_block_side(track, eta, stamp):
        """Remember independent, recent observations in the straight lane frame."""
        votes = track.setdefault('near_votes', [])
        votes[:] = [(t, e) for t, e in votes if 0 <= stamp - t <= 0.55]
        if votes and stamp - votes[-1][0] < 0.07:
            return
        if not 0.065 <= abs(eta) <= 0.32:
            return
        votes.append((stamp, eta))
        recent = [e for _, e in votes[-3:]]
        if len(recent) == 3 and all(e * eta > 0 for e in recent):
            track['near_eta'] = sorted(recent)[1]

    def track_blocks(self):
        """lidar clusters -> block tracks in lane coordinates (s of the block centre,
        side). A block is a narrow box not far from the lane centre, ahead of or beside
        the axle. Its position is taken in the odometry frame (stable while the robot
        yaws in the slalom). It stays tracked after leaving the lidar view (it is beside
        the robot then), until the manoeuvre is over."""
        adaptive = bool(self.gp('block_lidar_priority'))
        g = self.gp
        t = self.now()
        if (self.in_win('s_construction') or self.blocks_trk) and self.odom is not None \
                and t - self.odom_t < 0.5 and self.lane_odom is not None:
            _, ox, oy, yaw = self.odom
            cy, sy = math.cos(yaw), math.sin(yaw)
            frame = self.slalom if adaptive and self.slalom is not None else self.lane_odom
            th = frame['th']
            fx, fy, nx, ny = math.cos(th), math.sin(th), -math.sin(th), math.cos(th)
            for (b, r, w, n), (b1, r1, b2, r2) in zip(self.obs, self.obs_mid):
                x = 0.5 * (r1 * math.cos(b1) + r2 * math.cos(b2))      # centre of the box face
                y = 0.5 * (r1 * math.sin(b1) + r2 * math.sin(b2))
                bx, by = ox + x * cy - y * sy, oy + x * sy + y * cy    # in the odometry frame
                xi = (bx - ox) * fx + (by - oy) * fy                   # along the lane
                lateral = (bx - frame['px']) * nx + (by - frame['py']) * ny
                # The side of the block is taken in the robot frame from the lane seen in this
                # very frame: the odometry yaw lags while the robot swings, and a block a
                # metre ahead changes sides there. Only a calm frame counts (lane roughly
                # along the robot), and only once the robot runs along the straight before
                # the blocks (its lane line is fixed there) or the block is very close:
                # in the last turn of the zigzag the lane bends between the robot and the
                # block, and the block "changed sides".
                e_la = self.lane[2] if self.lane else 0.0
                psi = self.lane[3] if self.lane else 0.0
                calm = self.lane is not None and abs(psi) < 0.3
                eta = y - (e_la + psi * x)
                # before the layout is known a block must stand clearly aside from the
                # lane centre; afterwards any narrow box in the lane is one of the three
                eta_ok = abs(eta) <= 0.45 if self.block_layout else 0.08 <= abs(eta) <= 0.40
                if adaptive:
                    eta = lateral
                    eta_ok = abs(eta) <= 0.34 and 0.035 <= w <= 0.32
                if n >= 3 and w < 0.45 and -0.25 <= xi <= 1.6 and eta_ok:
                    sc = self.s + xi
                    # one track per block, matched by s only: a block seen from far can be
                    # on the "wrong" side while the robot swings in the slalom, that must
                    # not make a second, opposite track
                    candidates = (k for k in self.blocks_trk if abs(k['s'] - sc) < 0.20)
                    if adaptive:
                        # During a sharp turn several tracks may lie within the
                        # matching radius. Avoid pulling an old track forward.
                        hit = min((k for k in candidates if abs(k['origin_s'] - sc) < 0.19),
                                  key=lambda k: abs(k['s'] - sc), default=None)
                        if hit is None and xi < 0.18:
                            continue
                    else:
                        hit = next(candidates, None)
                    if hit is None:
                        hit = {'s': sc, 'origin_s': sc, 'side': 0.0, 'eta': 0.0, 'w': 0.0, 't': t}
                        self.blocks_trk.append(hit)
                        self.log(f'BLOCK: tracked at s={sc:.2f} m (xi={xi:.2f} eta={eta:+.2f} w={w:.2f}, '
                                 f'robot s={self.s:.2f})')
                    else:
                        hit['s'] = 0.5 * hit['s'] + 0.5 * sc
                    if adaptive:
                        if self.slalom is not None and 0.23 <= xi <= 1.15:
                            # Use the measured separation of both rows when
                            # the lane heading drifts along the slalom.
                            centres = [k['eta'] for k in self.blocks_trk if k['side']]
                            left, right = max(centres + [eta]), min(centres + [eta])
                            mid = 0.5 * (left + right) if 0.21 <= left - right <= 0.48 else 0.
                            self.vote_block_side(hit, eta - mid, t)
                            if 'near_eta' in hit and hit['near_votes'] and hit['near_votes'][-1][0] == t:
                                side = math.copysign(1., hit['near_eta'])
                                if hit['side'] != side:
                                    self.log(f"BLOCK: measured s={sc:.2f} side={side:+.0f} eta={hit['near_eta']:+.2f}")
                                hit['side'] = side
                                # Smooth the actual position independently from
                                # the side vote. A changing midpoint must not
                                # move an old measurement to a new position.
                                hit['eta'] = (0.85 * hit['eta'] + 0.15 * eta) if hit['w'] else eta
                                hit['w'] = 1.0
                        elif 0.15 <= xi <= 0.75 and 0.06 <= abs(lateral) <= 0.34:
                            # Before the fixed slalom line exists, take the side
                            # from the lane frame when the block is close and the
                            # lane frame is still valid.
                            self.vote_block_side(hit, lateral, t)
                            if 'near_eta' in hit and hit['near_votes'] and hit['near_votes'][-1][0] == t:
                                side = math.copysign(1., hit['near_eta'])
                                if hit['side'] != side:
                                    self.log(f"BLOCK: measured s={sc:.2f} side={side:+.0f} eta={hit['near_eta']:+.2f}")
                                hit['side'] = side
                                hit['eta'] = (0.85 * hit['eta'] + 0.15 * lateral) if hit['w'] else lateral
                                hit['w'] = 1.0
                        hit['t'] = t
                        continue
                    if xi <= 1.3 and calm and (self.slalom is not None or xi <= 0.5):   # a vote of the calm,
                        wt = 1.0 / (xi + 0.3) ** 2  # a close one counts much more (far: the lane heading matters)
                        hit['eta'] = (hit['eta'] * hit['w'] + eta * wt) / (hit['w'] + wt)
                        hit['w'] += wt
                        hit['side'] = math.copysign(1.0, hit['eta']) if abs(hit['eta']) >= 0.08 else 0.0
                    hit['t'] = t
        self.blocks_trk = [k for k in self.blocks_trk
                           if t - k['t'] < float(g('block_keep_s')) and k['s'] > self.s - 0.6]
        if adaptive:
            return  # each side was measured separately in the straight lane frame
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

    def block_offset(self, track, nominal, distance):
        side = track['side']
        if self.gp('block_lidar_priority'):
            # Keep the target inside the lane even for noisy centre estimates.
            return max(-0.20, min(0.20, track['eta'] - side * distance))
        return -side * nominal if track['w'] < 0.5 else track['eta'] - side * distance

    def block_profile(self, s_la):
        """lateral offset of the reference path at lane coordinate s_la: the lane line
        shifted so that the robot passes every tracked block `block_pass_dist` from its
        centre on its free side (the place of a block is measured by the lidar, so a lane
        line a few cm off does not matter; until the place is measured the shift is
        `avoid_offset` from the line), cosine blends in between. r0: the shift away from
        a block starts once the axle is r0 past it, r1: it is complete r1 before the
        next one."""
        g = self.gp
        d = float(g('avoid_offset'))
        pass_d = float(g('block_pass_dist'))
        trk = sorted((k for k in self.blocks_trk if k['side'] != 0.0), key=lambda k: k['s'])
        if not trk:
            return 0.0
        r0 = float(g('block_r0'))
        pts = [(trk[0]['s'] - 1.0, 0.0)]
        for i, k in enumerate(trk):
            eta = self.block_offset(k, d, pass_d)
            pts.append((k['s'] - float(g('block_enter')), eta))
            pts.append((k['s'] + r0, eta))
            if i + 1 < len(trk):
                n = trk[i + 1]
                pts.append((n['s'] + float(g('block_r1')),
                            self.block_offset(n, d, pass_d)))
        pts.append((trk[-1]['s'] + r0 + float(g('block_exit')), 0.0))
        pts.append((1e9, 0.0))
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= s_la <= x1:
                if x1 - x0 < 1e-6:
                    return y1
                u = (s_la - x0) / (x1 - x0)
                return y0 + (y1 - y0) * (0.5 - 0.5 * math.cos(math.pi * u))
        return 0.0

    # ---------------------------------------------------------------- lane following
    def lane_follow(self, v_des, offset=0.0, allow_lost=True, look=None, profile=None):
        """pure pursuit on the lane centre; returns nothing (publishes cmd).
        offset: lateral offset of the target, ramped; profile(s_la): offset taken
        from a function of the look-ahead lane coordinate (construction blocks);
        look: a shorter look-ahead for tight manoeuvres."""
        t = self.now()
        if self.lane is None or t - self.lane_t > 0.5:
            self.stop()
            return
        ok, conf = self.lane[0], self.lane[1]
        kappa = abs(self.lane[4])
        img_t = self.lane[12]
        if ok < 0.5:
            self.lost_t += 0.05
        else:
            self.lost_t = 0.0
            self.lost_reported = False
            self.e_last = self.lane[2]
            self.rec['phase'] = None
            self.rec['n'] = 0
        slow_s, stop_s = float(self.gp('lane_lost_slow_s')), float(self.gp('lane_lost_stop_s'))
        if self.lost_t > stop_s or (not allow_lost and self.lost_t > 0.3):
            if allow_lost and self.state == 'LANE' and self.slalom is None and self.recover():
                return                             # a step back, turning towards the lane last seen
            self.stop()
            if not self.lost_reported:
                self.lost_reported = True
                self.log(f'LANE_LOST at s={self.s:.2f} m, holding')
            return
        if self.lost_t > slow_s:
            v_des = min(v_des, 0.07)
        elif conf < float(self.gp('conf_slow')):
            v_des = min(v_des, v_des * 0.6)
        if kappa > 0.5:
            v_des = min(v_des, math.sqrt(float(self.gp('a_lat')) / kappa))
        v = max(0.05, v_des)
        rate = float(self.gp('offset_rate'))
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
        off = self.offset if profile is None else profile(self.s + xl)
        x, y = self.to_current_frame(px + off * nx, py + off * ny, img_t)
        if profile is not None and self.slalom is not None and self.gp('block_lidar_priority'):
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
        # Use the measured speed for steering so the robot does not pivot while
        # still accelerating; never use less than a small positive value.
        v_eff = min(v, max(self.v_meas, 0.05))
        w = 2.0 * v_eff * math.sin(alpha) / L
        # Do not amplify a noisy/low-quality lane estimate into full steering.
        steer_scale = 1.0
        if self.lane[1] < float(self.gp('conf_slow')):
            steer_scale *= 0.5
        if self.lane[5] < 0.5:
            steer_scale *= 0.5
        w *= max(0.25, steer_scale)
        if profile is not None:
            self.prof_n = getattr(self, 'prof_n', 0) + 1
            if self.prof_n % 8 == 0:               # the slalom, step by step (twice a second)
                self.log(f'SLALOM s={self.s:.2f} trk=' + ' '.join(f'({k["s"]:.2f},{k["side"]:+.0f},eta{k["eta"]:+.2f},'
                                                                 f'{t - k["t"]:.1f}s)' for k in self.blocks_trk)
                         + f' off={off:+.3f} e={self.lane[2]:+.2f} psi={self.lane[3]:+.2f} '
                           f'tgt=({x:+.2f},{y:+.2f}) alpha={alpha:+.2f} w={w:+.2f}')
        if self.front_blocked():
            self.stop()
            if not self.emergency_reported:
                self.emergency_reported = True
                self.log(f'OBSTACLE_AHEAD at s={self.s:.2f} m')
            return
        self.emergency_reported = False
        # Stall guard: command asks to go but the odometry shows the robot is not moving
        # (blocked wheel, obstacle or furniture). Stop instead of pushing forever and
        # winding the speed loop up.
        if v_des > 0.05 and self.v_meas < float(self.gp('stall_v_meas')) \
                and self.state in ('LANE', 'BAR_APPROACH', 'BAR_PASS', 'FINISH'):
            if getattr(self, 'stall_t0', None) is None:
                self.stall_t0 = t
            elif t - self.stall_t0 >= float(self.gp('stall_s')):
                self.stall_t0 = None
                self.stop()
                self.log(f'STALL at s={self.s:.2f} m ({self.state}): command v={v_des:.2f}, '
                         f'measured {self.v_meas:.2f} - stopping')
                self.set_state('IDLE')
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
            if self.light[0] == 3.0 and self.light[1] > 0.25:
                self.green_t += 0.05
            else:
                self.green_t = 0.0
            if self.green_t >= 0.25 or float(self.gp('s_start')) > 0.0:     # a zone test starts at once
                self.start_pose = self.odom
                self.last_xy = (self.odom[1], self.odom[2])
                self.yaw_ref = self.yaw_un
                self.s = float(self.gp('s_start'))
                self.set_state('ACCEL')
        elif self.state == 'ACCEL':
            self.step_accel()
        elif self.state == 'BRAKE_HOLD':
            self.stop()
            if t - self.t_state >= float(self.gp('brake_hold_s')):
                if int(self.gp('level')) == 0:
                    self.log('LEVEL 0: the braking zone is done - end of the level, standing still')
                    self.set_state('DONE')
                else:
                    self.set_state('LANE')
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
        elif self.state == 'DONE':
            self.stop()

    def step_accel(self):
        d_stop = float(self.gp('brake_target_s'))
        rem = d_stop - self.s
        v = min(float(self.gp('v_accel')), math.sqrt(max(0.0, 2.0 * float(self.gp('brake_dec')) * rem)))
        if rem <= 0.03 or (rem < 0.12 and self.v_cmd < 0.02):
            self.stop()
            self.log(f'BRAKE: stopped at s={self.s:.2f} m (zone centre {d_stop:.2f})')
            self.set_state('BRAKE_HOLD')
            return
        # The start straight is straight: hold the initial heading instead of
        # chasing the lane centre (the lane estimate on the start mat can be
        # biased and used to steer the robot off the track immediately).
        w = -1.2 * self.heading()
        w = max(-float(self.gp('w_max')), min(float(self.gp('w_max')), w))
        if self.front_blocked():
            self.stop()
            return
        self.publish(v, w)

    def zone_speed(self):
        s = self.s
        g = self.gp
        v = float(g('v_cruise'))
        if self.in_win('s_zigzag'):
            v = min(v, float(g('v_zigzag')))
        if self.in_win('s_construction') or self.blocks_trk:
            v = min(v, float(g('v_blocks')))
        if self.in_win('s_hairpin1'):
            v = min(v, float(g('v_hairpin')))
        if self.in_win('s_hairpin2'):
            v = min(v, float(g('v_hairpin2')))
        if s >= float(g('s_barrier')):
            v = min(v, float(g('v_barrier')))
        return v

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
        # parking entry: blue floor and/or the marker, only in this stretch and driving straight
        straight = self.lane is not None and abs(self.lane[4]) < 0.4 and abs(self.lane[3]) < 0.3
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
        # construction blocks: the reference path weaves between the tracked blocks
        if s >= float(g('s_barrier')) and int(g('level')) >= 4:
            self.bar = {'s_stop': None, 'open_t': 0.0, 'seen': False,
                        'reappear': 0, 'logged_timeout': False}
            self.set_state('BAR_APPROACH')
            return
        if g('block_lidar_priority') and self.in_win('s_construction') and any(
                not k['side'] and 0.0 < k['s'] - s < 0.34 for k in self.blocks_trk):
            self.stop()
            return
        if any(k['side'] for k in self.blocks_trk):
            self.lane_follow(self.zone_speed(), look=float(g('look_blocks')), profile=self.block_profile)
        else:
            self.lane_follow(self.zone_speed())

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
                self.log(f'BARRIER: stopped at s={self.s:.2f} m, stop bar {d:.2f} m ahead'
                         + (' (odometry fallback)' if s_fallback and self.bar['n_close'] < 2 else ''))
                self.set_state('BAR_WAIT')
                return
            near = (0.0 < d < 0.9) or self.s > float(g('s_stop_bar')) - 0.5
            self.lane_follow(float(g('v_barrier')) if near else float(g('v_bar_approach')))
        elif st == 'BAR_WAIT':
            self.stop()
            shield = self.land[BEAM_X] if self.land else -1.0
            if shield > 0.0:
                if not self.bar.get('seen'):
                    self.log(f'BARRIER: shield closed at ~{shield:.2f} m - waiting for the judge to raise it')
                self.bar['seen'] = True
                self.bar['open_t'] = 0.0
            else:
                self.bar['open_t'] = self.bar.get('open_t', 0.0) + 0.05
            waited = t - self.t_state
            gone = self.bar.get('open_t', 0.0) >= float(g('barrier_open_confirm_s'))
            if gone and self.bar.get('seen') and waited >= float(g('barrier_wait_min_s')):
                self.log(f'BARRIER: shield raised/gone, waited {waited:.1f} s')
                self.set_state('BAR_PASS')
            elif gone and not self.bar.get('seen') and bool(g('barrier_unseen_pass')) \
                    and waited >= float(g('barrier_unseen_wait_s')):
                self.log(f'BARRIER: shield never seen, passing by parameter after {waited:.1f} s')
                self.set_state('BAR_PASS')
            elif waited >= float(g('barrier_wait_max_s')) and not self.bar.get('logged_timeout'):
                self.bar['logged_timeout'] = True
                self.log(f'BARRIER: still waiting {waited:.1f} s '
                         f'(shield {"closed" if shield > 0 else "not seen"})')
        elif st == 'BAR_PASS':
            shield = self.land[BEAM_X] if self.land else -1.0
            if shield > 0.0:
                self.bar['reappear'] = self.bar.get('reappear', 0) + 1
                if self.bar['reappear'] >= 2:
                    self.stop()
                    self.log(f'BARRIER: shield reappeared at s={self.s:.2f} m - stopping and waiting')
                    self.set_state('BAR_WAIT')
                    return
            else:
                self.bar['reappear'] = 0
            if self.s - self.bar['s_stop'] >= float(g('barrier_pass_dist')):
                self.fin = {'at': None}
                self.set_state('FINISH')
                return
            self.lane_follow(float(g('v_barrier')), allow_lost=False)

    # ---------------------------------------------------------------- finish
    def step_finish(self):
        g = self.gp
        cx = self.land[CHECK_X] if self.land else -1.0
        # the band is looked for only where the lap ends (odometry, +-0.6 m a lap): plates
        # and arrows on the road elsewhere look like checkers to the detector
        if self.fin['at'] is None and self.s >= float(g('s_finish')) - 1.2:
            if cx > 0.0 and self.land_n != self.fin.get('n_land'):   # in two frames in a row: glare makes one
                self.fin['n_land'] = self.land_n
                self.fin['n_seen'] = self.fin.get('n_seen', 0) + 1
            elif cx <= 0.0:
                self.fin['n_seen'] = 0
            if self.fin.get('n_seen', 0) >= 2:
                self.fin['at'] = self.s + cx
                self.log(f'FINISH: checker band {cx:.2f} m ahead')
                # The checker band can look like a curved boundary. Complete
                # only the short straight after confirming the band twice.
                self.fin['course'] = self.yaw_un
        if self.fin['at'] is not None and self.s >= self.fin['at'] + float(g('finish_overshoot')):
            self.stop()
            self.log(f'DONE: lap finished, s={self.s:.2f} m, t={self.now() - self.t_launch:.1f} s')
            self.set_state('DONE')
            return
        if self.fin['at'] is not None:
            self.publish(float(g('v_finish')), 2.0 * wrap(self.fin['course'] - self.yaw_un))
        elif self.s >= float(g('s_finish')) + 0.30:
            self.stop()
        else:
            self.lane_follow(float(g('v_finish')))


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
