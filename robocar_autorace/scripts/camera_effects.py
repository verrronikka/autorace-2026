#!/usr/bin/env python3
"""Sim-only: make the clean Gazebo camera behave like the real USB camera in
the auditorium. Sits between the bridge and the pipeline:

   /camera/image_raw_clean  ->  [this node]  ->  /camera/image_raw

Effects (all parameters, all off by default on the real robot):
  * sensor latency with jitter and rare spikes (frame re-stamped? NO: the
    header keeps the true capture stamp, so downstream latency compensation
    sees the real age),
  * exposure drift / overexposure (gain, gamma), white-balance drift,
  * glossy-floor glare: soft white streaks that wash tape colour out,
  * sensor noise + vignette,
  * passers-by: dark silhouettes crossing the view.
"""
import collections
import math
import random

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=5)


class CameraEffects(Node):

    def __init__(self):
        super().__init__('camera_effects')
        self.declare_parameters('', [
            ('enabled', True), ('in_topic', '/camera/image_raw_clean'), ('out_topic', '/camera/image_raw'),
            ('latency_mean_s', 0.045), ('latency_std_s', 0.015), ('latency_spike_prob', 0.03),
            ('latency_spike_s', 0.16),
            ('gain_jitter', 0.12), ('gamma_jitter', 0.10), ('wb_jitter', 0.08), ('overexpose_prob', 0.04),
            ('overexpose_gain', 1.6), ('noise_std', 0.012), ('vignette', 0.30),
            ('glare_prob', 0.25), ('glare_max', 2), ('glare_strength', 0.85),
            ('person_period_s', 18.0), ('person_speed', 0.9),
        ])
        gp = lambda k: self.get_parameter(k).value
        self.gp = gp
        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, gp('out_topic'), 5)
        self.create_subscription(Image, gp('in_topic'), self.on_image, SENSOR_QOS)
        self.create_timer(0.01, self.tick)
        self.queue = collections.deque()
        self.rng = random.Random(7)
        self.gain = 1.0
        self.gamma = 1.0
        self.wb = 1.0
        self.person = None                 # (x, w, h, vx, colour)
        self.next_person = self.now() + float(gp('person_period_s')) * 0.5
        self.get_logger().info('camera effects: %s' % ('ON' if gp('enabled') else 'off'))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_image(self, msg):
        t = self.now()
        lat = 0.0
        out_msg = msg
        if self.gp('enabled'):
            lat = max(0.0, self.rng.gauss(float(self.gp('latency_mean_s')), float(self.gp('latency_std_s'))))
            if self.rng.random() < float(self.gp('latency_spike_prob')):
                lat += float(self.gp('latency_spike_s'))
            try:
                img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
                img = self.apply(img, t)
                out_msg = self.bridge.cv2_to_imgmsg(img, 'bgr8')
                out_msg.header = msg.header          # keep the true capture stamp
            except Exception as e:
                self.get_logger().error(f'effects failed: {e!r}', throttle_duration_sec=2.0)
                out_msg = msg
        self.queue.append((t + lat, out_msg))
        if len(self.queue) > 60:
            self.queue.popleft()

    def apply(self, img, t):
        g = self.gp
        r = self.rng
        h, w = img.shape[:2]
        # slow exposure / white-balance drift + rare overexposure ("sun in the lens")
        self.gain = float(np.clip(self.gain + r.uniform(-0.03, 0.03), 0.75, 1.35))
        self.gamma = float(np.clip(self.gamma + r.uniform(-0.02, 0.02), 0.8, 1.3))
        self.wb = float(np.clip(self.wb + r.uniform(-0.015, 0.015), 0.9, 1.1))
        gain = self.gain * (float(g('overexpose_gain')) if r.random() < float(g('overexpose_prob')) else 1.0)
        x = img.astype(np.float32) / 255.0
        x = np.power(np.clip(x * gain, 0, 1), self.gamma)
        x[:, :, 2] *= self.wb            # R
        x[:, :, 0] /= self.wb            # B
        # glossy floor glare: soft vertical streaks in the lower-middle band
        if r.random() < float(g('glare_prob')):
            n = 1 + r.randrange(int(g('glare_max')))
            for _ in range(n):
                cw = r.uniform(0.05, 0.16) * w
                ch = r.uniform(0.15, 0.40) * h
                cx = r.uniform(0.1, 0.9) * w
                cy = r.uniform(0.45, 0.85) * h
                mask = np.zeros((h // 8, w // 8), np.float32)
                cv2.ellipse(mask, (int(cx / 8), int(cy / 8)), (int(cw / 8), int(ch / 8)), 0, 0, 360, 1.0, -1)
                mask = cv2.GaussianBlur(cv2.resize(mask, (w, h)), (0, 0), sigmaX=w / 25)
                x = x + (1.0 - x) * mask[:, :, None] * float(g('glare_strength')) * r.uniform(0.5, 1.0)
        # passers-by
        if self.person is None and t >= self.next_person:
            pw, ph = r.uniform(0.12, 0.22) * w, r.uniform(0.35, 0.6) * h
            self.person = [(-pw if r.random() < 0.5 else w + pw), pw, ph,
                           (1 if r.random() < 0.5 else -1) * float(g('person_speed')) * w,
                           tuple(int(c) for c in (r.uniform(40, 120), r.uniform(30, 110), r.uniform(20, 90)))]
            self.next_person = t + float(g('person_period_s')) * r.uniform(0.6, 1.4)
        if self.person is not None:
            p = self.person
            p[0] += p[3] * 0.0667
            x0, x1 = int(max(0, p[0])), int(min(w, p[0] + p[1]))
            y0 = int(h - p[2] - r.uniform(0, 0.05 * h))
            if x1 > x0:
                col = np.array(p[4], np.float32) / 255.0
                x[y0:, x0:x1] = x[y0:, x0:x1] * 0.15 + col * 0.85
            if p[0] + p[1] < 0 or p[0] > w:
                self.person = None
        # noise + vignette
        noise = np.random.normal(0.0, float(g('noise_std')), (h, w, 1)).astype(np.float32)
        x = x + noise
        vg = float(g('vignette'))
        if vg > 0:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
            x = x * (1.0 - vg * d[:, :, None] ** 2)
        return (np.clip(x, 0, 1) * 255.0).astype(np.uint8)

    def tick(self):
        t = self.now()
        while self.queue and self.queue[0][0] <= t:
            self.pub.publish(self.queue.popleft()[1])


def main():
    rclpy.init()
    node = CameraEffects()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
