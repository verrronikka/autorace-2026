from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LaneDetection:
    error: float | None
    debug: np.ndarray
    paired: bool = True


def run_centres(row):
    """Locate individual paint strokes along a scan line."""
    edges = np.flatnonzero(np.diff(np.pad(row > 0, (1, 1))))
    return [
        (int(left) + int(right) - 1) / 2
        for left, right in zip(edges[::2], edges[1::2])
        if 2 <= right - left <= len(row) * 0.10
    ]


def keep_vertical_components(mask, min_height):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_HEIGHT] >= min_height) * 255
    return keep[labels]


class LaneDetector:
    """Estimate a lookahead point from pairs of yellow and white boundaries."""

    def __init__(self, roi_top, roi_bottom, sample_row, horizon, lane_width_slope,
                 yellow_low, yellow_high, white_low, white_high):
        if not 0 <= horizon < roi_top < sample_row < roi_bottom <= 1:
            raise ValueError('Expected horizon < roi_top < sample_row < roi_bottom')
        if lane_width_slope <= 0:
            raise ValueError('lane_width_slope must be positive')
        self.roi_top = roi_top
        self.roi_bottom = roi_bottom
        self.sample_row = sample_row
        self.horizon = horizon
        self.lane_width_slope = lane_width_slope
        self.yellow = (np.asarray(yellow_low, dtype=np.uint8),
                       np.asarray(yellow_high, dtype=np.uint8))
        self.white = (np.asarray(white_low, dtype=np.uint8),
                      np.asarray(white_high, dtype=np.uint8))

    def detect(self, frame):
        height, width = frame.shape[:2]
        top, bottom = int(height * self.roi_top), int(height * self.roi_bottom)
        aim_row = int(height * self.sample_row)
        hsv = cv2.cvtColor(frame[top:bottom], cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, *self.yellow)
        white = cv2.inRange(hsv, *self.white)
        debug = frame.copy()
        roi = debug[top:bottom]
        roi[yellow > 0] = (0, 190, 255)
        roi[white > 0] = (240, 240, 240)
        cv2.rectangle(debug, (0, top), (width - 1, bottom - 1), (140, 140, 140), 1)

        pairs = []
        single_edges = []
        predicted_centre = width / 2
        long_yellow = keep_vertical_components(yellow, max(8, height // 36))
        long_white = keep_vertical_components(white, max(8, height // 36))
        for row in range(top, bottom, max(1, height // 125)):
            expected_width = width * self.lane_width_slope * (row / height - self.horizon)
            candidates = [
                (left, right)
                for left in run_centres(yellow[row - top])
                for right in run_centres(white[row - top])
                if 0.55 * expected_width <= right - left <= 1.65 * expected_width
            ]
            if candidates:
                left, right = min(candidates, key=lambda pair: (
                    abs(pair[1] - pair[0] - expected_width)
                    + 1.6 * abs(sum(pair) / 2 - predicted_centre)
                ))
                predicted_centre = (left + right) / 2
                pairs.append((row, predicted_centre))
                cv2.circle(debug, (round(left), row), 3, (0, 210, 255), -1)
                cv2.circle(debug, (round(right), row), 3, (255, 255, 255), -1)
                cv2.circle(debug, (round(predicted_centre), row), 2, (0, 210, 0), -1)
                continue

            # Use a continuous edge when the inner or outer boundary leaves the view.
            estimates = [
                edge + expected_width / 2 for edge in run_centres(long_yellow[row - top])
            ] + [
                edge - expected_width / 2 for edge in run_centres(long_white[row - top])
            ]
            estimates = [estimate for estimate in estimates if 0 <= estimate < width]
            if estimates:
                centre = min(estimates, key=lambda estimate: abs(estimate - predicted_centre))
                if abs(centre - predicted_centre) <= width * 0.22:
                    predicted_centre = centre
                    single_edges.append((row, centre))

        near_target = [pair for pair in pairs if abs(pair[0] - aim_row) < height * 0.025]
        paired = len(near_target) >= 4
        supported = near_target if paired else pairs + single_edges
        if len(supported) < 4:
            return LaneDetection(None, debug)

        rows, centres = np.asarray(supported).T
        closest = np.argsort(np.abs(rows - aim_row))[:5]
        target = np.median(centres[closest])
        target_row = int(np.median(rows[closest]))
        cv2.line(debug, (width // 2, target_row), (round(target), target_row), (0, 0, 255), 2)
        cv2.circle(debug, (round(target), target_row), 5, (0, 210, 0), -1)
        # Positive ROS yaw turns left, towards smaller image-column coordinates.
        return LaneDetection((width / 2 - target) / (width / 2), debug, paired)
