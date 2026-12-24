"""Evaluate a Gazebo parking manoeuvre using recorded poses and model bounds."""
import argparse
import csv
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

from clearance import footprint, gap


def inside(pose, part, bounds):
    """Minimum signed distance of a rotated component to the cell boundary."""
    x, y, yaw = pose
    dx, dy, a, b = part
    c, s = math.cos(yaw), math.sin(yaw)
    x += c * dx - s * dy
    y += s * dx + c * dy
    rx, ry = abs(c)*a + abs(s)*b, abs(s)*a + abs(c)*b
    x0, y0, x1, y1 = bounds
    return min(x-x0-rx, x1-x-rx, y-y0-ry, y1-y-ry)


def evaluate(log, src, occupied):
    package = src / 'robocar_gazebo'
    track = yaml.safe_load((package / 'config/track2026.yaml').read_text())
    props = yaml.safe_load((package / 'config/props_meta.yaml').read_text())
    marker = 'marker_' + occupied
    bx, by, *_ = map(float, props['markers'][marker].split())
    model = ET.parse(package / 'models' / marker / 'model.sdf')
    a, b, _ = map(float, model.findtext('.//collision/geometry/box/size').split())
    box = bx, by, a/2, b/2
    free = 1 if occupied == 'right' else 2
    cell = track['parking_cells'][free-1]
    parts = list(footprint(src / 'robocar_description/config/geometry.yaml'))
    with log.open() as stream:
        rows = [(float(row['t']), row['state'],
                 tuple(float(row[k]) for k in ('true_x', 'true_y', 'true_yaw')))
                for row in csv.DictReader(stream)]
    if not all(math.isfinite(v) for _, _, pose in rows for v in pose):
        raise ValueError('Non-finite Gazebo pose')
    wait = [(t, pose) for t, state, pose in rows if state == 'PARK_WAIT']
    if not wait or wait[-1][0] - wait[0][0] < 1.8:
        raise ValueError('No complete parking pause')
    margin, name = min((inside(pose, part, cell), name)
                       for _, pose in wait for name, part in parts)
    distance = min(gap(pose, part, box) for _, _, pose in rows for _, part in parts)
    lane = next((pose for t, st, pose in rows if t > wait[-1][0] and st == 'LANE'), None)
    if lane is None:
        raise ValueError('Missing lane return')
    low, high = sorted(track['mid_lane_y'])
    lane_margin = min(inside(lane, part, (-math.inf, low, math.inf, high)) for _, part in parts)
    print(f'free cell {free}, minimum margin {margin*1000:.1f} mm ({name}), '
          f'marker gap {distance*1000:.1f} mm, lane return margin {lane_margin*1000:.1f} mm')
    if min(margin, distance, lane_margin) <= 0 or math.cos(lane[2]) < 0.95:
        raise SystemExit('Parking check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--occupied', choices=('left', 'right'), required=True)
    parser.add_argument('--src', type=Path, default=Path.home() / 'robocar/src')
    args = parser.parse_args()
    evaluate(args.log, args.src, args.occupied)
