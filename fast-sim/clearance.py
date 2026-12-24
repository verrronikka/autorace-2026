"""Estimate planar separation from the three Gazebo blocks using recorder data."""
import argparse
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

from block_scene import poses


def footprint(path):
    parts = json.loads(path.read_text())["components"]
    for name, part in parts.items():
        local = map(float, part["xyz"].split())
        offset = map(float, part["bbox_origin"].split())
        x, y, z = [a + b for a, b in zip(local, offset)]
        dx, dy, dz = [float(x) / 2 for x in part["bbox_size"].split()]
        if name == "caster":  # simulation uses a sphere here
            dx = dy = 0.0425
        yield name, (x, y, dx, dy)


def gap(pose, part, block):
    """Signed separating-axis margin. Positive implies the rectangles are disjoint."""
    x, y, yaw = pose
    u, v, a, b = part
    bx, by, h, k = block
    c, s = math.cos(yaw), math.sin(yaw)
    rx, ry = bx - (x + c*u - s*v), by - (y + s*u + c*v)
    return max(abs(rx) - h - abs(c)*a - abs(s)*b,
               abs(ry) - k - abs(s)*a - abs(c)*b,
               abs(c*rx + s*ry) - a - abs(c)*h - abs(s)*k,
               abs(c*ry - s*rx) - b - abs(s)*h - abs(c)*k)


def route_margins(samples, parts, positions, lane_y):
    """Check the construction straight only, using the vehicle body, not the trail."""
    low, high = sorted(lane_y)
    start, end = positions[0][0] + 0.18, positions[-1][0] - 0.18
    start_index = next((i for i, (_, (x, y, _)) in enumerate(samples)
                        if end < x <= start and low < y < high), None)
    if start_index is None:
        raise ValueError("No entry into the straight")
    segment = []
    for t, pose in samples[start_index:]:
        segment.append((t, pose))
        if pose[0] <= end:
            break
    if segment[0][1][0] < positions[0][0] or segment[-1][1][0] > end:
        raise ValueError("The track does not cover all three blocks")
    edge = math.inf
    for _, (x, y, yaw) in segment:
        c, s = math.cos(yaw), math.sin(yaw)
        for _, (u, v, a, b) in parts:
            cy = y + s*u + c*v
            radius = abs(s)*a + abs(c)*b
            edge = min(edge, cy - radius - low, high - cy - radius)
    crossed = []
    for bx, by in positions:
        _, (_, y, _) = min(segment, key=lambda row: abs(row[1][0] - bx))
        # On this east-to-west straight, higher world y is to the right.
        crossed.append((y - by) * (by - (low + high) / 2) < 0)
    return edge, crossed


def report(log, src, layout, check_route=False):
    parts = list(footprint(src / "robocar_description/config/geometry.yaml"))
    package = src / "robocar_gazebo"
    meta = yaml.safe_load((package / "config/props_meta.yaml").read_text())
    with log.open() as f:
        samples = [(float(r["t"]), tuple(float(r[k]) for k in ("true_x", "true_y", "true_yaw")))
                   for r in csv.DictReader(f) if r["true_x"] and r["true_y"] and r["true_yaw"]]
    if not samples:
        raise ValueError("No Gazebo poses in recorder log")
    positions, gaps = [], []
    for number, line in enumerate(poses(meta, layout), 1):
        x, y, _, roll, pitch, yaw = map(float, line.split())
        if roll or pitch or yaw:
            raise ValueError("Only axis-aligned blocks are supported")
        sdf = ET.parse(package / f"models/block{number}/model.sdf")
        dx, dy, _ = map(float, sdf.findtext(".//collision/geometry/box/size").split())
        block = (x, y, dx/2, dy/2)
        margin, t, name = min((gap(p, part, block), t, name)
                              for t, p in samples for name, part in parts)
        positions.append((x, y))
        gaps.append(margin)
        print(f"block {number}   {1000*margin:+.1f} mm   t={t:.2f} s   nearest part: {name}")


    if check_route:
        lane_y = yaml.safe_load((package / "config/track2026.yaml").read_text())["top_lane_y"]
        edge, crossed = route_margins(samples, parts, positions, lane_y)
        print(f"Edge margin: {edge*1000:+.1f} mm, passed on free sides: {crossed}")
        if edge <= 0 or min(gaps) <= 0 or not all(crossed):
            raise SystemExit("Construction route check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--src", type=Path, default=Path.home() / "robocar/src")
    parser.add_argument("--layout", help="alt or three sides e.g. rlr", default="alt")
    parser.add_argument("--check-route", action="store_true")
    args = parser.parse_args()
    report(args.log, args.src, args.layout, args.check_route)
