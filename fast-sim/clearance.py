"""Estimate planar separation from the three Gazebo blocks using recorder data."""
import argparse
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml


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


def report(log, src, layout):
    parts = list(footprint(src / "robocar_description/config/geometry.yaml"))
    package = src / "robocar_gazebo"
    meta = yaml.safe_load((package / "config/props_meta.yaml").read_text())
    with log.open() as f:
        samples = [(float(r["t"]), tuple(float(r[k]) for k in ("true_x", "true_y", "true_yaw")))
                   for r in csv.DictReader(f) if r["true_x"] and r["true_y"] and r["true_yaw"]]
    if not samples:
        raise ValueError("No Gazebo poses in recorder log")
    for number, line in enumerate(meta["blocks_" + layout], 1):
        x, y, _, roll, pitch, yaw = map(float, line.split())
        if roll or pitch or yaw:
            raise ValueError("Only axis-aligned blocks are supported")
        sdf = ET.parse(package / f"models/block{number}/model.sdf")
        dx, dy, _ = map(float, sdf.findtext(".//collision/geometry/box/size").split())
        block = (x, y, dx/2, dy/2)
        margin, t, name = min((gap(p, part, block), t, name)
                              for t, p in samples for name, part in parts)
        print(f"block {number}   {1000*margin:+.1f} mm   t={t:.2f} s   nearest part: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--src", type=Path, default=Path.home() / "robocar/src")
    parser.add_argument("--layout", choices=("alt", "rll"), default="alt")
    args = parser.parse_args()
    report(args.log, args.src, args.layout)
