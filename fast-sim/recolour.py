"""Recolour only the scratch Gazebo package for a camera regression test."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def recolour(models, brown):
    if brown not in (1, 2, 3):
        raise ValueError("BROWN_BLOCK must be 1, 2 or 3")
    for number in (1, 2, 3):
        path = models / f"block{number}" / "model.sdf"
        tree = ET.parse(path)
        # Match the bump material for one block. Leave geometry and poses intact.
        colour = "0.85 0.55 0.15 1" if number == brown else "0.95 0.95 0.95 1"
        for material in tree.findall(".//visual/material"):
            for name in ("ambient", "diffuse"):
                material.find(name).text = colour
        tree.write(path, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    recolour(Path(sys.argv[1]), int(sys.argv[2]))
