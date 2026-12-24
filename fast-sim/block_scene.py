"""Generate test layouts in the scratch Gazebo package only. Not a controller input."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import yaml


def poses(meta, order):
    if order == 'alt':
        return meta['blocks_alt']
    if len(order) != 3 or set(order) - set('lr'):
        raise ValueError('Use three sides in travel order, e.g. rlr')
    # Take the two lane offsets from the simulator. No metric dimensions
    # were inferred from the phone footage.
    rows = {side: pose.split()[1] for side, pose in zip('lr', meta['blocks_alt'])}
    result = []
    for side, original in zip(order, meta['blocks_alt']):
        fields = original.split()
        fields[1] = rows[side]
        result.append(' '.join(fields))
    return result


def configure(package, order):
    path = package / 'config/props_meta.yaml'
    meta = yaml.safe_load(path.read_text())
    layout = poses(meta, order)
    # The bundled launch file only accepts alt/rll. Use the private alt
    # slot for this run, including before the judge moves the props.
    meta['blocks_alt'] = layout
    path.write_text(yaml.safe_dump(meta, sort_keys=False))
    world = package / 'worlds/autorace2026.sdf'
    tree = ET.parse(world)
    models = {el.findtext('uri'): el for el in tree.findall('.//include')}
    for number, pose in enumerate(layout, 1):
        models[f'model://block{number}'].find('pose').text = pose
    tree.write(world, encoding='utf-8', xml_declaration=True)
    print(f'Gazebo block order: {order}', flush=True)


if __name__ == '__main__':
    configure(Path(sys.argv[1]), sys.argv[2])
