"""Predeclare varied DROID layouts independently of neural-policy outcomes.

Index zero is the released default layout. Other indices apply small, explicit
XY/yaw offsets to the default object/receptacle poses. These are custom layout
variations, not an official benchmark distribution; each needs reset checks.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--count', type=int, default=10)
    p.add_argument('--bank-seed', type=int, default=20261201)
    a = p.parse_args()
    assert a.count > 0
    a.output.mkdir(parents=True, exist_ok=False)
    for scene, names, xy in [(1, ('rubiks_cube', '_24_bowl'), (.025, .020)),
                              (3, ('_11_banana', 'small_KLT_visual_collision'), (.015, .015))]:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([a.bank_seed, scene])))
        for index in range(a.count):
            bodies = {}
            if index:
                for name, extent in zip(names, xy):
                    delta = rng.uniform(-extent, extent, size=2)
                    bodies[name] = {'translation_world': [float(delta[0]), float(delta[1]), 0.],
                                    'yaw_degrees': float(rng.uniform(-10., 10.))}
            row = {'schema': 'dreamzero_droid_initial_offsets_v1', 'scene': scene, 'index': index,
                   'seed': 42 + index, 'bank_seed': a.bank_seed, 'bodies': bodies,
                   'policy_outcomes_used': False, 'reset_qualification_required': True,
                   'official_initial_distribution': index == 0}
            (a.output / f'scene{scene}_start{index:03d}.json').write_text(json.dumps(row, indent=2)+'\n')


if __name__ == '__main__':
    main()
