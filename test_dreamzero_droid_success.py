"""Semantic controls for the custom DROID success metric, not policy outcomes."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.dreamzero_droid_success import DroidPlacementScorer, rotation


GEOMETRY = Path(__file__).parent / 'results/dreamzero/preparation20261201/geometry_candidate.json'


def placed(scene):
    geometry = json.loads(GEOMETRY.read_text())
    scorer = DroidPlacementScorer(scene, geometry)
    row = geometry[str(scene)]
    cp = np.r_[row['container']['nominal_position'], row['container']['nominal_quaternion_wxyz']]
    tp = np.r_[row['target']['nominal_position'], row['target']['nominal_quaternion_wxyz']]
    mesh = rotation(tp[3:]).apply(scorer.points)
    center = (mesh.max(0) + mesh.min(0)) / 2
    tp[:2] = cp[:2] + scorer.spec['center_xy'] - center[:2]
    tp[2] = cp[2] + scorer.spec['floor_z'] + .002 - mesh[:, 2].min()
    return scorer, tp, cp


@pytest.mark.parametrize('scene', (1, 2, 3))
def test_settled_released_placement_requires_one_second_and_reset(scene):
    scorer, tp, cp = placed(scene)
    for _ in range(14):
        m = scorer.frame(tp, np.zeros(6), cp, np.zeros(6), 0.)
        assert m['eligible'] and not m['success']
    assert scorer.frame(tp, np.zeros(6), cp, np.zeros(6), 0.)['success']
    json.dumps(m)
    scorer.reset()
    assert not scorer.frame(tp, np.zeros(6), cp, np.zeros(6), 0.)['success']


@pytest.mark.parametrize('scene', (1, 2, 3))
@pytest.mark.parametrize('case', ('outside', 'hovering', 'below_floor', 'held', 'moving', 'tipped'))
def test_invalid_placements_cannot_accumulate_success(scene, case):
    scorer, tp, cp = placed(scene)
    tv, cv, grip = np.zeros(6), np.zeros(6), 0.
    if case == 'outside':
        tp[0] += .3
    elif case == 'hovering':
        tp[2] += .3
    elif case == 'below_floor':
        tp[2] -= .1
    elif case == 'held':
        grip = 1.
    elif case == 'moving':
        tv[0] = .1
    else:
        cp[3:] = [1., 0., 0., 0.] if scene in (1, 2) else [0., 1., 0., 0.]
    for _ in range(30):
        m = scorer.frame(tp, tv, cp, cv, grip)
        assert not m['eligible'] and not m['success']
