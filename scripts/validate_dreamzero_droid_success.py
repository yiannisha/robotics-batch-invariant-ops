"""Validate custom DROID placement scoring with actual simulator fixtures.

This deliberately places objects; it is an evaluator test, never policy success.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from scripts.dreamzero_droid_runtime import boot
from scripts.dreamzero_droid_success import DroidPlacementScorer, rotation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', required=True, type=int, choices=(1, 2, 3))
    p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--geometry', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    geometry = json.loads(a.geometry.read_text())
    scorer = DroidPlacementScorer(a.scene, geometry)
    gg = geometry[str(a.scene)]
    app, env = boot(a.scene, 42, a.gpu_uuid)
    base = env.unwrapped
    target = base.scene[gg['target']['name']]
    container = base.scene[gg['container']['name']]
    report = {'metric': scorer.name, 'scene': a.scene, 'policy_inference': False,
              'official_success_metric': False, 'cases': []}
    for name in ('placed_released', 'outside_released', 'inside_closed_gripper'):
        obs, _ = env.reset(seed=42)
        obs, _ = env.reset(seed=42)
        cp = container.data.root_state_w[0].detach().cpu().numpy().copy()
        cavity = rotation(cp[3:7]) * scorer.nominal_receptacle.inv()
        nominal_target = rotation(gg['target']['nominal_quaternion_wxyz'])
        if a.scene == 2:
            # The can's long axis must enter the narrow mug vertically. A
            # horizontal can has inadequate collider clearance and is not a
            # valid positive placement fixture.
            nominal_target = Rotation.from_euler('y', 90, degrees=True) * nominal_target
        local_points = nominal_target.apply(scorer.points)
        center = (local_points.max(0) + local_points.min(0)) / 2
        offset = np.r_[np.asarray(scorer.spec['center_xy']) - center[:2],
                       scorer.spec['floor_z'] + .006 - local_points[:, 2].min()]
        if name == 'outside_released':
            offset[1] += .30
        target_rotation = cavity * nominal_target
        xyzw = target_rotation.as_quat()
        state = np.r_[cp[:3] + cavity.apply(offset), xyzw[[3, 0, 1, 2]], np.zeros(6)].astype(np.float32)
        target.write_root_state_to_sim(torch.tensor(state, device=base.device)[None])
        base.sim.forward()
        base.scene.update(base.physics_dt)
        joints = obs['policy']['arm_joint_pos'].detach().cpu().numpy().reshape(7)
        hold = torch.tensor(np.r_[joints, float(name == 'inside_closed_gripper')],
                            device=base.device, dtype=torch.float32)[None]
        scorer.reset()
        frames = []
        for step in range(120):
            obs, _, _, trunc, _ = env.step(hold)
            assert not bool(trunc.item())
            ts = target.data.root_state_w[0].detach().cpu().numpy().copy()
            cs = container.data.root_state_w[0].detach().cpu().numpy().copy()
            grip = float(obs['policy']['gripper_pos'].item())
            metric = scorer.frame(ts[:7], ts[7:], cs[:7], cs[7:], grip)
            frames.append({'step': step, 'target': ts.tolist(), 'container': cs.tolist(),
                           'gripper_fraction': grip, 'metric': metric})
        expected = name == 'placed_released'
        cameras = {k: obs['policy'][k][0, ..., :3].detach().cpu().numpy().copy()
                   for k in ('external_cam', 'external_cam_2', 'wrist_cam')}
        np.savez_compressed(a.output / f'{name}.cameras.npz', **cameras)
        row = {'name': name, 'expected_success': expected, 'actual_success': scorer.success,
               'pass': scorer.success == expected, 'frames': frames}
        report['cases'].append(row)
        (a.output / 'fixtures.json').write_text(json.dumps(report, indent=2) + '\n')
        print('SUCCESS_FIXTURE', name, scorer.success, 'expected', expected, flush=True)
    report['all_cases_pass'] = all(x['pass'] for x in report['cases'])
    (a.output / 'fixtures.json').write_text(json.dumps(report, indent=2) + '\n')
    env.close()
    app.close()
    if not report['all_cases_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
