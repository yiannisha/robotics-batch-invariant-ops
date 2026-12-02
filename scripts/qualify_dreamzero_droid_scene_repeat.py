"""Cold fixed-command reset/observation qualification for a DROID scene.

This replays an explicitly bound command trace; it does not perform policy
inference or produce task-success statistics. Rendering uses the separately
labelled frozen genuine-render sensor map.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from scripts.dreamzero_droid_runtime import boot
from scripts.dreamzero_droid_success import DroidPlacementScorer
from scripts.dreamzero_droid_oracle_state import DroidOracleState
from scripts.dreamzero_observation_oracle import FrozenObservationOracle, file_sha
from scripts.qualify_dreamzero_droid_reset import flatten, array_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=int, choices=(1, 3), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--geometry', type=Path, required=True)
    p.add_argument('--commands-episode', type=Path, required=True)
    p.add_argument('--start-definition', type=Path, required=True)
    p.add_argument('--simulation-identity', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--observation-bank', type=Path, required=True)
    p.add_argument('--oracle-mode', choices=('prime', 'read-only'), required=True)
    p.add_argument('--oracle-manifest-sha256')
    p.add_argument('--controls', type=int, choices=(8, 16, 450), default=450)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    identity = json.loads(a.simulation_identity.read_text())
    for row in identity['retained_files']:
        assert file_sha(row['path']) == row['sha256'], row['path']
    commands = json.loads(a.commands_episode.read_text())
    actions = np.asarray([x['action'] for x in commands['trajectory']], dtype=np.float32)
    assert actions.shape == (450, 8) and np.isfinite(actions).all()
    start = json.loads(a.start_definition.read_text())
    assert start['scene'] == a.scene and start['seed'] == a.seed and start['policy_outcomes_used'] is False
    app, env = boot(a.scene, a.seed, a.gpu_uuid, renderer='native', defer_timeout=True)
    base = env.unwrapped
    try:
        obs, _ = env.reset(seed=a.seed)
        obs, _ = env.reset(seed=a.seed)
        from scipy.spatial.transform import Rotation
        scorer = DroidPlacementScorer(a.scene, a.geometry)
        assert set(start['bodies']).issubset({scorer.geometry[k]['name'] for k in ('target', 'container')})
        for name, changes in start['bodies'].items():
            delta = np.asarray(changes['translation_world'], dtype=np.float64)
            yaw = float(changes['yaw_degrees'])
            assert delta.shape == (3,) and delta[2] == 0. and np.abs(delta[:2]).max() <= .025 and abs(yaw) <= 10.
            body = base.scene[name]
            state = body.data.root_state_w[0].detach().cpu().numpy().copy()
            state[:3] += delta.astype(np.float32)
            q = state[3:7]
            rotated = Rotation.from_euler('z', yaw, degrees=True) * Rotation.from_quat(q[[1, 2, 3, 0]])
            state[3:7] = rotated.as_quat()[[3, 0, 1, 2]].astype(np.float32)
            state[7:] = 0.
            body.write_root_state_to_sim(torch.tensor(state, device=base.device)[None])
        if start['bodies']:
            base.sim.forward()
            base.scene.update(base.physics_dt)
        hold = np.r_[obs['policy']['arm_joint_pos'].detach().cpu().numpy().reshape(7), 0.].astype(np.float32)
        for _ in range(8):
            obs, *_ = env.step(torch.tensor(hold, device=base.device)[None])
        base.episode_length_buf.zero_()
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        state_adapter = DroidOracleState(base, a.scene, identity)
        configuration = dict(state_adapter.configuration)
        configuration['fixed_command_qualification'] = {
            'script_sha256': file_sha(__file__), 'command_source_sha256': file_sha(a.commands_episode),
            'controls': a.controls, 'purpose': 'reset_qualification_without_policy_inference'}
        oracle = FrozenObservationOracle(a.observation_bank, configuration, a.oracle_mode,
                                          a.oracle_manifest_sha256)
        (a.output / 'oracle_configuration.json').write_text(json.dumps(configuration, indent=2)+'\n')
        (a.output / 'oracle_inputs').mkdir()
        rows = []
        initial = {k: array_hash(v) for k, v in flatten(base.scene.get_state()).items()}
        for step, action in enumerate(actions[:a.controls]):
            receipt = None
            if step % 8 == 0:
                arrays = state_adapter.arrays(step, a.seed)
                snapshot = a.output / 'oracle_inputs' / f'{step:06d}.npz'
                np.savez_compressed(snapshot, **arrays)
                images = {name: obs['policy'][name].detach().cpu().numpy().copy()
                          for name in ('external_cam', 'external_cam_2', 'wrist_cam')}
                _, receipt = oracle.lookup(arrays, images)
                receipt.update(control_step=step, input_snapshot_sha256=file_sha(snapshot))
            obs, _, terminated, truncated, _ = env.step(torch.tensor(action, device=base.device)[None])
            assert not bool(terminated.item()) and not bool(truncated.item())
            state = flatten(base.scene.get_state())
            rows.append({'step': step, 'action_sha256': array_hash(action),
                         'state_hashes': {k: array_hash(v) for k, v in state.items()}, 'oracle': receipt})
            if step % 100 == 0:
                print('FIXED_REPLAY_STEP', step, flush=True)
        (a.output / 'repeat.json').write_text(json.dumps({'purpose': 'fixed_command_scene_reset_qualification',
            'scene': a.scene, 'seed': a.seed, 'controls': a.controls, 'start_definition': start,
            'command_source_sha256': file_sha(a.commands_episode), 'policy_inference': False,
            'success_campaign_started': False, 'native_RTX_determinism_claimed': False,
            'oracle_mode': a.oracle_mode, 'frozen_manifest_sha256': a.oracle_manifest_sha256,
            'initial_state': initial, 'trajectory': rows}, indent=2)+'\n')
    finally:
        env.close()
        app.close()


if __name__ == '__main__':
    main()
