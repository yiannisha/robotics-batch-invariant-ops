"""One cold-process DreamZero DROID episode, or a frozen companion collection.

Used for preliminary full-episode reset/invariant qualification. No campaign
or outcome-based start selection is launched by this script. A batch keeps its
membership and target slot throughout the episode so AR caches retain identity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import random

import numpy as np
import torch

from scripts.dreamzero_droid_runtime import boot
from scripts.dreamzero_droid_success import DroidPlacementScorer
from scripts.qualify_dreamzero_droid_reset import flatten, array_hash
from scripts.run_dreamzero_droid_pairs import observation
from scripts.dreamzero_observation_oracle import FrozenObservationOracle, file_sha
from scripts.dreamzero_droid_oracle_state import DroidOracleState


PROMPTS = {1: 'put the cube in the bowl', 2: 'pick up the can and put it in the mug',
           3: 'put the banana in the bin'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=int, choices=(1, 2, 3), default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--geometry', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--queue', type=Path)
    p.add_argument('--request-start-index', type=int, default=0)
    p.add_argument('--mode', choices=('native', 'invariant'))
    p.add_argument('--batch-size', type=int, choices=(1, 2), default=1)
    p.add_argument('--target-slot', type=int, choices=(0, 1), default=0)
    p.add_argument('--companion', type=Path)
    p.add_argument('--collect-only', action='store_true')
    p.add_argument('--observation-bank', type=Path)
    p.add_argument('--oracle-mode', choices=('prime', 'read-only'))
    p.add_argument('--oracle-manifest-sha256')
    p.add_argument('--simulation-identity', type=Path)
    p.add_argument('--start-definition', type=Path)
    a = p.parse_args()
    assert a.target_slot < a.batch_size
    if not a.collect_only:
        assert a.queue and a.mode
        assert a.observation_bank and a.oracle_mode and a.simulation_identity, 'Native RTX observations are not qualified; use the explicit cached-render configuration'
        ready = json.loads((a.queue / 'ready.json').read_text())
        assert ready['mode'] == a.mode and ready['compile'] == 'eager'
        assert Path(f"/proc/{ready['pid']}").exists(), 'Stale worker readiness'
        if a.batch_size == 2:
            assert a.companion
    a.output.mkdir(parents=True, exist_ok=False)
    app, env = boot(a.scene, a.seed, a.gpu_uuid, renderer='native', defer_timeout=True)
    base = env.unwrapped
    obs, _ = env.reset(seed=a.seed)
    obs, _ = env.reset(seed=a.seed)
    start_definition = None
    if a.start_definition:
        from scipy.spatial.transform import Rotation
        start_definition = json.loads(a.start_definition.read_text())
        assert start_definition['scene'] == a.scene and start_definition['seed'] == a.seed
        assert start_definition['policy_outcomes_used'] is False
        allowed = {DroidPlacementScorer(a.scene, a.geometry).geometry[k]['name'] for k in ('target', 'container')}
        assert set(start_definition['bodies']).issubset(allowed)
        for name, changes in start_definition['bodies'].items():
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
        if start_definition['bodies']:
            base.sim.forward()
            base.scene.update(base.physics_dt)
    q = obs['policy']['arm_joint_pos'].detach().cpu().numpy().reshape(7)
    hold = np.r_[q, 0.].astype(np.float32)
    for _ in range(8):
        obs, *_ = env.step(torch.tensor(hold, device=base.device)[None])
    base.episode_length_buf.zero_()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    oracle, oracle_state = None, None
    if a.observation_bank:
        assert a.oracle_mode and a.simulation_identity
        identity = json.loads(a.simulation_identity.read_text())
        for row in identity['retained_files']:
            assert file_sha(row['path']) == row['sha256'], ('Pinned simulation asset/source changed', row['path'])
        oracle_state = DroidOracleState(base, a.scene, identity)
        (a.output / 'oracle_configuration.json').write_text(json.dumps(oracle_state.configuration, indent=2)+'\n')
        (a.output / 'world_configuration.usda').write_bytes(oracle_state.world_layer_bytes)
        oracle = FrozenObservationOracle(a.observation_bank, oracle_state.configuration, a.oracle_mode,
                                          a.oracle_manifest_sha256)
        (a.output / 'oracle_inputs').mkdir()

    def canonical_observation(current_obs, step):
        if oracle is None:
            return None
        arrays = oracle_state.arrays(step, a.seed)
        snapshot = a.output / 'oracle_inputs' / f'{step:06d}.npz'
        np.savez_compressed(snapshot, **arrays)
        images = {k: current_obs['policy'][k].detach().cpu().numpy().copy()
                  for k in ('external_cam', 'external_cam_2', 'wrist_cam')}
        result, receipt = oracle.lookup(arrays, images)
        for key, value in result.items():
            original = current_obs['policy'][key]
            assert original.shape == value.shape and original.dtype == torch.uint8
            current_obs['policy'][key] = torch.as_tensor(value, device=original.device, dtype=original.dtype)
        receipt.update(control_step=step, input_snapshot=str(snapshot), input_snapshot_sha256=file_sha(snapshot))
        return receipt

    initial_oracle_receipt = canonical_observation(obs, 0)
    frames = {}
    initial = observation(obs, frames, PROMPTS[a.scene])
    np.savez_compressed(a.output / 'initial_observation.npz', **initial)
    initial_state = flatten(base.scene.get_state())
    np.savez_compressed(a.output / 'initial_state.npz', **initial_state)
    initial_hashes = {k: array_hash(v) for k, v in initial_state.items()}
    if a.collect_only:
        alternative = hold.copy()
        alternative[0] += .2
        for _ in range(8):
            obs, *_ = env.step(torch.tensor(alternative, device=base.device)[None])
        companion_oracle_receipt = canonical_observation(obs, 8)
        companion = observation(obs, {}, PROMPTS[a.scene])
        np.savez_compressed(a.output / 'companion_observation.npz', **companion)
        (a.output / 'collection.json').write_text(json.dumps({'scene': a.scene, 'seed': a.seed,
            'initial_state': initial_hashes, 'policy_inference': False, 'renderer': 'frozen_native_render_oracle',
            'initial_oracle': initial_oracle_receipt, 'companion_oracle': companion_oracle_receipt}, indent=2)+'\n')
        if start_definition is not None:
            path = a.output / 'collection.json'
            report = json.loads(path.read_text())
            report.update(start_definition=start_definition, start_definition_sha256=file_sha(a.start_definition))
            path.write_text(json.dumps(report, indent=2)+'\n')
        env.close()
        app.close()
        return
    companion = None
    if a.companion:
        with np.load(a.companion) as d:
            companion = {k: d[k].copy() for k in d.files}
        assert str(companion['annotation.language.action_text']) == PROMPTS[a.scene]
    scorer = DroidPlacementScorer(a.scene, a.geometry)
    target_body = base.scene[scorer.geometry['target']['name']]
    container_body = base.scene[scorer.geometry['container']['name']]
    index = a.request_start_index
    records = []
    for step in range(450):
        if step % 8 == 0:
            oracle_receipt = initial_oracle_receipt if step == 0 else canonical_observation(obs, step)
            target = initial if step == 0 else observation(obs, frames, PROMPTS[a.scene])
            members = [target]
            if a.batch_size == 2:
                other = {k: np.repeat(v[-1:], target[k].shape[0], axis=0) if k.startswith('video.') else v
                         for k, v in companion.items()}
                members = [target, other] if a.target_slot == 0 else [other, target]
            batch = {k: np.stack([x[k] for x in members]) for k in target}
            batch.update(_reset=np.asarray(step == 0), _target_slot=np.asarray(a.target_slot),
                         _sample_seeds=np.full(a.batch_size, 1140, dtype=np.int64))
            stem = a.queue / f'{index:06d}'
            request = Path(str(stem)+'.request.npz')
            assert not request.exists(), request
            tmp = Path(str(stem)+'.tmp.npz')
            np.savez(tmp, **batch)
            tmp.replace(request)
            deadline = time.monotonic()+1800
            while not Path(str(stem)+'.json').exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(stem)
                time.sleep(.2)
            meta = json.loads(Path(str(stem)+'.json').read_text())
            assert meta['finite'] and meta['mode'] == a.mode and meta['target_slot'] == a.target_slot
            with np.load(Path(str(stem)+'.result.npz')) as d:
                actions = np.concatenate([d['action.joint_position'][a.target_slot],
                    d['action.gripper_position'][a.target_slot].reshape(-1, 1)], axis=-1)
            assert actions.shape == (24, 8)
            index += 1
        action = actions[step % 8].astype(np.float32).copy()
        action[-1] = float(action[-1] > .5)
        obs, reward, terminated, truncated, _ = env.step(torch.tensor(action, device=base.device)[None])
        state = flatten(base.scene.get_state())
        ts = target_body.data.root_state_w[0].detach().cpu().numpy()
        cs = container_body.data.root_state_w[0].detach().cpu().numpy()
        metric = scorer.frame(ts[:7], ts[7:], cs[:7], cs[7:], float(obs['policy']['gripper_pos'].item()))
        records.append({'step': step, 'action': action.tolist(), 'inference_index': meta['index'],
            'state': {k: v.tolist() for k, v in state.items()},
            'state_hashes': {k: array_hash(v) for k, v in state.items()},
            'policy_observation_oracle': oracle_receipt if step % 8 == 0 else None,
            'success_metric': metric, 'terminated': bool(terminated.item()), 'truncated': bool(truncated.item())})
        assert not bool(terminated.item())
        assert not bool(truncated.item()) or step == 449
        if step % 50 == 0:
            print('EPISODE_STEP', step, 'success', scorer.success, flush=True)
    report = {'purpose': 'preliminary_full_episode_qualification', 'mode': a.mode,
        'scene': a.scene, 'seed': a.seed, 'batch_size': a.batch_size, 'target_slot': a.target_slot,
        'renderer': 'frozen_native_render_oracle', 'compile': 'eager', 'initial_state': initial_hashes,
        'native_RTX_determinism_claimed': False, 'oracle_mode': a.oracle_mode,
        'oracle_manifest_sha256': a.oracle_manifest_sha256,
        'start_definition': start_definition,
        'start_definition_sha256': file_sha(a.start_definition) if a.start_definition else None,
        'automatic_timeout_reset_deferred_beyond_450_controls': True,
        'initial_input': {k: array_hash(v) for k, v in initial.items()}, 'success': scorer.success,
        'metric': scorer.name, 'official_success_metric': False, 'steps': len(records),
        'request_start_index': a.request_start_index, 'request_end_index': index,
        'trajectory': records, 'success_campaign_started': False}
    (a.output / 'episode.json').write_text(json.dumps(report, indent=2)+'\n')
    print('QUALIFICATION_EPISODE_RECORDED', a.output, flush=True)
    env.close()
    app.close()


if __name__ == '__main__':
    main()
