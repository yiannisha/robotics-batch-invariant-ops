"""Independent raw-artifact auditor for bounded DreamZero paired qualification.

Does not launch inference or simulator experiments.
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import cv2

def digest(a):
    a = np.asarray(a)
    return hashlib.sha256(str((a.shape, str(a.dtype))).encode() + a.tobytes()).hexdigest()
import argparse
parser = argparse.ArgumentParser(description='Independently audit one-start DreamZero cold paired qualification, including frozen image/state bindings and raw executed inference outputs.')
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--expected-episodes', type=int, default=8)
args = parser.parse_args()
assert args.expected_episodes >= 8 and args.expected_episodes % 4 == 0
repo = Path(__file__).resolve().parents[1]
root = args.root.resolve()
sys.path.insert(0, str(repo))
from scripts.dreamzero_observation_oracle import FrozenObservationOracle, file_sha
from scripts.qualify_dreamzero_droid_reset import array_hash
complete = json.loads((root / 'all_episodes_complete.json').read_text())
manifest = complete['frozen_manifest_sha256']
cfg = json.loads((root / 'bank/configuration.json').read_text())
oracle = FrozenObservationOracle(root / 'bank', cfg['configuration'], 'read-only', manifest)
for name, expected in json.loads((root / 'source_pins.json').read_text()).items():
    assert file_sha(repo / name) == expected, name
for key in oracle.manifest['entries']:
    with np.load(root / 'bank/objects' / f'{key}.npz') as d:
        arrays = {k.removeprefix('input/'): d[k].copy() for k in d.files if k.startswith('input/')}
    _, receipt = oracle.lookup(arrays)
    assert receipt['key'] == key
runs = {}
raw_files = {}
count = 0
for path in sorted(root.glob('*/episode.json')):
    a = json.loads(path.read_text())
    out = path.parent
    launch = json.loads((root / f'{out.name}.launch.json').read_text())
    cmd = launch['command']
    queue = Path(cmd[cmd.index('--queue') + 1])
    assert a['steps'] == 450 and len(a['trajectory']) == 450
    assert a['success_campaign_started'] is False and a['native_RTX_determinism_claimed'] is False
    assert a['request_end_index'] - a['request_start_index'] == 57
    if a['oracle_mode'] == 'read-only':
        assert a['oracle_manifest_sha256'] == manifest
    frames = {}
    metas = []
    for s, row in enumerate(a['trajectory']):
        assert row['step'] == s and (not row['terminated']) and (not row['truncated'])
        for name, expected in row['state_hashes'].items():
            assert array_hash(np.asarray(row['state'][name], dtype=np.float32)) == expected, (out.name, s, name)
        if s % 8:
            continue
        rec = row['policy_observation_oracle']
        assert rec['control_step'] == s
        snapshot = out / 'oracle_inputs' / f'{s:06d}.npz'
        assert file_sha(snapshot) == rec['input_snapshot_sha256']
        with np.load(snapshot) as d:
            arrays = {k: d[k].copy() for k in d.files}
        images, actual = oracle.lookup(arrays)
        assert actual['key'] == rec['key'] and actual['camera_identities'] == rec['camera_identities']
        if s == 0:
            with np.load(out / 'initial_observation.npz') as initial_obs:
                assert all((array_hash(initial_obs[k]) == a['initial_input'][k] for k in initial_obs.files))
            with np.load(out / 'initial_state.npz') as d:
                assert all((array_hash(d[k]) == a['initial_state'][k] and d[k].tobytes() == arrays['physics/' + k].tobytes() for k in d.files))
        else:
            assert all((array_hash(v) == a['trajectory'][s - 1]['state_hashes'][k.removeprefix('physics/')] for k, v in arrays.items() if k.startswith('physics/')))
        index = a['request_start_index'] + s // 8
        assert row['inference_index'] == index
        stem = queue / f'{index:06d}'
        meta = json.loads(Path(str(stem) + '.json').read_text())
        assert meta['mode'] == a['mode'] and meta['finite']
        with np.load(Path(str(stem) + '.request.npz')) as req, np.load(Path(str(stem) + '.result.npz')) as result:
            assert int(req['_target_slot']) == a['target_slot'] and bool(req['_reset']) == (s == 0)
            assert np.array_equal(req['_sample_seeds'], np.full(a['batch_size'], 1140, dtype=np.int64))
            if a['batch_size'] == 2:
                companion_path = Path(cmd[cmd.index('--companion') + 1])
                with np.load(companion_path) as other:
                    for name in other.files:
                        expected = np.repeat(other[name][-1:], req[name][a['target_slot']].shape[0], axis=0) if name.startswith('video.') else other[name]
                        assert np.array_equal(req[name][1 - a['target_slot']], expected), (out.name, s, name, 'companion mismatch')
            slot = a['target_slot']
            if s == 0:
                with np.load(out / 'initial_observation.npz') as initial_obs:
                    assert all((np.array_equal(req[k][slot], initial_obs[k]) for k in initial_obs.files))
            for name, v in req.items():
                if name.startswith(('video.', 'state.')):
                    assert digest(v[slot:slot + 1]) == meta['raw_target_sha256'][name]
            for name, output in {'external_cam': 'video.exterior_image_1_left', 'external_cam_2': 'video.exterior_image_2_left', 'wrist_cam': 'video.wrist_image_left'}.items():
                frames.setdefault(output, []).append(cv2.resize(images[name][0, :, :, :3], (320, 180), interpolation=cv2.INTER_LINEAR))
                selected = frames[output][-4:]
                if len(frames[output]) > 1:
                    selected = [selected[0]] * (4 - len(selected)) + selected
                assert np.array_equal(np.stack(selected), req[output][slot]), (out.name, s, output)
            metas.append({k: meta[k] for k in ['raw_target_sha256', 'normalized_target_sha256', 'noise']})
            actions = np.concatenate([result['action.joint_position'][slot], result['action.gripper_position'][slot].reshape(-1, 1)], axis=-1).astype(np.float32)
            actions[:, -1] = (actions[:, -1] > 0.5).astype(np.float32)
            assert all((actions[j].tobytes() == np.asarray(a['trajectory'][s + j]['action'], dtype=np.float32).tobytes() for j in range(min(8, 450 - s))))
        for suffix in ['.request.npz', '.result.npz', '.json']:
            p = Path(str(stem) + suffix)
            raw_files[str(p)] = file_sha(p)
        count += 1
    a['_audit_metas'] = metas
    runs[out.name] = a
assert len(runs) == args.expected_episodes
for mode in ['native', 'invariant']:
    for b in [1, 2]:
        subset = [a for a in runs.values() if a['mode'] == mode and a['batch_size'] == b]
        assert len(subset) == args.expected_episodes // 4
        ref = subset[0]
        for a in subset[1:]:
            assert a['initial_state'] == ref['initial_state'] and a['initial_input'] == ref['initial_input'] and (a['success'] == ref['success'])
            assert a['_audit_metas'] == ref['_audit_metas']
            assert all((x['action'] == y['action'] and x['state_hashes'] == y['state_hashes'] and ((x['policy_observation_oracle'] or {}).get('key') == (y['policy_observation_oracle'] or {}).get('key')) for x, y in zip(a['trajectory'], ref['trajectory'])))
bi = [a for a in runs.values() if a['mode'] == 'invariant']
ref = bi[0]
for a in bi:
    for x, y in zip(a['_audit_metas'], ref['_audit_metas']):
        assert x['raw_target_sha256'] == y['raw_target_sha256'] and x['normalized_target_sha256'] == y['normalized_target_sha256']
        assert [n['target_sha256'] for n in x['noise']] == [n['target_sha256'] for n in y['noise']]
assert all((a['initial_input'] == ref['initial_input'] and all((x['action'] == y['action'] and x['state_hashes'] == y['state_hashes'] for x, y in zip(a['trajectory'], ref['trajectory']))) for a in bi))
assert all((a['initial_state'] == ref['initial_state'] and a['initial_input'] == ref['initial_input'] for a in runs.values()))
for a in runs.values():
    x, y = (a['_audit_metas'][0], ref['_audit_metas'][0])
    assert x['raw_target_sha256'] == y['raw_target_sha256'] and x['normalized_target_sha256'] == y['normalized_target_sha256']
    assert [n['target_sha256'] for n in x['noise']] == [n['target_sha256'] for n in y['noise']]
native_s = next((a for a in runs.values() if a['mode'] == 'native' and a['batch_size'] == 1))
native_b = next((a for a in runs.values() if a['mode'] == 'native' and a['batch_size'] == 2))
native_joint_diff = np.abs(np.asarray([x['action'][:7] for x in native_s['trajectory']], dtype=np.float32) - np.asarray([x['action'][:7] for x in native_b['trajectory']], dtype=np.float32))
native_stability = {'success_flip': native_s['success'] != native_b['success'], 'executed_joint_max_abs_difference_radians': float(native_joint_diff.max()), 'actions_exact': all((x['action'] == y['action'] for x, y in zip(native_s['trajectory'], native_b['trajectory']))), 'physical_trajectory_exact': all((x['state_hashes'] == y['state_hashes'] for x, y in zip(native_s['trajectory'], native_b['trajectory']))), 'first_success_control_index_by_batch_size': {str(a['batch_size']): next((x['step'] for x in a['trajectory'] if x['success_metric']['success']), None) for a in [native_s, native_b]}}
report = {'status': 'bounded_full_horizon_frozen_sensor_map_qualified', 'episodes': args.expected_episodes, 'controls_per_episode': 450, 'auditor_source_sha256': file_sha(__file__), 'raw_policy_requests_checked': count, 'raw_file_sha256': raw_files, 'frozen_manifest_sha256': manifest, 'bank_entries': len(oracle.manifest['entries']), 'all_same_condition_repeats_exact': True, 'all_invariant_cross_batch_trajectories_exact': True, 'native_RTX_determinism_claimed': False, 'official_success_metric': False, 'success_campaign_started': False, 'native_one_start_stability_qualification': native_stability, 'success_outcomes_qualification_only': {k: a['success'] for k, a in runs.items()}, 'scope': 'scene{} seed{}, eager, B1/B2 targetslot{}, fixed companion,450 controls; finite cached-render configuration'.format(ref['scene'],ref['seed'],ref['target_slot'])}
(root / 'independent_audit.tmp.json').write_text(json.dumps(report, indent=2))
(root / 'independent_audit.tmp.json').replace(root / 'independent_audit.json')
print(json.dumps({k: v for k, v in report.items() if k != 'raw_file_sha256'}, indent=2))
