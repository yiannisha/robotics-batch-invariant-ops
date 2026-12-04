import concurrent.futures
import gzip
import hashlib
import io
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import numpy as np
import torch


OUTPUT = Path(__file__).resolve().parent
SCRATCH = OUTPUT.parent.parent
LINGBOT = "LingBot-VLA 2.0"
OPENWAM = "OpenWAM"
EPISODE_HASHES = {}
FRAME_HASHES = {}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def audited_bytes(path, hashes):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    expected = hashes.get(str(path))
    if expected is None:
        raise ValueError(f'File has no audit binding: {path}')
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f'File differs from its audit binding: {path}')
    return data


def survey():
    jobs = []
    root = SCRATCH / 'lingbot-recovery-20261126'
    study = root / 'paired/full2500_study001'
    audit_path = root / 'paired_audits/progress015/independent_audit.json'
    audit = read_json(audit_path)
    assert audit['status'] == 'lingbot_paired_raw_inputs_actions_and_observable_trajectories_independently_verified'
    assert audit['episode_files_bound_to_verified_bytes'] and audit['all_completed_blocks_pass_reset_AA_and_invariant_trajectory_checks']
    EPISODE_HASHES.update(audit['episode_file_sha256'])
    FRAME_HASHES.update(audit['raw_files_sha256'])
    for b in audit['blocks']:
        if b['task'] != 'hanging_mug':
            continue
        single = study / 'blocks' / b['task'] / f"start-{b['initialization']:02d}" / 'native_singleton.json.gz'
        jobs.append((LINGBOT, study, single, 'native_dynamic', b, audit_path))
    assert len(jobs) == 50 and {b['initialization'] for _, _, _, _, b, _ in jobs} == set(range(50))
    hashes = {str(audit_path): sha(audit_path.read_bytes())}
    root = SCRATCH / 'openwam-20261201'
    for shard, count in enumerate((26, 21, 27)):
        audit_path = root / f'campaign500_resume001/prior-shard-{shard}.independent_audit.json'
        audit = read_json(audit_path)
        assert audit['status'] == 'raw_frames_requests_controls_and_paired_outcomes_verified'
        assert audit['completed_starts'] == count
        study = root / f'campaign500001/shard-{shard}'
        assert sha((study/'protocol.json').read_bytes()) == audit['protocol_sha256']
        picks = [study / rel for rel in audit['files'] if rel.endswith('/native_singleton.json.gz')]
        assert len(picks) == count
        for rel, binding in audit['files'].items():
            if rel.startswith('frames/'):
                FRAME_HASHES[str(study / rel)] = binding['sha256']
            if rel.endswith(('/native_singleton.json.gz', '/native_batched.json.gz')):
                EPISODE_HASHES[str(study / rel)] = binding['sha256']
        for path in picks:
            jobs.append((OPENWAM, study, path, 'native_batched', None, audit_path))
        hashes[str(audit_path)] = sha(audit_path.read_bytes())
    assert len(jobs) == 124
    return jobs, hashes


def extract(job):
    model, root, single, batch_name, audit_block, audit_path = job
    batch = single.with_name(f'{batch_name}.json.gz')
    label = {'model': model, 'task': single.parents[1].name,
             'start': int(single.parent.name.removeprefix('start-'))}
    result = dict(label, audit=str(audit_path), episodes=[str(single), str(batch)],
                  missing=[], errors=[], outcome_flip=None, peaks=None)
    episodes = []
    for path in (single, batch):
        try:
            data = audited_bytes(path, EPISODE_HASHES)
            episodes.append(json.loads(gzip.decompress(data)))
        except FileNotFoundError:
            result['missing'].append(str(path))
        except (ValueError, OSError, EOFError) as exc:
            result['errors'].append(f'{path}: {exc}')
    if len(episodes) != 2:
        return result
    a,b = episodes
    assert a['condition'] == 'native_singleton' and b['condition'] == batch_name
    assert all(e['task'] == label['task'] and e['initialization'] == label['start'] for e in episodes)
    assert a['seed'] == b['seed'] and a['trajectory'][0] == b['trajectory'][0]
    assert all(type(e['success']) is bool and e['success'] == e['trajectory'][-1]['controller']['eval_success'] for e in episodes)
    if audit_block is not None:
        assert all(audit_block['outcomes'][e['condition']] == e['success'] for e in episodes)
        assert a['seed'] == audit_block['seed']
    assert all(c['batch_size'] == 1 for c in a['calls'])
    assert [c['batch_size'] for c in b['calls']] == (
        [2] * len(b['calls']) if model == OPENWAM
        else [[1, 2, 4, 8][i % 4] for i in range(len(b['calls']))])
    n = min(len(a['steps']), len(b['steps']))
    assert n > 0 and all(len(e['trajectory']) == len(e['steps'])+1 for e in episodes)
    result.update(seed=a['seed'], matched_steps=n, outcome_flip=a['success'] != b['success'],
                  successes=[a['success'], b['success']])
    peak = np.zeros(2)
    cache = {}
    for i in range(1, n+1):
        positions = []
        for episode in episodes:
            frame = episode['trajectory'][i]
            assert frame['controller']['take_action_count'] == i
            relative = Path(frame['raw_frame'])
            assert len(relative.parts) == 2 and relative.parts[0] == 'frames'
            path = root / relative
            if path not in cache:
                try:
                    payload = audited_bytes(path, FRAME_HASHES)
                    # Every frame is authenticated before loading its retained payload.
                    raw = torch.load(io.BytesIO(gzip.decompress(payload)), map_location='cpu', weights_only=False)
                    pose = raw['observation']['endpose']
                    positions_xyz = np.asarray([pose['left_endpose'], pose['right_endpose']], dtype=np.float64)
                    assert positions_xyz.shape == (2,7) and np.isfinite(positions_xyz).all()
                    assert raw['controller'] == frame['controller']
                    cache[path] = positions_xyz[:, :3]
                except FileNotFoundError:
                    result['missing'].append(str(path))
                    cache[path] = None
                except (AssertionError, KeyError, RuntimeError, ValueError, OSError, EOFError) as exc:
                    result['errors'].append(f'{path}: {type(exc).__name__}: {exc}')
                    cache[path] = None
            positions.append(cache[path])
        if all(x is not None for x in positions):
            peak = np.maximum(peak, np.linalg.norm(positions[0]-positions[1], axis=-1))
    if not result['missing'] and not result['errors']:
        result['peaks'] = dict(zip(('left','right'), (100 * peak).tolist()))
    return result


def main():
    torch.set_num_threads(1)
    jobs, hashes = survey()
    results = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=16, mp_context=multiprocessing.get_context('fork'),
    ) as pool:
        active = {pool.submit(extract, job): job for job in jobs}
        for future in concurrent.futures.as_completed(active):
            try:
                results.append(future.result())
            except Exception as exc:
                model, _, single, batch_name, _, audit_path = active[future]
                results.append(dict(model=model, task=single.parents[1].name,
                                    start=int(single.parent.name.removeprefix('start-')),
                                    audit=str(audit_path), episodes=[str(single),str(single.with_name(batch_name+'.json.gz'))],
                                    missing=[], errors=[f'{type(exc).__name__}: {exc}'], outcome_flip=None, peaks=None))
            if len(results) % 10 == 0:
                print(f'{len(results)}/{len(jobs)} audited pairs processed', flush=True)
    print(Counter((r['model'],r['peaks'] is not None) for r in results), flush=True)
    (OUTPUT/'robotwin.json').write_text(json.dumps(dict(starts=results,audit_sha256=hashes),indent=2)+'\n')


if __name__ == '__main__':
    main()
