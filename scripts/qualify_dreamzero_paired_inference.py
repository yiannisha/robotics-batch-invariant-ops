"""Small fixed-input and autoregressive-cache qualification for the queue worker.

Replays retained genuine observations rather than launching success episodes.
Outputs are candidate qualification evidence; native batching is allowed to
differ, while repeats and invariant arrangements must be exactly equal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue', required=True, type=Path)
    p.add_argument('--fixtures', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--mode', choices=('native', 'invariant'), required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 1800
    while not (a.queue / 'ready.json').exists():
        if time.monotonic() > deadline:
            raise TimeoutError('Worker readiness deadline')
        time.sleep(1)
    ready = json.loads((a.queue / 'ready.json').read_text())
    assert ready['mode'] == a.mode and ready['compile'] == 'eager', ready
    with np.load(a.fixtures / '000001.request.npz') as d:
        first = {k: d[k].copy() for k in d.files if not k.startswith('_')}
    with np.load(a.fixtures / '000005.request.npz') as d:
        later = {k: d[k][0].copy() for k in d.files if not k.startswith('_')}
    target = {k: v[0].copy() for k, v in first.items()}
    companion = {k: v[1].copy() for k, v in first.items()}
    index = 0
    results, metadata, artifacts = {}, {}, []
    for label, size, slot in [('singleton', 1, 0), ('batch2', 2, 0),
                              ('singleton_repeat', 1, 0), ('batch2_repeat', 2, 0),
                              ('batch2_slot1', 2, 1), ('batch2_slot1_repeat', 2, 1)]:
        # Two consecutive calls exercise the actual AR cache. Both consume the
        # identical target observation sequence, independently of prior outputs.
        for chunk, item in enumerate((target, later)):
            other = {k: (np.repeat(v[-1:], item[k].shape[0], axis=0) if k.startswith('video.') else v)
                     for k, v in companion.items()}
            members = [item] if size == 1 else ([item, other] if slot == 0 else [other, item])
            batch = {k: np.stack([x[k] for x in members]) for k in item}
            batch.update(_reset=np.asarray(chunk == 0), _target_slot=np.asarray(slot),
                         _sample_seeds=np.full(size, 1140, dtype=np.int64))
            stem = a.queue / f'{index:06d}'
            request = Path(str(stem) + '.request.npz')
            assert not request.exists(), request
            tmp = Path(str(stem) + '.tmp.npz')
            np.savez(tmp, **batch)
            tmp.replace(request)
            deadline = time.monotonic() + 1800
            meta_path = Path(str(stem) + '.json')
            while not meta_path.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(f'Request deadline: {stem}')
                time.sleep(.2)
            meta = json.loads(meta_path.read_text())
            with np.load(Path(str(stem) + '.result.npz')) as d:
                values = {k: d[k][slot].copy() for k in d.files}
            key = f'{label}/chunk{chunk}'
            results[key] = values
            metadata[key] = meta
            for suffix in ('.request.npz', '.result.npz', '.json'):
                path = Path(str(stem) + suffix)
                artifacts.append({'path': str(path), 'sha256': sha(path)})
            index += 1
            print('REQUEST_RECORDED', key, meta['seconds'], flush=True)
    comparisons = []
    for chunk in (0, 1):
        for left, right, required in [('singleton', 'singleton_repeat', True),
                                      ('batch2', 'batch2_repeat', True),
                                      ('batch2_slot1', 'batch2_slot1_repeat', True),
                                      ('singleton', 'batch2', a.mode == 'invariant'),
                                      ('singleton', 'batch2_slot1', a.mode == 'invariant')]:
            lk, rk = f'{left}/chunk{chunk}', f'{right}/chunk{chunk}'
            lm, rm = metadata[lk], metadata[rk]
            inputs_exact = lm['normalized_target_sha256'] == rm['normalized_target_sha256']
            noise_exact = [x['target_sha256'] for x in lm['noise']] == [x['target_sha256'] for x in rm['noise']]
            tensors = {}
            for name, value in results[lk].items():
                other = results[rk][name]
                delta = value.astype(np.float64) - other.astype(np.float64)
                tensors[name] = {'exact': value.dtype == other.dtype and value.shape == other.shape and value.tobytes() == other.tobytes(),
                                 'max_abs': float(np.max(np.abs(delta))), 'rms': float(np.sqrt(np.mean(delta ** 2)))}
            comparisons.append({'left': lk, 'right': rk, 'required_exact': required,
                                'inputs_exact': inputs_exact, 'noise_exact': noise_exact,
                                'outputs': tensors, 'pass': inputs_exact and noise_exact and
                                (not required or all(x['exact'] for x in tensors.values()))})
    report = {'mode': a.mode, 'compile': 'eager', 'requests': index, 'worker_runtime': ready,
              'all_required_checks_pass': all(x['pass'] for x in comparisons),
              'comparisons': comparisons, 'artifacts': artifacts,
              'success_evaluation': False, 'full_horizon_qualification': False}
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print('QUALIFICATION_RECORDED', a.output, report['all_required_checks_pass'], flush=True)
    if not report['all_required_checks_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
