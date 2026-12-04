"""Replay and compare the audited DreamZero chunk-0 action scheduler traces."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / 'results/dreamzero/preparation20261201'
SOURCE_REVISION = 'ab790c198fbce33503358efbbd4187ce9a89adf3'
ACTION_HEAD = Path('groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py')
PATCHED_ACTION_HEAD_SHA256 = '7fcd164c07f857a9b6d2c43e214e9f8e823e922ce3a1f1213ef7d1a7b44f8fe8'
MODES = ('native', 'invariant')
CASES = {'singleton': (0, 1), 'batch2': (2, 2), 'singleton_repeat': (4, 1), 'batch2_repeat': (6, 2)}
COMMANDS = ('action.joint_position', 'action.gripper_position')
SEED = 1140


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_digest(value):
    # Same encoding as the paired worker for NumPy inputs.
    header = str((value.shape, str(value.dtype))).encode()
    return sha(header + value.tobytes())


def command_fingerprints(commands):
    return {key: {'sha256': array_digest(value), 'shape': list(value.shape), 'dtype': str(value.dtype)}
            for key, value in commands.items()}


def noise_identity(meta, batch):
    noise = meta['noise']
    require(len(noise) == 2 and all(
        len(row['sample_sha256']) == batch and row['shape'][0] == batch
        and row['target_sha256'] == row['sample_sha256'][0] for row in noise
    ), 'Expected video and action noise from target slot 0')
    return [{'shape': row['shape'][1:], 'sha256': row['target_sha256']} for row in noise]


def read_reference(evidence=EVIDENCE):
    manifest = json.loads((evidence / 'figure3_chunk0_reference.json').read_bytes())
    require(manifest['source_revision'] == SOURCE_REVISION, 'Unexpected DreamZero source revision')
    reports = {}
    for mode in MODES:
        payload = (evidence / f'{mode}_two_chunk_qualification.json').read_bytes()
        entry = manifest['modes'][mode]
        require(sha(payload) == entry['qualification_sha256'], f'{mode}: qualification report differs')
        report = json.loads(payload)
        require(report['mode'] == mode and report['compile'] == 'eager'
                and report['all_required_checks_pass'] is True, f'{mode}: qualification did not pass')
        archived_hash = {Path(item['path']).name: item['sha256'] for item in report['artifacts']}
        for label, (index, _) in CASES.items():
            artifacts = entry['cases'][label]['archive_sha256']
            for suffix in ('request.npz', 'result.npz', 'json'):
                require(artifacts[suffix] == archived_hash[f'{index:06d}.{suffix}'],
                        f'{mode}/{label}: reference source differs from qualification')
        reports[mode] = next(row for row in report['comparisons']
                             if row['left'] == 'singleton/chunk0' and row['right'] == 'batch2/chunk0')
        require(reports[mode]['pass'] is True and reports[mode]['inputs_exact'] is True
                and reports[mode]['noise_exact'] is True, f'{mode}: missing archived chunk-0 comparison')
    return manifest['modes'], reports


def check_request(payload, reference, batch, context):
    require(sha(payload) == reference['archive_sha256']['request.npz'], f'{context}: request bytes differ')
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        require(data['_reset'].shape == () and data['_reset'].item() is True
                and data['_target_slot'].shape == () and data['_target_slot'].item() == 0
                and np.array_equal(data['_sample_seeds'], np.full(batch, SEED, dtype=np.int64)),
                f'{context}: expected cache reset, target slot 0 and seed {SEED}')
        keys = [k for k in data.files if not k.startswith('_')]
        require(all(len(data[k]) == batch for k in keys), f'{context}: unexpected batch size')
        # The worker sends text as a list and records hashes for the remaining
        # array inputs. The exact archived NPZ hash above also binds the text.
        raw = {k: array_digest(data[k][:1]) for k in keys if k != 'annotation.language.action_text'}
        require(raw == reference['raw_target_sha256'], f'{context}: raw target input differs')


def read_run(queue, index, mode, label, batch, reference):
    context = f'{mode}/{label}'
    stem = queue / f'{index:06d}'
    check_request(stem.with_suffix('.request.npz').read_bytes(), reference, batch, context)
    meta = json.loads(stem.with_suffix('.json').read_bytes())
    require(meta['mode'] == mode and meta['compile'] == 'eager' and meta['index'] == index
            and meta['target_slot'] == 0 and meta['sample_seeds'] == [SEED] * batch
            and meta['finite'] is True, f'{context}: unexpected worker response')
    noise = noise_identity(meta, batch)
    for key in ('raw_target_sha256', 'normalized_target_sha256'):
        require(meta[key] == reference[key], f'{context}: {key} differs from archive')
    require(noise == reference['noise'], f'{context}: initial noise differs from archive')
    with np.load(stem.with_suffix('.result.npz'), allow_pickle=False) as data:
        require(set(data.files) == set(COMMANDS) and all(len(data[k]) == batch for k in COMMANDS),
                f'{context}: unexpected command tensors')
        commands = {key: data[key][0] for key in COMMANDS}
        require(all(np.isfinite(a).all() for a in commands.values()), f'{context}: nonfinite final commands')
        require(command_fingerprints(commands) == reference['commands'],
                f'{context}: final commands differ from archived replay')

    trace = meta['action_trace']
    count = trace['scheduler_steps']
    require(trace['stage'] == 'post_action_scheduler_step' and trace['reset'] is True
            and type(count) is int and count > 0
            and trace['dtype'] in ('torch.bfloat16', 'torch.float16', 'torch.float32'),
            f'{context}: invalid action trace metadata')
    payload = stem.with_suffix('.action_trace.npz').read_bytes()
    require(sha(payload) == trace['sha256'], f'{context}: action trace bytes differ')
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        step, timestep, action = data['step'], data['timestep'], data['action']
    require(step.dtype == np.int64 and np.array_equal(step, np.arange(count))
            and np.issubdtype(timestep.dtype, np.integer) and timestep.shape == (count,)
            and action.dtype == np.float32 and action.shape == (count, *noise[-1]['shape'])
            and np.isfinite(action).all(), f'{context}: incomplete or invalid scheduler trace')
    identities = (meta['raw_target_sha256'], meta['normalized_target_sha256'], noise)
    return step, timestep, action, trace['dtype'], identities, commands


def same_bytes(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def compare(root, evidence=EVIDENCE):
    references, reports = read_reference(evidence)
    deltas = {}
    common = None
    for mode in MODES:
        runs = {}
        for index, (label, (_, batch)) in enumerate(CASES.items()):
            run = read_run(root / mode, index, mode, label, batch, references[mode]['cases'][label])
            step, timestep, _, dtype, identities, _ = run
            if common is None:
                common = (step, timestep, dtype, identities)
            require(same_bytes(step, common[0]) and same_bytes(timestep, common[1]) and dtype == common[2],
                    f'{mode}/{label}: action scheduler timesteps or dtype differ')
            require(identities == common[3], f'{mode}/{label}: target inputs or initial noise differ')
            runs[label] = run
        for label in ('singleton', 'batch2'):
            run, repeat = runs[label], runs[f'{label}_repeat']
            require(same_bytes(run[2], repeat[2]),
                    f'{mode}/{label}: same-condition action-state repeat differs')
            require(all(same_bytes(run[-1][key], repeat[-1][key]) for key in COMMANDS),
                    f'{mode}/{label}: same-condition final command repeat differs')
        single, batched = runs['singleton'], runs['batch2']
        for key in COMMANDS:
            x, y = single[-1][key], batched[-1][key]
            archived = reports[mode]['outputs'][key]
            delta = np.abs(x.astype(np.float64) - y.astype(np.float64))
            require(same_bytes(x, y) == archived['exact'] and float(delta.max()) == archived['max_abs'],
                    f'{mode}: final command delta differs from archived chunk-0 replay for {key}')
        difference = np.abs(single[2].astype(np.float64) - batched[2].astype(np.float64))
        deltas[mode] = difference.reshape(len(single[0]), -1).max(axis=1)
    output = root / 'figure3.csv'
    with output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('step', 'timestep', 'native_max_abs', 'invariant_max_abs'))
        writer.writerows(zip(common[0], common[1], deltas['native'], deltas['invariant']))
    print(f'Verified archived commands and repeats. Wrote {len(common[0])} scheduler updates to {output}')
    return output


def wait_for(path, process, timeout):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if process.poll() is not None:
            raise RuntimeError(f'Worker exited with code {process.returncode} while waiting for {path}')
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Worker did not write {path}; inspect its log')
        time.sleep(.2)


def run_worker(args, mode, requests):
    queue = args.output_dir / mode
    queue.mkdir()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(REPO), str(args.dreamzero_source))),
               DYNAMIC_CACHE_SCHEDULE='false', NUM_DIT_STEPS='8', ENABLE_TENSORRT='false')
    env.pop('LOAD_TRT_ENGINE', None)
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
               '-m', 'scripts.run_dreamzero_paired_worker', '--mode', mode, '--compile', 'eager',
               '--model-path', str(args.model_path), '--tokenizer-path', str(args.tokenizer_path),
               '--queue', str(queue), '--trace-action-denoising']
    with (args.output_dir / f'{mode}.log').open('x') as log:
        worker = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            wait_for(queue / 'ready.json', worker, args.timeout)
            ready = json.loads((queue / 'ready.json').read_bytes())
            require(ready['mode'] == mode and ready['compile'] == 'eager' and ready['rank_count'] == 2
                    and ready['cache'] is False and ready['noise_seed'] == SEED, f'{mode}: worker is not qualified')
            for index, request in enumerate(requests):
                temporary = queue / f'{index:06d}.request.tmp.npz'
                temporary.write_bytes(request)
                temporary.replace(queue / f'{index:06d}.request.npz')
                wait_for(queue / f'{index:06d}.json', worker, args.timeout)
        finally:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGTERM)
                try:
                    worker.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait()


def run(args):
    source = args.dreamzero_source
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    require(revision == SOURCE_REVISION and sha((source / ACTION_HEAD).read_bytes()) == PATCHED_ACTION_HEAD_SHA256,
            'Use the pinned DreamZero checkout with the supplied Figure 3 patch')
    references, _ = read_reference()
    all_requests = {}
    for mode in MODES:
        archive = getattr(args, f'{mode}_archive')
        requests = []
        for label, (index, batch) in CASES.items():
            payload = (archive / f'{index:06d}.request.npz').read_bytes()
            check_request(payload, references[mode]['cases'][label], batch, f'{mode}/{label}')
            requests.append(payload)
        all_requests[mode] = requests
    args.output_dir.mkdir()
    for mode in MODES:
        run_worker(args, mode, all_requests[mode])
    compare(args.output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    execute = commands.add_parser('run', help='Replay the retained requests on two GPUs and compare')
    execute.add_argument('--dreamzero-source', type=Path, required=True)
    execute.add_argument('--model-path', type=Path, required=True)
    execute.add_argument('--tokenizer-path', type=Path, required=True)
    execute.add_argument('--native-archive', type=Path, required=True, help='Native qualification queue directory')
    execute.add_argument('--invariant-archive', type=Path, required=True, help='Invariant qualification queue directory')
    execute.add_argument('--timeout', type=float, default=1800, help='Seconds per worker readiness or request')
    offline = commands.add_parser('compare', help='Verify and compare existing traced queues on CPU')
    for command in (execute, offline):
        command.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.command == 'run':
        args.dreamzero_source = args.dreamzero_source.resolve()
        args.model_path = args.model_path.resolve()
        args.tokenizer_path = args.tokenizer_path.resolve()
        run(args)
    else:
        compare(args.output_dir)


if __name__ == '__main__':
    main()
