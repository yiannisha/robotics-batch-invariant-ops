"""Compare DreamZero target actions across batch sizes using audited DROID requests."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import numpy as np


SIZES = (1, 2, 4, 8, 16, 32)
CHUNKS = 6
REPO = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def load_fixtures(root):
    pilot = root / 'qualification/full_cached_render001'
    hashes = json.loads((pilot / 'independent_audit.json').read_text())['raw_file_sha256']
    queue = root / 'numerical/native_cfg67_readonly001/queue'
    fixtures, pins = [], {}
    # Unchanged target sequence from native B1 and real same-task companion
    # from the audited B2 episode. Other companion states vary by slot.
    for index in [*range(CHUNKS * 2), 57]:
        path = queue / f'{index:06d}.request.npz'
        identity = sha256(path)
        if hashes.get(str(path)) != identity:
            raise ValueError(f'Fixture differs from the audited request: {path}')
        pins[str(path)] = identity
        with np.load(path, allow_pickle=False) as request:
            slot = 1 if index == 57 else 0
            fixtures.append({key: request[key][slot].copy() for key in request.files
                             if not key.startswith('_')})
    return fixtures[:CHUNKS], fixtures[CHUNKS:], pins


class WorkerExit(RuntimeError):
    pass


class Worker:
    def __init__(self, process, queue, log, mode):
        self.process = process
        self.queue = queue
        self.log = log
        self.mode = mode
        self.index = 0

    def await_json(self, path):
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            code = self.process.poll()
            if code is not None:
                raise WorkerExit(f'{self.mode} worker exited with code {code}. See {self.log}')
            if path.exists():
                try:
                    return json.loads(path.read_text())
                except json.JSONDecodeError:
                    pass
            time.sleep(.25)
        raise TimeoutError(f'Timed out waiting for {path}')

    def run(self, members, slot, reset):
        target = members[slot]
        batch = {key: np.stack([member[key] for member in members]) for key in target}
        seeds = np.arange(12_040, 12_040 + len(members), dtype=np.int64)
        seeds[slot] = 1140
        batch.update(_target_slot=np.asarray(slot), _reset=np.asarray(reset), _sample_seeds=seeds)
        stem = self.queue / f'{self.index:06d}'
        request, metadata, result = [Path(f'{stem}.{ending}') for ending in
                                     ('request.npz', 'json', 'result.npz')]
        temporary = Path(f'{stem}.tmp.npz')
        np.savez(temporary, **batch)
        temporary.rename(request)
        meta = self.await_json(metadata)
        if (meta['index'] != self.index or meta['mode'] != self.mode or meta['compile'] != 'eager'
                or not meta['finite'] or meta['target_slot'] != slot
                or meta['sample_seeds'] != seeds.tolist()):
            raise ValueError(f'Unexpected response metadata: {metadata}')
        with np.load(result, allow_pickle=False) as response:
            arrays = {}
            for key in ('action.joint_position', 'action.gripper_position'):
                if response[key].shape[0] != len(members):
                    raise ValueError(f'Wrong output batch size: {result}')
                arrays[key] = response[key][slot].copy()
        self.index += 1
        return arrays, meta, {str(path): sha256(path) for path in (request, metadata, result)}


@contextmanager
def launch(root, output, name, mode, gpu_uuids, env, expandable=False):
    directory = output / name
    directory.mkdir()
    queue, log = directory / 'queue', directory / 'worker.log'
    queue.mkdir()
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               '--nproc_per_node=2', '-m', 'scripts.run_dreamzero_paired_worker',
               '--model-path', str(root / 'checkpoint'), '--tokenizer-path', str(root / 'tokenizer'),
               '--queue', str(queue), '--mode', mode, '--compile', 'eager']
    worker_env = env.copy()
    if expandable:
        worker_env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    with log.open('x') as stream:
        process = subprocess.Popen(command, cwd=REPO, env=worker_env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    try:
        write_json(directory / 'launch.json', {'pid': process.pid, 'command': command,
                   'gpu_uuids': gpu_uuids, 'allocator': worker_env.get('PYTORCH_CUDA_ALLOC_CONF')})
        worker = Worker(process, queue, log, mode)
        ready = worker.await_json(queue / 'ready.json')
        if ready['mode'] != mode or ready['compile'] != 'eager' or ready['rank_count'] != 2:
            raise ValueError(f'Unexpected worker identity: {ready}')
        yield worker
    finally:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def compare(left, right, require_actions):
    a, m, _ = left
    b, n, _ = right
    same_inputs = all(m[key] == n[key] and bool(m[key]) for key in
                      ('raw_target_sha256', 'normalized_target_sha256'))
    noise_a = [row['target_sha256'] for row in m['noise']]
    noise_b = [row['target_sha256'] for row in n['noise']]
    actions = {}
    for key, value in a.items():
        other = b[key]
        exact = value.dtype == other.dtype and value.shape == other.shape and value.tobytes() == other.tobytes()
        max_abs = float(np.abs(value.astype(np.float64) - other.astype(np.float64)).max())
        actions[key] = {'exact': exact, 'max_abs': max_abs}
    return {'inputs_exact': same_inputs, 'noise_exact': bool(noise_a) and noise_a == noise_b,
            'actions': actions, 'pass': same_inputs and bool(noise_a) and noise_a == noise_b
            and (not require_actions or all(row['exact'] for row in actions.values()))}


def run_size(worker, size, targets, companions, references, report, save):
    result = {'batch_size': size, 'status': 'running', 'requests': [], 'comparisons': []}
    report.append(result)
    save()
    slots = (0,) if size == 1 else (0, size - 1)
    for slot in slots:
        baseline = []
        for repeat in range(2):
            for chunk, target in enumerate(targets):
                # Use the held companion for slot 0's run and a set of different
                # genuine same-task observations for the end-slot run.
                members = [companions[-1] if slot == 0 else companions[i % (len(companions) - 1)]
                           for i in range(size - 1)]
                members = [{key: np.repeat(value[-1:], target[key].shape[0], axis=0)
                            if key.startswith('video.') else value for key, value in member.items()}
                           for member in members]
                members.insert(slot, target)
                row = worker.run(members, slot, chunk == 0)
                _, metadata, artifacts = row
                result['requests'].append({'slot': slot, 'repeat': repeat, 'chunk': chunk,
                    'seconds': metadata['seconds'], 'memory': metadata['gpu_memory_by_rank'],
                    'file_sha256': artifacts})
                if repeat:
                    summary = compare(baseline[chunk], row, require_actions=True)
                    result['comparisons'].append(dict(summary, kind='same_condition_repeat', slot=slot, chunk=chunk))
                else:
                    baseline.append(row)
                if size != 1:
                    summary = compare(references[chunk], row, require_actions=worker.mode == 'invariant')
                    result['comparisons'].append(dict(summary, kind='singleton_vs_batch', slot=slot,
                                                       chunk=chunk, repeat=repeat))
                save()
                print(worker.mode, size, slot, repeat, chunk, 'recorded', flush=True)
        if size == 1:
            references.extend(baseline)
    result['status'] = ('pass' if all(row['pass'] for row in result['comparisons'])
                        else 'exactness_or_input_mismatch')
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--dreamzero-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-uuids', nargs=2, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    devices = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if any(line.split(',')[0].strip() in args.gpu_uuids for line in devices.splitlines()):
        raise RuntimeError('DreamZero sweep GPUs are in use')
    targets, companions, fixture_pins = load_fixtures(args.root)
    provenance = [Path(__file__).resolve(), REPO / 'scripts/run_dreamzero_paired_worker.py',
                  *sorted((REPO / 'batch_invariant_ops').rglob('*.py'))]
    source_pins = {str(path): sha256(path) for path in provenance}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(args.gpu_uuids), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONPATH=f'{args.dreamzero_source.resolve()}:{REPO}', OMP_NUM_THREADS='8',
               HF_HOME=str(args.root / 'cache/huggingface'), XDG_CACHE_HOME=str(args.root / 'cache'),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    report = {'status': 'running', 'requested_batch_sizes': list(SIZES), 'autoregressive_calls': CHUNKS,
              'gpu_uuids': args.gpu_uuids, 'checkpoint_path': str(args.root / 'checkpoint'),
              'dreamzero_source_commit': subprocess.check_output(
                  ['git', '-C', str(args.dreamzero_source), 'rev-parse', 'HEAD'], text=True).strip(),
              'source_sha256': source_pins, 'fixture_sha256': fixture_pins, 'modes': {}}

    def save():
        write_json(output / 'progress.json', report)

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    save()
    try:
        for mode in ('invariant', 'native'):
            results, references = [], []
            report['modes'][mode] = results
            largest_completed = 0
            sizes = list(SIZES)
            attempt = 0
            expandable = False
            while sizes:
                with launch(args.root, output, f'{mode}-{attempt}', mode, args.gpu_uuids, env,
                            expandable=expandable) as worker:
                    while sizes:
                        size = sizes.pop(0)
                        if any(sha256(Path(path)) != digest for path, digest in source_pins.items()):
                            raise ValueError('Pinned sweep source changed')
                        try:
                            run_size(worker, size, targets, companions, references, results, save)
                        except WorkerExit:
                            if not re.search(r'CUDA out of memory|torch\.OutOfMemoryError',
                                             worker.log.read_text(errors='replace'), re.IGNORECASE):
                                raise
                            results[-1].update(status='cuda_out_of_memory', worker_log=str(worker.log))
                            save()
                            if size == 1:
                                raise
                            # Retry on a clean worker with an expandable allocator.
                            # After a confirmed capacity failure, probe the skipped
                            # smaller sizes so a B4 limit does not hide B3 coverage.
                            if not expandable:
                                sizes.insert(0, size)
                                expandable = True
                            else:
                                sizes = list(range(largest_completed + 1, size))
                            break
                        largest_completed = max(largest_completed, size)
                        if results[-1]['status'] != 'pass':
                            sizes.clear()
                attempt += 1
        report['status'] = 'sweep_finished'
    except BaseException as error:
        report.update(status='stopped', error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
