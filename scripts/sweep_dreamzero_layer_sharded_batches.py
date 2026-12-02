"""Extend DreamZero's full-batch sweep using layer sharding and host KV storage."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from scripts.sweep_dreamzero_batch_sizes import (
    REPO, Worker, WorkerExit, compare, load_fixtures, run_size, sha256, write_json,
)


@contextmanager
def launch(output, root, env):
    directory = output / 'invariant-sharded'
    queue = directory / 'queue'
    queue.mkdir(parents=True)
    log = directory / 'worker.log'
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               '--nproc_per_node=1', '-m', 'scripts.run_dreamzero_layer_sharded_worker',
               '--model-path', str(root / 'checkpoint'), '--tokenizer-path', str(root / 'tokenizer'),
               '--queue', str(queue), '--mode', 'invariant', '--compile', 'eager']
    with log.open('x') as stream:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    try:
        fields = Path(f'/proc/{process.pid}/stat').read_text().rsplit(') ', 1)[1].split()
        write_json(directory / 'launch.json', {'pid': process.pid, 'start_ticks': fields[19],
                   'command': command, 'gpu_uuids': env['CUDA_VISIBLE_DEVICES'].split(',')})
        worker = Worker(process, queue, log, 'invariant')
        ready = worker.await_json(queue / 'ready.json')
        if ready['mode'] != 'invariant' or ready['compile'] != 'eager' or ready['rank_count'] != 1:
            raise ValueError(f'Unexpected sharded worker identity: {ready}')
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


def audited_response(queue, index, hashes=None):
    stem = queue / f'{index:06d}'
    metadata_path, result_path = Path(f'{stem}.json'), Path(f'{stem}.result.npz')
    if hashes is not None:
        for path in (metadata_path, result_path):
            if sha256(path) != hashes[str(path)]:
                raise ValueError(f'Prior response differs from its recorded hash: {path}')
    meta = json.loads(metadata_path.read_text())
    slot = meta['target_slot']
    with np.load(result_path, allow_pickle=False) as arrays:
        result = {key: arrays[key][slot].copy() for key in ('action.joint_position', 'action.gripper_position')}
    return result, meta, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--dreamzero-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-uuids', nargs='+', required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if len(set(args.gpu_uuids)) != len(args.gpu_uuids) or len(args.gpu_uuids) < 3:
        raise ValueError('Select at least three distinct idle GPUs')
    devices = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if any(line.split(',')[0].strip() in args.gpu_uuids for line in devices.splitlines()):
        raise RuntimeError('A selected GPU is already running a compute process')
    output.mkdir(parents=True)
    previous = root / 'numerical/batch_sweep001'
    previous_report = json.loads((previous / 'progress.json').read_text())
    if previous_report['status'] != 'sweep_finished':
        raise RuntimeError('Prior sweep is still active')
    prior_sizes = previous_report['modes']['invariant'][:2]
    if [row['batch_size'] for row in prior_sizes] != [1, 2] or any(row['status'] != 'pass' for row in prior_sizes):
        raise RuntimeError('Prior B1/B2 measurements must be complete')
    targets, companions, fixtures = load_fixtures(root)
    prior_queue = previous / 'invariant-0/queue'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(args.gpu_uuids), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONPATH=f'{args.dreamzero_source.resolve()}:{REPO}', OMP_NUM_THREADS='8',
               HF_HOME=str(root / 'cache/huggingface'), XDG_CACHE_HOME=str(root / 'cache'),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    source_paths = [Path(__file__).resolve(), REPO / 'scripts/run_dreamzero_layer_sharded_worker.py',
                    REPO / 'scripts/run_dreamzero_paired_worker.py', REPO / 'scripts/sweep_dreamzero_batch_sizes.py',
                    *sorted((REPO / 'batch_invariant_ops').rglob('*.py'))]
    pins = {str(path): sha256(path) for path in source_paths}
    report = {
        'status': 'loading', 'gpu_uuids': args.gpu_uuids, 'full_batch_at_every_layer': True,
        'inference_mode': 'invariant_eager', 'cfg_ranks': 1,
        'checkpoint': str(root / 'checkpoint'), 'source_sha256': pins, 'fixture_sha256': fixtures,
        'prior_progress_sha256': sha256(previous / 'progress.json'),
        'dreamzero_source_commit': subprocess.check_output(
            ['git', '-C', str(args.dreamzero_source), 'rev-parse', 'HEAD'], text=True).strip(),
        'prior_action_checks': [], 'sizes': [],
    }

    def save():
        write_json(output / 'progress.json', report)

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    save()
    try:
        with launch(output, root, env) as worker:
            report['status'] = 'running'
            references = []
            for size in (1, 2, 4, 8, 16, 32):
                if any(sha256(Path(path)) != identity for path, identity in pins.items()):
                    raise ValueError('Pinned experiment source changed')
                if size == 1:
                    chunks = 6
                else:
                    # Each measured size exercises two autoregressive requests.
                    # Large sizes also run six at the final cache depth below.
                    chunks = 2
                start = worker.index
                print('START_FULL_BATCH', size, flush=True)
                try:
                    run_size(worker, size, targets[:chunks], companions, references, report['sizes'], save)
                except WorkerExit:
                    log = worker.log.read_text(errors='replace')
                    if 'OutOfMemoryError' not in log and 'CUDA out of memory' not in log:
                        raise
                    report['sizes'][-1].update(status='cuda_out_of_memory', worker_log=str(worker.log))
                    report['status'] = 'finished_at_memory_limit'
                    break
                if size <= 2:
                    prior = prior_sizes[size - 1]
                    offset = 0 if size == 1 else len(prior_sizes[0]['requests'])
                    for chunk in range(chunks):
                        old = audited_response(prior_queue, offset + chunk, prior['requests'][chunk]['file_sha256'])
                        new = audited_response(worker.queue, start + chunk)
                        match = compare(old, new, require_actions=True)
                        report['prior_action_checks'].append(dict(match, batch_size=size, chunk=chunk))
                        if not match['pass']:
                            raise ValueError(f'Sharded B{size} differs from prior worker at chunk {chunk}')
                    if report['sizes'][-1]['status'] != 'pass':
                        raise ValueError(f'Sharded B{size} failed input or action controls')
                if size >= 16 and report['sizes'][-1]['status'] == 'pass':
                    print('START_FULL_CACHE_BATCH', size, flush=True)
                    try:
                        run_size(worker, size, targets, companions, references, report['sizes'], save)
                    except WorkerExit:
                        log = worker.log.read_text(errors='replace')
                        if 'OutOfMemoryError' not in log and 'CUDA out of memory' not in log:
                            raise
                        report['sizes'][-1].update(status='cuda_out_of_memory', worker_log=str(worker.log))
                        report['status'] = 'finished_at_memory_limit'
                        break
                save()
            else:
                report['status'] = 'finished'
    except BaseException as error:
        report.update(status='stopped', error=str(error))
        raise
    finally:
        report['updated_unix_time'] = time.time()
        save()


if __name__ == '__main__':
    main()
