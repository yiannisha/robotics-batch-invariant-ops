"""Two-rank DreamZero inference with explicit per-sample noise and fixed mode.

Run with torchrun and PYTHONPATH pointing at the official DreamZero checkout.
The historical native worker is retained unchanged. This worker exposes a
candidate invariant integration which must pass qualification before use.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from tianshou.data import Batch


def digest(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().contiguous()
        header = str((tuple(value.shape), str(value.dtype))).encode()
        payload = value.view(torch.uint8).numpy().tobytes()
    else:
        value = np.asarray(value)
        header = str((value.shape, str(value.dtype))).encode()
        payload = value.tobytes()
    return hashlib.sha256(header + payload).hexdigest()


def write_action_trace(queue, index, records, reset):
    if not records:
        raise RuntimeError('The patched action scheduler did not emit any steps')
    steps, timesteps, states, counts = zip(*records)
    if counts != (len(records),) * len(records) or steps != tuple(range(len(records))):
        raise RuntimeError('Incomplete or out-of-order action scheduler trace')
    dtype = states[0].dtype
    if dtype not in (torch.bfloat16, torch.float16, torch.float32) or any(x.dtype != dtype for x in states):
        raise RuntimeError('Action states must share a dtype that converts losslessly to float32')
    temporary = queue / f'{index:06d}.action_trace.tmp.npz'
    path = queue / f'{index:06d}.action_trace.npz'
    np.savez(temporary, step=np.asarray(steps, dtype=np.int64),
             timestep=torch.stack(timesteps).cpu().numpy(),
             action=torch.stack(states).float().cpu().numpy())
    temporary.replace(path)
    return {'stage': 'post_action_scheduler_step', 'scheduler_steps': len(records),
            'dtype': str(dtype), 'reset': reset, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--mode', choices=('native', 'invariant'), required=True)
    parser.add_argument('--compile', choices=('official', 'eager'), default='eager')
    parser.add_argument('--tokenizer-path')
    parser.add_argument('--trace-action-denoising', action='store_true',
                        help='Save the target action state after each scheduler update (patched eager source)')
    args = parser.parse_args()
    if args.trace_action_denoising and args.compile != 'eager':
        parser.error('Action denoising tracing requires the eager worker')
    if args.compile == 'eager':
        os.environ['TORCH_COMPILE_DISABLE'] = '1'
    elif args.mode == 'invariant':
        raise ValueError('Compiled invariant dispatch has not been qualified; use shared eager backend')
    if any(args.queue.glob('*.request.npz')) or (args.queue / 'ready.json').exists():
        raise ValueError('Use a fresh queue for each worker; stale readiness is insufficient')
    os.environ['ENABLE_DIT_CACHE'] = 'false'
    os.environ['ATTENTION_BACKEND'] = 'TE'
    # Match the official server: scheduler steps specialize on Python state.
    torch._dynamo.config.recompile_limit = 800
    from socket_test_optimized_AR import init_mesh
    from groot.vla.model.n1_5.sim_policy import GrootSimPolicy
    from groot.vla.data.schema import EmbodimentTag
    mesh = init_mesh()
    rank = dist.get_rank()
    group = dist.new_group(backend='gloo')
    policy = GrootSimPolicy(embodiment_tag=EmbodimentTag('oxe_droid'),
                            model_path=args.model_path, device='cuda', device_mesh=mesh,
                            tokenizer_path_override=args.tokenizer_path)
    if args.mode == 'invariant':
        from batch_invariant_ops import enable_batch_invariant_mode
        enable_batch_invariant_mode()
    head = policy.trained_model.action_head
    action_steps = []
    if args.trace_action_denoising:
        if not hasattr(head, '_action_step_trace'):
            raise RuntimeError('Apply research/dreamzero/figure3-action-scheduler-trace.patch to the DreamZero checkout')
        if rank == 0:
            def capture_action_step(step, timestep, sample, schedule_length):
                # Copy the target before later updates can reuse its storage.
                # Transfer snapshots to the CPU only after inference returns.
                action_steps.append((step, timestep.detach().clone(),
                                     sample[target_slot].detach().clone(), schedule_length))

            head._action_step_trace = capture_action_step
    noise_records = []
    original_noise = head.generate_noise
    sample_seeds = None
    target_slot = 0

    def capture_noise(shape, **kwargs):
        assert sample_seeds is not None and shape[0] == len(sample_seeds)
        # The official B=1 generator and seed are preserved independently for
        # every request member, including targets placed in nonzero slots.
        options = {k: v for k, v in kwargs.items() if k != 'seed'}
        noise = torch.cat([original_noise((1, *shape[1:]), seed=int(seed), **options)
                           for seed in sample_seeds], dim=0)
        noise_records.append({'shape': list(noise.shape), 'target_sha256': digest(noise[target_slot:target_slot+1]),
                              'sample_sha256': [digest(x[None]) for x in noise]})
        return noise

    head.generate_noise = capture_noise
    input_records = {}
    original_apply = policy.apply

    def capture_apply(batch, **kwargs):
        batch = original_apply(batch, **kwargs)
        for key, value in batch.normalized_obs.items():
            if torch.is_tensor(value) or isinstance(value, np.ndarray):
                input_records[key] = digest(value[target_slot:target_slot+1])
        return batch

    policy.apply = capture_apply
    args.queue.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        ready_path = args.queue / ('ready.tmp.json' if args.trace_action_denoising else 'ready.json')
        ready_path.write_text(json.dumps({'pid': os.getpid(), 'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(), 'cache': False, 'noise_seed': head.seed,
            'mode': args.mode, 'compile': args.compile, 'rank_count': dist.get_world_size(),
            'invariant_qualification_passed': False}))
        if args.trace_action_denoising:
            ready_path.replace(args.queue / 'ready.json')
    index = 0
    while True:
        request = args.queue / f'{index:06d}.request.npz'
        objects = [None]
        if rank == 0:
            while not request.exists():
                time.sleep(0.1)
            with np.load(request, allow_pickle=False) as data:
                objects[0] = {key: data[key] for key in data.files}
        dist.broadcast_object_list(objects, src=0, group=group)
        obs = objects[0]
        reset = bool(obs.pop('_reset'))
        target_slot = int(obs.pop('_target_slot', np.asarray(0)))
        count = len(obs['state.joint_position'])
        assert 0 <= target_slot < count
        sample_seeds = np.asarray(obs.pop('_sample_seeds', np.full(count, head.seed)), dtype=np.int64)
        assert sample_seeds.shape == (count,)
        if reset:
            head.language = None
            head.current_start_frame = 0
            head.clip_feas = head.ys = None
            head.kv_cache1 = head.kv_cache_neg = None
            head.crossattn_cache = head.crossattn_cache_neg = None
        obs['annotation.language.action_text'] = obs['annotation.language.action_text'].tolist()
        # The upstream encode_prompt masks all rows with each row's length.
        # Equal instructions avoid changing target semantics in both modes.
        assert len(set(obs['annotation.language.action_text'])) == 1, 'Use same-task companions until upstream text masking is repaired and qualified'
        noise_records.clear()
        input_records.clear()
        action_steps.clear()
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            result, _ = policy.lazy_joint_forward_causal(Batch(obs=obs))
        torch.cuda.synchronize()
        memory = {'rank': rank, 'gpu_uuid': str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
                  'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved(),
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
        memory_by_rank = [None] * dist.get_world_size()
        dist.all_gather_object(memory_by_rank, memory, group=group)
        if rank == 0:
            arrays = {key: value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
                      for key, value in result.act.items()}
            temporary = args.queue / f'{index:06d}.result.tmp.npz'
            np.savez(temporary, **arrays)
            temporary.replace(args.queue / f'{index:06d}.result.npz')
            meta = {'index': index, 'seconds': time.monotonic()-t0,
                    'mode': args.mode, 'compile': args.compile, 'target_slot': target_slot,
                    'sample_seeds': sample_seeds.tolist(),
                    'gpu_memory_by_rank': memory_by_rank,
                    'normalized_target_sha256': dict(input_records), 'noise': list(noise_records),
                    'raw_target_sha256': {k: digest(v[target_slot:target_slot+1]) for k,v in obs.items() if isinstance(v,np.ndarray)},
                    'finite': all(bool(np.isfinite(v).all()) for v in arrays.values())}
            meta_path = args.queue / f'{index:06d}.json'
            if args.trace_action_denoising:
                meta['action_trace'] = write_action_trace(args.queue, index, action_steps, reset)
                meta_temporary = meta_path.with_suffix('.tmp.json')
                meta_temporary.write_text(json.dumps(meta, indent=2))
                meta_temporary.replace(meta_path)
            else:
                meta_path.write_text(json.dumps(meta, indent=2))
            print('COMPLETED', json.dumps(meta), flush=True)
        dist.barrier(group=group)
        index += 1


if __name__ == '__main__':
    main()
