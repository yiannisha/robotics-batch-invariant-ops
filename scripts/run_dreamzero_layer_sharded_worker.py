"""Run the existing DreamZero eager worker with full-batch layer placement.

Placement changes tensor devices only. The same eager operator path and CFG
arithmetic run at the original tensor shapes. Large KV caches use host RAM.
"""

from functools import wraps
import os

import torch


def place_layers(policy):
    """Keep encoders and denoising heads on the primary GPU, shard DiT blocks."""
    head = policy.trained_model.action_head
    model = head.model
    primary = model.patch_embedding.weight.device
    count = torch.cuda.device_count()
    if head.ip_size != 1 or count < 2:
        raise RuntimeError('Layer placement requires one CFG rank and at least two GPUs')
    if head.trt_engine is not None:
        raise RuntimeError('Layer placement requires the eager DiT path')

    # Reuse conditioning projections within each device during a block pass.
    # Block inputs and outputs retain their original shapes and dtypes.
    staged = {}
    write_cache = False
    forward_blocks = model._forward_blocks
    diffusion = head._run_diffusion_steps
    create_cross_cache = head._create_crossattn_caches

    @wraps(forward_blocks)
    def run_blocks(*args, **kwargs):
        staged.clear()
        try:
            return forward_blocks(*args, **kwargs)
        finally:
            staged.clear()

    @wraps(diffusion)
    def run_diffusion(*args, **kwargs):
        nonlocal write_cache
        previous = write_cache
        write_cache = kwargs['kv_cache_metadata']['update_kv_cache']
        try:
            return diffusion(*args, **kwargs)
        finally:
            write_cache = previous

    @wraps(create_cross_cache)
    def create_cross_caches(batch_size, dtype, device):
        # The pinned eager DiT accepts this cache but never reads it.
        return create_cross_cache(batch_size, dtype, torch.device('cpu'))

    def place_block(block, device, last):
        block.to(device)
        forward = block.forward

        @wraps(forward)
        def run_block(**kwargs):
            x = kwargs['x']
            old_cache = kwargs['kv_cache']
            with torch.cuda.device(device):
                kwargs['x'] = x.to(device)
                kwargs['kv_cache'] = old_cache.to(device)
                for name in ('e', 'context', 'freqs', 'freqs_action', 'freqs_state'):
                    value = kwargs[name]
                    cache_key = (name, device)
                    if cache_key not in staged:
                        staged[cache_key] = value.to(device)
                    kwargs[name] = staged[cache_key]
                result, new_cache = forward(**kwargs)
                if write_cache:
                    # Both guidance branches retain their history. Large cache
                    # tensors move to host between calls to leave room for the
                    # full attention score matrix on the computing device.
                    if x.shape[0] >= 4:
                        new_cache = new_cache.to('cpu')
                else:
                    # DreamZero discards these updates on denoising-only calls.
                    new_cache = old_cache
                if last:
                    result = result.to(primary)
                return result, new_cache

        block.forward = run_block

    model._forward_blocks = run_blocks
    head._run_diffusion_steps = run_diffusion
    head._create_crossattn_caches = create_cross_caches
    for index, block in enumerate(model.blocks):
        device = torch.device('cuda', 1 + index * (count - 1) // len(model.blocks))
        place_block(block, device, index == len(model.blocks) - 1)
    for index in range(count):
        with torch.cuda.device(index):
            torch.cuda.empty_cache()
    forward_policy = policy.lazy_joint_forward_causal

    @wraps(forward_policy)
    def run_policy(*args, **kwargs):
        for device in range(count):
            torch.cuda.reset_peak_memory_stats(device)
        result = forward_policy(*args, **kwargs)
        peaks = [torch.cuda.max_memory_allocated(device) for device in range(count)]
        print('LAYER_SHARDING_PEAK_ALLOCATED_BYTES', peaks, flush=True)
        return result

    policy.lazy_joint_forward_causal = run_policy
    print('LAYER_SHARDING_READY', count, 'GPUs, large KV on CPU, full batch per layer', flush=True)


def main():
    # Match the order and configuration used by the existing eager worker.
    os.environ.update(TORCH_COMPILE_DISABLE='1', ENABLE_DIT_CACHE='false', ATTENTION_BACKEND='TE')
    from groot.vla.model.n1_5 import sim_policy
    from scripts.run_dreamzero_paired_worker import main as paired_worker

    class LayerShardedPolicy(sim_policy.GrootSimPolicy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            place_layers(self)

    sim_policy.GrootSimPolicy = LayerShardedPolicy
    paired_worker()


if __name__ == '__main__':
    main()
