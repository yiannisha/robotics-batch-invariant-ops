# DreamZero Figure 3 action denoising

The experiment compares native singleton and batch 2, and invariant singleton
and batch 2, on the audited chunk-0 input. Each condition is repeated. Every
request has a fresh autoregressive cache, seed 1140 for each member, and target
slot 0. The companion and its input bytes come from the original qualification.

The hook applies to DreamZero revision
`ab790c198fbce33503358efbbd4187ce9a89adf3`, in
`groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py`.
In `WANPolicyHead.lazy_joint_video_action`, it runs immediately after
`sample_scheduler_action.step(...)[0]` returns the new `noisy_input_action`.
The separate video scheduler may use a rescaled timestep. The hook records the
action timestep passed to UniPC and the updated target state before the policy
casts or unnormalizes its action output. The worker saves snapshots losslessly
as float32 and retains their original dtype. Without
`--trace-action-denoising`, the paired worker can still use the unpatched
checkout.

The CSV has columns `step,timestep,native_max_abs,invariant_max_abs`.
Each row uses a zero-based scheduler update index and the actual action
timestep. Each maximum covers all internal action tensor entries for the
target in that update. The row count comes from the action schedule. The
pinned DROID head configures 16 scheduler updates and the archived runs log
eight DiT evaluations. Updates that reuse a model prediction still contribute
a trace row.

The comparator checks the archived request bytes, matching raw and normalized
target input hashes and both initial-noise hashes, exact same-condition
internal traces and final commands, and exact replay of the archived final
command tensors. The compact
[`figure3_chunk0_reference.json`](../../results/dreamzero/preparation20261201/figure3_chunk0_reference.json)
was derived from the 24 retained request, result, and metadata files whose
hashes match the committed native and invariant qualification reports. The
archived native joint maximum of 0.03703993558883667 radians checks the final
commands. The CSV values come solely from the new scheduler snapshots and are
in internal action units.

## CPU test

From the research checkout, using any Python environment with NumPy installed:

```bash
python -m unittest -v scripts.test_compare_dreamzero_action_trace
```

## GPU host run

Run from the research repository. Set these three paths for the experiment
host and select two compatible GPUs with room for the archived two-rank eager
worker. The example uses GPU indices 0 and 1.

```bash
set -euo pipefail
REPO=/path/to/robotics-batch-invariant-ops
DREAMZERO_CHECKOUT=/path/to/dreamzero
DZ_ROOT=/path/to/dreamzero-recovery-20261201
export CUDA_VISIBLE_DEVICES=0,1
export HF_HOME="$DZ_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

cd "$REPO"
FIG3_ROOT=$(mktemp -d "$DZ_ROOT/figure3-XXXXXXXX")
git -C "$DREAMZERO_CHECKOUT" worktree add --detach "$FIG3_ROOT/source" \
  ab790c198fbce33503358efbbd4187ce9a89adf3
git -C "$FIG3_ROOT/source" apply --check "$REPO/research/dreamzero/figure3-action-scheduler-trace.patch"
git -C "$FIG3_ROOT/source" apply "$REPO/research/dreamzero/figure3-action-scheduler-trace.patch"

"$DZ_ROOT/envs/inference/bin/python" -m scripts.compare_dreamzero_action_trace run \
  --dreamzero-source "$FIG3_ROOT/source" \
  --model-path "$DZ_ROOT/checkpoint" \
  --tokenizer-path "$DZ_ROOT/tokenizer" \
  --native-archive "$DZ_ROOT/numerical/native_eager001/queue" \
  --invariant-archive "$DZ_ROOT/numerical/invariant_eager001/queue" \
  --output-dir "$FIG3_ROOT/run"

printf '%s\n' "$FIG3_ROOT/run/figure3.csv"
```

The output directory retains the two worker logs and the eight raw trace
bundles. The comparator writes the CSV only after all checks pass. For
verification of an existing traced run, use the `compare` subcommand with
`--output-dir` pointing to the run directory. Move any existing CSV first to
preserve it.

### External inputs

| Path | Required contents |
|---|---|
| `$DREAMZERO_CHECKOUT` | Git checkout containing the pinned DreamZero revision |
| `$DZ_ROOT/envs/inference/bin/python` | Recovered inference environment with PyTorch 2.8.0+cu129, CUDA/NCCL, Transformer Engine, NumPy, Tianshou, and the DreamZero dependencies |
| `$DZ_ROOT/checkpoint` | `GEAR-Dreams/DreamZero-DROID` revision `96ad344138c66e82536422432ad742f015784942`, including ten shards, index, model config, and `experiment_cfg/` |
| `$DZ_ROOT/tokenizer` | The retained tokenizer at revision `66cb9e7e85526fe440a945569e42c72fb6cbc0ad` |
| `$HF_HUB_CACHE` | Retained Wan auxiliary model cache described in [auxiliary_hub_identity.json](../../results/dreamzero/preparation20261201/auxiliary_hub_identity.json) |
| `$DZ_ROOT/numerical/{native,invariant}_eager001/queue` | `000000.request.npz`, `000002.request.npz`, `000004.request.npz`, and `000006.request.npz` in each queue |

The host run uses the committed reference fingerprints for the original
metadata and final commands.
