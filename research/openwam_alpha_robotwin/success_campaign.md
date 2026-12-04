# OpenWAM paired success campaign — 2026-12-01

The campaign launched on 2026-12-01 at 21:36:56 UTC after the numerical,
full fixed-action and complete policy-repeat pilot gates passed. Frozen cohort:
all50 clean tasks ×10 varied starts =500 paired starts, four conditions plus
full repeats =4000 episodes. Three independent model/simulator workers use
GPUs3/4/5 by UUID. GPUs6/7 remain available to DreamZero preparation.
Output: `/scratch/hadjiyiannis_3_gmail_com/openwam-20261201/campaign500001`.
No full-cohort success result is available at launch.

The OpenWAM endpoint is singleton versus batched task-success differences,
separately for native and invariant inference. Report success flips in both
directions; a zero observed difference is a valid result. No policy tuning or
policy-outcome filtering of starts.

Use the pinned Full RoboTwin checkpoint and official source recorded in
`checkpoint.txt` / `model_commit.txt`. Runtime recovery is isolated under
`/scratch/hadjiyiannis_3_gmail_com/openwam-20261201`.
Use real three-camera observations, released EEF-state/action conversions and
normalization, ten synchronous denoising steps, 32-action chunks, and official
task success/horizons. Compile and DiT cache are disabled equally across all
conditions, matching the numerical investigation. Released absolute success
rates use different optimization settings and are not reproduced here.

The retained RoboTwin installation and rigid reset union033 provide the
starting reset implementation. Its prior joint-control qualification does not
qualify the EEF planner: full EEF episodes need their own repeat controls.
The local RoboTwin revision also differs from OpenWAM's documented verified
revision; report the actual stack without claiming paper-rate reproduction.

## Execution gates

1. Pilot predefined `adjust_bottle`, first expert-eligible candidate beginning
   400000. Check actual-input native singleton equivalence to official inference.
2. Check current native/invariant B1/B2 inference with fixed target tensors and
   indexed noise, including both target positions.
3. Execute native singleton, native batch2, invariant singleton and invariant
   batch2, plus complete repeats of each. Require exact canonical physics,
   controller, task fields, CPU/CUDA RNG and rendered observations; exact
   same-condition full trajectories; and exact invariant cross-batch commands,
   trajectories and outcomes. Retain failed attempts without counting them.
4. Independently audit raw frames, requests, EEF action conversion, termination
   and success labels. Preserve partial evidence and a1.5TB free-space reserve.
5. Freeze a balanced cohort across all50 supported clean tasks after measuring
   pilot runtime. Record starts/task before observing cohort outcomes. No
   significance-based stopping or success-based task/start selection.

Batch2's fixed companion uses the real initial observation of the same task,
separate indexed noise, and alternating target slot by policy call. This tests
that explicitly recorded composition; do not generalize to arbitrary workloads.

Report per-task/overall condition counts, paired batched-minus-singleton
success-rate differences and intervals, both directions of success flips,
discordance rates and exact McNemar tests where informative. Keep invariant
versus native singleton fidelity changes separate from batching effects.

Runner: `scripts/run_openwam_paired_success.py`.
Raw-evidence auditor: `scripts/audit_openwam_paired_success.py`.
This document does not claim a completed campaign or accepted success result.

## First runtime findings

Pinned checkpoint recovered and hash-verified; model loads all12,406,754,092
parameters. Real-EEF native singleton matches the official inference engine
bitwise. Minimal current-runtime qualification passes invariant actions and
joint video latents at B1/B2 in both target positions; native B2 changes actions
by up to0.0078125 and latents by0.07421875.

The first complete eight-episode pilot is rejected. All eight episodes succeeded
in114 controls, but identical initial states and first action chunks diverged
physically after the first EEF command in every same-condition repeat. These
are not accepted success-rate observations. Fixed-action replay reproduces
the failure. Matching the launch environment and resetting cuRobo seed/graph
buffers alone did not fix it. The original worker and all raw attempts are
retained under `pilot001`, `eef_replay001` through `eef_replay003`.
Short controller probes subsequently investigated deterministic algorithms and
the cuRobo optimizer before a new full pilot.

The full fixed-action controller gate now passes with cuRobo's existing Torch
L-BFGS implementation (`use_cuda_kernel=False`), deterministic algorithms,
TF32 disabled and explicit seed/buffer resets before each EEF command. Three
complete114-command replays match exactly; an independent CPU check decoded
and verified all345 raw frame references, including physics, controller, task,
CPU/CUDA RNG and real rendered images. The seeded CPU-planner fallback was not
adopted. This is a recorded simulator optimizer configuration change applied
equally to every policy condition, not a change to neural action outputs.

The complete `pilot002` policy-repeat pilot and independent raw audit passed:
914 raw-frame references and32 prepared requests verified. All four conditions
and their repeats succeeded on this one start. Native singleton used113 controls
and batch2 used114; invariant singleton/batch2 both used113 with bitwise-identical
chunks, executed commands and trajectories. Every same-condition repeat was
exact. This one-start pilot is qualification evidence, not a population success
estimate. The raw audit reconstructs the official unnormalizer's strided output
layout when redoing quaternion conversion; contiguous reconstruction changes
rounding by one ULP and is not an equivalent replay. New calls explicitly record
physical array strides. No tolerance replaced the exact conversion check.

Accepted preparation receipts are under
`results/openwam_alpha_robotwin/success_preparation20261201/`. Raw evidence
remains in scratch; the repository receipts do not imply a second raw archive.
The supervisor pins source bytes, preserves partial attempts, and stops owned
workers if a worker fails, execution source changes or the1.5TB reserve is reached.
Successful completion automatically runs raw audits and paired success reports.

## Cabinet repeat failure and continuation

The first launch stopped all three shards after 74 completed starts. On
`put_object_cabinet` initialization 6, seed 500051, the invariant singleton
repeat diverged at recorded state 378. The preceding physical state and all
commands through that control were exact. A robot drive velocity target
differed by about 2.22e-8, and the cabinet and object states also differed.
The next model input changed at request 12, after this controller/physics
difference. The failed attempt and both interrupted attempts remain under
`campaign500001`.

The continuation uses the original per-task seed order, validates completed
prefixes and restores the saved canonical state for any interrupted start.
Shards 1 and 2 resumed with their existing controller. Shard 0 resumed after
three complete 700-command fixed-action replays on the failing start.

The cabinet repair freezes the cuRobo plans calculated for exact
planner inputs during the first pass. Replays look up the same joint state,
target, arm, robot configuration and static planning world in the frozen
bank. Physics, task checks and camera rendering still run live. All four
conditions use the same block-local bank and every repeat must match in full.
The resumed protocol records which cabinet starts used this controller
configuration. Report them with that scope when combining evidence.

Continuation output is under `campaign500_resume001` and the cabinet
qualification is under `eef_cabinet_replay001` in the same scratch root.
The 74 original block summaries are retained by hash. The raw evidence audit
checks the original segments independently.

The repair qualification used seed 500051 and the retained invariant
singleton commands. The new first pass reproduced the original reference
trajectory exactly. Two further cold resets reproduced every state and camera
observation using the 1,400 frozen plans. The independent audit verified
2,103 frame references and the 2,800 repeated lookups. The resumed cabinet
policy episodes still have to pass the four-condition repeat contract.

## December 4 campaign checkpoint

The [partial progress report](../../results/openwam_alpha_robotwin/success_campaign20261204/progress.json)
records the original independently audited segment and the continuation's
producer-checked blocks. Its evidence archive preserves the block summaries
and stopped-worker logs. The two excluded continuation starts are
`open_microwave/3` (invariant batched repeat differed) and
`place_mouse_pad/8` (invariant singleton repeat trajectory differed).
The campaign still requires independent audit of the continuation.

The [initial head-camera capture](../../results/openwam_alpha_robotwin/success_preparation20261201/initial_head_camera.png)
comes from the fixed-action EEF replay qualification.
