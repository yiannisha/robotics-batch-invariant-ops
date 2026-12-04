# DreamZero success-campaign preparation

The paired success campaign ran December 2–3, 2026. The final section
records the completed cohort, protocol, and audited results.

Preparation began on December 1, 2026, with short trajectory and reset checks.

## Evaluation definition discovered in the released source

The checkpoint-compatible official simulation is `arhanjain/sim-evals` at
`3a6b0e8177f696947f49c082728f10ef5133ede1`, used by DreamZero's released
`eval_utils/run_sim_eval.py`. It offers three instructions:

| Scene | Instruction | Manipulated body | Receptacle |
| --- | --- | --- | --- |
| 1 | put the cube in the bowl | rubiks_cube | _24_bowl |
| 2 | pick up the can and put it in the mug | _10_potted_meat_can | _25_mug |
| 3 | put the banana in the bin | _11_banana | small_KLT_visual_collision |

**The official simulation does not implement task success.** In
`src/sim_evals/environments/droid_environment.py`, `RewardsCfg` has no terms
and `TerminationsCfg` contains only `mdp.time_out`. Episodes last 30 simulated
seconds at 15 control steps per second: 450 steps. Reporting nonzero reward or
termination as task success would therefore be invalid.

A success campaign needs a separately named, validated geometric placement
evaluator. Its geometry, release/settling requirements and boundary tolerances
must be frozen before policy outcomes are inspected. Positive, negative,
rim/perched, grasped/hovering, tipped-container and moving-object fixtures must
be checked. It must be described as a custom DROID simulation evaluation,
not an official benchmark success metric. Mesh inspection alone does not
constitute this validation.

The asset dataset is pinned to `owhan/DROID-sim-environments` revision
`5b815672a9a2e3ae596ae845188ae4be5c5d2f34`. Three scene files refer to public
NVIDIA USD meshes; those external meshes and their dependencies must also be
retained and hashed for a fully reproducible scene.

## Runtime recovery

Scratch root:
`/scratch/hadjiyiannis_3_gmail_com/dreamzero-recovery-20261201`.

The pinned DreamZero checkout remains the sibling `dreamzero` at
`ab790c198fbce33503358efbbd4187ce9a89adf3`. All ten recovered checkpoint
shards at `GEAR-Dreams/DreamZero-DROID` revision
`96ad344138c66e82536422432ad742f015784942` match the SHA-256 and byte counts
retained in `results/dreamzero/checkpoint_identity.json`.
Download manifests and launch/source receipts are under scratch `logs/`.

Separate Python 3.11 environments were recovered for inference and simulation.
Both use torch 2.8.0+cu129. Simulation uses IsaacLab 2.2 / IsaacSim 5.0,
numpy 1.26.0 and Warp 1.8.1. Current unpinned Warp 1.20 is incompatible with
IsaacSim 5.0's use of `warp.types.array`; the failed launch is retained.
Flatdict needs setuptools below 81 and building without isolation.

Reserved inference devices are UUIDs
`GPU-5fb9d7f1-65cd-ed25-9ba6-d086c3e5ca5b` and
`GPU-a85eae54-d6ea-0c38-fc85-92990146d0b7`; simulation uses
`GPU-b03defa1-ef8a-de89-5d3b-d05b46a5cb0b`.

## Required qualification

1. `scripts/qualify_dreamzero_droid_reset.py` records all 450 steps of a
   cold-process fixed-action replay, including physics-state and three-camera
   byte identities. Repeated cold processes must agree before accepting
   closed-loop repeatability. An identical starting-state digest alone is
   insufficient. Both native rendering and an explicitly documented renderer
   without temporal effects can be investigated; neither is accepted until
   measured.
2. `scripts/run_dreamzero_paired_worker.py` adds a **candidate**, not yet
   qualified, invariant integration, explicit per-member noise generated using
   the original B=1 generator, target-slot identities, and a shared eager
   backend. The historical native worker remains unchanged. Companions must
   use the same instruction because upstream `encode_prompt` incorrectly
   applies every row's sequence length to all rows. Equal instructions avoid
   this semantic confound without claiming the bug is repaired.
3. Verify B=1 compatibility with the official backend, exact same-condition
   repeats, and invariant singleton/batched equality on the batch sizes and
   target slots intended for the campaign. Cache reset must cover both CFG
   ranks and all autoregressive state; subsequent chunks retain that state.
4. Run complete same-condition closed-loop repeats from cold canonical starts
   and compare every policy input, generated noise, action and realized state.
5. Validate the custom success evaluator on actual placed/released simulator
   fixtures and freeze its specification. Then freeze starts and conditions
   independently of policy outcomes.

Only after these gates pass is a paired success campaign ready. Primary
outputs must include both directions of native singleton/batched success
flips, the corresponding invariant flips, rate deltas and paired intervals.
No policy-success-driven task/start filtering, tuning, or large ancillary
throughput/video-quality study is part of this preparation.

## Measured preparation progress

Compact evidence is retained under `results/dreamzero/preparation20261201/`.
The initial measurements below preceded the now-completed bounded full-horizon
qualification, documented in the final section and its retained receipt. Native
RTX observations remain unqualified; the completed qualification uses the
explicitly scoped frozen observation configuration.

- Native and invariant eager workers each completed 12 requests: B=1, B=2 in
  both target slots, repeats, and two consecutive autoregressive chunks. Target
  normalized inputs and per-member noise match across arrangements. All
  same-condition repeats are exact. All invariant robot actions are exact
  across both B=2 target positions. Native joint outputs differ by up to
  0.03703994 rad in the first chunk and 0.02116567 rad in the second.
- Every one of the 72 raw request/result/metadata artifacts was independently
  rehashed against the numerical reports. These are small numerical checks,
  not full-horizon or task-success results.
- The recovered eager native singleton differs from the historical compiled
  singleton by up to 0.05879354 rad despite identical normalized target
  inputs. The historical worker remains unchanged, and no compiled/eager
  equivalence is claimed. Both arms of the proposed comparison use the same
  eager backend.
- The official model supports one or two CFG ranks. All 12 native requests on
  one CFG rank exactly reproduce the two-rank outputs. B=2 memory use is high;
  both native and invariant two-CFG workers subsequently passed AR-cache/reset
  probes with a 10 GiB reservation on GPU 7. Native full episodes also fit
  alongside the real renderer on that GPU. Full invariant closed-loop
  qualification subsequently passed on the retained scene-1 default start.
- Two independent cold 450-step fixed-action runs have identical initial,
  all 450 recorded physical states, and final `get_state()` values. All 450
  camera frames differ. Disabling global temporal effects and tone-map dither
  alone did not repair image identity. The terminal `get_state()` follows the
  simulator's automatic timeout reset, so the final-state comparison is not
  evidence about the pre-reset terminal pose; the recorded pre-step states
  cover the controlled horizon.
- The custom scorer passes 21 semantic tests and actual simulator positive,
  outside, and closed-gripper fixtures for scenes 1 and 3. Scene 2 has no valid
  stable positive fixture yet: teleported can/mug placements are physically
  unstable. It remains excluded from evaluator-qualified tasks independently
  of policy outcomes. No success thresholds were changed to force that case
  to pass.
- CUDA visibility by UUID works with a simulator launcher that separately
  supplies the corresponding physical Vulkan ordinal. Subsequent simulator
  jobs stay on the assigned GPU instead of opening incidental contexts on
  other users' devices.

### Explicit cached-render configuration and scope

Fourteen retained renderer probes failed exact raw pixels, including documented
accumulation reset, fixed seed/frame controls, temporal/denoiser controls, a
supported path-tracing mode, and the USD scene delegate. Native RTX camera
determinism remains unqualified; physical-state repeatability alone is
insufficient for a closed-loop inference comparison.

The candidate fallback is a finite, content-addressed sensor map. Its keys bind
exact typed physical state, controller/actuator buffers, all three camera poses
and intrinsics, lights, render controls, RNG states, seed and control index. The
configuration binds package/source identities and a complete composed World
export with expanded instance geometry. First visits retain genuine three-view
RGBA renders; changed physical states cannot reuse an old state's images.
Policy identity, inference mode and batch condition are not key inputs. After
priming, a frozen manifest binds all entries and read-only runs fail on any
unknown state or altered bytes. This is a **cached-render evaluation
configuration**, not proof of native RTX determinism or an official benchmark.
Its results would be conditional on that finite sensor map; first-visit
stochastic image assignment can amplify tiny native trajectory differences.

The first World export retained unstable generated prototype identifiers and
was correctly rejected on cold replay. The repaired export expands instances
and retains their geometry and instance layout. Independent cold processes
then matched both initial and moved-companion observations exactly, with
different images and keys for the changed state. The oracle and success scorer
currently pass 31 targeted tests. A fresh source-pinned repeat and one predeclared
layout-jitter cold prefix have also passed. The bounded one-start full-horizon closed-loop qualification is now complete,
as recorded in the final section.

The native two-CFG worker on GPUs 6/7 also passed eight AR-cache/reset requests
with a 10 GiB allocation on GPU 7. All retained expected outputs remained exact.
This established simulator co-location capacity before the later bounded
full-episode qualification passed. A bounded one-start native/invariant singleton/B=2
pilot is preparation only. No DreamZero success-rate campaign has started.

Predeclared custom starts cover only scorer-qualified scenes 1 and 3: the
released layout plus nine small deterministic XY/yaw perturbations per scene.
Seeds alone do not vary the released simulator's physical layout. These starts
were generated without policy outcomes and require reset qualification; they
are not an official initial-state distribution.

A frozen sensor map is a deterministic environment configuration, but nearby
states may receive independently noisy first renders. Consequently, a success
flip measured in this configuration cannot automatically be attributed to the
ordinary renderer's numerical sensitivity or generalized across render-map
realizations. The readiness receipt must retain this scope. Public rigid-body
and articulation states and controller buffers are keyed; hidden PhysX solver
buffers are not exported as a full engine snapshot. Cold full-horizon replay
qualification is therefore required in addition to key coverage.

The current paired policy protocol uses explicit per-member noise seed 1140 on
each autoregressive request; native and invariant arms receive identical target
noise. This fixes the policy's diffusion randomness rather than averaging over
policy seeds. B=2 keeps a genuine same-task companion and target slot 0 fixed
through the episode; the companion's collected observation is held constant.
Numerical qualification also covered target slot 1, but the full-horizon pilot
covers slot 0 only. Its native arm is the recovered **eager** backend, not the
historical compiled backend.

The recovered auxiliary WAN cache resolves to
`Wan-AI/Wan2.1-I2V-14B-480P@6b73f84e66371cdfe870c72acd6826e1d61cf279`.
The retained auxiliary receipt lists the 11 local snapshot files, sizes and
cache blob identities. These cache identities were not independently rehashed;
the separate trained DreamZero checkpoint receipt did independently verify all
ten checkpoint shards.

### Completed bounded full-horizon qualification

The retained full-horizon receipt records eight cold episodes of 450 controls
on scene 1, predeclared default start: native/invariant singleton/B=2,
priming followed by one frozen read-only replay per condition. The independent
auditor verified the frozen sensor map, all recorded physical states, actual
policy image history against cached three-camera renders, actual executed
actions against raw inference outputs, and all same-condition repeats. All
invariant singleton/B=2 trajectories were exact. This qualifies only the
explicit finite cached-render configuration and the retained source/backend
identity. It supplies no task-success-rate estimate. Scene 3 has qualified
scorer fixtures but still needs its own full neural cold replay; scene 2
remains excluded. No DreamZero success campaign was launched.

### Final scene/reset and process-cleanup checks

Scene 3 (banana/bin) additionally passed an independent cold fixed-command
replay of all 450 controls: every physical-state/action hash and all 57 frozen
three-camera observations matched. A genuinely different predeclared scene-3
layout also repeated exactly for 16 controls and two camera-input times. These
checks perform no neural inference and are not scene-3 task-success trials.
Together with the scorer's positive/negative physical fixtures, they establish
scene/reset integration; a full scene-3 neural cold replay has not been measured.
The retained `scene3_reset_qualification.json` names that scope explicitly.

`run_dreamzero_droid_episode_guarded.py` supervises the unchanged qualified
episode process. A real stale-bank configuration assertion was rejected, its
Kit child was stopped and reaped, and no CUDA process remained. This addresses
the observed simulator-on-exception leak without changing the qualified model
or episode source. Its receipt is `failure_cleanup_qualification.json`.

All DreamZero GPU jobs have stopped. No full success campaign was launched.
The supported next experiment is a **conditional cached-render evaluation**:
predeclare starts/companions, prime all four paths, freeze their genuine-image
sensor map, then run read-only paired episodes and fail on any unknown state or
nonrepeat. Preserve every start and both success-flip directions; do not select
starts using outcomes. Existing full neural qualification covers scene 1,
default start, eager native/invariant B=1/B=2 with target slot 0. Scene 2 remains
excluded because its positive physical fixture did not qualify. Full varied-start
neural rollouts and scene-3 neural replay remain unmeasured, so they must pass
the same fail-closed replay checks before entering any aggregate result.

The independently audited raw-artifact receipt, frozen configuration/manifest,
and qualified source hashes are retained alongside the compact receipt under
`results/dreamzero/preparation20261201/`. To rerun the non-GPU artifact audit:

```bash
/scratch/hadjiyiannis_3_gmail_com/dreamzero-recovery-20261201/envs/sim/bin/python \
  -m scripts.audit_dreamzero_droid_pilot \
  --root /scratch/hadjiyiannis_3_gmail_com/dreamzero-recovery-20261201/qualification/full_cached_render001 \
  --expected-episodes 8
```

The final pilot audit verified 456 real policy requests / 1,368 raw files. Native
singleton and B=2 both succeeded on the single qualification start, while their
executed joint commands differed by up to 0.88065 radians over diverged closed-loop
trajectories and first latched success at control indices 310 and 395. Invariant
singleton/B=2 trajectories were bitwise identical. These are one-start
qualification observations, **not success-rate estimates**.

### Paired success campaign

The campaign uses the 20 predeclared starts, ten for cube into bowl and ten
for banana into bin. Each scene runs on its own two-GPU worker. Each start
runs native and invariant eager inference at B1 and B2, with eight full
450-control episodes including one read-only repeat per condition. The worker
collects a same-task companion before inference and holds that observation
and the target slot fixed in B2. All conditions share the per-start sensor
map and the same target diffusion noise.

The custom placement metric applies to both scenes. Only starts whose
complete episodes pass the independent raw replay audit enter the paired
success counts. The first full neural reset check for banana into bin occurs
inside its first audited start. Analyze singleton-only and batch-only
successes separately for each inference mode and scene.

Both scenes completed all ten starts. The independent audits verified exact
same-condition repeats and exact invariant B1/B2 actions and trajectories on
all 20 starts, covering 160 episodes and 9,120 recorded policy requests.

| Scene | Native B1 | Native B2 | Native success flips (B1 only / B2 only) | Invariant B1 | Invariant B2 | Invariant success flips |
|---|---:|---:|---:|---:|---:|---:|
| Cube into bowl | 10/10 | 10/10 | 0 / 0 | 10/10 | 10/10 | 0 |
| Banana into bin | 7/10 | 6/10 | 2 / 1 | 4/10 | 4/10 | 0 |
| Combined | 17/20 | 16/20 | 2 / 1 | 14/20 | 14/20 | 0 |

Native batching changed the outcome on 3 of 20 starts and reduced the
aggregate success rate by 5 percentage points. Each native flip was in
banana into bin and had its first executed action difference at control 0.
The result applies to these two scenes, the custom placement metric, and the
frozen-render replay protocol with target slot 0 and one fixed companion.

The [summary](../../results/dreamzero/success_campaign20261202/summary.json)
lists all paired outcomes and hashes. The adjacent audit archive contains the
two protocols, start definitions, and original per-start audit reports. Raw
rollouts and render banks remain under
`/scratch/hadjiyiannis_3_gmail_com/dreamzero-recovery-20261201/success_campaign001`.
The runner is `scripts/run_dreamzero_success_campaign.py`.
