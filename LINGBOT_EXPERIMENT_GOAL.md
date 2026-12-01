# Goal: finish the LingBot-VLA2 experiment campaign

Requested November 26, 2026. The active research priority is LingBot-VLA2;
existing pi05/RDT/CogACT evidence is preserved. No WAM experiments are in scope.
The focused LingBot goal is now active in the application. The previous broader
four-model campaign remains incomplete; creating this goal does not mark it complete.

## Objective and fixed comparison

Finish the released fine-tuned LingBot-VLA2 RoboTwin campaign across all 50 tasks
and 50 qualified starts per task (2,500 paired starts, eight episodes per start).
Primary results compare native singleton with native dynamic batching and
invariant singleton with invariant dynamic batching. Report bitwise exactness,
action RMS/MSE/max deviation, first divergence, and physical trajectory drift.
Record paired success outcomes as secondary metrics; do not maximize success,
change the prescribed sample after observing errors, or filter on policy success.

Within each comparison, restore the same canonical physics/controller/task/RNG
state and initial observations, reset all policy state, and use explicit indexed
per-request noise. Retain the prescribed dynamic batch cycle, companions and
target positions. Require identical fixed-action replay and complete
same-condition repeats before accepting simulator evidence.

## Accepted starting evidence

- Released checkpoint revision `0451855729ec904f970600e0aec8b84661423afe`;
  corrected adapter `scripts.model_invariance.adapters.lingbot_robotwin_exact_v2`.
- Corrected TF32-off diagnostics: 600 request/noise pairs, 46,800 arrangements;
  22,200 native arrangements nonexact; invariant outputs and recorded flow stages exact.
- Corrected B1/B8 source inventory: 33 patterns each, reconciled to 56,100 audited
  component records. This does not establish held-out or performance completion.
- Native and invariant primary paths share deterministic token-choice MoE.
  The released atomic-MoE baseline is a separate nonrepeatable supplement.
- Reset qualification and prior accepted numerical evidence have recorded source
  hashes. Their raw files must be recovered or regenerated before renewed acceptance.

## Required completion evidence

- [ ] Recover pinned checkpoint, source, simulator/runtime and raw evidence. Inventory
  current mounts and GPUs; the November 13 storage and GPU observations are historical.
  The original scratch campaign directory is absent on the November 26 host.
- [x] Resolve retained-data storage without discarding provenance. Reassess and
  document capacity against the full prescribed study; preserve the earlier 1.5 TB
  prelaunch reserve until an evidence-backed replacement is qualified.
- [ ] Restore or requalify exact reset, fixed-action and repeat controls on the pinned
  runtime. Requalify any changed checkpoint, inference, preprocessing or simulator path.
- [ ] Run all 2,500 paired starts, retaining eight conditions/repeats per start,
  inputs, outputs, snapshots, trajectories, source hashes and runtime provenance.
- [ ] Independently audit full episode coverage and bindings; compute per-task
  action errors, dual-arm trajectory drift, first divergence, paired bootstrap
  intervals and secondary success differences. Review exported figures.
- [ ] Perform the final prepared-neural-input exposure audit, excluding noise and
  request IDs from observation identity; seal a valid numerical freeze.
- [ ] Run the prescribed fresh held-out replay and singleton-fidelity measurements;
  independently verify exactness, coverage and all freeze/input/source bindings.
- [ ] Complete six-mode causal comparisons and captured local operator replay;
  distinguish local repair evidence from any unproven globally earliest operator.
- [ ] Complete isolated policy, serving/queue and operator measurements using the
  corrected operator plan and independently accepted isolation evidence. Reject
  interference; preserve interrupted attempts without accepting their timings.
- [ ] Publish accepted results, reviewed figures, research notes and provenance;
  perform requirement-by-requirement completion audit. No completion claim from
  scripts, queued jobs, partial records or unavailable raw evidence.

The paired stability study is the priority. Ancillary timing must not gate its
execution or reporting once simulator and retention requirements are satisfied.

## Recovery progress: November 26, 2026

The new host has roughly 12 TB available on scratch; the historical 1.5 TB
capacity blocker no longer applies there. GPU UUIDs differ, so old numerical and
simulator runtime acceptance cannot simply be transferred. Recovery root:
`/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126`.

Recovered clean source checkouts: LingBot `be969b8fd117fb70550c5d4bf4bc328211b5b1b6`,
RoboTwin `13c3c47ff4312dd62484bcd51be034af55c062d1`, and LeRobot v0.4.2
`58f70b6bd370864139a3795ac3497a9eae8c42d5`. Twenty source files bound by the old
diagnostic acceptance match; four LeRobot dataset/utility files differ from the
old modified checkout. Those differences are recorded, not silently accepted.

The released checkpoint and RoboTwin asset archives have been recovered against
their archived SHA-256/size records, together with metadata-only Qwen assets at
the pinned revision. Separate Python 3.12 inference and Python 3.10 simulator
environments are restored. Acquisition and checkpoint loading do not establish
numerical equivalence on this host; renewed numerical checks remain required.

New-host simulator progress: Curobo v0.7.8 is built for SM120, official
post-install package changes and embodiment path expansion are recorded, and
`adjust_bottle` passed independent three-repeat complete replay qualification
(400 controls/repeat, 1,203 frames). Initial RGB and physics hashes match the
archived pilot. The complete 50-task reset roster is running with frozen helper
sources; full-roster coverage and paired inference are not yet accepted.

The versioned merged record
`results/four_model/current_evidence/lingbot_recovery_20261126_qualified_union003.json`
binds eight independently audited tasks: `adjust_bottle`, `lift_pot`,
`hanging_mug`, `stack_bowls_three`, `scan_object`, `handover_block`, `click_bell`,
and `open_microwave`. The microwave qualification includes three complete
1,500-control replays and 4,503 exact raw frames. The click-bell recorder covers
its task-owned callback explicitly. Failed attempts remain retained, and the
cabinet initialization repair is still awaiting replay acceptance.

The subsequent `qualified_union007` record binds 12 accepted tasks, adding
`stack_blocks_three`, `put_object_cabinet`, `place_shoe`, and `beat_block_hammer`.
The cabinet initialization repair passed three complete 700-control replays
and independent verification of 2,103 raw frames; the earlier failed attempt
remains retained.

Corrected, per-call TF32-off native source collection has recorded 16 of the
prescribed 200 episodes at this checkpoint. All 16 have independently verified
reconstruction evidence: 6,010 raw frames, 127 policy calls and 80 selected
inputs, with corrected precision records verified (`progress_audit004`).
Collection resumed with the sealed 11-task qualification snapshot after source
and raw-file hashes were rechecked; the later hammer task awaits the next resume.
These
source episodes supply future numerical inputs and are not paired stability
trials. The 2,500-start paired campaign has not begun. Missing historical raw
exposure identities remain unresolved; prospective collection alone does not
prove held-out freshness against the previous campaign.

### Rigid-body coverage correction

Inspection of the dump-bin task exposed direct SAPIEN Entity references. It also
showed that the legacy physics helper's optional `get_velocity` calls do not
capture rigid-body velocities on Entity objects in the installed SAPIEN version.
The retained legacy replay reports establish exactness for their recorded fields;
they do **not** qualify the stronger rigid-body state contract required before
primary paired acceptance. Prior task counts must be read with this limitation.

`probe_robotwin_exact_initialization_v3.py` explicitly captures dynamic-component
linear/angular velocities, sleeping state, mass/inertia, damping, gravity,
kinematic state/target, locked axes and solver settings. Task recorder v4 binds
Entity references to scene actor indices and poses; auditor v4 requires the new
physics schema and verifies these bindings. Twenty-seven focused/regression tests
and an actual CPU SAPIEN API smoke passed. Full replay requalification remains
pending; no stronger task acceptance is claimed from tests or the smoke alone.
The first v4 helper variant used the wrong sleeping-property API and its launched
attempt was stopped and retained. The corrected immutable variant is
`rigid_source_v4_002`, currently running `dump_bin_bigbin_rigid004`.

The full 50-task stronger requalification is running separately in
`task_roster_rigid_v4_001`; legacy results are not reused. The paired runner and
bound episode auditor now require the stronger qualification report and check
the rigid-body schema and Entity bindings on every retained frame. Forty-seven
relevant tests pass, including rejection of legacy and partial attestations.
At this checkpoint no task has completed the stronger independent replay audit.
The superseded legacy roster job was stopped with all outputs retained; its
terminal receipt and 15 completed legacy reports are archived under
`qualification/recovery-20261126-legacy_roster_stopped001`. The source collector
and both stronger replay jobs continue. No old physics acceptance is promoted
to the stronger contract.

The first stronger merged union (`rigid_qualified_union001`) now accepts two
tasks: `lift_pot` and `dump_bin_bigbin`. The dump-bin report verifies 1,803 full
rigid-state frames across three 600-control replays, 3,606 Action records and
9,015 Entity-to-physics bindings. The stronger all-task roster continues; these
two task reports do not establish full-roster or paired model completion.

`rigid_qualified_union003` adds `turn_switch` and `hanging_mug`, for four accepted
tasks. The stamp-seal attempt exposed a render-only Entity target outside the
rigid-actor list. Recorder/auditor v5 captures its scene index, name, pose and
explicit render-only component type, rejecting unknown components and conflicting
aliases. Rigid-body capture is unchanged; earlier nonvisual task paths remain
frozen. Fifty-one relevant tests and a SAPIEN check with a render system passed.
The CPU-only visual smoke lacked a render system and was rejected. The failed
stamp attempt remains retained; `stamp_seal_visual002` is running and is not yet
accepted. The paired runner/auditor also validates this visual state extension.

`rigid_qualified_union004` accepts six tasks after adding `stack_bowls_three`
and the repaired `stamp_seal`. The stamp report independently verifies all
1,203 rigid-state frames and 1,203 render-only Entity records across three
400-control replays. This is reset/replay evidence, not a paired model result.

`rigid_qualified_union006` adds `scan_object` and `stack_bowls_two`, bringing the
stronger accepted count to eight tasks. The corrected source-corpus snapshot
audit 005 verifies 29 completed episodes, 10,001 raw frames, 213 policy calls and
142 selected inputs. Collection continues toward 200 episodes; paired stability
has not been measured on this recovered runtime.

Model-free reconstruction recovered six distinct historical pilot requests,
independently matching every tensor's dtype, shape and byte SHA-256 to the
archived evidence. These cover all 24 calls in `lingbot-closed-loop-pilot-001`;
raw request files and independent audits are retained in
`historical_recovery/20261126-pilot001`. Other historical categories, including
the 1,172 source-corpus request records, remain unresolved. This partial history
recovery is not a final freshness seal and does not gate the primary paired
launch. Numerical qualification, full reset coverage and the full input corpus
still precede that launch; ancillary timing does not.

`rigid_qualified_union009` accepts 12 tasks after adding `handover_block`,
`click_bell`, `stack_blocks_two`, and the cabinet rigid-state replay. After that
cabinet acceptance, the v4 roster was stopped to upgrade capture; its partial
next-task attempt remains retained. The visual-aware v2 roster driver is now
running in `task_roster_visual_v5_002`, reusing those 12 byte-bound reports without
rewriting their audits. Fifty-nine relevant tests pass. Source collection's
current segment finished normally at 44/200 episodes, and independent snapshot
audit 006 is running. Those 44 episodes are not all accepted merely by collection.

Append-only source collection resumed as `native_source_v3_resume004` while the
independent auditor reads its immutable 44-episode snapshot. The old collector
was terminal; sealed episode hashes, producer/source pins and the 12-task proof
snapshot were rechecked before launch. All 44 sealed episode payloads remained
unchanged after launch. This removes an intermediate scheduling wait, not an
acceptance check: the complete 200-episode corpus must still pass independent
audit before numerical qualification/primary paired acceptance.

## Recovery checkpoint: November 27, 2026

`lingbot_recovery_20261126_rigid_qualified_union014.json` binds 24 independently
audited tasks under the corrected rigid-component capture contract. These are
model-free fixed-action replay qualifications, not paired inference results.
The append-only native source collector completed 64 of 200 source episodes.
Independent corpus audit 007 is rebuilding that sealed 64-episode snapshot;
44 episodes remain the latest independently accepted corpus scope until that
audit finishes. Resume 005 runs concurrently with this intermediate audit using
an immutable 23-task qualification snapshot. The complete 200-episode corpus
must pass independent reconstruction before numerical input sealing.

The paired runner and independent episode auditor now explicitly reject native
simulator drift, horizon differences or outcome differences when singleton and
dynamic inference issue identical commands. This closes an acceptance gap; it
is not a measured batching result. The relevant 72-test suite passed. A separate
source and recorded-frame check confirms dual-arm drift uses actual simulated
end-effector link poses. Benchmark `joint_action.vector` contains drive targets;
actual articulation qpos is retained separately in the physics snapshots.

The first supplemental `put_bottles_dustbin` reset attempt failed at seed 100000
inside the released expert's `play_once`, before policy evaluation. Its raw
attempt is retained. The released evaluator rejects such expert candidates,
whereas the earlier reset qualifier stopped on non-`UnStableError` exceptions.
Versioned qualifier v2 now records the exact stderr byte range and hash for
released expert failures; independent replay auditor v6 verifies those bytes
and distinguishes expert exceptions from instrumentation/reset errors. Four
new rejection tests and 31 existing simulator tests passed. The retry starts
again at seed 100000 and retains every candidate; no policy-outcome filtering
is introduced. This retry is not accepted until three complete exact replays
and independent audit finish. Existing live frozen helpers are unchanged.

The primary 2,500-start paired stability study has not started. No numerical
variance or paired success result is inferred from these source episodes or
reset qualifications. Historical evidence recovery and ancillary timing do not
gate its launch once its simulator, numerical and retention requirements pass.

The subsequent `rigid_qualified_union021` checkpoint binds 32 independently
verified reset tasks. Accepted supplemental proofs include `press_stapler`,
`put_bottles_dustbin`, `place_can_basket` and `place_burger_fries`; the failed
first dustbin attempt remains retained. The accepted dustbin retry covers
three 1,700-control replays and 5,103 exact raw frames.

Corpus audit 007 has independently rebuilt all 64 episodes in its immutable
snapshot: 20,371 raw frames, 436 model-call input/action reconstructions, and
320 selected neural inputs. All 21,563 retained file hashes were subsequently
rechecked, as were the producer source pins and the preserved 44-episode
prefix. The accepted scope is 64 of 200 source episodes; neither full numerical
qualification nor paired stability is established by this audit. Append-only
source collection continues beyond that snapshot.

## Native collection exposure correction

A comparison of independently rebuilt signatures from corpus audit 007 found
that 7 of its 256 selected held-out observations had already been consumed by
native source-policy calls. The earlier final freshness checker included old
native request banks, diagnostics and paired requests, but omitted the new
source collection's own model-call request bank. These selections therefore
cannot establish fresh held-out coverage. The accepted 64-episode input/action
reconstruction remains valid; its preliminary held-out selection is not a
freshness seal.

Versioned freshness auditor
`scripts/audit_lingbot_heldout_observation_disjointness_v2.py` now includes the
complete independently audited native collection request bank, verifies every
container SHA and the exact bank roster, and excludes noise and request IDs
from input identity. Four new tests cover noise-independent identity, changed
and unrecorded files, and rejection of partial source audits; eight relevant
tests passed. The full historical and 2,500-start paired audit requirements are
unchanged.

Before numerical qualification, derive a separate versioned prospective
held-out selection from retained source frames that excludes source-inference
inputs, independently reconstruct that selection, and preserve the existing
producer, source episodes and preliminary selections. Keep the prescribed
per-episode input counts and diagnostic inputs. This correction requires no
additional inference or policy-outcome filtering. Final freshness against
history, diagnostics and the completed paired study remains required afterward;
missing historical evidence still does not gate the primary paired launch.

The retained-frame selector `scripts/reselect_lingbot_source_holdout.py` now
produces a separate derived corpus with the original episodes and diagnostics
unchanged. It keeps eight held-out anchors per episode and chooses the nearest
unexposed prepared input, with lower-index ties, recording every rejected
candidate. Source native calls, all diagnostic inputs and earlier held-out
selections are excluded by the complete six-key neural-input identity. No
neural inference or policy-outcome selection is used. The original producer and
its preliminary selections remain retained.

A 64-episode producer smoke retained all 320 selected inputs and changed exactly
seven held-out rows; metadata screening found zero source/diagnostic collisions
and 256 distinct held-out identities. This is producer evidence, not accepted
freshness. Independent auditor v3 is reconstructing the source and selections,
including each rejected nearest candidate, from actual retained tensors and
official CPU preprocessing. Eleven relevant tests passed. The full 200-episode
source corpus must still be collected, reconstructed, reselected and audited
before numerical sealing; final historical/paired freshness remains separate.

`rigid_qualified_union030` binds 44 independently audited reset tasks, including
the accepted cold laptop initialization repair, stapler-pad and empty-cup tasks.

## Full reset qualification recovered

`rigid_qualified_union033` binds all 50 prescribed tasks to independently audited
three-repeat cold-reset fixed-action replays: 150 complete repetitions and
93,150 checked frames. Initial observations, controller/task/RNG state, complete
rigid-body state and replay trajectories match exactly within each task's
repeats. This is model-free simulator qualification, not paired policy results.
The scale task required a versioned cold pre-motion arm selection restoration;
its failed first attempt remains retained. The final scale and basket replay
audits passed. The superseded roster driver was stopped after its unique work
was accepted, with its partial duplicate basket attempt retained.

The corrected native collector completed its 92-episode segment and resumed
with the immutable 48-task snapshot that existed when its predecessor gate
opened. Its separate 92-episode reconstruction audit is running. The full
two-task reset proofs are now available for the subsequent explicit resume;
all 200 source episodes remain required. Latest independently accepted source
coverage is still 64 episodes, and the separate 64-episode held-out reselection
audit remains pending. No new numerical or paired stability completion is
inferred from full reset qualification.

The corrected-selection smoke passed independent reconstruction on its complete
64-episode scope: 20,371 frames, 436 native calls, all 320 selected inputs and
each nearest-candidate rejection trace. All 21,563 audited retained file hashes
were rechecked after the audit. Exactly seven held-out rows changed; the 256
held-out identities are distinct and disjoint from native source calls and
diagnostic inputs. Episodes and diagnostic rows are preserved byte-for-byte.
This accepts the correction method on the partial snapshot, not full numerical
input qualification or historical/paired freshness. The full 200-episode
correction and independent reconstruction remain required.

The final exposure checker is now version 3. It preserves the complete paired,
historical and native-source-bank checks and additionally emits the exact
`noise_and_request_ids_excluded` field required by the existing numerical-freeze
gate. A schema check using the actual emitted constant fields passes that gate,
and a false exclusion guarantee is rejected. Changing noise/request IDs leaves
the six-key prepared identity unchanged. Nine relevant tests passed. These are
interface/identity checks only, not a freshness seal or numerical freeze.

Corrected operator-tool preparation now supports newly generated v2-adapter
B1/B8 traces directly. The previous builders and component sweep guards required
the legacy adapter label, whereas the renewed traces must retain the corrected
adapter identity. The unified corrected builder requires actual TF32-off flags,
the pinned checkpoint/configuration and matching source provenance. Versioned
linear/remaining qualifiers and sweeps, remaining-component audit and full
inventory audit preserve that identity; generic reduction measurement and
independent linear auditing remain reusable without modification. Legacy code
and accepted evidence are unchanged. Eight relevant tests passed, including
synthetic case generation, precision/provenance rejection and rejection of
legacy component labels before measurement. No actual recovered-runtime source
trace or operator qualification is claimed by this tool preparation.

The original source-corpus audit 008 is accepted on its sealed 92-episode
snapshot: 27,362 frames, 587 native model-call reconstructions and 460 selected
inputs. All 28,996 audited retained hashes were rechecked; the prior 64-episode
prefix and producer source pins remain intact. This advances accepted source
reconstruction to 92 of 200 episodes. It does not establish freshness for the
original preliminary held-out rows or renew numerical/model stability evidence.

A separate guarded historical-reconstruction run has started on the observed
idle GPU 4 while primary corrected TF32-off collection continues on GPU 3. The
auxiliary run follows the old TF32-on constructor path solely to recover old
request containers. Before every neural forward, it requires exact container
SHA membership in the retained original historical authorities and durably
records that authorization. Unmatched prepared input ends the recovery attempt
before inference, preserving its preparation and preceding partial replay.
Thus the permitted forward inputs are a subset of already archived historical
inputs, not a new numerical benchmark corpus. Guard tests, including a real
recovered container, passed; independent post-run verification is queued.
No additional original containers, complete history coverage, or historical
trajectory equivalence are claimed from launch. Legacy and primary evidence
remain separate; none of this recovery gates primary paired launch.

The first combined recovery snapshot now retains 191 distinct original
campaign-002 request containers, 89 beyond the earlier 102-container snapshot.
Each recovered file and contributing source path was independently rechecked
against the original historical audit's container SHA-256; duplicate source
paths are counted once. The combined collector requires that exact historical
authority file, preserves the earlier recovered set, and performs no inference.
This is partial request-byte recovery, not complete historical coverage or
historical trajectory equivalence. Guarded reconstruction continues separately.
Metadata reconciliation also confirms that all 82 independently audited
campaign-001 request containers overlap the later campaign-002 authority; this
does not prove the remaining earlier-bank request roles are recovered.


## November 27: full source collection finished; independent acceptance pending

All 200 prescribed source episodes across the 50 tasks are collected, yielding
1,000 selected inputs (200 diagnostic and 800 preliminary held-out inputs).
The final manifest SHA-256 is
`5185983398517ed0419640f8db0ff91f6d184cb3063502f11c60002ebe90ddba`.
The 192-episode segment terminated before the final eight-episode resume; its
sealed episode files, source pins, prior audited raw files and all 50 rigid
reset qualifications were checked before that resume. The collected manifest,
qualification snapshot and launch receipts are retained in
`results/four_model/qualification/recovery-20261127-full200-source-collected001/`.
These are source-input collection records, not primary paired stability results.

The complete source reconstruction audit (`--require-complete`) is running.
Acceptance still requires its actual completed report and retained-file checks.
The queued pipeline then derives the versioned held-out reselection, independently
reconstructs that full derived corpus, seals the numerical input manifest, and
runs corrected diagnostic-only B1/B8 operator traces and actual B16/B32 capacity
measurements. The diagnostic supervisor independently recounts capacity before
running all 600 diagnostic request/noise pairs and singleton fidelity, followed
by the independent diagnostic audit. Unequal native/invariant feasible batch
sets stop that automatic handoff for an explicit mode-specific replay plan;
no feasible arrangements are silently dropped. These queued stages are not
completed measurements, a numerical freeze, or a held-out freshness seal.

A pre-execution review found that the legacy capacity probe selected companions
with the older unrelated-episode schedule. The new version
`scripts/probe_model_large_batches_v2.py` follows the frozen split-local schedule;
six regression checks passed, including held-out exclusion and rejection of a
changed frozen companion order. The old queued capacity launcher was stopped
before any child/model execution and retained with its replacement receipt.
Operational source and launch records are retained under
`results/four_model/qualification/recovery-20261127-full200-input-pipeline001/`.

The latest combined historical recovery snapshot retains 673 distinct original
campaign-002 request containers, including 75 beyond the preceding 598-container
snapshot. Every retained container and contributing source path was independently
rechecked against the fixed original 1,077-container authority. All previous
recovered files are preserved; this snapshot itself executes no inference.
Complete historical exposure coverage and historical trajectory equivalence
remain unproven. Primary paired collection has not started; history recovery and
ancillary timings do not gate it once its numerical, simulator and retention
requirements pass.

## November 27: complete source reconstruction accepted

The complete source audit finished and independently rebuilt all 200 episodes,
48,034 raw frames, 1,048 policy calls and 1,000 selected inputs using the official
CPU transforms without neural inference. All 51,130 retained-file SHA-256 records
were rechecked afterward; the previous accepted 92-episode raw prefix is preserved.
The audit SHA-256 is
`2aeec6145ea187ec761cfcfc38a0177904ea51e707b2b16e0b85bcd40d2f27ce`.
Compressed exact audit/manifest bytes, auditor source and acceptance scope are in
`results/four_model/qualification/recovery-20261127-full200-source-audit009/`.

The full200 held-out reselection completed in a separate derived directory,
changing ten selection rows while preserving all 200 episode records and all
200 diagnostic rows. Its independent full-corpus reconstruction audit is now
running. Numerical qualification and the primary paired study remain pending.
Source reconstruction does not establish singleton/batched model stability,
paired physical trajectories, or final held-out freshness.

A separate model-free preliminary exposure screen rebuilt the six-key prepared
input identities from the actual bytes of the 673 recovered historical native
request containers and all 800 prospective held-out inputs. It found zero
intersections, excluding noise and request IDs. Report/source/launch evidence is
retained in `results/four_model/qualification/recovery-20261127-preliminary-heldout-history001/`.
This covers only the recovered historical subset: the complete historical and
paired-study exposure checks remain required, and no final freshness seal or
numerical freeze is claimed.

### Pending corrected operator sweep dispatch fix (2026-11-27)

Preflight review found both versioned linear/remaining sweep runners pinned and archived the v2 qualifier but invoked the unversioned module. Neither corrected sweep has run. Each runner now derives its invoked module from the pinned qualifier filename. A mocked subprocess check exercised all 17 batch/position arrangements per one synthetic case in both runners and verified every dispatch selected its v2 qualifier; no neural inference, GPU arithmetic or operator acceptance is claimed by this check. Actual corrected operator measurements and independent coverage audit remain pending.

### Historical container recovery snapshot 008 (2026-11-27)

The retained combined recovery snapshot now contains 732 original request containers (59 additional to snapshot 007). The original-authority report binding and all 732 retained container SHA256 values were rechecked before copying the report and independent acceptance receipt to `results/four_model/qualification/recovery-20261127-historical-combined008/`. This is partial historical recovery, not complete exposure coverage, new numerical qualification or trajectory evidence. The preliminary held-out exclusion screen still covers snapshot 007 (673 containers), not the additional 59. No commit or push was made.

### Full200 corrected selection independently accepted and inputs sealed (2026-11-27)

The v3 independent audit accepted all 200 episodes and 1,000 selected inputs, verifying source episodes and diagnostics unchanged and held-out exclusion from source native calls and diagnostic inputs. Audit SHA256: `dac3e0b4a05f0965ad6799445fca55d601c0307d7755d13e1e6d07390cb2ae95`. The supervisor reverified all 51,130 retained-file hashes and sealed 200 diagnostic plus 800 held-out observations with three indexed noise samples each. Sealed manifest SHA256: `0ad9cd33cea66f70c54206998af47abf0005f9a13f97688d364b4b89d1d8c540`. Exact compressed audit/manifests and acceptance receipts are retained in `results/four_model/qualification/recovery-20261127-full200-reselection-audit001/`. Actual numerical/operator qualification, paired study and final comprehensive exposure audit remain pending.

### Recovered-runtime B1/B8 traces completed (2026-11-27)

Both actual corrected TF32-off diagnostic-only traces completed and generated the linear, reduction and remaining-operator case sets. Trace hashes and disabled TF32 fields were rechecked before archiving `results/four_model/qualification/recovery-20261127-full200-operator-traces001/`. These are observed operator inventories and generated cases, not completed arithmetic qualification. The B16/B32 capacity producer has started; its actual evidence and independent capacity audit remain pending, followed by the full diagnostic replay.

### Recovered-runtime large-batch capacity accepted; full diagnostic started (2026-11-27)

Actual capacity measurements completed all 24 prescribed arrangements: native and invariant B16/B32, six arrangements each. Independent capacity recount accepted every arrangement and frozen companion identity; both batch sizes are feasible in both modes. Raw records SHA256 `7016f11292e69d538f3a650e99ca1720f82b838ddd8cfbb697691b77c1ace495`; archived under `results/four_model/qualification/recovery-20261127-full200-capacity001/`. The full 200-observation × three-noise diagnostic has now started with batches 1,2,4,8,16,32 in both modes, including singleton fidelity. This launch is not completed numerical qualification or paired trajectory evidence.

### Complete corrected operator measurement queue prepared (2026-11-27)

A source-pinned supervisor now waits for independently accepted full600 numerical diagnostics before using the same GPU for all 33 trace-derived operator cases. It requests 100 seeds across all 17 batch/position arrangements per case (24 linear, six reductions, three remaining cases; 56,100 component records in total), independent complete component audits and final B1/B8 coverage reconciliation. Each failed process retains its logs and stops the supervisor. This is a queued measurement plan, not completed operator evidence. Ancillary timing remains unqualified and is not a primary campaign gate. No commit or push was made.

### First recovered-runtime numerical pair retained (2026-11-27; preliminary)

The first of 600 prescribed request/noise pairs wrote all 78 arrangements: 39 per mode across B1/2/4/8/16/32. A direct raw-prefix recount found native output nonexact in 37/39 arrangements and invariant output plus every recorded stage exact in 39/39. Exact raw prefix, singleton fidelity comparison and runtime provenance are retained in `results/four_model/qualification/recovery-20261127-numerical-first-pair001/`. This single-pair observation is not full diagnostic acceptance or simulator evidence; complete diagnostics and independent audit remain running/pending. Native versus invariant singleton fidelity is separately nonexact and must be quantified in the completed report.

### Historical container recovery snapshot 009 (2026-11-27)

The combined retained bank now contains 819 original SHA-matched request containers, 87 additional to snapshot 008. All recovered containers and contributing source bytes were independently rehashed against the fixed original authority, with all 732 prior containers preserved. Reports are retained under `results/four_model/qualification/recovery-20261127-historical-combined009/`. Complete historical coverage and the final exposure audit remain pending; the earlier preliminary held-out screen covers only 673 historical containers. No new neural inference was executed by combining these banks.

### Historical container recovery snapshot 010 (2026-11-27)

The combined retained bank now contains 868 original SHA-matched request containers, 49 additional to snapshot 009. All recovered and contributing source bytes were independently rehashed against the original authority and the prior 819-container set was preserved. Reports are retained under `results/four_model/qualification/recovery-20261127-historical-combined010/`. This remains partial history recovery; complete historical coverage and final prepared-input exposure acceptance remain pending. No new inference was executed by combining the banks.

### First20 recovered-runtime numerical pairs retained (2026-11-27; preliminary)

An immutable raw prefix now retains the first 20 complete request/noise pairs (1,560 arrangement records plus 20 singleton-fidelity comparisons) and runtime provenance under `results/four_model/qualification/recovery-20261127-numerical-first20-pairs001/`. Direct recount: native 740/780 output comparisons nonexact; invariant 780/780 output comparisons and recorded stages exact. This 20/600 prefix is preliminary and does not replace the required complete independent diagnostic audit or simulator evidence. Full numerical diagnostics remain running.

### Guarded historical producer terminal; combined snapshot 011 (2026-11-27)

The guarded historical producer finished with 188 complete episodes and retained partial/rejected attempts for the other 12; it stopped before forwarding unarchived candidate inputs. Its independent guard audit has started and is not yet accepted. Consolidation now retains 988/1,077 original full200 request containers (120 additional to snapshot 010); all recovered and contributing source hashes were independently rechecked against the original authority and all prior 868 containers preserved. Reports are retained under `results/four_model/qualification/recovery-20261127-historical-combined011/`. The remaining 89 full200 containers, earlier request-role gaps and other required historical categories remain unresolved. Complete historical exposure coverage and final held-out freshness acceptance are not claimed.

### Bounded model-free search for missing historical initial inputs launched (2026-11-27)

All 12 rejected guarded-recovery attempts stopped at call zero. A separate auxiliary scanner now searches up to 100 released expert seeds per affected task/split for first-call containers matching the 89 missing original-authority hashes. It uses the existing transform-only server whose inference method raises, retains all attempted initial candidates and worker logs, excludes the already recovered 988 containers, and stops each phase on its first new exact-authority match. It executes no policy and does not select or modify primary starts. Three focused authority-subtraction tests passed. The numerical diagnostic remains unchanged on GPU3; model-free simulation uses the released GPU4. Search launch is not recovered-byte acceptance, complete history coverage or simulator benchmark evidence.

### Historical forward-guard independent audit accepted (2026-11-27)

The independent guard auditor verified all 982 forward attempts and their 982 unique request containers against original byte authorities, with zero new prepared-input identities introduced by forwarding. Report, lock and complete pre-forward ledger are retained exactly compressed under `results/four_model/qualification/recovery-20261127-historical-guard-audit001/`; all retained request hashes and lock/ledger bindings were rechecked before archival. The combined bank has 988 original containers including six recovered from the corrected source. This establishes guarded input exposure only, not historical trajectory equivalence, complete history coverage or primary paired stability.

The model-free search positive control reproduced `handover_mic/200001/policy-call-0` as an exact original container (SHA256 `9f50bfbe3444559a482b9805974bc07a83d2dd9bf8b9ab65ec8e20b51335505d`), independently checked against the original authority and recovered bank. Launch, source, lock and positive-control receipts are retained under `results/four_model/qualification/recovery-20261127-model-free-history-search001/`. This verifies one reconstruction control; no additional missing container or complete search acceptance is claimed.

The first bounded search phase (`handover_mic`, held-out seeds 200000–200099) completed all 100 seed attempts. Independent recount and retained candidate hashing found 78 prepared candidates, 1 already recovered original match(es), and no match among the 89 missing originals. Exact phase evidence is indexed in `handover_mic_heldout_phase_audit001.json`. This is a bounded negative search result; the other task/split phases continue, and complete historical recovery is not established.

### 2026-11-27 — retained first 50 numerical pairs (preliminary)

The live full-600 diagnostic has progressed beyond 50 pairs. A fixed first-50
snapshot is retained in
`results/four_model/qualification/recovery-20261127-numerical-first50-pairs001/`,
including 3,900 arrangement records, 50 singleton fidelity records, runtime,
producer source, scope and metric-consistency receipt. The retained prefix has
exactly 39 arrangements per mode per request/noise pair. Invariant outputs and
all recorded stages are exact in all 1,950 comparisons; native outputs differ
in 1,850/1,950 comparisons. Native maximum output absolute deviation is
0.004018068313598633 and maximum output RMSE is 0.0001704137881450823.
The existing independent metric checker verified 89,750 metric objects for
finite errors, counts and original-dtype byte fingerprint consistency. This is
metadata consistency, not independent arithmetic reexecution, full diagnostic
acceptance or physical trajectory evidence. The prescribed 600-pair run and
subsequent operator sweeps remain pending. No simulator policy pairs have been
launched and no new commits or pushes were made for this snapshot.

### 2026-11-27 — guarded full paired-study handoff queued

A retained operational supervisor now waits for the actual complete full-600
independent numerical acceptance and complete corrected operator acceptance.
It does not accept partial prefixes or queued sweeps. Before launching the
unchanged full paired runner, it rehashes sources, manifest, numerical records,
component measurements and audits; checks all 50 reset proofs and raw replay
bindings; and requires the target GPU to have no compute owner. It reassesses
current scratch free space against twice the observed-size projection plus the
original 1.5 TB reserve. That projection remains conditional, not a hard bound.
During the study it monitors free space and source hashes, stopping its owned
process group while retaining evidence if the reserve is breached or sources
change. Interrupted study evidence requires review; there is no automatic
restart. A successful full run is followed by the independent complete episode
audit, without claiming that this satisfies later held-out, causal or timing
requirements. Historical recovery and ancillary timings are not launch gates.

Supervisor, source pins, launch receipt and explicit queued-only scope are in
`results/four_model/qualification/recovery-20261127-primary-handoff001/`.
The waiting process was verified live (PID 1673408, start ticks 54506418).
The primary study directory was verified absent: this handoff is not evidence
of any completed or started policy pairs. No commits or pushes were made.

### 2026-11-27 — second bounded historical seed phase independently checked

The model-free `hanging_mug` diagnostic search completed all 100 seeds
100000–100099. Independent recount verified all 100 result files and the bytes
of 79 prepared candidates against the original 1,077-container authority and
the separately recovered 988-container bank. Two candidates reproduce already
recovered original containers; none matches any of the remaining 89 missing
containers. The receipt is
`results/four_model/qualification/recovery-20261127-model-free-history-search001/hanging_mug_diagnostic_phase_audit001.json`.
This bounds a negative search result for this seed range only. No neural
inference was performed by the search, no missing historical exposure was
recovered, and the full multi-phase search remains incomplete. Primary paired
study starts are unaffected. The full numerical diagnostic remains active;
no commits or pushes were made for this phase.

### 2026-11-27 — first new missing container from model-free seed search

The `move_stapler_pad` held-out seed search found an original archived request
at seed 200002. Independent verification confirmed candidate
`bd6ee0172fc84cda703c19aa0d94ae0d60238f00f5fe0baa7fcb7b3585ede0b1.pt.gz`
has original container SHA256
`94572f8a5c809857e5e4ceb9e12e825509c1c71e5e9b12bee6039521bf25fbf2`
and was absent from the previously accepted 988-container bank. No neural
forward was executed by this search. The exact first prepared input is now
recovered; later policy calls or an entire historical trajectory are not proven.
The search moved on to its next task/split phase.

Combined snapshot `full200_combined_matches012` independently rehashes all
989 recovered containers and contributing source files against the original
1,077-container authority, preserving all prior 988. Its report hash is
`7354890305b97f3f58d56e083963ec79ec37c2dff1b6296f4007ee5375e8efb2`.
There are 88 remaining containers in that authority; earlier-source roles and
other historical categories remain separate outstanding requirements.
Receipts and report are retained under
`results/four_model/qualification/recovery-20261127-historical-combined012/`
and the model-free search archive. Historical exposure coverage is incomplete;
no paired simulator stability was measured. No commits or pushes were made.

### 2026-11-27 — guarded recovery from independently matched initial seed

The separately versioned `recover_lingbot_matched_initial_source_v2` preserves
the original guarded TF32-on historical inference path and strict 1,708-tensor
checkpoint check, while selecting only the independently recovered
`move_stapler_pad` held-out seed 200002. It verifies that first input against the
original authority before loading the model, requires exact reproduction of
that input before the first forward, and keeps the unchanged durable archive
byte guard before every forward. An unrecognized later input stops the attempt
before neural execution and retains the partial trajectory and candidate.
There is no seed substitution or policy-outcome filtering. This auxiliary
one-seed recovery does not establish historical trajectory equivalence or
corrected primary model evidence. Five existing guard/audit regression tests
passed; source review also confirmed the ledger call precedes the neural call.

A fresh availability check found GPU
`GPU-5fb9d7f1-65cd-ed25-9ba6-d086c3e5ca5b` idle with no compute owner. The
auxiliary attempt runs there; the full numerical study continues on its
original GPU. Producer PID 3486500/start ticks 54988657 and supervisor PID
3486449/start ticks 54988647 were verified live. Independent terminal byte-guard
audit is queued after this attempt. Source, preflight, launch receipts and
explicit unaccepted scope are retained under
`results/four_model/qualification/recovery-20261127-matched-initial-guard001/`.
No new recovery beyond the first verified container is claimed until actual
retained bytes are independently checked. No commits or pushes were made.

### 2026-11-27 — matched-seed recovery terminal audit accepted; 996 containers

The selected `move_stapler_pad` seed 200002 recovery completed one episode and
8 neural calls. Producer exit was zero. The independent byte-guard auditor
verified every one of the 8 retained forwarded inputs against the original
archive authority and recorded zero new prepared-input identities introduced
by forwarding. Its audit SHA256 is
`2006f737d214a79cd9032093f6df0536894d2b060393ec85bb27ee8a138b28b7`.
The initial-match bindings, ledger, candidate lock, all 8 request files and
source episode file were independently rehashed before archiving the terminal
receipt. This proves guarded input recovery, not historical trajectory
identity or primary corrected inference behavior.

Combined snapshot `full200_combined_matches013` contains 996/1,077 original
containers: seven additional containers beyond the separately recovered first
input and the previous 989-container snapshot. Every retained container and
contributing source file was independently rehashed against the original
historic authority, and all previous 989 containers are preserved. The report
SHA256 is `09f73d1693b52a7285e41c972d9a3bbb1ca5383caf5d635cb598d5bfd80f831d`.
81 containers from this authority remain missing; other historical roles and
categories also remain incomplete. Guard audit/ledger/lock and terminal receipts
are in the matched-initial archive, and the combined report and independent
hash acceptance are in
`results/four_model/qualification/recovery-20261127-historical-combined013/`.
The historical recovery is separate from the still-running full numerical QA
and has not started any primary paired benchmark episodes. No commits or pushes
were made.

### 2026-11-27 — retained first 100 numerical pairs (preliminary)

The active full-600 numerical diagnostic completed 100 pairs. A fixed first-100
snapshot in
`results/four_model/qualification/recovery-20261127-numerical-first100-pairs001/`
retains 7,800 arrangement records, 100 singleton fidelity records, runtime and
producer source. Independent recount confirms 100 distinct request/noise pairs
and 39 arrangements per mode per pair. Invariant outputs and every recorded
stage are exact in all 3,900 comparisons; native outputs and recorded stages
differ in 3,700/3,900 comparisons. Native maximum aggregate output absolute
error is 0.004018068313598633 and maximum output RMSE is
0.0001704137881450823. The existing independent metric consistency checker
verified 179,500 metric objects, including finite errors, mismatch counts and
original-dtype fingerprints. This is retained-prefix metadata consistency,
not arithmetic reexecution, complete diagnostic acceptance or physical
trajectory evidence. The prescribed remaining 500 pairs continue on the same
pinned path; the full independent audit, operator qualification and primary
paired benchmark remain pending. No commits or pushes were made.

### 2026-11-27 — place_a2b_left bounded historical phase independently checked

The model-free `place_a2b_left` held-out phase completed all 100 seeds
200000–200099. Independent recount verified all 100 result files and 90
prepared candidate files against the original 1,077-container authority and
the search's frozen 988-container exclusion bank. Two candidates reproduce
already recovered original containers; none recovers a missing container.
The phase receipt is retained in the model-free search archive as
`place_a2b_left_heldout_phase_audit001.json`. This is a bounded negative result,
not complete historical coverage. The scan has moved to `place_bread_skillet`
diagnostic seeds, with no neural inference in the search. The separate
accepted combined recovery bank remains 996 containers. The full numerical
QA has reached 101/600 pairs and is still active; no primary paired benchmark
has started. No commits or pushes were made for this phase.

### 2026-11-27 — expanded preliminary historical/held-out overlap screen

The model-free expanded screen compared all 996 recovered original containers
from combined snapshot 013 with all 800 distinct reserved held-out inputs from
the independently accepted full-200 reselection corpus. Prepared-neural-input
identities exclude noise and request IDs. There were zero intersections.
The report SHA256 is
`2b9de0db9d2f467bddfe2fd508a2d17835d4402cda8f7e68b0f6056d3ce219e3`.
Producer SHA256 is
`916f6a9577a7ac82f13f90b29d471ef6688fa509aac0feecf1f506d987ac1185`.
Before archiving, independent recount rechecked both manifest/report bindings,
996/800 distinct identity counts, empty intersection and all 1,796 retained
input-file hashes. Exact report, producer, prepared-identity helper and launch
receipt are retained under
`results/four_model/qualification/recovery-20261127-preliminary-heldout-history002/`.

This is preliminary screening of recovered history only. The remaining 81
containers, earlier source roles, other historical categories and future full
paired-study input bank are not covered. It cannot provide final exposure
acceptance or a freshness seal, and no held-out neural evaluation occurred.
The full numerical run and historical seed search remain active. No commits
or pushes were made for this screen.

### 2026-11-27 — place_bread_skillet bounded phase independently checked

The model-free `place_bread_skillet` diagnostic phase completed seeds
100000–100099. Independent recount checked all 100 result files and 36 prepared
candidate files against the original archive authority and frozen search
exclusion bank. There were no original-container matches in this phase and no
new missing-container recovery. Receipt:
`results/four_model/qualification/recovery-20261127-model-free-history-search001/place_bread_skillet_diagnostic_phase_audit001.json`.
This proves a bounded negative search result only; it does not explain why
other historical inputs remain missing or establish complete exposure coverage.
No policy inference was used in this search. The combined accepted bank stays
996/1,077, full numerical QA is active at 118/600 pairs, and primary paired
benchmark evidence remains absent. No commits or pushes were made.


### 2026-11-27 — historical recovery expanded to 1,016 original containers

Accepted combined snapshot 016 contains 1,016/1,077 original request
containers; 61 remain missing from this authority. Its independent hash
acceptance preserves all 1,010 containers in snapshot 015 and verifies six
additional containers against the original authority and retained source
files. Report SHA256:
`439d49f05f066e5443ce5ac6718f55a2a8f819f92e215e1c20d3292bce81db16`.
Evidence is retained in
`results/four_model/qualification/recovery-20261127-historical-combined016/`.

The guarded `put_bottles_dustbin` seed 100004 recovery completed 13 forwards;
`put_object_cabinet` seed 100030 completed six. Independent guard audits
verified every prepared request against previously archived bytes before
inference. Their audits, locks, ledgers and terminal receipts are retained in
`recovery-20261127-matched-bottles-guard001/` and
`recovery-20261127-matched-cabinet-guard001/` beneath the qualification folder.
These historical TF32-on runs establish recovered input bytes, not corrected
runtime stability or historical physical trajectory equivalence.

The matched `place_phone_stand` seed 200001 attempt failed repeated expert
eligibility and stopped before any neural forward. Its already verified
initial container is retained in the combined bank, but no episode is accepted
and no substitute seed was used. The rejected attempt and its eligibility
record are retained in `recovery-20261127-matched-phone-rejected001/`.

The preliminary historical/held-out screen still covers snapshot 013's 996
containers only; the additional 20 containers have not yet received that
screen. Historical categories and earlier source roles remain incomplete.
Full numerical qualification is still running (197/600 complete pairs at this
observation); the primary paired simulator study has not started. No commits
or pushes were made for this update.


### 2026-11-27 — expanded historical/held-out screen through snapshot 016

The CPU-only screen of all 1,016 recovered historical inputs against 800
reserved held-out inputs completed with zero prepared-input identity
intersections, excluding noise and request IDs. Independent verification
rehashed all 1,816 input files, checked both manifest/report bindings, producer
hash, distinct identity counts and empty intersection. Report SHA256:
`db6b2647fdeb483f44037051557862130bae01c1e9f49ce01f7acbbfb0081db8`.
Exact compressed report, producer, launch, log, identity helper and independent
receipt are retained in
`results/four_model/qualification/recovery-20261127-preliminary-heldout-history003/`.
This supersedes the recovered-bank scope of screen 002, but does not provide
complete historical exposure coverage or the final freshness seal. No held-out
neural inference occurred. Primary paired starts remain zero; the full
numerical run is live at 199/600 pairs. No commits or pushes were made.


### 2026-11-27 — retained first 200 numerical pairs (preliminary)

The immutable first-200 prefix retains 15,600 arrangement records and 200
singleton fidelity records with runtime and producer source in
`results/four_model/qualification/recovery-20261127-numerical-first200-pairs001/`.
Independent metadata recount confirms 200 distinct request/noise pairs with
39 arrangements per mode per pair. All 7,800 invariant comparisons have exact
outputs and recorded stages. Native outputs and stages differ in 7,400/7,800
comparisons; maximum aggregate output absolute error is 0.004018068313598633,
and maximum output RMSE is 0.0001704137881450823. The metric consistency checker
verified 359,000 metric objects. These are retained-prefix metadata and
fingerprint checks, not arithmetic reexecution or full-600 acceptance.
The same pinned numerical producer continues. Physical paired stability and
comparative success-rate evidence remain pending. No commits or pushes were
made for this checkpoint.


### 2026-11-27 — bounded model-free historical search finished

The scanner terminated with its bounded-search completion report and four
new initial-container matches overall. The final `scan_object` held-out
phase independently verifies all 100 result files (seeds 200000–200099),
26 prepared candidates, two already recovered original matches and zero new
missing-container matches. Its receipt SHA256 is
`862d28eb80d1a433a37fea9b9d4998ffaa953eef781418a465cc93d3b2c13723`.
Receipt and terminal search report are retained in
`results/four_model/qualification/recovery-20261127-model-free-history-search001/`.
No neural inference was performed by the scanner. Bounded search completion
does not establish complete historical exposure coverage; the accepted bank
remains 1,016/1,077 original containers. Numerical qualification remains live
at 207/600 pairs, and primary paired simulator starts remain zero. No commits
or pushes were made.


### 2026-11-27 — retained first 300 numerical pairs (preliminary)

The immutable first-300 prefix retains 23,400 arrangement records and 300
singleton fidelity records with runtime and producer source in
`results/four_model/qualification/recovery-20261127-numerical-first300-pairs001/`.
The retained data contain 300 distinct request/noise pairs with 39 arrangements
per mode per pair. All 11,700 invariant comparisons have exact outputs and
recorded stages. Native outputs and stages differ in 11,100/11,700 comparisons;
maximum aggregate output absolute error is 0.0040853023529052734, and maximum
output RMSE is 0.0002993607652503266. The metric consistency checker verified
538,500 metric objects. A separate check rehashed the raw/fidelity snapshots,
producer and scope bindings and recounted both compressed record streams.
These are retained-prefix metadata and fingerprint checks, not arithmetic
reexecution or full-600 acceptance. The pinned numerical producer continues.
Physical paired stability and comparative success-rate evidence remain pending.
No commits or pushes were made for this checkpoint.


### 2026-11-28 — recovered supervision without restarting numerical inference

The numerical producer remained live at 415/600 pairs, but the original
diagnostic supervisor was absent. The operator and primary handoffs had exited
while reading the missing diagnostic acceptance file. Their failure logs are
retained with replacement supervisor sources and launch identities in
`results/four_model/qualification/recovery-20261128-supervision001/`.
All 681 original primary source pins were rehashed unchanged. A replacement
audit supervisor waits on the existing producer identity, then runs the original
full diagnostic audit and acceptance checks. Replacement operator and primary
handoffs wait on the recovered supervisor identities with their original
measurement, audit and resource checks. No numerical inference was restarted,
no acceptance gate was bypassed, and paired simulator starts remain zero.
The reason the original diagnostic supervisor disappeared is not established.
No commits or pushes were made.


### 2026-11-28 — retained first 450 numerical pairs (preliminary)

Retained 35,100 arrangement records and 450 singleton fidelity records in
`results/four_model/qualification/recovery-20261128-numerical-first450-pairs001/`.
All 17,550 invariant comparisons have exact outputs and recorded stages.
Native outputs and stages differ in 16,650/17,550 comparisons; maximum output
absolute error is 0.006842300295829773 and maximum output RMSE is
0.0003483536899540821. The consistency checker verified 807,750 metric objects;
a separate check rehashed raw/fidelity/producer/scope bindings and recounted
both compressed streams. This is partial numerical metadata and fingerprint
evidence, not arithmetic reexecution, full-600 acceptance or physical paired
evidence. The existing numerical producer and recovered handoffs remain live.
No commits or pushes were made.

### 2026-11-28: retained 500-pair numerical checkpoint

Retained the first 500 of 600 diagnostic request/noise pairs in `results/four_model/qualification/recovery-20261128-numerical-first500-pairs001/`, including raw comparisons, singleton fidelity, runtime, producer, scope and metric check. Independently rehashed the retained raw/fidelity files and producer/scope bindings and recounted 39,000 comparison rows and 500 fidelity rows. All 19,500 invariant arrangements were bitwise exact at every recorded stage and output; 18,500 of 19,500 native outputs differed. Maximum native output absolute error was 0.006842300295829773 and maximum RMS error was 0.0003483536899540821. The consistency check covered 897,500 metric objects; it does not reexecute arithmetic. This is preliminary numerical evidence, not full diagnostic acceptance or physical simulator evidence. The existing numerical producer continues; no paired simulator episodes have started.

### 2026-11-28: retained 550-pair numerical checkpoint

Retained the first 550 of 600 diagnostic request/noise pairs in `results/four_model/qualification/recovery-20261128-numerical-first550-pairs001/`, with raw comparisons, singleton fidelity, runtime, producer, scope and metric check. Independently rehashed raw/fidelity files and producer/scope bindings and recounted 42,900 comparison rows and 550 fidelity rows. All 21,450 invariant arrangements were bitwise exact at every recorded stage and output; 20,350 of 21,450 native outputs differed. Maximum native output absolute error remained 0.006842300295829773 and maximum RMS error 0.0003483536899540821. The consistency check covered 987,250 metric objects and did not reexecute arithmetic. This remains preliminary numerical evidence, not full diagnostic acceptance or physical simulator evidence. The existing numerical producer continues; no paired simulator episodes have started.


### 2026-11-28: full 600-pair numerical diagnostic accepted

The recovered producer completed all 600 request/noise pairs across 200 diagnostic observations. The independent full diagnostic auditor accepted 46,800 arrangement records and 600 singleton fidelity records; its audit SHA is `ee688dc5f5ae0aca65865c9afd3d8f199f2525463fc2c992fe6baf2082119601`. All 23,400 invariant arrangements have bitwise exact outputs and all recorded stages. Native outputs differ in 22,200 of 23,400 arrangements. Native versus invariant singleton fidelity differs on all 600 records; this is a separate comparison from singleton versus batch stability.

Retained all diagnostic raw data, fidelity, runtime, logs, launch scopes, acceptance and audit in `results/four_model/qualification/recovery-20261128-full600-numerical001/`. A separate retention check rehashed every copied file and recounted both compressed streams; it does not reexecute arithmetic. The operator arithmetic sweep has now started. The full 2,500-start paired simulator study remains pending operator acceptance; no physical trajectory or paired success findings are claimed. No commits or pushes were made.


### 2026-11-28: linear qualification accepted; reduction qualifier corrected

All 408 linear arrangements (40,800 measurements) passed independent audit. The first reduction arrangement failed before measurement because the v2 qualifier unconditionally applied matrix-only singleton stride reconstruction to mean operands. New v3 qualifier and sweep files restrict that reconstruction to `source_strided_matmul`; CPU checks verified mean/softmax preserve operands and a null right operand, and matrix stride reconstruction remains exact. Existing neural inference sources and the original qualifier are unchanged.

Recovery002 reused linear records but failed its re-audit because their source archive was not linked. Recovery003 retains that archive link and resumes the reduction/remaining sweeps with full audits and the original primary checks. All failed attempts and control sources are retained in `results/four_model/qualification/recovery-20261128-reduction-layout-fix001/`. No simulator evidence is accepted and no paired episodes have started. No commits or pushes were made.


### 2026-11-28: reduction measurements resumed with v4 qualifier

Recovery003 passed the reused linear re-audit but exposed a second matrix-only assumption: serializing singleton right strides for mean/softmax, which have no right operand. The retained v4 qualifier serializes this as null; v3 remains unchanged as failed-attempt provenance. Recovery004 passed linear re-audit and has produced 900 complete reduction measurement rows, all with exact invariant comparisons so far. This partial recount is not full operator acceptance. Operator supervisor PID 730235/start 65839863 and primary handoff PID 730236/start 65839863 were independently observed live. Failed logs, replacement control sources and re-audit are retained in `results/four_model/qualification/recovery-20261128-reduction-layout-fix002/`. Simulator episodes remain pending full qualification. No commits or pushes were made.


### 2026-11-28: full corrected operator qualification accepted

All 33 trace-derived operator cases completed 17 arrangements over 100 seeds: 40,800 linear, 10,200 reduction and 5,100 remaining measurements (56,100 total). All component audits and the independent coverage audit passed. Coverage SHA is `4a82de482db88d4ba0a7668c6476405060f1c3b579c1ce212fd45a409c9e35c7`. Raw records, audits, scopes and logs are retained in `results/four_model/qualification/recovery-20261128-full-operator-qualification001/`; a separate retention check rehashed source and retained files, verified decompressed raw bytes and recounted each stream. Detailed per-arrangement logs and qualifier archives remain retained in scratch. Performance remains unqualified. Primary recovery004 is now performing its prelaunch checks; no completed simulator evidence is claimed. No commits or pushes were made.


### 2026-11-28: full paired study launched after accepted QA

Primary recovery004 passed full numerical/operator audit bindings, all 50 reset qualification proofs, frozen source checks, scratch projection/reserve and exclusive GPU checks. At 2026-11-28T16:19:30Z it launched the unchanged full paired runner for 2,500 starts and 20,000 episodes, PID 945648/start 65899415. The live process is initializing the model; no completed physical episode results are yet verified. Prelaunch free storage was 11,883,830,976,512 bytes. Launch/control/pin/preflight records and initial logs are retained in `results/four_model/qualification/recovery-20261128-primary-launch001/`. This is launch provenance, not simulator evidence or campaign completion. No commits or pushes were made.


### 2026-11-28: first complete paired start independently verified

The first `lift_pot` start (seed 300002) completed all eight conditions/repeats. The unchanged independent bound episode auditor verified 868 observable-state frames, reconstructed 24 policy calls from raw inputs and official CPU transforms/postprocessing, checked indexed noise/companions, canonical resets, exact same-condition repeats and exact invariant singleton/batch actions and trajectories. Native first action divergence is index 50; all four base conditions succeeded (secondary outcome only). This is one start, not aggregate task or campaign evidence. The full study continues at start 1.

Evidence is retained in `results/four_model/qualification/recovery-20261128-first-paired-audit001/`; a separate check rehashed every raw/episode file bound by the audit. The initial audit with CUDA hidden failed during package device-capability import, with no results accepted; the successful audit exposed idle auxiliary GPU4 for that query and performed no neural inference. Both attempts are retained. Raw frame/request archives remain in scratch. Final exposure sealing and numerical acceptance remain separate. No commits or pushes were made.


### 2026-11-28: first ten paired starts independently verified

The unchanged bound episode auditor independently verified the first ten `lift_pot` starts: 80 episodes, 8,340 full observable-state frames and 212 reconstructed policy calls. All completed starts passed canonical resets, indexed noise/companion/input/command checks, exact same-condition repeats and exact invariant singleton/batch actions and trajectories. Native first action divergence is index 50 at each of these ten starts. These are preliminary results from one task; no full-task or cross-task inference is claimed.

Audit, launch, logs and ten blocks of episode/selection/summary evidence are retained in `results/four_model/qualification/recovery-20261128-first10-paired-audit001/`; a separate check rehashed all raw and episode files bound by the audit. Raw frame/request archives remain in scratch. The study continues through the eleventh start. Full 2,500-start coverage, final exposure/numerical acceptance and remaining goal requirements are still outstanding. No commits or pushes were made.


### 2026-11-28: first thirty paired starts independently verified

The bound episode auditor verified the first thirty `lift_pot` starts: 240 episodes, 25,052 full observable-state frames and 644 reconstructed policy calls. All passed reset, indexed input/noise/companion/command checks, exact same-condition repeats and exact invariant singleton/batch actions and trajectories. These preliminary observations cover one task only. Audit, launch, logs and block evidence are retained in `results/four_model/qualification/recovery-20261128-first30-paired-audit001/`; a separate check rehashed all bound raw and episode files. Raw frame/request archives remain in scratch. The live study has completed 32 starts; full cohort and remaining goal requirements are outstanding. No commits or pushes were made.

### First 50 paired starts independently audited (2026-11-28)

The first task, `lift_pot`, completed 50 starts / 400 episodes. The unchanged bound auditor independently verified 41,848 frames and reconstructed 1,084 policy calls, passing reset, same-condition repeat, and invariant action/trajectory checks for all 50 starts. Audit SHA256: `eb53f71b82a91d7275b7499de73296a3af45367a7082d0168fd886d847ec38ca`. A separate retention pass rehashed all 13753 unique audit-bound files and retained the report and episode files in `results/four_model/qualification/recovery-20261128-first50-paired-audit001/`. Raw banks remain retained on scratch. This is one task of the prescribed 50-task campaign; full-campaign completion and final QA remain pending. The main campaign continues on `hanging_mug`.


### First 70 paired starts independently audited (2026-11-29)

The unchanged bound auditor verified 70 starts / 560 episodes across `lift_pot` (50 starts) and `hanging_mug` (20 starts): 150,834 observable-state frames and 3,304 reconstructed policy calls. All audited starts pass canonical reset, same-condition repeat and invariant singleton/batch action and trajectory checks. Audit SHA256: `9a122c93f9a42e6d5280bcb849d1c55497f593939df27ce80e884446a075b575`. A separate retention pass rehashed all 54,819 unique audit-bound files and verified 773 retained report, launch, log and block files in `results/four_model/qualification/recovery-20261129-first70-paired-audit001/`. Raw banks remain retained on scratch. This is partial campaign evidence; full 2,500-start coverage and remaining final acceptance requirements are outstanding. The main campaign continues unchanged. No commits or pushes were made.


### First 79 paired starts independently audited (2026-11-29)

The unchanged bound auditor verified 79 starts / 632 episodes across `lift_pot` (50 starts) and `hanging_mug` (29 starts): 201,486 observable-state frames and 4,336 reconstructed policy calls. All audited starts pass canonical reset, same-condition repeat and invariant singleton/batch action and trajectory checks. Audit SHA256: `c747bdb98811e7edfe6e4773ca8e9dafc290397373c26b1faa1583ee309365b7`. A separate retention pass rehashed all 73,777 unique audit-bound files and verified 872 retained report, launch, log and block files in `results/four_model/qualification/recovery-20261129-first79-paired-audit001/`. The initial archive copy stopped on an unpadded directory name; the corrected pass resolves starts from their block summaries and verifies all copies. Raw banks remain retained on scratch. This is partial campaign evidence; full 2,500-start coverage and remaining final acceptance requirements are outstanding. The main campaign continues unchanged. No commits or pushes were made.


### First 100 paired starts independently audited (2026-11-29)

The unchanged bound auditor verified 100 starts / 800 episodes across `lift_pot` and `hanging_mug` (50 starts each): 317,748 observable-state frames and 6,700 reconstructed policy calls. All audited starts pass canonical reset, same-condition repeat and invariant singleton/batch action and trajectory checks. Audit SHA256: `6f35c8c5eb68fb8e3246ba641d45105bef715a928c86506239e033cbcb495a8b`. A separate retention pass rehashed all 117,568 unique audit-bound files and verified 1,103 retained report, launch, log and block files in `results/four_model/qualification/recovery-20261129-first100-paired-audit001/`. Raw banks remain retained on scratch. This covers two tasks of the prescribed 50-task campaign; full 2,500-start coverage and remaining final acceptance requirements are outstanding. The main campaign continues unchanged on `stack_bowls_three`. No commits or pushes were made.


### First 150 paired starts independently audited (2026-11-29)

The unchanged bound auditor verified 150 starts / 1,200 episodes across `lift_pot`, `hanging_mug` and `stack_bowls_three` (50 starts each): 554,470 observable-state frames and 11,606 reconstructed policy calls. All audited starts pass canonical reset, same-condition repeat and invariant singleton/batch action and trajectory checks. Audit SHA256: `14af5cd52f2e5088de41d1f7e15cda734c67cca7c78c9bfa67fc8eed7a275802`. A separate retention pass rehashed all 205,431 unique audit-bound files and verified 1,653 retained report, launch, log and block files in `results/four_model/qualification/recovery-20261129-first150-paired-audit001/`. Raw banks remain retained on scratch. This covers three tasks of the prescribed 50-task campaign; full 2,500-start coverage and remaining final acceptance requirements are outstanding. The main campaign has completed 182 starts and continues unchanged on `scan_object`. No commits or pushes were made.


### First 200 paired starts independently audited (2026-11-30)

The unchanged bound auditor verified 200 starts / 1,600 episodes across `lift_pot`, `hanging_mug`, `stack_bowls_three` and `scan_object` (50 starts each): 621,236 observable-state frames and 13,192 reconstructed policy calls. All audited starts pass canonical reset, same-condition repeat and invariant singleton/batch action and trajectory checks. Audit SHA256: `b3ec034238b2edbe82b7cf8823b9992eb09b8169b8234d52a5909291dcc66945`. A separate retention pass rehashed all 228,532 unique audit-bound files and verified 2,203 retained report, launch, log and block files in `results/four_model/qualification/recovery-20261130-first200-paired-audit001/`. Raw banks remain retained on scratch. This covers four tasks of the prescribed 50-task campaign; full 2,500-start coverage and remaining final acceptance requirements are outstanding. The main campaign has completed 230 starts and continues unchanged on `handover_block`. No commits or pushes were made.


### First 250 paired starts independently audited (2026-11-30)

The frozen `progress011` independent audit verified 250 paired starts / 2,000 episodes across the first five tasks, including 750,506 raw frames and 15,992 reconstructed policy calls. All audited blocks passed reset, same-condition repeat, and invariant action/observable physical trajectory checks. The audit uses official CPU transforms without neural inference. Report SHA-256: `00ae3ac23b93d0aed3b4b0b6eddb3c8e02b16b46493ab8d0aa20602ed7eacc48`.

A separate retention pass rehashed all 275,714 unique audit-bound raw and episode files against the report and verified all 2,753 copied report/launch/log/episode/block evidence files. Evidence and receipt: `results/four_model/qualification/recovery-20261130-first250-paired-audit001/`. Raw banks remain retained on scratch. This is prefix evidence only: the full 2,500-start campaign, final numerical QA acceptance, and remaining goal requirements are incomplete. The live primary run continued without configuration changes or restarts.


### First 304 paired starts independently audited (2026-11-30)

The unchanged `progress012` bound auditor independently verified 304 starts / 2,432 episodes across six complete tasks and four cabinet starts: 824,232 observable-state frames and 17,744 reconstructed policy calls. All audited blocks passed canonical reset, same-condition repeat, and invariant singleton/batch action and physical trajectory checks. Official CPU transforms and postprocessing were used without neural inference. Report SHA-256: `88c0d15c5f1472bb7bb02acaa51febe1a56743928ad5e02c86b82f7d2b5b3ba5`.

A separate retention pass rehashed all 301,504 unique audit-bound raw and episode files and verified 3,347 archived report/launch/log/block files. Evidence and receipt: `results/four_model/qualification/recovery-20261130-first304-paired-audit001/`. Raw banks remain retained on scratch. This is partial campaign evidence; full 2,500-start coverage, final numerical acceptance and remaining goal requirements are outstanding. The primary campaign continues unchanged. No commits or pushes were made.


### First 350 paired starts independently audited (2026-12-01)

The unchanged `progress013` bound auditor independently verified 350 starts / 2,800 episodes across seven complete tasks: 945,292 observable-state frames and 20,400 reconstructed policy calls. All audited blocks passed canonical reset, same-condition repeat, and invariant singleton/batch action and physical trajectory checks. Official CPU transforms and postprocessing were used without neural inference. Report SHA-256: `abb2de22964166dfca9f72db3f36db9157fac94c2abeb5429d650bf15dd11dc9`.

A separate retention pass rehashed all 345,509 unique audit-bound raw and episode files and verified 3,853 archived report/launch/log/block files. Evidence and receipt: `results/four_model/qualification/recovery-20261201-first350-paired-audit001/`. Raw banks remain retained on scratch. This is partial campaign evidence; full 2,500-start coverage, final numerical acceptance and remaining goal requirements are outstanding. The primary campaign continues unchanged. No commits or pushes were made.


### First 400 paired starts independently audited (2026-12-01)

The unchanged `progress014` bound auditor independently verified 400 starts / 3,200 episodes across eight complete tasks: 1,131,606 observable-state frames and 24,302 reconstructed policy calls. All audited blocks passed canonical reset, same-condition repeat, and invariant singleton/batch action and physical trajectory checks. Official CPU transforms and postprocessing were used without neural inference. Report SHA-256: `f98c3c17068d36d2f00982ebdba97facf3f09e4243f16766ace6af70f1532a2d`.

A separate retention pass rehashed all 414,484 unique audit-bound raw and episode files and verified 4,403 archived report/launch/log/block files. Evidence and receipt: `results/four_model/qualification/recovery-20261201-first400-paired-audit001/`. Raw banks remain retained on scratch. This is partial campaign evidence; full 2,500-start coverage, final numerical acceptance and remaining goal requirements are outstanding. The primary campaign continues unchanged. No commits or pushes were made.


### First 450 paired starts independently audited (2026-12-01)

The unchanged `progress015` bound auditor independently verified 450 starts / 3,600 episodes across nine complete tasks: 1,317,138 observable-state frames and 28,240 reconstructed policy calls. All audited blocks passed canonical reset, same-condition repeat, and invariant singleton/batch action and physical trajectory checks. Official CPU transforms and postprocessing were used without neural inference. Report SHA-256: `68097c2e459aecedeb37b999be6266c5277cdbe5247460ded0000dd6cf57f2ab`.

A separate retention pass rehashed all 483,199 unique audit-bound raw and episode files and verified 4,953 archived report/launch/log/block files. Evidence and receipt: `results/four_model/qualification/recovery-20261201-first450-paired-audit001/`. Raw banks remain retained on scratch. This is partial campaign evidence; full 2,500-start coverage, final numerical acceptance and remaining goal requirements are outstanding. The primary campaign continues unchanged. No commits or pushes were made.
