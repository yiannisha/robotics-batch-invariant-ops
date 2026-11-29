"""Launch full paired study only after renewed independently accepted QA.

Queued work is not evidence. Never restart an interrupted study automatically.
Ancillary timings and historical recovery do not gate primary paired evidence.
"""
from pathlib import Path
import datetime,hashlib,json,os,shutil,signal,subprocess,time
R=Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126')
REPO=Path('/home/hadjiyiannis_3_gmail_com/batch-invariance-research/robotics-batch-invariant-ops')
GPU='GPU-17594d78-b021-bba8-5fcd-7e09d2bdf8f9'
OUT=R/'paired/full2500_study001'
CONTROL=R/'logs/primary_after_full200_acceptance_recovery001'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
 with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
def live(pid,ticks):
 try:
  f=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()
  return f[19]==ticks and f[0]!='Z'
 except FileNotFoundError:return False
pins={str(p.resolve()):sha(p) for base in (REPO/'scripts',REPO/'batch_invariant_ops') for p in base.rglob('*.py')}
pins[str(Path(__file__).resolve())]=sha(Path(__file__))
manifest=R/'campaign/recovered_full200_inputs001/replay_manifest.json'
qualification=R/'qualification/rigid_qualified_union033.json'
projection=R/'logs/primary_retention_projection_full200_001.json'
for p in (manifest,qualification,projection):pins[str(p.resolve())]=sha(p)
write(CONTROL.with_suffix('.pins.json'),dict(source_sha256=pins,primary_started=False,full_campaign_complete=False))
while any(live(*handle) for handle in ((2435984,'61844165'),(2447149,'61847418'))):time.sleep(5)
assert all(sha(p)==h for p,h in pins.items()), 'Pinned sources changed; manual review required'
diag=R/'numerical/recovered_full200_diagnostic001'
operators=R/'numerical/recovered_full200_operator_measurements001'
dready=json.loads((diag/'accepted_diagnostic_ready001.json').read_text())
qa_path=diag/'independent_diagnostic_audit001.json'
assert sha(qa_path)==dready['audit_sha256']
qa=json.loads(qa_path.read_text())
assert qa['status']=='complete_four_model_diagnostic_independently_verified'
assert qa['invariant_output_and_all_recorded_stages_exact'] is True
assert qa['manifest_sha256']==sha(manifest)
assert qa['runtime_sha256']==sha(diag/'invariance.jsonl.gz.runtime.json')
assert qa['diagnostic_sha256']==sha(diag/'invariance.jsonl.gz')
oready=json.loads((operators/'accepted_operators_ready001.json').read_text())
coverage=operators/'independent_coverage_audit.json'
assert sha(coverage)==oready['coverage_audit_sha256']
c=json.loads(coverage.read_text())
assert c['full_traced_operator_qualification_complete'] is True
assert c['all_component_measurements_complete'] is True
for p,h in c['source_traces'].items():assert sha(p)==h
for component in c['components']:
 assert sha(component['configuration'])==component['configuration_sha256']
 assert sha(component['audit'])==component['audit_sha256']
 audit=json.loads(Path(component['audit']).read_text())
 assert sha(component['records'])==audit['raw_records_sha256']
q=json.loads(qualification.read_text());assert len(q['prescribed_tasks'])==50 and set(q['qualified_tasks'])==set(q['prescribed_tasks'])
for entry in q['qualified_tasks'].values():
 p=Path(entry['directory'])/'independent_audit.json'
 assert sha(p)==entry['independent_audit_sha256']
 proof=json.loads(p.read_text());assert proof['initial_state_and_full_trajectories_exact'] and proof['cpu_and_cuda_rng_verified']
 assert sha(p.parent/'replays.jsonl')==proof['raw_replays_sha256']
proj=json.loads(projection.read_text());reserve=proj['prelaunch_reserve_bytes']
assert reserve==1500000000000
free=shutil.disk_usage(R).free
assert free>=proj['two_times_observed_size_projection_bytes']+reserve, 'Insufficient observed-size projection plus reserve'
gpu_rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total','--format=csv,noheader'],text=True)
assert GPU in gpu_rows
compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert not any(line.split(',')[0].strip()==GPU for line in compute.splitlines()), 'Target GPU has a compute owner; do not share'
assert not OUT.exists(), 'Existing study must be reviewed; no automatic restart'
write(CONTROL.with_suffix('.prelaunch.json'),dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),diagnostic_audit_sha256=sha(qa_path),operator_coverage_sha256=sha(coverage),qualification_sha256=sha(qualification),scratch_free_bytes=free,observed_size_projection_sha256=sha(projection),prelaunch_reserve_bytes=reserve,projection_is_not_hard_upper_bound=True,gpu_inventory=gpu_rows,compute_inventory=compute,ancillary_timing_not_a_launch_gate=True,history_recovery_not_a_launch_gate=True,full_campaign_complete=False))
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPU,VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',OMP_NUM_THREADS='8',XDG_CACHE_HOME=str(R/'cache'),HF_HOME=str(R/'cache/huggingface'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',UV_CACHE_DIR=str(R/'cache/uv'),CUBLAS_WORKSPACE_CONFIG=':4096:8',QWEN3VL_PATH=str(R/'assets/lingbot_qwen_metadata'),LINGBOT_VLA2_SOURCE=str(R/'sources/lingbot-vla2'),LINGBOT_VLA2_CHECKPOINT=str(R/'assets/lingbot_vla2/checkpoints/global_step_50000/hf_ckpt'),LINGBOT_ROBOTWIN_EXACT_MANIFEST=str(manifest))
python=str(R/'envs/lingbot/bin/python')
common=['--source',R/'sources/lingbot-vla2','--checkpoint',R/'assets/lingbot_vla2/checkpoints/global_step_50000/hf_ckpt','--qwen-metadata',R/'assets/lingbot_qwen_metadata','--qualification-union',qualification]
cmd=list(map(str,[python,'-m','scripts.run_lingbot_robotwin_paired_study_v2',*common,'--robotwin-source',R/'sources/robotwin','--robotwin-python',R/'envs/robotwin/bin/python','--manifest',manifest,'--qa-runtime',diag/'invariance.jsonl.gz.runtime.json','--qa-records',diag/'invariance.jsonl.gz','--qa-audit',qa_path,'--output',OUT]))
with CONTROL.with_suffix('.study.log').open('xb') as log:
 child=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
f=Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ',1)[1].split()
write(CONTROL.with_suffix('.study.launch.json'),dict(pid=child.pid,start_ticks=f[19],command=cmd,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),prescribed_paired_starts=2500,prescribed_episodes=20000,full_campaign_complete=False))
stop_reason=None
while child.poll() is None:
 if shutil.disk_usage(R).free<reserve:stop_reason='scratch_free_space_below_retained_evidence_reserve'
 elif not all(sha(p)==h for p,h in pins.items()):stop_reason='pinned_source_changed'
 if stop_reason:
  os.killpg(child.pid,signal.SIGTERM);break
 time.sleep(30)
code=child.wait();write(CONTROL.with_suffix('.study.terminal.json'),dict(exit_code=code,stop_reason=stop_reason,evidence_deleted=False,full_campaign_complete=False))
assert code==0 and stop_reason is None, 'Study stopped; preserve and independently review partial evidence'
audit=OUT/'independent_episode_audit001.json'
cmd=list(map(str,[python,'-m','scripts.audit_lingbot_paired_study_bound_v2',*common,'--directory',OUT,'--output',audit,'--require-complete']))
with CONTROL.with_suffix('.audit.log').open('xb') as log:code=subprocess.call(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
assert code==0
proof=json.loads(audit.read_text());assert proof['cohort_rollouts_complete'] and proof['completed_paired_starts']==2500 and proof['episodes']==20000
write(CONTROL.with_suffix('.paired_audit_ready.json'),dict(status='full_paired_study_independently_audited_remaining_campaign_requirements_pending',audit_sha256=sha(audit),full_campaign_complete=False))
