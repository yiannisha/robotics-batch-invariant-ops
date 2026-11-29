"""Run full diagnostic inputs after independently checked actual capacity evidence."""
from pathlib import Path
import os,json,hashlib,subprocess,time,sys,datetime
r=Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126')
repo=Path('/home/hadjiyiannis_3_gmail_com/batch-invariance-research/robotics-batch-invariant-ops')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
 with p.open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
def live(pid,ticks):
 try:
  f=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split();return f[0]!='Z' and f[19]==ticks
 except FileNotFoundError:return False
while live(3429981,'52799424'):time.sleep(5)
capacity_root=r/'numerical/recovered_full200_capacity001';assert json.loads((capacity_root/'producer_terminal.json').read_text())['exit_code']==0
ready=json.loads((r/'logs/full200_inputs_ready001.json').read_text());manifest=Path(ready['manifest']);assert sha(manifest)==ready['manifest_sha256']
m=json.loads(manifest.read_text());assert len(m['observations'])==1000 and sum(x['split']=='diagnostic' for x in m['observations'])==200
trace_root=r/'numerical/recovered_full200_operator_traces001';trace=json.loads((trace_root/'b1.json').read_text());configuration=trace['adapter_execution_configuration'];adapter='scripts.model_invariance.adapters.lingbot_robotwin_exact_v2'
capacity=capacity_root/'capacity.jsonl';rows=[json.loads(x) for x in capacity.read_text().splitlines()];assert rows
for row in rows:assert row['adapter']==adapter and row['adapter_execution_configuration']==configuration and row['replay_manifest_sha256']==sha(manifest)
sys.path.insert(0,str(repo/'scripts'));sys.path.insert(0,str(repo))
from scripts.audit_full_cross_model_campaign import capacity_audit
issues=[];result=capacity_audit(capacity,manifest.parent,issues);assert result['complete'] and not issues,issues
write(capacity_root/'independent_capacity_audit001.json',dict(status='actual_capacity_arrangements_and_frozen_companions_independently_recounted',capacity_sha256=sha(capacity),manifest_sha256=sha(manifest),adapter_execution_configuration=configuration,**result,numerical_qualification_complete=False))
mode_sizes={mode:[1,2,4,8,*[s for s in [16,32] if result['feasible'][f'{mode}|B{s}']]] for mode in ['native','batch_invariant']}
if mode_sizes['native']!=mode_sizes['batch_invariant']:
 write(capacity_root/'different_mode_capacities_require_explicit_replay_plan.json',dict(mode_batch_sizes=mode_sizes,reason='Preserve every feasible mode-specific arrangement without changing provenance on resume',diagnostic_started=False));sys.exit(0)
out=r/'numerical/recovered_full200_diagnostic001';out.mkdir(parents=True,exist_ok=False)
pins={str(repo/p):sha(repo/p) for p in ['scripts/run_model_replay_invariance.py','scripts/audit_four_model_diagnostic_v2.py','scripts/model_invariance/adapters/lingbot_robotwin_exact_v2.py','scripts/model_invariance/adapters/lingbot_robotwin_exact.py','batch_invariant_ops/batch_invariant_ops.py']}
write(out/'launch_scope.json',dict(manifest=str(manifest),manifest_sha256=sha(manifest),source_sha256=pins,mode_batch_sizes=mode_sizes,diagnostic_only=True,expected_request_noise_pairs=600,numerical_qualification_complete=False,primary_paired_study_started=False))
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='GPU-17594d78-b021-bba8-5fcd-7e09d2bdf8f9',OMP_NUM_THREADS='8',HF_HOME=str(r/'cache/huggingface'),XDG_CACHE_HOME=str(r/'cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',QWEN3VL_PATH=str(r/'assets/lingbot_qwen_metadata'),LINGBOT_ROBOTWIN_EXACT_MANIFEST=str(manifest),LINGBOT_VLA2_SOURCE=str(r/'sources/lingbot-vla2'),LINGBOT_VLA2_CHECKPOINT=str(r/'assets/lingbot_vla2/checkpoints/global_step_50000/hf_ckpt'))
python=str(r/'envs/lingbot/bin/python')
def run(cmd,name):
 assert all(sha(p)==h for p,h in pins.items())
 with (out/(name+'.log')).open('xb') as log:p=subprocess.Popen(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 f=Path(f'/proc/{p.pid}/stat').read_text().rsplit(') ',1)[1].split();write(out/(name+'.launch.json'),dict(pid=p.pid,start_ticks=f[19],command=cmd,completed=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 assert p.wait()==0,(name,'failed; preserve partial raw evidence')
 assert all(sha(p)==h for p,h in pins.items())
records=out/'invariance.jsonl.gz';fidelity=out/'singleton_fidelity.jsonl.gz';runtime=Path(str(records)+'.runtime.json')
run([python,'-m','scripts.run_model_replay_invariance','--adapter',adapter,'--manifest',str(manifest),'--output',str(records),'--fidelity-output',str(fidelity),'--split','diagnostic','--batch-sizes',*map(str,mode_sizes['native']),'--fail-on-invariant-violation'],'diagnostic')
audit=out/'independent_diagnostic_audit001.json'
run([python,'-m','scripts.audit_four_model_diagnostic_v2','--model-id','lingbot_robotwin_exact','--manifest',str(manifest),'--diagnostic',str(records),'--fidelity',str(fidelity),'--runtime',str(runtime),'--capacity',str(capacity),'--output',str(audit)],'audit')
a=json.loads(audit.read_text());assert a['status']=='complete_four_model_diagnostic_independently_verified' and a['request_noise_pairs']==600 and a['diagnostic_observations']==200 and a['invariant_output_and_all_recorded_stages_exact'] is True
write(out/'accepted_diagnostic_ready001.json',dict(status='full600_diagnostic_and_singleton_fidelity_independently_verified',audit_sha256=sha(audit),records_sha256=sha(records),runtime_sha256=sha(runtime),manifest_sha256=sha(manifest),operator_qualification_pending=True,primary_paired_study_started=False,full_model_campaign_complete=False))
