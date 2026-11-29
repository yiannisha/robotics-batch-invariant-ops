from pathlib import Path
import os,json,hashlib,subprocess,time,datetime
r=Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126')
repo=Path('/home/hadjiyiannis_3_gmail_com/batch-invariance-research/robotics-batch-invariant-ops')
out=r/'numerical/recovered_full200_diagnostic001'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
 with p.open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
scope=json.loads((out/'launch_scope.json').read_text());pins=scope['source_sha256'];manifest=Path(scope['manifest'])
assert sha(manifest)==scope['manifest_sha256']
while True:
 try:
  f=Path('/proc/1739615/stat').read_text().rsplit(') ',1)[1].split()
  if f[0]=='Z' or f[19]!='53434030':break
 except FileNotFoundError:break
 time.sleep(5)
assert all(sha(p)==h for p,h in pins.items())
capacity=r/'numerical/recovered_full200_capacity001/capacity.jsonl'
records=out/'invariance.jsonl.gz';fidelity=out/'singleton_fidelity.jsonl.gz';runtime=Path(str(records)+'.runtime.json')
python=str(r/'envs/lingbot/bin/python');env=os.environ.copy();env['OMP_NUM_THREADS']='8'
def run(cmd,name):
 assert all(sha(p)==h for p,h in pins.items())
 with (out/(name+'.log')).open('xb') as log:
  p=subprocess.Popen(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  write(out/(name+'.launch.json'),dict(pid=p.pid,command=cmd,recovered_supervision=True))
  assert p.wait()==0,'Independent audit failed; retain raw evidence'
 assert all(sha(p)==h for p,h in pins.items())
audit=out/'independent_diagnostic_audit001.json'
run([python,'-m','scripts.audit_four_model_diagnostic_v2','--model-id','lingbot_robotwin_exact','--manifest',str(manifest),'--diagnostic',str(records),'--fidelity',str(fidelity),'--runtime',str(runtime),'--capacity',str(capacity),'--output',str(audit)],'audit')
a=json.loads(audit.read_text());assert a['status']=='complete_four_model_diagnostic_independently_verified' and a['request_noise_pairs']==600 and a['diagnostic_observations']==200 and a['invariant_output_and_all_recorded_stages_exact'] is True
write(out/'accepted_diagnostic_ready001.json',dict(status='full600_diagnostic_and_singleton_fidelity_independently_verified',audit_sha256=sha(audit),records_sha256=sha(records),runtime_sha256=sha(runtime),manifest_sha256=sha(manifest),operator_qualification_pending=True,primary_paired_study_started=False,full_model_campaign_complete=False))
