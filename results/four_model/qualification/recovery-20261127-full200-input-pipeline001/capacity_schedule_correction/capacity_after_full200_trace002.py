"""Actual diagnostic-only capacity measurements after full audited inputs and traces."""
from pathlib import Path
import json,os,subprocess,time
r=Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126')
repo=Path('/home/hadjiyiannis_3_gmail_com/batch-invariance-research/robotics-batch-invariant-ops')
def live():
 try:
  f=Path('/proc/1344832/stat').read_text().rsplit(') ',1)[1].split();return f[0]!='Z' and f[19]=='52285560'
 except FileNotFoundError:return False
while live():time.sleep(5)
trace=r/'numerical/recovered_full200_operator_traces001'
assert json.loads((trace/'trace_and_cases_complete.json').read_text())['status']=='actual_corrected_diagnostic_traces_and_cases_created'
ready=json.loads((r/'logs/full200_inputs_ready001.json').read_text());manifest=Path(ready['manifest'])
import hashlib
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==ready['manifest_sha256']
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='GPU-17594d78-b021-bba8-5fcd-7e09d2bdf8f9',OMP_NUM_THREADS='8',HF_HOME=str(r/'cache/huggingface'),XDG_CACHE_HOME=str(r/'cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',QWEN3VL_PATH=str(r/'assets/lingbot_qwen_metadata'),LINGBOT_ROBOTWIN_EXACT_MANIFEST=str(manifest),LINGBOT_VLA2_SOURCE=str(r/'sources/lingbot-vla2'),LINGBOT_VLA2_CHECKPOINT=str(r/'assets/lingbot_vla2/checkpoints/global_step_50000/hf_ckpt'))
out=r/'numerical/recovered_full200_capacity001';out.mkdir(parents=True,exist_ok=False)
cmd=[str(r/'envs/lingbot/bin/python'),'-m','scripts.probe_model_large_batches_v2','--adapter','scripts.model_invariance.adapters.lingbot_robotwin_exact_v2','--manifest',str(manifest),'--batch-sizes','16','32','--output',str(out/'capacity.jsonl')]
with (out/'producer.log').open('xb') as log:p=subprocess.Popen(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
f=Path(f'/proc/{p.pid}/stat').read_text().rsplit(') ',1)[1].split()
(out/'launch.json').write_text(json.dumps(dict(pid=p.pid,start_ticks=f[19],command=cmd,complete=False,independent_acceptance_pending=True),indent=2)+'\n')
assert p.wait()==0,'Capacity producer failed; preserve evidence'
(out/'producer_terminal.json').write_text(json.dumps(dict(exit_code=0,independent_acceptance_pending=True,numerical_qualification_complete=False),indent=2)+'\n')
