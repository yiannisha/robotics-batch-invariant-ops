"""Queue diagnostic-only actual B1/B8 traces after independently accepted full inputs."""
from pathlib import Path
import os,json,hashlib,subprocess,time,datetime
r=Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126')
repo=Path('/home/hadjiyiannis_3_gmail_com/batch-invariance-research/robotics-batch-invariant-ops')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def live(pid,ticks):
 try:
  fields=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split();return fields[0]!='Z' and fields[19]==ticks
 except FileNotFoundError:return False
def write(p,obj):
 with p.open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
while live(1214943,'52251726'):time.sleep(5)
ready=json.loads((r/'logs/full200_inputs_ready001.json').read_text())
assert ready['status']=='full200_audited_reselected_numerical_input_manifest_ready'
manifest=Path(ready['manifest']);assert sha(manifest)==ready['manifest_sha256']
m=json.loads(manifest.read_text());assert len(m['observations'])==1000
rows=[x for x in m['observations'] if x['split']=='diagnostic'];assert len(rows)==200
out=r/'numerical/recovered_full200_operator_traces001';out.mkdir(parents=True,exist_ok=False)
source_names=['scripts/trace_model_operator_shapes_with_masks_v2.py','scripts/trace_model_operator_shapes_v2.py','scripts/build_lingbot_corrected_operator_cases.py','scripts/model_invariance/adapters/lingbot_robotwin_exact_v2.py','scripts/model_invariance/adapters/lingbot_robotwin_exact.py','batch_invariant_ops/batch_invariant_ops.py']
pins={name:sha(repo/name) for name in source_names}
write(out/'launch_scope.json',dict(manifest=str(manifest),manifest_sha256=sha(manifest),source_sha256=pins,diagnostic_only=True,numerical_qualification_complete=False,primary_paired_study_started=False))
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='GPU-17594d78-b021-bba8-5fcd-7e09d2bdf8f9',OMP_NUM_THREADS='8',HF_HOME=str(r/'cache/huggingface'),XDG_CACHE_HOME=str(r/'cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',QWEN3VL_PATH=str(r/'assets/lingbot_qwen_metadata'),LINGBOT_ROBOTWIN_EXACT_MANIFEST=str(manifest),LINGBOT_VLA2_SOURCE=str(r/'sources/lingbot-vla2'),LINGBOT_VLA2_CHECKPOINT=str(r/'assets/lingbot_vla2/checkpoints/global_step_50000/hf_ckpt'))
python=str(r/'envs/lingbot/bin/python')
def run(cmd,name):
 assert all(sha(repo/p)==h for p,h in pins.items())
 with (out/(name+'.log')).open('xb') as log:p=subprocess.Popen(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 fields=Path(f'/proc/{p.pid}/stat').read_text().rsplit(') ',1)[1].split()
 write(out/(name+'.launch.json'),dict(pid=p.pid,start_ticks=fields[19],command=cmd,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed=False))
 assert p.wait()==0,name
 assert all(sha(repo/p)==h for p,h in pins.items())
for size in [1,8]:
 run([python,'-m','scripts.trace_model_operator_shapes_with_masks_v2','--adapter','scripts.model_invariance.adapters.lingbot_robotwin_exact_v2','--manifest',str(manifest),'--batch-size',str(size),'--replay-indices',','.join(str(x['replay_index']) for x in rows[:size]),'--implementation','native','--output',str(out/f'b{size}.json')],f'b{size}')
run([python,'-m','scripts.build_lingbot_corrected_operator_cases','--b1',str(out/'b1.json'),'--b8',str(out/'b8.json'),'--output',str(out/'cases')],'build_cases')
write(out/'trace_and_cases_complete.json',dict(status='actual_corrected_diagnostic_traces_and_cases_created',traces_sha256={str(out/f'b{s}.json'):sha(out/f'b{s}.json') for s in [1,8]},operator_measurements_complete=False,numerical_qualification_complete=False))
