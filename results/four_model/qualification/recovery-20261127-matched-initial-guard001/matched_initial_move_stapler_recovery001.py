from pathlib import Path
import datetime,hashlib,json,os,subprocess
R=Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126')
REPO=Path('/home/hadjiyiannis_3_gmail_com/batch-invariance-research/robotics-batch-invariant-ops')
GPU='GPU-5fb9d7f1-65cd-ed25-9ba6-d086c3e5ca5b'
OUT=R/'history_recovery/matched_initial_move_stapler001'
LOG=R/'logs/matched_initial_move_stapler_recovery001'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
 with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
result=R/'history_recovery/model_free_initial_seed_search001/attempts/move_stapler_pad/heldout/200002/result.json'
qualification=R/'history_recovery/native_guarded_tf32_on001/qualification_snapshots/646c7ab388a6aad37e14b02d78a783a71900c349da99a9221de250bc8bf7b3f0.json'
authorities=[REPO/'results/four_model/current_evidence'/n for n in ('lingbot_full200_native_corpus_independent_audit.json','lingbot_native_corpus_partial_audit.json')]
pins={str(p):sha(p) for p in [result,qualification,REPO/'scripts/recover_lingbot_matched_initial_source_v2.py',REPO/'scripts/audit_lingbot_guarded_recovery.py',*authorities]}
compute=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert not any(line.split(',')[0].strip()==GPU for line in compute.splitlines()),'Selected auxiliary GPU is occupied'
assert not OUT.exists()
write(LOG.with_suffix('.preflight.json'),dict(pins=pins,gpu_uuid=GPU,compute_inventory=compute,primary_inference_evidence=False,primary_paired_study_started=False,historical_trajectory_equivalence_claimed=False))
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPU,VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',OMP_NUM_THREADS='8',XDG_CACHE_HOME=str(R/'cache'),HF_HOME=str(R/'cache/huggingface'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',UV_CACHE_DIR=str(R/'cache/uv'),CUBLAS_WORKSPACE_CONFIG=':4096:8',QWEN3VL_PATH=str(R/'assets/lingbot_qwen_metadata'),LINGBOT_VLA2_CHECKPOINT=str(R/'assets/lingbot_vla2/checkpoints/global_step_50000/hf_ckpt'))
python=str(R/'envs/lingbot/bin/python')
cmd=[python,'-m','scripts.recover_lingbot_matched_initial_source_v2','--source',str(R/'sources/lingbot-vla2'),'--checkpoint',str(R/'assets/lingbot_vla2/checkpoints/global_step_50000/hf_ckpt'),'--qwen-metadata',str(R/'assets/lingbot_qwen_metadata'),'--robotwin-source',str(R/'sources/robotwin'),'--robotwin-python',str(R/'envs/robotwin/bin/python'),'--qualification-union',str(qualification),'--matched-initial-result',str(result),'--output',str(OUT)]
for a in authorities:cmd+=['--historical-authority',str(a)]
with LOG.with_suffix('.producer.log').open('xb') as log:child=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
f=Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ',1)[1].split();write(LOG.with_suffix('.producer.launch.json'),dict(pid=child.pid,start_ticks=f[19],command=cmd,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
code=child.wait();write(LOG.with_suffix('.producer.terminal.json'),dict(exit_code=code));assert code==0
assert all(sha(p)==h for p,h in pins.items())
audit=OUT/'independent_guard_audit001.json'
cmd=[python,'-m','scripts.audit_lingbot_guarded_recovery','--directory',str(OUT),'--output',str(audit)]
with LOG.with_suffix('.audit.log').open('xb') as log:code=subprocess.call(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
write(LOG.with_suffix('.audit.terminal.json'),dict(exit_code=code));assert code==0
proof=json.loads(audit.read_text());assert proof['all_forward_inputs_have_byte_exact_prior_authority'] and proof['new_prepared_input_identities_introduced_by_forwarding']==0
write(LOG.with_suffix('.guard_audit_ready.json'),dict(status='matched_seed_forward_ledger_independently_audited',audit_sha256=sha(audit),forward_attempts=proof['forward_attempt_records'],recovered_unique_containers=proof['recovered_unique_containers'],historical_trajectory_equivalence_claimed=False,full_campaign_complete=False))
