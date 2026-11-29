"""Prepare numerical inputs only after complete source and reselection audits."""
import pathlib,json,hashlib,subprocess,time,os,datetime
r=pathlib.Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126');repo=pathlib.Path('/home/hadjiyiannis_3_gmail_com/batch-invariance-research/robotics-batch-invariant-ops');c=r/'replay/native_source_v3_001';d=r/'replay/native_source_reselected_full200_001';sealed=r/'campaign/recovered_full200_inputs001'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def live(pid,ticks):
 try:
  f=pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split();return f[19]==str(ticks) and f[0]!='Z'
 except FileNotFoundError:return False
def write(path,value):
 assert not path.exists();path.write_text(json.dumps(value,indent=2)+'\n')
def wait(pid,ticks):
 while live(pid,ticks):time.sleep(5)
def validate(a,directory,derived=False):
 assert a['status']=='native_corpus_completed_episode_inputs_and_actions_independently_rebuilt'
 assert a['completed_native_episodes']==200 and a['all_prescribed_native_episodes_rebuilt'] is True
 assert a['corrected_precision_records_verified'] is True and a['official_cpu_transforms_only_no_neural_inference'] is True
 snapshot=pathlib.Path(a['manifest_snapshot']);assert sha(snapshot)==a['manifest_snapshot_sha256'];m=json.loads(snapshot.read_text())
 assert len(m['episodes'])==200 and len(m['observations'])==a['selected_inputs_rebuilt']==1000
 assert sha(directory/'candidate_lock.json')==a['candidate_lock_sha256']
 lock=json.loads((directory/'candidate_lock.json').read_text());tasks=lock['prescribed_tasks'];assert len(tasks)==50 and len(set(tasks))==50
 assert {(e['task'],e['split'],e['ordinal']) for e in m['episodes']}=={(task,split,ordinal) for task in tasks for split in ['diagnostic','heldout'] for ordinal in [0,1]}
 for e in m['episodes']:assert sha(directory/e['source_episode_file'])==e['sha256']
 for path,h in a['raw_files_sha256'].items():assert pathlib.Path(path).resolve().is_relative_to(directory.resolve()) and sha(path)==h
 for _,h in lock['source_sha256'].items():assert sha(directory/'source_snapshots'/h)==h
 if derived:
  assert a['derived_heldout_native_and_diagnostic_exclusion_verified'] and a['source_episodes_and_diagnostic_inputs_preserved']
 return m
print('Waiting on final-source supervisor 3801122/51858347',flush=True);wait(3801122,'51858347')
launch=json.loads((r/'logs/native_corpus_full200_audit009.launch.json').read_text());wait(launch['pid'],launch['start_ticks'])
audit=c/'progress_audit009.json';a=json.loads(audit.read_text());assert a['auditor_sha256']==sha(repo/'scripts/audit_lingbot_campaign_corpus_v2.py');m=validate(a,c)
write(r/'logs/full200_source_acceptance001.json',dict(status='complete_source_audit_and_all_retained_hashes_reverified',episodes=200,inputs=1000,audit_sha256=sha(audit),manifest_snapshot_sha256=a['manifest_snapshot_sha256'],numerical_qualification_complete=False))
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='GPU-17594d78-b021-bba8-5fcd-7e09d2bdf8f9',OMP_NUM_THREADS='8',HF_HOME=str(r/'cache/huggingface'),XDG_CACHE_HOME=str(r/'cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
python=str(r/'envs/lingbot/bin/python');common=['--source',str(r/'sources/lingbot-vla2'),'--checkpoint',str(r/'assets/lingbot_vla2/checkpoints/global_step_50000/hf_ckpt'),'--qwen-metadata',str(r/'assets/lingbot_qwen_metadata')]
def run(cmd,name):
 with (r/'logs'/(name+'.log')).open('xb') as log:p=subprocess.Popen(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 f=pathlib.Path(f'/proc/{p.pid}/stat').read_text().rsplit(') ',1)[1].split()
 write(r/'logs'/(name+'.launch.json'),dict(pid=p.pid,start_ticks=f[19],command=cmd,observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),neural_inference_executed=False,stage_complete=False))
 print('START',name,p.pid,f[19],flush=True);code=p.wait();assert code==0,(name,code);print('FINISHED',name,flush=True)
assert not d.exists() and not sealed.exists()
run([python,'-m','scripts.reselect_lingbot_source_holdout','--directory',str(c),'--audit',str(audit),'--output',str(d),*common],'full200_reselection001')
new_audit=d/'independent_audit001.json'
run([python,'-m','scripts.audit_lingbot_campaign_corpus_v3','--directory',str(d),'--output',str(new_audit),'--require-complete',*common],'full200_reselection_audit001')
a=json.loads(new_audit.read_text());assert a['auditor_sha256']==sha(repo/'scripts/audit_lingbot_campaign_corpus_v3.py');derived=validate(a,d,derived=True)
assert m['episodes']==derived['episodes'] and [x for x in m['observations'] if x['split']=='diagnostic']==[x for x in derived['observations'] if x['split']=='diagnostic']
write(r/'logs/full200_reselection_acceptance001.json',dict(status='complete_derived_source_and_selection_audit_all_raw_hashes_reverified',episodes=200,inputs=1000,audit_sha256=sha(new_audit),source_episodes_and_diagnostics_preserved=True,final_historical_and_paired_freshness_pending=True,numerical_qualification_complete=False))
run([python,'-m','scripts.build_lingbot_campaign_replay_manifest','--directory',str(d),'--audit',str(new_audit),'--output',str(sealed)],'full200_input_seal001')
manifest=sealed/'replay_manifest.json';value=json.loads(manifest.read_text());assert value['model_id']=='lingbot_robotwin_exact' and len(value['observations'])==1000 and value['noise_shape']==[1000,3,50,55]
write(r/'logs/full200_inputs_ready001.json',dict(status='full200_audited_reselected_numerical_input_manifest_ready',manifest=str(manifest),manifest_sha256=sha(manifest),diagnostic_observations=200,heldout_observations=800,numerical_qualification_complete=False,final_historical_and_paired_freshness_pending=True,primary_paired_study_started=False))
print('Full200 numerical input manifest ready; actual numerical diagnostics and operator requalification remain required',flush=True)
