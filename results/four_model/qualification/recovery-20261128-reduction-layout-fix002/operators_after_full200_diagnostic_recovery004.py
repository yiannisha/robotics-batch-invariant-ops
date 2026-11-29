"""Measure all corrected trace-derived operator cases after accepted diagnostic."""
from pathlib import Path
import os,json,hashlib,subprocess,time,datetime
r=Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126')
repo=Path('/home/hadjiyiannis_3_gmail_com/batch-invariance-research/robotics-batch-invariant-ops')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
 with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
def live(pid,ticks):
 try:
  s=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split();return s[0]!='Z' and s[19]==ticks
 except FileNotFoundError:return False
names=['run_lingbot_exact_linear_sweep_v2.py','run_lingbot_exact_remaining_sweep_v2.py','run_rdt_source_matrix_sweep_v4.py','qualify_lingbot_exact_linear_ops_v2.py','qualify_lingbot_exact_remaining_ops_v2.py','qualify_rdt_source_matrix_ops_v4.py','audit_lingbot_exact_linear_ops.py','audit_source_conv_mean_softmax.py','audit_lingbot_exact_remaining_ops_v2.py','audit_lingbot_exact_operator_coverage_v3.py','run_model_replay_invariance.py','qualify_real_shape_matrix_ops.py','audit_pi05_actual_operators.py']
pins={str(repo/'scripts'/n):sha(repo/'scripts'/n) for n in names}
pins.update({str(p):sha(p) for p in (repo/'batch_invariant_ops').rglob('*.py')})
while live(2435984,'61844165'):time.sleep(5)
diagnostic=r/'numerical/recovered_full200_diagnostic001';ready=json.loads((diagnostic/'accepted_diagnostic_ready001.json').read_text());assert sha(diagnostic/'independent_diagnostic_audit001.json')==ready['audit_sha256']
traces=r/'numerical/recovered_full200_operator_traces001';cases=traces/'cases';trace_ready=json.loads((traces/'trace_and_cases_complete.json').read_text())
for p,h in trace_ready['traces_sha256'].items():assert sha(p)==h
for p in cases.glob('*.json'):pins[str(p)]=sha(p)
out=r/'numerical/recovered_full200_operator_measurements004';out.mkdir(exist_ok=False)
write(out/'launch_scope.json',dict(source_sha256=pins,diagnostic_audit_sha256=ready['audit_sha256'],actual_measurements_complete=False,primary_paired_study_started=False,ancillary_timing_not_qualified=True))
archive=out/'pinned_sources';archive.mkdir()
for p,h in pins.items():
 dest=archive/h
 if not dest.exists():dest.write_bytes(Path(p).read_bytes())
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='GPU-17594d78-b021-bba8-5fcd-7e09d2bdf8f9',OMP_NUM_THREADS='8',CUBLAS_WORKSPACE_CONFIG=':4096:8',XDG_CACHE_HOME=str(r/'cache'),HF_HOME=str(r/'cache/huggingface'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
python=str(r/'envs/lingbot/bin/python')
def run(module,args,name):
 assert all(sha(p)==h for p,h in pins.items())
 cmd=[python,'-m',module,*map(str,args)]
 with (out/(name+'.log')).open('xb') as log:p=subprocess.Popen(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 s=Path(f'/proc/{p.pid}/stat').read_text().rsplit(') ',1)[1].split();write(out/(name+'.launch.json'),dict(pid=p.pid,start_ticks=s[19],command=cmd,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 code=p.wait();write(out/(name+'.terminal.json'),dict(exit_code=code));assert code==0,(name,code)
 assert all(sha(p)==h for p,h in pins.items())
components=[]
for kind,runner,auditor in [('linear','run_lingbot_exact_linear_sweep_v2','audit_lingbot_exact_linear_ops'),('reduction','run_rdt_source_matrix_sweep_v4','audit_source_conv_mean_softmax'),('remaining','run_lingbot_exact_remaining_sweep_v2','audit_lingbot_exact_remaining_ops_v2')]:
 config=cases/(kind+'_cases.json');records=out/(kind+'.jsonl');logs=out/(kind+'_logs');audit=out/(kind+'_independent_audit.json')
 args=['--config',config,'--output',records,'--logs',logs]
 if kind=='reduction':
  configs=json.loads(config.read_text())['configurations'];keys=[f'{c["id"]}|B{b}|{pos}' for c in configs for b in (1,2,4,8,16,31,32,33,64) for pos in (('first',) if b==1 else ('first','last'))];args+=['--arrangements',*keys]
 if kind=='linear':
  previous=r/'numerical/recovered_full200_operator_measurements001'
  accepted=json.loads((previous/'linear_independent_audit.json').read_text())
  assert sha(previous/'linear.jsonl')==accepted['raw_records_sha256'] and accepted['raw_records']==40800
  os.link(previous/'linear.jsonl',records)
  (out/'source_linear_qualifier_sources').symlink_to(previous/'source_linear_qualifier_sources',target_is_directory=True)
 else:run('scripts.'+runner,args,kind+'_sweep')
 args=['--config',config,'--records',records,'--output',audit,'--require-complete']
 if kind=='reduction':args+=['--qualifier-sources',logs]
 run('scripts.'+auditor,args,kind+'_audit');components+=['--component',config,records,audit]
coverage=out/'independent_coverage_audit.json'
run('scripts.audit_lingbot_exact_operator_coverage_v3',['--b1',traces/'b1.json','--b8',traces/'b8.json','--output',coverage,'--require-complete',*components],'coverage_audit')
a=json.loads(coverage.read_text());assert a['full_traced_operator_qualification_complete']
write(out/'accepted_operators_ready001.json',dict(status='all_corrected_trace_operator_measurements_independently_verified',coverage_audit_sha256=sha(coverage),primary_paired_study_started=False,ancillary_timing_not_qualified=True))
