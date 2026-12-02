"""Supervise a frozen50-task paired success cohort across reserved GPU shards.

No retries, outcome-based stopping or deletion of partial evidence.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
from scripts.collect_lingbot_robotwin_campaign_replay_v2 import require,sha,write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','robotwin-source','robotwin-python','qualification-union','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--inference-gpu',required=True);p.add_argument('--sim-gpu',required=True)
    p.add_argument('--worker-gpus',nargs='+',help='One complete model/simulator worker per reserved UUID')
    p.add_argument('--starts-per-task',type=int,default=10);a=p.parse_args()
    r=a.root;repo=Path(__file__).resolve().parents[1]
    numerical=r/'live_numerical001.json';pilot=r/'pilot002/independent_audit.json';replay=r/'eef_replay004/qualification.json'
    for path,status in [(numerical,'current_runtime_live_input_numerical_qualification_passed'),
                        (pilot,'raw_frames_requests_controls_and_paired_outcomes_verified'),
                        (replay,'complete_fixed_eef_action_replays_exact')]:
        require(json.loads(path.read_text())['status']==status,'Qualification missing: '+str(path))
    replay_raw=r/'eef_replay004/raw_verification.json'
    replay_proof=json.loads(replay.read_text());raw_proof=json.loads(replay_raw.read_text())
    require(raw_proof['status']=='three_full_EEF_replays_raw_frames_independently_verified' and
            raw_proof['raw_frame_references']==3*(replay_proof['controls_per_repeat']+1),'Full raw EEF audit missing')
    require(sha(r/'pilot002/frozen_workers/adjust_bottle/robotwin_exact_worker.py')==replay_proof['worker_sha256'],
            'Policy pilot used a different controller worker')
    require(not a.output.exists(),'Retain previous campaign');a.output.mkdir(parents=True)
    tasks=json.loads(a.qualification_union.read_text())['prescribed_tasks'];require(len(tasks)==len(set(tasks))==50,'Expected all50 distinct tasks')
    resources=[(gpu,gpu) for gpu in a.worker_gpus] if a.worker_gpus else [(a.inference_gpu,a.sim_gpu),(a.inference_gpu,a.inference_gpu)]
    count=len(resources);require(0<count<=len(tasks),'Invalid shard count')
    sources=[Path(__file__),repo/'scripts/run_openwam_paired_success.py',repo/'scripts/model_invariance/adapters/openwam_alpha_robotwin.py',
             repo/'scripts/audit_openwam_paired_success.py',repo/'scripts/summarize_openwam_success.py',
             repo/'scripts/collect_lingbot_robotwin_campaign_replay_v2.py',repo/'scripts/qualify_simpler_fixed_action_replay.py']
    for root in [repo/'batch_invariant_ops',r/'sources/OpenWAM/openwam',r/'sources/OpenWAM/benchmarks',
                 a.robotwin_source/'envs',a.robotwin_source/'envs/curobo/src/curobo']:
        sources+=list(root.rglob('*.py'))
    sources+=list((a.robotwin_source/'task_config').rglob('*.yml'))
    sources+=list((r/'sources/OpenWAM/configs').rglob('*.yaml'))
    sources+=list((a.robotwin_source/'assets/embodiments').rglob('*.yml'))
    pins={str(x.resolve()):sha(x) for x in sources};snapshots=a.output/'source_snapshots';snapshots.mkdir()
    for path,identity in pins.items():
        target=snapshots/(identity+Path(path).suffix)
        if not target.exists():target.write_bytes(Path(path).read_bytes())
    write_json(a.output/'cohort.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        tasks=tasks,starts_per_task=a.starts_per_task,total_paired_starts=50*a.starts_per_task,total_episodes=400*a.starts_per_task,
        seed_start=500000,batch_size=2,same_condition_full_episode_repeats=True,policy_outcome_filtering=False,
        source_sha256=pins,qualification_sha256={str(x):sha(x) for x in (numerical,pilot,replay,replay_raw)},
        gpus_by_shard=resources,minimum_free_bytes=1500000000000))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=a.inference_gpu,OMP_NUM_THREADS='8',
        XDG_CACHE_HOME=str(r/'cache'),HF_HOME=str(r/'cache/hf'),CUBLAS_WORKSPACE_CONFIG=':4096:8',
        VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    processes=[]
    for index,(inference_gpu,sim_gpu) in enumerate(resources):
        output=a.output/f'shard-{index}'
        command=[sys.executable,'-u','-m','scripts.run_openwam_paired_success','--source',str(r/'sources/OpenWAM'),
            '--checkpoint',str(r/'checkpoint'),'--robotwin-source',str(a.robotwin_source),'--robotwin-python',str(a.robotwin_python),
            '--qualification-union',str(a.qualification_union),'--output',str(output),'--sim-gpu',sim_gpu,
            '--starts',str(a.starts_per_task),'--seed-start','500000','--tasks',*tasks[index::count]]
        with (a.output/f'shard-{index}.log').open('xb') as log:
            process=subprocess.Popen(command,cwd=repo,env=dict(env,CUDA_VISIBLE_DEVICES=inference_gpu),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        ticks=Path(f'/proc/{process.pid}/stat').read_text().rsplit(') ',1)[1].split()[19]
        write_json(a.output/f'shard-{index}.launch.json',dict(pid=process.pid,start_ticks=ticks,command=command));processes.append(process)
    stop_reason=None
    while any(x.poll() is None for x in processes):
        if shutil.disk_usage(r).free<1500000000000:stop_reason='evidence_space_reserve'
        elif any(x.poll() not in (None,0) for x in processes):stop_reason='paired_worker_failed'
        elif not all(Path(path).is_file() and sha(Path(path))==identity for path,identity in pins.items()):stop_reason='execution_source_changed'
        if stop_reason:
            for child in processes:
                if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
            break
        time.sleep(20)
    codes=[x.wait() for x in processes]
    write_json(a.output/'rollouts_terminal.json',dict(exit_codes=codes,stop_reason=stop_reason,evidence_deleted=False))
    require(codes==[0]*count and stop_reason is None,'Partial campaign retained; independent review required')
    for index in range(count):
        output=a.output/f'shard-{index}';audit=output/'independent_audit.json'
        command=[sys.executable,'-m','scripts.audit_openwam_paired_success','--directory',str(output),
            '--source',str(r/'sources/OpenWAM'),'--checkpoint',str(r/'checkpoint'),'--output',str(audit)]
        with (a.output/f'audit-{index}.log').open('xb') as log:subprocess.run(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        command=[sys.executable,'-m','scripts.summarize_openwam_success','--directory',str(output),'--audit',str(audit),'--output',str(output/'success_statistics.json')]
        with (a.output/f'statistics-{index}.log').open('xb') as log:subprocess.run(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    from scripts.summarize_openwam_success import contrast
    blocks=[json.loads(path.read_text()) for index in range(count) for path in (a.output/f'shard-{index}/blocks').glob('*/start-*/block_summary.json')]
    require(len(blocks)==50*a.starts_per_task,'Incomplete prescribed cohort')
    report=dict(status='all50_tasks_paired_success_cohort_independently_audited',completed_starts=len(blocks),
        cohort_sha256=sha(a.output/'cohort.json'),audit_sha256=[sha(a.output/f'shard-{i}/independent_audit.json') for i in range(count)],
        contrasts=[contrast(blocks,left,right) for left,right in [('native_singleton','native_batched'),
            ('invariant_singleton','invariant_batched'),('native_singleton','invariant_singleton'),('native_batched','invariant_batched')]])
    write_json(a.output/'success_statistics.json',report)

if __name__=='__main__':main()
