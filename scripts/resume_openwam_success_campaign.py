"""Continue disjoint OpenWAM shard prefixes and retain each run separately."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts.collect_lingbot_robotwin_campaign_replay_v2 import require, sha, write_json


def set_argument(command, name, value):
    command[command.index(name)+1] = str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker-gpus', nargs=3, required=True)
    parser.add_argument('--repair-proof', type=Path, required=True)
    parser.add_argument('--repair-log', type=Path, required=True)
    args = parser.parse_args()
    original, output = args.previous.resolve(), args.output.resolve()
    replay_proof = args.repair_proof.resolve()
    repo = Path(__file__).resolve().parents[1]
    root = original.parent
    minimum_bytes = 1_500_000_000_000
    require(not output.exists(), 'Use a fresh continuation directory')
    for index in range(3):
        launch = json.loads((original/f'shard-{index}.launch.json').read_text())
        old = Path(f'/proc/{launch["pid"]}/stat')
        if old.is_file():
            fields = old.read_text().rsplit(') ',1)[1].split()
            require(fields[19]!=launch['start_ticks'] or fields[0]=='Z', 'Original shard still active')
    output.mkdir(parents=True)
    snapshots = output/'source_snapshots'
    snapshots.mkdir()
    code = [Path(__file__).resolve(), repo/'scripts/run_openwam_paired_success.py',
            repo/'scripts/openwam_eef_plan_bank.py', repo/'scripts/audit_openwam_paired_success.py',
            repo/'scripts/qualify_openwam_eef_replay.py']
    pins = {str(path):sha(path) for path in code}
    for path, identity in pins.items():
        shutil.copy2(path, snapshots/(identity+'.py'))
    status = {'utc':datetime.now(timezone.utc).isoformat(), 'original_campaign':str(original),
              'cohort_sha256':sha(original/'cohort.json'), 'source_sha256':pins, 'shards':{}}
    active = {}

    def save():
        write_json(output/'progress.json', status)

    def launch_shard(index):
        gpu = args.worker_gpus[index]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='8',
                   XDG_CACHE_HOME=str(root/'cache'), HF_HOME=str(root/'cache/hf'),
                   CUBLAS_WORKSPACE_CONFIG=':4096:8', VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        prior = original/f'shard-{index}'
        destination = output/f'shard-{index}'
        command = json.loads((original/f'shard-{index}.launch.json').read_text())['command']
        set_argument(command, '--output', destination)
        set_argument(command, '--sim-gpu', gpu)
        command += ['--continue-from', str(prior)]
        if index == 0:
            command += ['--frozen-plan-bank-proof', str(replay_proof)]
        with (output/f'shard-{index}.log').open('x') as log:
            child = subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,
                                     start_new_session=True)
        active[index] = child
        fields = Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ',1)[1].split()
        status['shards'][str(index)] = {'status':'running','pid':child.pid,'start_ticks':fields[19],
                                      'command':command,'gpu_uuid':gpu,'prior':str(prior)}
        write_json(output/f'shard-{index}.launch.json',status['shards'][str(index)])
        save()

    def terminate(signum, _frame):
        raise SystemExit(128+signum)

    status['shards']['0'] = {'status':'waiting_for_failing_start_controller_qualification',
                             'proof':str(replay_proof)}
    signal.signal(signal.SIGTERM, terminate)
    save()
    repair_deadline = time.monotonic()+7200
    try:
        launch_shard(1)
        launch_shard(2)
        while active or status['shards']['0']['status'].startswith('waiting'):
            require(shutil.disk_usage(root).free >= minimum_bytes,'Evidence reserve reached')
            require(all(Path(path).is_file() and sha(Path(path))==digest for path,digest in pins.items()),
                    'Pinned continuation source changed')
            if status['shards']['0']['status'].startswith('waiting'):
                if replay_proof.exists():
                    proof = json.loads(replay_proof.read_text())
                    require(proof['task']=='put_object_cabinet' and proof['start']==6
                            and proof['status']=='complete_fixed_eef_action_replays_exact'
                            and proof['controls_per_repeat']==700 and proof['frozen_plan_bank'],
                            'Incorrect failing-start qualification')
                    launch_shard(0)
                elif (time.monotonic()>repair_deadline
                      or (args.repair_log.exists() and 'Traceback (most recent call last)' in args.repair_log.read_text())):
                    status['shards']['0']['status'] = 'controller_qualification_failed_or_timed_out'
                    save()
            for index, process in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                entry = status['shards'][str(index)]
                entry.update(status='rollouts_complete' if code==0 else 'stopped_on_failed_check',exit_code=code)
                active.pop(index)
                save()
            if active or status['shards']['0']['status'].startswith('waiting'):
                time.sleep(15)
    finally:
        for process in active.values():
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
        for process in active.values():
            process.wait()
        save()


if __name__=='__main__':
    main()
