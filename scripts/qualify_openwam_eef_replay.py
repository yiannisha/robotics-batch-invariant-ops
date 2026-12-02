"""Three complete fixed-EEF-action replays from a retained native episode."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import torch
from scripts.collect_lingbot_robotwin_campaign_replay_v2 import Worker,require,retain,sha,write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('study','robotwin-source','robotwin-python','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--task',default='adjust_bottle')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--condition', default='native_singleton')
    p.add_argument('--worker',type=Path)
    p.add_argument('--qualify-controller-change',action='store_true')
    p.add_argument('--max-controls',type=int)
    p.add_argument('--frozen-plan-bank', action='store_true')
    a=p.parse_args()
    require(not a.output.exists(),'Retain previous qualification');a.output.mkdir(parents=True)
    folder=a.study/'blocks'/a.task/f'start-{a.start:03d}'
    selection=json.loads((folder/'selection.json').read_text())
    episode_path=folder/(a.condition+'.json.gz');episode=json.loads(gzip.decompress(episode_path.read_bytes()))
    if a.max_controls:episode['steps']=episode['steps'][:a.max_controls]
    reset=dict(selection['request'],op='reset',episode_info=selection['selection']['episode_info'],instruction=selection['selection']['instruction'])
    worker=a.worker or a.study/'frozen_workers'/a.task/'robotwin_exact_worker.py'
    if a.frozen_plan_bank:
        from scripts.openwam_eef_plan_bank import instrument_worker
        require(a.qualify_controller_change, 'Plan-bank qualification must compare fresh repeats')
        frozen = a.output / 'source'
        frozen.mkdir()
        for source in worker.parent.glob('*.py'):
            shutil.copy2(source, frozen / source.name)
        worker = frozen / worker.name
        instrument_worker(worker)
    sim=Worker(a.robotwin_python,worker,a.robotwin_source,a.output/'worker')
    records=[]
    def capture(frame):
        path=Path(frame['path']);value=torch.load(path,map_location='cpu',weights_only=False)
        retained=retain(a.output,'frames',value);path.unlink()
        return {k:v for k,v in frame.items() if k!='path'}|{'raw_frame':retained}
    try:
        # Match the benchmark expert pass that initializes CUDA and planners.
        warm=sim.rpc(selection['request'])['result']
        require(warm['eligible'],'Retained expert eligibility differs')
        capture(warm['canonical'])
        for repeat in range(3):
            frames=[capture(sim.rpc(reset)['result'])]
            for step in episode['steps']:frames.append(capture(sim.rpc(dict(op='step',action=step['action']))['result']))
            strip=lambda xs:[{k:v for k,v in x.items() if k!='raw_frame'} for x in xs]
            write_json(a.output/f'repeat-{repeat}.json',dict(frames=frames,controls=episode['steps']))
            reference=records[0] if a.qualify_controller_change and records else frames if a.qualify_controller_change else episode['trajectory']
            mismatch=next((i for i,(x,y) in enumerate(zip(strip(frames),strip(reference))) if x!=y),None)
            require(strip(frames)==strip(reference),f'Fixed EEF replay differs at frame {mismatch}')
            final=frames[-1]['controller']
            if not a.max_controls:require(final['eval_success'] or final['take_action_count']==final['step_limit'],'Incomplete replay')
            records.append(frames)
            print(f'EXACT EEF {a.task}/{repeat}: {len(frames)-1} controls',flush=True)
            if repeat == 0 and a.frozen_plan_bank:
                bank_at_freeze = sim.rpc(dict(op='freeze_openwam_plans'))['result']
        if a.frozen_plan_bank:
            bank_after_repeat = sim.rpc(dict(op='openwam_plan_status'))['result']
            require(bank_after_repeat['misses'] == bank_at_freeze['misses']
                    and bank_after_repeat['hits']-bank_at_freeze['hits'] == 4*len(episode['steps']),
                    'Unexpected frozen-plan replay coverage')
    finally:sim.close()
    write_json(a.output/'qualification.json',dict(status='short_fixed_eef_probe_exact' if a.max_controls else 'complete_fixed_eef_action_replays_exact',repeats=3,
        controls_per_repeat=len(episode['steps']),task=a.task,start=a.start,condition=a.condition,source_episode_sha256=sha(episode_path),
        worker_sha256=sha(worker),controller_changed=a.qualify_controller_change,
        frozen_plan_bank=a.frozen_plan_bank,
        plan_bank_source_sha256=sha(worker.parent/'openwam_eef_plan_bank.py') if a.frozen_plan_bank else None,
        frozen_plan_manifest_sha256=sha(a.output/'worker/eef_plans/manifest.json') if a.frozen_plan_bank else None,
        frozen_plan_repeat_lookups=bank_after_repeat['hits']-bank_at_freeze['hits'] if a.frozen_plan_bank else None,
        canonical_physics_controller_task_cpu_cuda_rng_and_images_exact=True))

if __name__=='__main__':main()
