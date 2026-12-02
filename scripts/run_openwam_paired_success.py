"""Real-EEF OpenWAM paired success episodes with complete repeat controls.

Compile and DiT cache are disabled consistently with the numerical study.
Partial and failed attempts are retained; only checked blocks enter progress.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from PIL import Image
import torch
from batch_invariant_ops import set_batch_invariant_mode
from scripts.collect_lingbot_robotwin_campaign_replay_v2 import (
    Worker, atomic, qualified_worker, require, retain, sha, tensor_signature, write_json,
)
from scripts.model_invariance.adapters.openwam_alpha_robotwin import OpenWAMAlphaRobotwinAdapter
from scripts.qualify_simpler_fixed_action_replay import digest

CONDITIONS = ('native_singleton','native_batched','invariant_singleton','invariant_batched')

class LiveAdapter(OpenWAMAlphaRobotwinAdapter):
    def _validate_paths(self):
        for path in (self.source/'openwam/deploy/model_loader.py', self.checkpoint/'config.yaml',
                     self.checkpoint/'checkpoint_step_118655.safetensors', self.checkpoint/'normalization_stats.npy'):
            require(path.is_file(), f'Missing inference asset: {path}')

    def prepare(self, model, observation, instruction, seed):
        from benchmarks.utils.action_conversion import robotwin_endpose_to_eef20d
        from openwam.dataloader.transforms.multiview import format_prompt_for_inference
        poses = observation['endpose']
        state = robotwin_endpose_to_eef20d(poses['left_endpose'],poses['right_endpose'],poses['left_gripper'],poses['right_gripper'])
        cameras = observation['observation']
        images = {name:Image.fromarray(cameras[key]['rgb']) for name,key in
                  [('head_camera','head_camera'),('left_wrist_camera','left_camera'),('right_wrist_camera','right_camera')]}
        cfg = model._batch_invariance_cfg
        processed = model._batch_invariance_preprocessor.preprocess(dict(images=images,state=state,prompt=format_prompt_for_inference(instruction)))
        conditions = dict(prompt=processed['prompt'],first_frame_image=[processed['image']],
            num_frames=int(cfg.inference.num_frames),video_num_frames=int(cfg.inference.video_num_frames),
            height=int(cfg.inference.height),width=int(cfg.inference.width),seed=seed,tiled=False,denoise_steps=10,proprio=state)
        with torch.inference_mode():
            pipeline = model.video_backbone.preprocess_input_for_inference(
                prompt=conditions['prompt'],first_frame_image=conditions['first_frame_image'],
                num_frames=conditions['video_num_frames'],height=conditions['height'],width=conditions['width'],
                seed=seed,num_inference_steps=10,shift=model.action_backbone.shift_action,tiled=False)
            reference = pipeline.get('first_frame_latents')
            if reference is not None:
                latents=pipeline['latents'].clone();latents[:,:,:reference.shape[2]]=reference
                pipeline['latents']=latents;pipeline['noise']=latents
            noise=torch.randn(1,conditions['num_frames']-1,model.action_dim,device=self.device,dtype=model.dtype,
                              generator=torch.Generator(device=self.device).manual_seed(seed))
            proprio=model.normalize_deploy_proprio(state)
        return dict(pipeline={k:v.detach().cpu() if isinstance(v,torch.Tensor) else v for k,v in pipeline.items()},
                    action_noise=noise[0].cpu(),proprio=proprio.cpu(),seed=seed,official_conditions=conditions)

def sample_signature(sample):
    return dict(pipeline={k:tensor_signature(v) for k,v in sample['pipeline'].items() if isinstance(v,torch.Tensor)},
        action_noise=tensor_signature(sample['action_noise']),proprio=tensor_signature(sample['proprio']),
        seed=sample['seed'],prompt=sample['official_conditions']['prompt'])

def retain_request(root,sample):
    # Raw cameras and physical state are retained separately in frame records.
    return retain(root,'requests',dict(pipeline={k:v for k,v in sample['pipeline'].items() if isinstance(v,torch.Tensor)},
        action_noise=sample['action_noise'],proprio=sample['proprio'],seed=sample['seed'],
        prompt=sample['official_conditions']['prompt']))

def compare(episodes):
    for name in CONDITIONS:
        for field in ('calls','steps','trajectory','success'):
            require(digest(episodes[name][field])==digest(episodes[name+'_repeat'][field]),f'{name}: repeat {field} differs')
    require(len({digest(e['trajectory'][0]) for e in episodes.values()})==1,'Initial physics/controller/task/RNG/observation differs')
    require(len({e['calls'][0]['input_sha256'] for e in episodes.values()})==1,'Initial prepared target differs')
    a,b=episodes['invariant_singleton'],episodes['invariant_batched']
    for field in ('steps','trajectory','success'):
        require(digest(a[field])==digest(b[field]),'Invariant '+field+' differs')
    require([c['action_sha256'] for c in a['calls']]==[c['action_sha256'] for c in b['calls']],'Invariant chunks differ')
    a,b=episodes['native_singleton'],episodes['native_batched']
    first=next((i for i,(x,y) in enumerate(zip(a['steps'],b['steps'])) if x['action']!=y['action']),None)
    if first is None:
        require(a['steps']==b['steps'] and a['trajectory']==b['trajectory'] and a['success']==b['success'],
                'Identical native controls diverged in simulator')
    else:
        require(a['trajectory'][:first+1]==b['trajectory'][:first+1],'Native physical divergence precedes controls')
        require(a['calls'][a['steps'][first]['call']]['input_sha256']==b['calls'][b['steps'][first]['call']]['input_sha256'],
                'Native first control divergence lacks equal-input attribution')
    return dict(same_condition_full_episode_repeats_exact=True,invariant_actions_and_trajectories_exact=True,
                native_first_action_divergence=first)

def retained_prefix(directories, tasks, starts, seed_start, batch_size):
    """Validate completed prefixes in immutable earlier segments."""
    records = {task: {} for task in tasks}
    for directory in directories:
        protocol = json.loads((directory / 'protocol.json').read_text())
        require(protocol['starts_per_task'] == starts and protocol['seed_start'] == seed_start
                and protocol['batch_size'] == batch_size and protocol['tasks'] == tasks,
                f'Incompatible continuation protocol: {directory}')
        for path in directory.glob('blocks/*/start-*/block_summary.json'):
            row = json.loads(path.read_text())
            task, initial = row['task'], row['initialization']
            require(task in records and 0 <= initial < starts and initial not in records[task],
                    f'Invalid or duplicate start: {path}')
            require(path.parent.parent.name == task and path.parent.name == f'start-{initial:03d}',
                    f'Start path mismatch: {path}')
            require(row['same_condition_full_episode_repeats_exact']
                    and row['invariant_actions_and_trajectories_exact']
                    and len(list(path.parent.glob('*.json.gz'))) == 8,
                    f'Incomplete retained start: {path}')
            records[task][initial] = (row, path)
    for task, rows in records.items():
        require(sorted(rows) == list(range(len(rows))), f'Noncontiguous prefix: {task}')
        seeds = [rows[i][0]['seed'] for i in range(len(rows))]
        require(all(0 < b-a <= 100 for a, b in zip([seed_start-1, *seeds], seeds)),
                f'Seed sequence differs for {task}')
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','checkpoint','robotwin-source','robotwin-python','qualification-union','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sim-gpu',required=True)
    p.add_argument('--tasks',nargs='+',default=['adjust_bottle'])
    p.add_argument('--starts',type=int,default=1)
    p.add_argument('--seed-start',type=int,default=400000)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--minimum-free-tb',type=float,default=1.5)
    p.add_argument('--continue-from', type=Path, action='append', default=[])
    p.add_argument('--max-new-starts', type=int)
    p.add_argument('--frozen-plan-bank-proof', type=Path)
    a=p.parse_args()
    require(a.starts>0 and a.batch_size>1,'Invalid cohort/batch')
    require(not a.output.exists(),'New output directory required; retain partial attempts')
    a.output.mkdir(parents=True)
    os.environ.update(OPENWAM_SOURCE=str(a.source),OPENWAM_CHECKPOINT=str(a.checkpoint),OPENWAM_KEEP_PREPROCESSORS='1')
    adapter=LiveAdapter();adapter.source=a.source;adapter.checkpoint=a.checkpoint
    adapter.native_deps=Path(sys.prefix)/'lib/python3.12/site-packages';adapter.python_deps=adapter.native_deps
    q=json.loads(a.qualification_union.read_text());tasks=q['prescribed_tasks'] if a.tasks==['all'] else a.tasks
    require(set(tasks)<=set(q['qualified_tasks']),'Task lacks canonical reset coverage')
    carried = retained_prefix(a.continue_from, tasks, a.starts, a.seed_start, a.batch_size)
    retained_count = sum(len(rows) for rows in carried.values())
    plan_task = None
    if a.frozen_plan_bank_proof:
        proof = json.loads(a.frozen_plan_bank_proof.read_text())
        require(proof['status']=='complete_fixed_eef_action_replays_exact' and proof['repeats']==3
                and proof['frozen_plan_bank'] and proof['canonical_physics_controller_task_cpu_cuda_rng_and_images_exact']
                and proof['frozen_plan_repeat_lookups']==4*proof['controls_per_repeat'],
                'Frozen-controller qualification proof is incomplete')
        plan_task = proof['task']
        require(plan_task in tasks, 'Frozen controller proof names another task')
        from scripts.openwam_eef_plan_bank import instrument_worker
    workers={};source_hashes={}
    for task in tasks:
        original,_=qualified_worker(q['qualified_tasks'][task]);folder=a.output/'frozen_workers'/task;folder.mkdir(parents=True)
        for path in original.parent.glob('*.py'):shutil.copy2(path,folder/path.name)
        worker=folder/'robotwin_exact_worker.py';source=worker.read_text()
        require(source.count("action_type='qpos'")==1,'Unexpected worker control path')
        source=source.replace('import yaml\n',
            'import yaml\ntorch.use_deterministic_algorithms(True)\ntorch.backends.cuda.matmul.allow_tf32=False\ntorch.backends.cudnn.allow_tf32=False\n')
        needle='    from generate_episode_instructions import generate_episode_descriptions\n'
        require(source.count(needle)==1,'Unexpected worker initialization path')
        source=source.replace(needle,needle+
            '    from curobo.opt.newton.lbfgs import LBFGSOpt\n'
            '    original_lbfgs_init=LBFGSOpt.__init__\n'
            '    def deterministic_lbfgs_init(self,config=None):\n'
            '        if config is not None:config.use_cuda_kernel=False\n'
            '        original_lbfgs_init(self,config)\n'
            '        self.use_cuda_kernel=False\n'
            '    LBFGSOpt.__init__=deterministic_lbfgs_init\n')
        # cuRobo has RNG and graph state beyond torch's global CUDA generator.
        # Reset its documented seed/buffer interface before every EEF request,
        # identically in all policy conditions; do not change planned actions.
        source=source.replace("                    env.take_action(action,action_type='qpos')",
            "                    for planner in (env.robot.left_planner, env.robot.right_planner):\n"
            "                        planner.motion_gen.reset(reset_seed=True)\n"
            "                        planner.motion_gen_batch.reset(reset_seed=True)\n"
            "                    env.take_action(action,action_type='ee')")
        worker.write_text(source);workers[task]=worker
        if task == plan_task:
            instrument_worker(worker)
            require(sha(worker)==proof['worker_sha256'], 'Qualified controller worker differs from campaign worker')
            qualified_bank = a.frozen_plan_bank_proof.parent/'source/openwam_eef_plan_bank.py'
            require(sha(folder/'openwam_eef_plan_bank.py')
                    ==proof.get('plan_bank_source_sha256',sha(qualified_bank)),
                    'Qualified plan bank source differs from campaign source')
        for path in folder.glob('*.py'):source_hashes[str(path)]=sha(path)
    for path in (Path(__file__),Path(sys.modules[OpenWAMAlphaRobotwinAdapter.__module__].__file__)):
        source_hashes[str(path.resolve())]=sha(path)
    for path in (Path(__file__).parents[1]/'batch_invariant_ops').rglob('*.py'):source_hashes[str(path.resolve())]=sha(path)
    identity=dict(schema_version=1,model='OpenWAM-Alpha-Sim-RoboTwin-Full',
        checkpoint_revision='04b96af53eeeb111c64631f822efcbb82f4b186e',source_commit='c51935fb24c0d4a206ebb41f02841372c6cf2f7e',
        tasks=tasks,starts_per_task=a.starts,seed_start=a.seed_start,batch_size=a.batch_size,
        target_position='policy_call modulo batch_size',conditions=list(CONDITIONS),same_condition_repeats=True,
        compile_enabled=False,dit_cache_enabled=False,denoise_steps=10,action_horizon=32,simulator_config='demo_clean',
        controller_contract='curobo_Torch_LBFGS_seed_and_graph_buffer_reset_per_EEF_command_TF32_off_deterministic_algorithms',
        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        official_source_path=str(a.source),robotwin_source_path=str(a.robotwin_source),
        retained_prefix_blocks={str(path.resolve()):sha(path) for rows in carried.values()
                                for _,path in rows.values()},
        prior_protocols={str((directory/'protocol.json').resolve()):sha(directory/'protocol.json')
                         for directory in a.continue_from},
        frozen_plan_bank_task=plan_task,
        frozen_plan_bank_qualification_sha256=sha(a.frozen_plan_bank_proof) if plan_task else None,
        policy_outcome_start_filtering=False,source_sha256=source_hashes,qualification_union_sha256=sha(a.qualification_union),
        checkpoint_sha256={str(x):sha(x) for x in a.checkpoint.rglob('*') if x.is_file() and '.cache' not in x.parts},
        inference_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),sim_gpu=a.sim_gpu)
    require(identity['checkpoint_sha256'][str(a.checkpoint/'checkpoint_step_118655.safetensors')]==
        'd07ff6f8cfb627ebf47313e65af38773fabcb3861d52fdc7c3bc5e7bee33f6fe','Wrong checkpoint bytes')
    write_json(a.output/'protocol.json',identity);print('LOADING_MODEL',flush=True)
    model=adapter.load_model()
    from benchmarks.utils.action_conversion import eef20d_to_ee16d
    completed=[]
    def read_frame(frame):
        path=Path(frame['path']);raw=torch.load(path,map_location='cpu',weights_only=False)
        stored=retain(a.output,'frames',raw);path.unlink()
        return {k:v for k,v in frame.items() if k!='path'}|{'raw_frame':stored},raw['observation']
    for task in tasks:
        rows = carried[task]
        previous = rows[len(rows)-1][0]['seed'] if rows else a.seed_start-1
        for initial in range(len(rows),a.starts):
            require(shutil.disk_usage(a.output).free>=a.minimum_free_tb*1e12,'Evidence reserve reached')
            for path,expected in source_hashes.items():require(sha(Path(path))==expected,'Execution source changed')
            folder=a.output/'blocks'/task/f'start-{initial:03d}'
            previous_selections = [d/'blocks'/task/folder.name/'selection.json' for d in a.continue_from]
            prior_selection = next((p for p in reversed(previous_selections) if p.is_file()), None)
            old_gpu=os.environ['CUDA_VISIBLE_DEVICES'];os.environ['CUDA_VISIBLE_DEVICES']=a.sim_gpu
            try:sim=Worker(a.robotwin_python,workers[task],a.robotwin_source,folder/'worker')
            finally:os.environ['CUDA_VISIBLE_DEVICES']=old_gpu
            try:
                selection=None
                retained_selection = json.loads(prior_selection.read_text()) if prior_selection else None
                candidates = [retained_selection['request']['seed']] if retained_selection else range(previous+1,previous+101)
                for seed in candidates:
                    request=dict(op='expert',task=task,seed=seed,test_num=100,instruction_type='unseen')
                    if retained_selection:
                        require(previous<seed<=previous+100 and request==retained_selection['request'],
                                'Retained partial start uses a different seed or protocol')
                    response=sim.rpc(request,allow_unstable=True)
                    with (folder/'expert_seeds.jsonl').open('a') as f:f.write(json.dumps(dict(request=request,response=response))+'\n')
                    if response['ok'] and response['result']['eligible']:selection=response['result'];break
                require(selection is not None,'No expert-eligible seed in prescribed window');previous=seed
                canonical,initial_obs=read_frame(selection['canonical']);selection['canonical']=canonical
                if retained_selection:
                    require(selection==retained_selection['selection'],
                            'Restored partial start differs from its retained initial state/instruction')
                write_json(folder/'selection.json',dict(request=request,selection=selection))
                reset=dict(request,op='reset',episode_info=selection['episode_info'],instruction=selection['instruction'])
                # Fixed real reset image/state, with separate indexed noise, is
                # the companion. This is explicitly a same-observation batch.
                companion=adapter.prepare(model,initial_obs,selection['instruction'],918273)
                companion_path=retain_request(a.output,companion);episodes={}
                for condition in (*CONDITIONS,*(x+'_repeat' for x in CONDITIONS)):
                    if task==plan_task and condition==CONDITIONS[0]+'_repeat':
                        bank_at_freeze=sim.rpc(dict(op='freeze_openwam_plans'))['result']
                    frame,obs=read_frame(sim.rpc(reset)['result']);require(frame==canonical,'Canonical reset differs')
                    trajectory,calls,steps=[frame],[],[]
                    invariant,batched=condition.startswith('invariant'),'batched' in condition
                    while not frame['controller']['eval_success'] and frame['controller']['take_action_count']<frame['controller']['step_limit']:
                        call=len(calls);key=f'{task}/{seed}/policy-call-{call}'
                        noise_seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'little')
                        target=adapter.prepare(model,obs,selection['instruction'],noise_seed)
                        signature=sample_signature(target);target_path=retain_request(a.output,target)
                        position=call%a.batch_size if batched else 0
                        samples=[companion]*(a.batch_size-1) if batched else [];samples.insert(position,target)
                        started=time.monotonic()
                        with torch.inference_mode(),set_batch_invariant_mode(invariant):
                            output=adapter.run_model(model,adapter.compose_batch(samples))
                        chunk=output['actions'][position].numpy()
                        require(chunk.shape==(32,20) and np.isfinite(chunk).all(),'Invalid EEF chunk')
                        calls.append(dict(call=call,noise_id=key,noise_seed=noise_seed,target_position=position,batch_size=len(samples),
                            input_sha256=digest(signature),signatures=signature,raw_request=target_path,
                            companion_request=companion_path if batched else None,
                            action_sha256=tensor_signature(output['actions'][position])['sha256'],
                            physical_strides_bytes=list(chunk.strides),physical_chunk=chunk.tolist()))
                        print(f'CALL {task}/{initial}/{condition}/{call}: {time.monotonic()-started:.2f}s',flush=True)
                        if call==0 and not (a.output/'official_equivalence.json').exists():
                            with torch.inference_mode():official=adapter.run_official_model(model,adapter.compose_batch([target]))
                            exact=torch.equal(official['actions'][0],output['actions'][position])
                            write_json(a.output/'official_equivalence.json',dict(exact=exact,raw_request=target_path,
                                max_abs=float((official['actions'][0]-output['actions'][position]).abs().max())))
                            require(exact,'Adapter differs from official native singleton')
                        for action in chunk:
                            converted=eef20d_to_ee16d(action)
                            frame,obs=read_frame(sim.rpc(dict(op='step',action=converted.tolist()))['result'])
                            steps.append(dict(call=call,action=converted.tolist()));trajectory.append(frame)
                            if frame['controller']['eval_success'] or frame['controller']['take_action_count']>=frame['controller']['step_limit']:break
                    require(calls and steps,'Empty episode')
                    episode=dict(task=task,initialization=initial,seed=seed,condition=condition,calls=calls,steps=steps,
                        trajectory=trajectory,success=frame['controller']['eval_success'])
                    atomic(folder/(condition+'.json.gz'),gzip.compress(json.dumps(episode).encode(),compresslevel=1,mtime=0))
                    episodes[condition]=episode
                    print(f'EPISODE {task}/{initial}/{condition}: controls={len(steps)} success={episode["success"]}',flush=True)
                checks=compare(episodes)
                if task==plan_task:
                    bank_final=sim.rpc(dict(op='openwam_plan_status'))['result']
                    repeat_lookups=2*sum(len(episodes[name+'_repeat']['steps']) for name in CONDITIONS)
                    require(bank_final['frozen'] and bank_final['misses']==bank_at_freeze['misses']
                            and bank_final['hits']-bank_at_freeze['hits']==repeat_lookups,
                            'Frozen plan bank did not supply all repeat controls')
                    checks.update(frozen_plan_bank=dict(before_repeats=bank_at_freeze,after_repeats=bank_final,
                        manifest_sha256=sha(folder/'worker/eef_plans/manifest.json'),repeat_lookups=repeat_lookups))
                summary=dict(task=task,initialization=initial,seed=seed,**checks,
                    success={name:e['success'] for name,e in episodes.items()},independent_audit_pending=True)
                write_json(folder/'block_summary.json',summary);completed.append(summary)
                write_json(a.output/'progress.json',dict(completed_starts=len(completed),prescribed_starts=len(tasks)*a.starts,
                    retained_prior_starts=retained_count,
                    total_completed_starts=retained_count+len(completed),
                    success_counts={c:sum(x['success'][c] for x in completed) for c in CONDITIONS},
                    native_success_flips=sum(x['success']['native_singleton']!=x['success']['native_batched'] for x in completed),
                    invariant_success_flips=sum(x['success']['invariant_singleton']!=x['success']['invariant_batched'] for x in completed)))
                print(f'BLOCK {task}/{initial}: {checks}',flush=True)
            finally:sim.close()
            if a.max_new_starts is not None and len(completed) >= a.max_new_starts:
                write_json(a.output/'terminal.json',dict(status='requested_new_start_limit_reached',
                           completed_starts=len(completed),retained_prior_starts=retained_count))
                return
    write_json(a.output/'terminal.json',dict(status='paired_rollouts_complete_independent_audit_pending',
               completed_starts=len(completed),retained_prior_starts=retained_count))

if __name__=='__main__':main()
