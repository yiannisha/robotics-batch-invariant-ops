"""Independently bind OpenWAM paired outcomes to retained raw frames/requests.

No neural inference is performed. This verifies simulator/control evidence;
it does not independently recompute the model's denoising outputs.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scripts.collect_lingbot_robotwin_campaign_replay_v2 import content_digest,require,sha,tensor_signature,write_json
from scripts.qualify_simpler_fixed_action_replay import digest
from scripts.run_openwam_paired_success import CONDITIONS,compare

def audit(root,source,checkpoint):
    protocol=json.loads((root/'protocol.json').read_text())
    # Conversion is imported from the pinned official checkout, located by the
    # original command's protocol path rather than a separate reimplementation.
    sys.path.insert(0,str(source))
    from benchmarks.utils.action_conversion import eef20d_to_ee16d
    from benchmarks.utils.action_conversion import robotwin_endpose_to_eef20d
    from openwam.deploy.model_loader import _build_normalizer
    from omegaconf import OmegaConf
    normalizer=_build_normalizer(OmegaConf.load(checkpoint/'config.yaml'),str(checkpoint))
    verified={};blocks=[];frame_count=0;request_count=0
    def raw(relative):
        path=root/relative
        require(path.resolve().is_relative_to(root.resolve()),'Raw reference escapes study')
        data=path.read_bytes();value=torch.load(io.BytesIO(gzip.decompress(data)),map_location='cpu',weights_only=False)
        require(content_digest(value)==path.name.split('.')[0],'Raw content address differs')
        verified[relative]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        return value
    for summary_path in sorted((root/'blocks').glob('*/start-*/block_summary.json')):
        summary=json.loads(summary_path.read_text());folder=summary_path.parent;episodes={}
        for condition in (*CONDITIONS,*(c+'_repeat' for c in CONDITIONS)):
            path=folder/(condition+'.json.gz');data=path.read_bytes();episode=json.loads(gzip.decompress(data))
            verified[str(path.relative_to(root))]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
            require(episode['condition']==condition,'Condition label differs')
            require(len(episode['trajectory'])==len(episode['steps'])+1,'Frame/control count differs')
            for index,frame in enumerate(episode['trajectory']):
                value=raw(frame['raw_frame']);frame_count+=1
                for key,label in [('observation','observation'),('physics','physics'),('rng','rng'),('task_state','task_state')]:
                    require(digest(value[key])==frame[label+'_sha256'],'Raw '+key+' differs')
                require(value['physics']['schema']=='robotwin_physics_rigid_components_v2','Incomplete rigid capture')
                require('cuda' in value['rng'],'CUDA RNG missing')
                require(value['controller']==frame['controller'],'Raw controller differs')
                require(frame['controller']['take_action_count']==index,'Controller step index differs')
            conversion_chunks=[]
            for call in episode['calls']:
                batched='batched' in condition
                size=protocol['batch_size'] if batched else 1
                require(call['batch_size']==size and call['target_position']==call['call']%size,
                        'Batch size or target position differs from protocol')
                require(bool(call['companion_request'])==batched,'Companion presence differs from condition')
                value=raw(call['raw_request']);request_count+=1
                signature=dict(pipeline={k:tensor_signature(v) for k,v in value['pipeline'].items()},
                    action_noise=tensor_signature(value['action_noise']),proprio=tensor_signature(value['proprio']),
                    seed=value['seed'],prompt=value['prompt'])
                require(signature==call['signatures'] and digest(signature)==call['input_sha256'],'Raw prepared input differs')
                index=next(i for i,s in enumerate(episode['steps']) if s['call']==call['call'])
                observation=raw(episode['trajectory'][index]['raw_frame'])['observation']
                pose=observation['endpose']
                state=robotwin_endpose_to_eef20d(pose['left_endpose'],pose['right_endpose'],pose['left_gripper'],pose['right_gripper'])
                expected=normalizer.normalize(np.asarray(state,np.float32))
                require(np.array_equal(expected,value['proprio'].numpy()),'Prepared proprio differs from real simulator EEF state')
                key=f'{episode["task"]}/{episode["seed"]}/policy-call-{call["call"]}'
                seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'little')
                require(call['noise_id']==key and call['noise_seed']==seed==value['seed'],'Indexed target noise identity differs')
                chunk=np.asarray(call['physical_chunk'],np.float32)
                require(chunk.shape==(32,20) and np.isfinite(chunk).all(),'Invalid retained action chunk')
                require(tensor_signature(torch.from_numpy(chunk))['sha256']==call['action_sha256'],'Action chunk differs')
                # The official unified-action gather returns a strided array.
                # Its layout selects NumPy's quaternion reduction path; an
                # artificial contiguous reconstruction can differ by one ULP.
                layout=normalizer.unnormalize(np.zeros((size,32,value['action_noise'].shape[-1]),np.float32))
                physical=torch.from_numpy(np.asarray(layout,np.float32))[call['target_position']].numpy()
                require(call.get('physical_strides_bytes',list(physical.strides))==list(physical.strides),
                        'Recorded physical output layout differs from official normalizer')
                physical[:]=chunk;conversion_chunks.append(physical)
                if call['companion_request']:
                    companion=raw(call['companion_request'])
                    require(companion['seed']==918273,'Companion noise identity differs')
            offsets={}
            for step in episode['steps']:
                index=step['call'];offset=offsets.get(index,0);offsets[index]=offset+1
                expected=eef20d_to_ee16d(conversion_chunks[index][offset])
                require(expected.tobytes()==np.asarray(step['action'],np.float32).tobytes(),'Executed EEF conversion differs')
            final=episode['trajectory'][-1]['controller']
            require(final['eval_success'] or final['take_action_count']==final['step_limit'],'Episode is incomplete')
            require(episode['success']==final['eval_success'],'Success label differs from task evaluator')
            episodes[condition]=episode
        checks=compare(episodes)
        for key,value in checks.items():require(summary[key]==value,'Summary verification differs')
        require(summary['success']=={name:e['success'] for name,e in episodes.items()},'Summary success differs')
        blocks.append(summary)
    require(blocks,'No complete checked blocks')
    metrics={}
    for prefix in ('native','invariant'):
        pairs=[(b['success'][prefix+'_singleton'],b['success'][prefix+'_batched']) for b in blocks]
        metrics[prefix]=dict(starts=len(pairs),singleton_successes=sum(x for x,y in pairs),batched_successes=sum(y for x,y in pairs),
            singleton_only=sum(x and not y for x,y in pairs),batched_only=sum(y and not x for x,y in pairs),
            paired_rate_delta=sum(int(y)-int(x) for x,y in pairs)/len(pairs))
    return dict(status='raw_frames_requests_controls_and_paired_outcomes_verified',neural_outputs_recomputed=False,
        protocol_sha256=sha(root/'protocol.json'),completed_starts=len(blocks),prescribed_starts=len(protocol['tasks'])*protocol['starts_per_task'],
        raw_frame_references_verified=frame_count,prepared_request_references_verified=request_count,
        files=verified,metrics=metrics,full_cohort_complete=len(blocks)==len(protocol['tasks'])*protocol['starts_per_task'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),'Audit output already exists')
    report=audit(a.directory,a.source,a.checkpoint);write_json(a.output,report)
    print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))

if __name__=='__main__':main()
