"""Minimal current-runtime B1/B2 checks on retained real simulator requests."""
import argparse
import gzip
import io
import json
import os
from pathlib import Path
import sys
import torch
from batch_invariant_ops import set_batch_invariant_mode
from scripts.collect_lingbot_robotwin_campaign_replay_v2 import require,sha,write_json
from scripts.run_openwam_paired_success import LiveAdapter

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','checkpoint','study','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),'Retain previous qualification')
    os.environ.update(OPENWAM_SOURCE=str(a.source),OPENWAM_CHECKPOINT=str(a.checkpoint))
    adapter=LiveAdapter();adapter.source=a.source;adapter.checkpoint=a.checkpoint
    adapter.native_deps=Path(sys.prefix)/'lib/python3.12/site-packages';adapter.python_deps=adapter.native_deps
    model=adapter.load_model()
    proof=json.loads((a.study/'official_equivalence.json').read_text());require(proof['exact'],'Official singleton mismatch')
    path=a.study/proof['raw_request']
    sample=torch.load(io.BytesIO(gzip.decompress(path.read_bytes())),map_location='cpu',weights_only=False)
    sample['official_conditions']={'prompt':sample['prompt']}
    companion={**sample,'action_noise':sample['action_noise'].clone()}
    companion['action_noise']=torch.randn(companion['action_noise'].shape,dtype=companion['action_noise'].dtype,
                                         generator=torch.Generator().manual_seed(293847))
    checks=[]
    for invariant in (False,True):
        def run(samples,position):
            with torch.inference_mode(),set_batch_invariant_mode(invariant):
                out=adapter.run_model(model,adapter.compose_batch(samples))
            return {k:v[position].clone() for k,v in out.items()}
        baseline=run([sample],0)
        for label,samples,position in [('singleton_repeat',[sample],0),('batch2_slot0',[sample,companion],0),
                                        ('batch2_slot1',[companion,sample],1)]:
            out=run(samples,position)
            row=dict(invariant=invariant,arrangement=label,exact={k:torch.equal(v,out[k]) for k,v in baseline.items()},
                     max_abs={k:float((v-out[k]).abs().max()) for k,v in baseline.items()})
            checks.append(row);print(json.dumps(row),flush=True)
            if invariant or label=='singleton_repeat':require(all(row['exact'].values()),'Required exactness failed')
    write_json(a.output,dict(status='current_runtime_live_input_numerical_qualification_passed',
        request_sha256=sha(path),official_equivalence_sha256=sha(a.study/'official_equivalence.json'),checks=checks))

if __name__=='__main__':main()
