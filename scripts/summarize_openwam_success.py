"""Paired success flips and task-stratified bootstrap intervals after raw audit."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.stats import beta,binomtest
from scripts.collect_lingbot_robotwin_campaign_replay_v2 import require,sha,write_json

def contrast(blocks,left,right,replicates=10000):
    groups=defaultdict(list)
    for b in blocks:groups[b['task']].append((int(b['success'][left]),int(b['success'][right])))
    rows=np.asarray([v for group in groups.values() for v in group],dtype=np.int8)
    n=len(rows);left_only=int(((rows[:,0]==1)&(rows[:,1]==0)).sum())
    right_only=int(((rows[:,0]==0)&(rows[:,1]==1)).sum());flips=left_only+right_only
    rng=np.random.default_rng(20261201);boot=np.zeros(replicates)
    # Preserve the prescribed task composition while resampling paired starts.
    for values in groups.values():
        x=np.asarray(values);delta=x[:,1]-x[:,0]
        boot+=delta[rng.integers(0,len(delta),size=(replicates,len(delta)))].sum(axis=1)/n
    lower=0. if flips==0 else float(beta.ppf(.025,flips,n-flips+1))
    upper=1. if flips==n else float(beta.ppf(.975,flips+1,n-flips))
    return dict(left=left,right=right,starts=n,left_successes=int(rows[:,0].sum()),right_successes=int(rows[:,1].sum()),
        left_rate=float(rows[:,0].mean()),right_rate=float(rows[:,1].mean()),
        right_minus_left=float((rows[:,1]-rows[:,0]).mean()),
        paired_task_stratified_bootstrap_95_interval=np.quantile(boot,[.025,.975]).tolist(),
        left_only=left_only,right_only=right_only,success_flips=flips,flip_rate=flips/n,
        flip_rate_clopper_pearson_95_interval=[lower,upper],
        exact_mcnemar_pvalue=float(binomtest(right_only,flips,.5).pvalue) if flips else 1.,
        bootstrap_replicates=replicates,bootstrap_seed=20261201)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('directory','audit','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),'Retain prior result')
    audit=json.loads(a.audit.read_text());require(audit['status']=='raw_frames_requests_controls_and_paired_outcomes_verified','Unaccepted raw audit')
    require(audit['protocol_sha256']==sha(a.directory/'protocol.json'),'Protocol changed')
    for relative,identity in audit['files'].items():require(sha(a.directory/relative)==identity['sha256'],'Audited bytes changed')
    blocks=[json.loads(p.read_text()) for p in sorted((a.directory/'blocks').glob('*/start-*/block_summary.json'))]
    require(len(blocks)==audit['completed_starts'],'Unaudited blocks present')
    pairs=[('native_singleton','native_batched'),('invariant_singleton','invariant_batched'),
           ('native_singleton','invariant_singleton'),('native_batched','invariant_batched')]
    report=dict(status='audited_paired_success_statistics',full_cohort_complete=audit['full_cohort_complete'],
        audit_sha256=sha(a.audit),protocol_sha256=sha(a.directory/'protocol.json'),
        contrasts=[contrast(blocks,*pair) for pair in pairs],
        per_task={task:[contrast([b for b in blocks if b['task']==task],*pair) for pair in pairs]
                  for task in sorted({b['task'] for b in blocks})},
        interpretation='Batching contrasts are primary; native-versus-invariant contrasts also include singleton fidelity changes. Bootstrap intervals may degenerate in small or zero-discordance cohorts; report flip-rate exact intervals and counts.')
    write_json(a.output,report);print(json.dumps({k:v for k,v in report.items() if k!='per_task'},indent=2))

if __name__=='__main__':main()
