"""Retain a bounded live diagnostic prefix; this cannot accept the full run."""
import collections,gzip,hashlib,json
from pathlib import Path
from scripts.audit_pi05_actual_operators import check_metric
ROOT=Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126/numerical/recovered_full200_diagnostic001')
OUT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2)+'\n')
def prefix(name,count,destination):
    lines=[]
    with gzip.open(ROOT/name,'rb') as stream:
        for _ in range(count):
            line=next(stream);json.loads(line);lines.append(line)
    target=OUT/destination
    assert not target.exists(), 'Preserve existing snapshot'
    target.write_bytes(gzip.compress(b''.join(lines),mtime=0))
    return [json.loads(line) for line in lines]
rows=prefix('invariance.jsonl.gz',42900,'invariance_prefix.jsonl.gz')
fidelity=prefix('singleton_fidelity.jsonl.gz',550,'singleton_fidelity_prefix.jsonl.gz')
(OUT/'runtime.json').write_bytes((ROOT/'invariance.jsonl.gz.runtime.json').read_bytes())
pairs=collections.defaultdict(collections.Counter);modes={};checked=0
def walk(value):
    global checked
    if isinstance(value,dict):
        if 'tensors' in value and 'unequal_element_count' in value:
            check_metric(value);checked+=1
        for child in value.values():walk(child)
    elif isinstance(value,list):
        for child in value:walk(child)
for row in rows:
    mode=row['implementation'];pairs[(row['request_id'],row['noise_id'])][mode]+=1
    c=modes.setdefault(mode,dict(arrangements=0,output_nonexact=0,arrangements_with_nonexact_recorded_stage=0,max_output_absolute_error=0.,max_output_rmse=0.))
    c['arrangements']+=1;c['output_nonexact']+=int(not row['output']['exact'])
    stages=[]
    def collect(v):
        if isinstance(v,dict):
            if 'tensors' in v and 'unequal_element_count' in v:stages.append(v)
            for child in v.values():collect(child)
        elif isinstance(v,list):
            for child in v:collect(child)
    collect(row)
    c['arrangements_with_nonexact_recorded_stage']+=int(any(not metric['exact'] for metric in stages))
    c['max_output_absolute_error']=max(c['max_output_absolute_error'],row['output']['max_absolute_error'])
    c['max_output_rmse']=max(c['max_output_rmse'],row['output']['rmse'])
    walk(row)
for row in fidelity:walk(row)
assert len(pairs)==550 and all(dict(c)=={'native':39,'batch_invariant':39} for c in pairs.values())
write('preliminary_scope.json',dict(status='preliminary_complete550_pair_prefix_recounted_not_full_diagnostic_acceptance',request_noise_pairs=550,prescribed_pairs=600,raw_prefix_sha256=sha(OUT/'invariance_prefix.jsonl.gz'),fidelity_prefix_sha256=sha(OUT/'singleton_fidelity_prefix.jsonl.gz'),full_diagnostic_independently_verified=False,paired_simulator_evidence=False,modes=modes))
import scripts.audit_pi05_actual_operators as helper
write('metric_consistency_check.json',dict(status='retained_partial_metric_metadata_and_byte_fingerprints_consistent',metric_objects_checked=checked,helper_sha256=sha(Path(helper.__file__)),producer_sha256=sha(Path(__file__)),prefix_scope_sha256=sha(OUT/'preliminary_scope.json'),complete_diagnostic_independently_verified=False,arithmetic_reexecuted=False,simulator_evidence=False))
print(json.dumps(dict(pairs=len(pairs),metrics_checked=checked,modes=modes)))
