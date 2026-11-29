"""Model-free preliminary screen of recovered history; never a final freshness seal."""
from pathlib import Path
import hashlib,json,sys,datetime
import torch
repo=Path('/home/hadjiyiannis_3_gmail_com/batch-invariance-research/robotics-batch-invariant-ops');sys.path.insert(0,str(repo))
from scripts.audit_lingbot_heldout_observation_disjointness_v3 import prepared
r=Path('/scratch/hadjiyiannis_3_gmail_com/lingbot-recovery-20261126');d=r/'replay/native_source_reselected_full200_001';bank=r/'history_recovery/full200_combined_matches016';out=r/'history_recovery/preliminary_history_heldout_screen003.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not out.exists();torch.set_num_threads(2)
manifest=d/'collection_manifest.json';manifest_sha=sha(manifest);m=json.loads(manifest.read_text());assert len(m['episodes'])==200 and len(m['observations'])==1000
report_path=bank/'recovery_report.json';report_sha=sha(report_path);report=json.loads(report_path.read_text());assert report['recovered_request_count']==1016
original=Path(report['authority_path']);assert sha(original)==report['authority_sha256']=='24d67091b45b1987e0410993a3daac57404f32c712bc4fff8581b2a8037ed267'
authority={Path(p).name:h for p,h in json.loads(original.read_text())['raw_files_sha256'].items() if Path(p).parent.name=='requests'}
history=[]
for row in report['request_files']:
 p=Path(row['recovered_path']);assert row['original_sha256']==authority[p.name];key,_=prepared(p,authority[p.name]);history.append(dict(path=str(p),sha256=authority[p.name],prepared_input_identity=key))
held=[]
for row in m['observations']:
 if row['split']!='heldout':continue
 p=d/row['request_file'];before=sha(p);key,signatures=prepared(p,before);assert signatures==row['input_signatures'];held.append(dict(task=row['task'],seed=row['seed'],frame_index=row['frame_index'],path=str(p),sha256=before,prepared_input_identity=key))
assert len(held)==len({x['prepared_input_identity'] for x in held})==800
exposed={x['prepared_input_identity'] for x in history};collisions=[x for x in held if x['prepared_input_identity'] in exposed]
assert sha(manifest)==manifest_sha and sha(report_path)==report_sha
for row in history+held:assert sha(row['path'])==row['sha256']
result=dict(status='preliminary_recovered_native_history_vs_prospective_heldout_screen',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),candidate_manifest=str(manifest),candidate_manifest_sha256=manifest_sha,recovered_history_report=str(report_path),recovered_history_report_sha256=report_sha,original_history_authority_sha256=sha(original),historical_request_files_screened=len(history),historical_unique_prepared_inputs=len(exposed),prospective_heldout_inputs=800,collisions=collisions,collision_count=len(collisions),identity_kind='prepared_neural_inputs_before_first_model_operation',noise_and_request_ids_excluded=True,neural_inference_executed=False,complete_historical_exposure_coverage=False,completed_paired_starts=0,final_freshness_seal=False,producer_sha256=sha(__file__),historical_files=history,heldout_files=held)
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['historical_files','heldout_files','collisions']},indent=2));assert not collisions,'Known historical overlap; preserve report and reselect before qualification'
