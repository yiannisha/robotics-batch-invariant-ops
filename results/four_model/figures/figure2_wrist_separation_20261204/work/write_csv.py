import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path


WORK = Path(__file__).resolve().parent
OUT = WORK.parent
FIELDS = ('model', 'task', 'start', 'arm', 'peak_wrist_separation_cm', 'outcome_flip', 'validation_status')
ARMS = {'LingBot-VLA 2.0': ('left','right'), 'OpenWAM': ('left','right'), 'DreamZero': ('single',)}
EXPECTED = {'LingBot-VLA 2.0': 50, 'OpenWAM': 74, 'DreamZero': 20}


def model_start(r):
    return r['model'],r['task'],r['start']


def inventory(start):
    # Check all native episode frame references, including reset and any
    # trailing frames beyond the horizon used to compute the peak.
    if start['model'] == 'DreamZero':
        return []
    missing = []
    for value in start['episodes']:
        episode_path = Path(value)
        if not episode_path.is_file():
            missing.append(str(episode_path))
            continue
        with gzip.open(episode_path,'rt') as f:
            episode = json.load(f)
        root = episode_path.parents[3]
        for ref in {f['raw_frame'] for f in episode['trajectory']}:
            path = root / ref
            if not path.is_file():
                missing.append(str(path))
    return missing


def main():
    robotwin = json.loads((WORK/'robotwin.json').read_text())
    dream = json.loads((WORK/'dreamzero.json').read_text())
    starts = sorted(robotwin['starts']+dream['starts'], key=lambda r: (
        list(EXPECTED).index(r['model']),r['task'],r['start']))
    assert Counter(r['model'] for r in starts) == EXPECTED
    assert len({model_start(r) for r in starts}) == len(starts)
    counts = {k:dict(rows=0,unique_starts=0,outcome_flips=0,outcome_unknown=0,
                     rows_without_peak=0,initial_pose_only_rows=0) for k in EXPECTED}
    all_rows = []
    missing_files = set()
    for start in starts:
        peak = start['peaks']
        model = start['model']
        count = counts[model]
        count['unique_starts'] += 1
        flip = start['outcome_flip']
        assert flip is None or type(flip) is bool
        count['outcome_flips'] += flip is True
        count['outcome_unknown'] += flip is None
        start['missing'] = sorted(set(start['missing'] + inventory(start)))
        missing_files.update(start['missing'])
        if peak is None:
            state = 'missing_file' if start['missing'] else 'validation_failed'
        else:
            assert set(peak) == set(ARMS[model])
            assert all(math.isfinite(p) and p>=0. for p in peak.values())
            state = start.get('validation_status','audit_bound_recorded_pose')
        start['validation_status'] = state
        for arm in ARMS[model]:
            all_rows.append(dict(model=model,task=start['task'],start=start['start'],arm=arm,
                                 peak_wrist_separation_cm=peak[arm] if peak is not None else None,
                                 outcome_flip=int(flip) if flip is not None else None,
                                 validation_status=state))
            count['rows'] += 1
            count['rows_without_peak'] += peak is None
            count['initial_pose_only_rows'] += state == 'fk_initial_pose_only'
    assert len(all_rows) == 268
    with (OUT/'figure2.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    with (OUT/'figure2.csv').open(newline='') as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(all_rows)
    assert [r['validation_status'] for r in csv_rows] == [r['validation_status'] for r in all_rows]
    distinct_flips = {}
    for row in csv_rows:
        key = model_start(row)
        assert distinct_flips.setdefault(key,row['outcome_flip']) == row['outcome_flip']
    for model in counts:
        assert sum(flag=='1' for (m,_,_),flag in distinct_flips.items() if m==model) == counts[model]['outcome_flips']

    check_rows = [p for r in dream['starts'] for p in r.get('pose_checks',[])]
    validation = {
        'scope': 'independently audited native rollout pairs; only existing files used',
        'comparisons': {'LingBot-VLA 2.0': 'B1 vs dynamic B1/B2/B4/B8',
                        'OpenWAM': 'B1 vs B2', 'DreamZero': 'B1 vs B2'},
        'alignment': 'Same post-action control index through the shorter rollout. Wrist distance is Euclidean XYZ in cm.',
        'identifiers': 'Start is the zero-based task-local index. DreamZero arm single is the Panda arm.',
        'outcome_flip': 'Exclusive-or of the two full episode success flags. Count once per (model, task, start).',
        'counts': counts,
        'missing_files': sorted(missing_files),
        'validation_statuses': {
            'audit_bound_recorded_pose': 'RoboTwin recorded left/right end-effector XYZ, with episode and matched raw frame SHA-256 verified against the existing audit.',
            'fk_initial_pose_only': 'Reconstructed Panda link position. Initial pose agreed with both the retained stage link and recorded camera XYZ; a usable moving wrist-pose reference was unavailable.',
            'fk_sampled_moving_pose_checked': 'Reconstructed Panda link position with moving wrist-camera samples checked.',
            'missing_file': 'Peak left blank because a required extraction input was absent.',
            'validation_failed': 'Peak left blank because the available evidence could not be validated.',
        },
        'robotwin_audit_sha256': robotwin['audit_sha256'],
        'dreamzero_geometry': {k:v for k,v in dream.items() if k!='starts'},
        'dreamzero_reference_summary': {
            'episodes_checked': len(check_rows),
            'sampled_camera_poses': sum(x['sampled_camera_poses'] for x in check_rows),
            'usable_moving_camera_references': sum(x['motion_pose_reference_usable'] for x in check_rows),
            'max_initial_wrist_error_mm': max(x['recorded_initial_link_error_mm'] for x in check_rows),
            'max_initial_camera_error_mm': max(x['recorded_initial_camera_error_mm'] for x in check_rows),
            'max_recorded_wrist_camera_displacement_mm': max(x['sampled_camera_reference_max_displacement_mm'] for x in check_rows),
        } if check_rows else None,
        'starts': starts,
    }
    (OUT/'figure2_validation.json').write_text(json.dumps(validation,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:validation[k] for k in ('counts','missing_files','dreamzero_reference_summary')},indent=2))


if __name__ == '__main__':
    main()
