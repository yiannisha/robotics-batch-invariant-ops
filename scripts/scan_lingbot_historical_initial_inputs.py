"""Search released expert starts for missing historical first-call containers.

Official CPU transforms only; preprocessing_server forbids neural inference.
This auxiliary seed search never selects primary benchmark starts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from scripts.audit_lingbot_campaign_corpus_v2 import KEYS, preprocessing_server
from scripts.lingbot_historical_forward_guard import load_authorities, authorize, UnarchivedRecoveryInput
from scripts.recover_lingbot_guarded_native_source import Worker, qualified_worker, retain, sha, digest


def missing_authorities(known, recovered):
    """Subtract only exact authority matches, preserving unknown request roles."""
    seen = set()
    for row in recovered['request_files']:
        name = Path(row['original_path']).name
        assert any(x['original_path'] == row['original_path'] and
                   x['original_sha256'] == row['original_sha256'] for x in known.get(name, []))
        seen.add((name, row['original_sha256']))
    return {name: [x for x in entries if (name, x['original_sha256']) not in seen]
            for name, entries in known.items()
            if any((name, x['original_sha256']) not in seen for x in entries)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'checkpoint', 'qwen-metadata', 'robotwin-source', 'robotwin-python',
                 'qualification-union', 'historical-directory', 'recovered-report', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--historical-authority', type=Path, required=True)
    p.add_argument('--candidates-per-phase', type=int, default=100)
    a = p.parse_args()
    assert 1 <= a.candidates_per_phase <= 100
    a.output.mkdir(parents=True, exist_ok=False)
    known, bindings = load_authorities([a.historical_authority])
    recovered = json.loads(a.recovered_report.read_text())
    assert recovered['authority_sha256'] in bindings.values()
    missing = missing_authorities(known, recovered)
    q = json.loads(a.qualification_union.read_text())
    prior_lock = json.loads((a.historical_directory / 'candidate_lock.json').read_text())
    pins = dict(prior_lock['source_sha256'])
    for path in [Path(__file__).resolve(), Path(__file__).with_name('audit_lingbot_campaign_corpus_v2.py')]:
        pins[str(path)] = sha(path)
    for path, h in pins.items():
        assert sha(Path(path)) == h, path
    for path, h in prior_lock['qwen_metadata_files'].items():
        assert sha(Path(path)) == h, path
    rejections = sorted(a.historical_directory.rglob('unmatched_prepared_input.json'))
    attempts = [json.loads(path.read_text()) for path in rejections]
    assert attempts and all(x['previously_authorized_calls'] == 0 and
                            x['neural_inference_on_unmatched_input'] is False for x in attempts)
    phases = sorted({(x['task'], x['split']) for x in attempts})
    lock = dict(scope='model_free_historical_seed_search_not_primary_evidence',
                historical_authorities=bindings, recovered_report_sha256=sha(a.recovered_report),
                qualification_union_sha256=sha(a.qualification_union), source_sha256=pins,
                rejected_attempts_sha256={str(x): sha(x) for x in rejections},
                phases=phases, candidates_per_phase=a.candidates_per_phase,
                missing_unique_containers=len(missing), neural_inference_permitted=False)
    (a.output / 'candidate_lock.json').write_text(json.dumps(lock, indent=2) + '\n')
    snapshots = a.output / 'source_snapshots'
    snapshots.mkdir()
    for path, h in pins.items():
        dest = snapshots / h
        if not dest.exists():
            dest.write_bytes(Path(path).read_bytes())
        assert sha(dest) == h
    torch.set_num_threads(8)
    server = preprocessing_server(a.source, a.checkpoint, a.qwen_metadata)
    matches = []
    for task, split in phases:
        for path, h in pins.items():
            assert sha(Path(path)) == h, path
        worker, sources = qualified_worker(q['qualified_tasks'][task])
        start = 100000 if split == 'diagnostic' else 200000
        for seed in range(start, start + a.candidates_per_phase):
            folder = a.output / 'attempts' / task / split / str(seed)
            sim = Worker(a.robotwin_python, worker, a.robotwin_source, folder)
            result = dict(task=task, split=split, seed=seed, neural_inference_performed=False)
            try:
                request = dict(op='expert', task=task, seed=seed, test_num=100, instruction_type='unseen')
                response = sim.rpc(request, allow_unstable=True)
                result['expert_response'] = response
                if response['ok'] and response['result']['eligible']:
                    selection = response['result']
                    frame = sim.rpc(dict(request, op='reset', episode_info=selection['episode_info'],
                                         instruction=selection['instruction']))['result']
                    assert {k: v for k, v in frame.items() if k != 'path'} == {
                        k: v for k, v in selection['canonical'].items() if k != 'path'
                    }, 'Canonical reset changed'
                    raw_path = Path(frame['path']).resolve()
                    assert raw_path.is_relative_to(folder.resolve())
                    raw = torch.load(raw_path, map_location='cpu', weights_only=False)
                    for field in ('observation', 'physics', 'rng', 'task_state'):
                        assert digest(raw[field]) == frame[field + '_sha256']
                    assert raw['controller'] == frame['controller']
                    obs = raw['observation']
                    transformed = server._prepare_model_input(dict(task=selection['instruction'],
                        **{'observation.state': obs['joint_action']['vector'],
                           'observation.images.cam_high': obs['observation']['head_camera']['rgb'],
                           'observation.images.cam_left_wrist': obs['observation']['left_camera']['rgb'],
                           'observation.images.cam_right_wrist': obs['observation']['right_camera']['rgb']}))
                    target = {k: transformed[k] for k in KEYS}
                    noise_id = f'{task}/{seed}/policy-call-0'
                    noise_seed = int.from_bytes(hashlib.sha256(noise_id.encode()).digest()[:8], 'little')
                    target['noise'] = torch.randn(50, 55, generator=torch.Generator().manual_seed(noise_seed))
                    candidate = a.output / retain(a.output, 'prepared_candidates', target)
                    result.update(prepared_candidate=str(candidate), prepared_candidate_sha256=sha(candidate),
                                  noise_id=noise_id, worker_source_sha256=sources)
                    try:
                        result['missing_historical_authority_matches'] = authorize(candidate, missing)
                        matches.append(result.copy())
                    except UnarchivedRecoveryInput:
                        result['missing_historical_authority_matches'] = []
                (folder / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            finally:
                sim.close()
            print(json.dumps(dict(task=task, split=split, seed=seed,
                                  new_matches=len(matches), neural_inference_performed=False)), flush=True)
            if result.get('missing_historical_authority_matches'):
                break
    for path, h in pins.items():
        assert sha(Path(path)) == h, path
    (a.output / 'search_report.json').write_text(json.dumps(dict(
        status='bounded_model_free_historical_initial_seed_search_complete', matches=matches,
        neural_inference_performed=False, complete_historical_exposure_coverage=False), indent=2) + '\n')


if __name__ == '__main__':
    main()
