"""Audit completed OpenWAM segments and report coverage of the frozen cohort."""

import argparse
import json
from pathlib import Path

from scripts.audit_openwam_paired_success import audit
from scripts.collect_lingbot_robotwin_campaign_replay_v2 import require, sha, write_json
from scripts.summarize_openwam_success import contrast


def verify_plan_bank(summary_path, summary):
    receipt = summary.get('frozen_plan_bank')
    if not receipt:
        return
    folder = summary_path.parent / 'worker/eef_plans'
    manifest = folder / 'manifest.json'
    require(sha(manifest) == receipt['manifest_sha256'], 'Frozen plan manifest changed')
    data = json.loads(manifest.read_text())
    before, after = receipt['before_repeats'], receipt['after_repeats']
    require(data['schema']=='exact_input_curobo_path_v1'
            and len(data['plans'])==before['plans']==after['plans']
            and before['frozen'] and after['frozen']
            and data['prime_misses']==before['misses']==after['misses']
            and data['prime_hits']==before['hits']
            and after['hits']-before['hits']==receipt['repeat_lookups'], 'Plan coverage differs')
    for key, value in data['plans'].items():
        require(len(key)==64 and all(c in '0123456789abcdef' for c in key), 'Invalid plan key')
        require(sha(folder / f'{key}.npz') == value, 'Frozen plan bytes changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--continuation', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    original, continuation = args.original.resolve(), args.continuation.resolve()
    require(not args.output.exists(), 'Retain existing audit')
    cohort = json.loads((original / 'cohort.json').read_text())
    expected = {(task, initial) for task in cohort['tasks'] for initial in range(cohort['starts_per_task'])}
    rows, audit_hashes = {}, {}
    for index in range(len(cohort['gpus_by_shard'])):
        for previous, directory in [(True, original), (False, continuation)]:
            shard = directory / f'shard-{index}'
            paths = sorted(shard.glob('blocks/*/start-*/block_summary.json'))
            if not paths:
                continue
            proof_path = continuation / f'{"prior-" if previous else ""}shard-{index}.independent_audit.json'
            if not proof_path.exists():
                write_json(proof_path, audit(shard, args.source, args.checkpoint))
            proof = json.loads(proof_path.read_text())
            require(proof['status']=='raw_frames_requests_controls_and_paired_outcomes_verified'
                    and proof['completed_starts']==len(paths)
                    and proof['protocol_sha256']==sha(shard/'protocol.json'), 'Segment audit differs')
            # Reusing an audit is allowed only while the audited files remain exact.
            for relative, record in proof['files'].items():
                require(sha(shard/relative)==record['sha256'], f'Audited file changed: {relative}')
            audit_hashes[str(proof_path)] = sha(proof_path)
            protocol = json.loads((shard / 'protocol.json').read_text())
            for prior, identity in protocol.get('retained_prefix_blocks', {}).items():
                require(sha(Path(prior))==identity, 'Retained prefix changed')
            for path in paths:
                row = json.loads(path.read_text())
                key = row['task'], row['initialization']
                require(key in expected and key not in rows, f'Unexpected or duplicate start: {key}')
                verify_plan_bank(path, row)
                rows[key] = row
    all_rows = list(rows.values())
    require(all_rows, 'No audited blocks')
    comparisons = [('native_singleton','native_batched'),('invariant_singleton','invariant_batched')]
    by_controller = {
        'native_curobo': [r for r in all_rows if not r.get('frozen_plan_bank')],
        'frozen_curobo_plans': [r for r in all_rows if r.get('frozen_plan_bank')],
    }
    write_json(args.output, {
        'status': 'all_starts_independently_audited' if rows.keys()==expected else 'partial_starts_independently_audited',
        'completed_starts': len(rows), 'prescribed_starts': len(expected),
        'missing_starts': sorted(expected-rows.keys()),
        'cohort_sha256': sha(original/'cohort.json'), 'segment_audit_sha256': audit_hashes,
        'contrasts_by_controller': {
            name:[contrast(items,*pair) for pair in comparisons]
            for name,items in by_controller.items() if items
        },
    })


if __name__ == '__main__':
    main()
