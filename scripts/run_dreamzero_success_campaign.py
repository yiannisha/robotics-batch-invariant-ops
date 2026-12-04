"""Run one DreamZero DROID scene's predeclared paired success cohort."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from scripts.dreamzero_observation_oracle import file_sha, freeze


REPO = Path(__file__).resolve().parents[1]
MODES = ('native', 'invariant')
BATCH_SIZES = (1, 2)
SCRATCH_RESERVE = 1_500_000_000_000


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@contextmanager
def process(command, env, log):
    with log.open('x') as stream:
        child = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    try:
        fields = Path(f'/proc/{child.pid}/stat').read_text().rsplit(') ', 1)[1].split()
        write_json(log.with_suffix('.launch.json'), dict(pid=child.pid, start_ticks=fields[19],
                                                         command=command))
        yield child
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        write_json(log.with_suffix('.terminal.json'), dict(exit_code=child.returncode))


def watch(child, log, check, companion_worker=None, limit=3600):
    deadline = time.monotonic() + limit
    while child.poll() is None:
        check()
        require(time.monotonic() < deadline, f'Process exceeded deadline: {log}')
        if companion_worker:
            require(companion_worker.poll() is None, f'Inference worker exited during {log}')
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 32768))
            require(b'Traceback (most recent call last):' not in stream.read(), f'Process failed: {log}')
        time.sleep(2)
    require(child.returncode == 0, f'Process exited with code {child.returncode}: {log}')


def pinned_sources(receipts):
    pins = read_json(receipts / 'qualified_source_pins.json')
    preparation = read_json(receipts / 'preparation_receipt.json')
    for name in ('scripts/audit_dreamzero_droid_pilot.py',
                 'scripts/run_dreamzero_droid_episode_guarded.py'):
        pins[name] = preparation['all_DreamZero_script_source_sha256'][name]
    pins[str(Path(__file__).relative_to(REPO))] = file_sha(__file__)
    for name, identity in pins.items():
        require(file_sha(REPO / name) == identity, f'Qualified source changed: {name}')
    return pins


def summarize(block, audit, definition):
    outcomes = {}
    episodes = {}
    for mode in MODES:
        outcomes[mode] = {}
        for size in BATCH_SIZES:
            condition = f'{mode}_b{size}'
            primed = read_json(block / f'prime_{condition}' / 'episode.json')
            repeated = read_json(block / f'readonly_{condition}' / 'episode.json')
            require(primed['start_definition_sha256'] == repeated['start_definition_sha256']
                    == definition['sha256'], 'Episode used a different start')
            for episode in (primed, repeated):
                streak, latched = 0, False
                for step in episode['trajectory']:
                    metric = step['success_metric']
                    eligible = all(metric['checks'].values())
                    streak = streak + 1 if eligible else 0
                    latched = latched or streak >= 15
                    require((metric['eligible'], metric['consecutive'], metric['success'])
                            == (eligible, streak, latched), 'Success scorer latch differs')
                require(latched == episode['success'], 'Episode success differs from scorer')
            require(primed['success'] == repeated['success']
                    == audit['success_outcomes_qualification_only'][f'readonly_{condition}'],
                    'Success label differs from paired audit')
            outcomes[mode][str(size)] = repeated['success']
            episodes[condition] = repeated
    a, b = episodes['native_b1'], episodes['native_b2']
    first = next((i for i, (x, y) in enumerate(zip(a['trajectory'], b['trajectory']))
                  if x['action'] != y['action']), None)
    if first is not None:
        require(all(x['state_hashes'] == y['state_hashes'] for x,y in
                    zip(a['trajectory'][:first], b['trajectory'][:first])),
                'Native physical divergence precedes the first action difference')
        metas = []
        step = first - first % 8
        for condition, episode in [('native_b1', a), ('native_b2', b)]:
            command = read_json(block / f'readonly_{condition}.launch.json')['command']
            queue = Path(command[command.index('--queue')+1])
            index = episode['trajectory'][step]['inference_index']
            metas.append(read_json(queue / f'{index:06d}.json'))
        left, right = metas
        for key in ('raw_target_sha256', 'normalized_target_sha256'):
            require(left[key] == right[key], 'Native first changed action has different target input')
        require([x['target_sha256'] for x in left['noise']] == [x['target_sha256'] for x in right['noise']],
                'Native first changed action has different diffusion noise')
    else:
        require(all(x['state_hashes'] == y['state_hashes'] for x,y in zip(a['trajectory'], b['trajectory'])),
                'Native identical actions produced different physical states')
        require(a['success'] == b['success'], 'Native identical actions produced different success labels')
    return dict(scene=definition['definition']['scene'], start=definition['definition']['index'],
                seed=definition['definition']['seed'], start_sha256=definition['sha256'],
                success=outcomes, native_first_executed_action_difference=first,
                audit_sha256=file_sha(block/'independent_audit.json'),
                frozen_manifest_sha256=audit['frozen_manifest_sha256'],
                raw_policy_requests_audited=audit['raw_policy_requests_checked'])


def rates(rows):
    result = {}
    for mode in MODES:
        pairs = [(r['success'][mode]['1'], r['success'][mode]['2']) for r in rows]
        count = len(pairs)
        result[mode] = {
            'starts': count, 'singleton_successes': sum(a for a, b in pairs),
            'batch2_successes': sum(b for a, b in pairs),
            'singleton_only_successes': sum(a and not b for a, b in pairs),
            'batch2_only_successes': sum(b and not a for a, b in pairs),
            'batch_minus_singleton_rate_delta': sum(int(b)-int(a) for a,b in pairs)/count if count else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scene', type=int, choices=(1, 3), required=True)
    parser.add_argument('--gpu-uuids', nargs=2, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    assets = root / 'qualification'
    receipts = REPO / 'results/dreamzero/preparation20261201'
    sim_python, model_python = (str(root / 'envs' / name / 'bin/python') for name in ('sim', 'inference'))
    geometry = assets / 'droid_geometry_candidate.json'
    sim_gpu = args.gpu_uuids[-1]
    require(len(set(args.gpu_uuids)) == 2, 'Select two distinct idle GPUs')
    inventory = subprocess.check_output(
        ['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'], text=True)
    require(not any(line.split(',')[0].strip() in args.gpu_uuids for line in inventory.splitlines()),
            'Selected DreamZero GPUs are already running another process')
    output.mkdir(parents=True)
    pins = pinned_sources(receipts)
    cohort = [row for row in read_json(receipts/'predeclared_custom_starts.json')['starts']
              if row['definition']['scene']==args.scene]
    require([row['definition']['index'] for row in cohort]==list(range(10)), 'Wrong predeclared scene cohort')
    definitions = output / 'start_definitions'
    definitions.mkdir()
    for row in cohort:
        path = assets / 'predeclared_starts001' / row['file']
        require(file_sha(path)==row['sha256'] and read_json(path)==row['definition'], 'Predeclared start changed')
        shutil.copy2(path, definitions / path.name)
    scorer = read_json(receipts/'success_fixture_summary.json')
    require(args.scene in scorer['eligible_scenes_from_evaluator_fixtures_only'], 'No qualified scorer')
    sim_identity = read_json(assets/'oracle_simulation_identity001.json')
    sim_identity['simulator_gpu_uuid'] = sim_gpu
    write_json(output/'simulation_identity.json', sim_identity)
    source_commit = subprocess.check_output(
        ['git','-C',str(args.source),'rev-parse','HEAD'], text=True).strip()
    require(source_commit == 'ab790c198fbce33503358efbbd4187ce9a89adf3', 'Wrong DreamZero source revision')
    require(not subprocess.check_output(
        ['git','-C',str(args.source),'status','--porcelain'], text=True).strip(), 'DreamZero source is modified')
    checkpoint = read_json(REPO/'results/dreamzero/checkpoint_identity.json')
    require(all((root/'checkpoint'/name).stat().st_size==row['bytes'] for name,row in checkpoint['files'].items()),
            'Recovered checkpoint size differs from the audited release')
    snapshots = output / 'source_snapshots'
    for name in pins:
        path = snapshots / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, path)
    write_json(output/'protocol.json', dict(
        utc=datetime.now(timezone.utc).isoformat(), scene=args.scene, cohort=cohort,
        policy_outcome_filtering=False, compiled=False, target_slot=0, noise_seed=1140,
        conditions=[f'{mode}_b{size}' for mode in MODES for size in BATCH_SIZES],
        controls_per_episode=450, episodes_per_start=8, official_success_metric=False,
        renderer='frozen_native_render_oracle', gpu_uuids=args.gpu_uuids,
        checkpoint=checkpoint, source_commit=source_commit, source_sha256=pins,
        geometry_sha256=file_sha(geometry), simulation_identity_sha256=file_sha(output/'simulation_identity.json')))
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='8',
               HF_HOME=str(root/'cache/huggingface'), XDG_CACHE_HOME=str(root/'cache'),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    sim_env = dict(env, CUDA_VISIBLE_DEVICES=sim_gpu, OMNI_KIT_ACCEPT_EULA='YES',
                   VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                   PYTHONPATH=f'{root}/sources/sim-evals/src:{REPO}')
    model_env = dict(env, CUDA_VISIBLE_DEVICES=','.join(args.gpu_uuids),
                     PYTHONPATH=f'{args.source.resolve()}:{REPO}')
    verified_rows = []
    progress = dict(status='running', stage='preflight', scene=args.scene, prescribed_starts=len(cohort),
                    success_campaign_started=True, completed_starts=0, rates=rates(verified_rows))

    def mark(stage, **fields):
        progress.update(stage=stage, **fields)
        write_json(output/'progress.json', progress)
        print(stage, fields, flush=True)

    def check_space():
        require(shutil.disk_usage(root).free>=SCRATCH_RESERVE, 'Scratch evidence reserve reached')

    def check_pins():
        check_space()
        require(all(file_sha(REPO/name)==identity for name,identity in pins.items()), 'Pinned source changed')

    def run_episode(block, name, definition, *, oracle='prime', mode=None, size=1, queue=None,
                    index=0, companion=None, manifest=None, worker=None):
        check_pins()
        mark(name, active_start=definition['definition']['index'])
        destination = block / name
        command = [sim_python,'-u','-m','scripts.run_dreamzero_droid_episode',
                   '--scene',str(args.scene),'--seed',str(definition['definition']['seed']),
                   '--gpu-uuid',sim_gpu,'--geometry',str(geometry),'--output',str(destination),
                   '--observation-bank',str(block/'bank'),'--oracle-mode',oracle,
                   '--simulation-identity',str(output/'simulation_identity.json'),
                   '--start-definition',str(definitions/definition['file'])]
        if mode is None:
            command += ['--collect-only']
        else:
            command += ['--queue',str(queue),'--request-start-index',str(index),'--mode',mode,
                        '--batch-size',str(size),'--target-slot','0','--companion',str(companion)]
        if manifest:
            command += ['--oracle-manifest-sha256',manifest]
        log = block/f'{name}.log'
        with process(command, sim_env, log) as child:
            watch(child, log, check_space, companion_worker=worker)
        if mode is None:
            require((destination/'companion_observation.npz').is_file(), 'Companion was not recorded')
            return
        episode = read_json(destination/'episode.json')
        require(episode['steps']==450 and episode['request_end_index']==index+57, 'Incomplete rollout')
        mark(name+'_complete', success=episode['success'])
        return episode['request_end_index']

    @contextmanager
    def worker(block, mode, phase):
        check_pins()
        mark(f'load_{mode}_{phase}')
        directory = block / f'{mode}_{phase}_worker'
        queue = directory / 'queue'
        queue.mkdir(parents=True)
        log = directory / 'worker.log'
        command = [model_python,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
                   '-m','scripts.run_dreamzero_paired_worker','--mode',mode,'--compile','eager',
                   '--model-path',str(root/'checkpoint'),'--tokenizer-path',str(root/'tokenizer'),
                   '--queue',str(queue)]
        with process(command, model_env, log) as child:
            deadline = time.monotonic() + 900
            while not (queue/'ready.json').exists():
                require(child.poll() is None and time.monotonic()<deadline, f'Inference startup failed: {log}')
                time.sleep(2)
            ready = read_json(queue/'ready.json')
            require(ready['rank_count']==2 and ready['mode']==mode and ready['compile']=='eager',
                    'Unexpected worker identity')
            yield child, queue

    def run_both(block, definition, model, mode, phase, companion, index=0, manifest=None):
        child, queue = model
        oracle = 'read-only' if phase=='readonly' else 'prime'
        for size in BATCH_SIZES:
            index = run_episode(block,f'{phase}_{mode}_b{size}',definition,oracle=oracle,mode=mode,size=size,
                                queue=queue,index=index,companion=companion,worker=child,manifest=manifest)
        return index

    def stop_on_signal(signum, _frame):
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM, stop_on_signal)
    mark('cohort_bound')
    try:
        for definition in cohort:
            block = output / 'blocks' / Path(definition['file']).stem
            block.mkdir(parents=True)
            write_json(block/'source_pins.json', pins)
            run_episode(block,'companion',definition)
            companion = block/'companion/companion_observation.npz'
            with worker(block,'native','prime') as model:
                run_both(block,definition,model,'native','prime',companion)
            with worker(block,'invariant','all') as model:
                index = run_both(block,definition,model,'invariant','prime',companion)
                mark('freeze_bank')
                freeze(block/'bank')
                manifest = file_sha(block/'bank/frozen_manifest.json')
                run_both(block,definition,model,'invariant','readonly',companion,index,manifest)
            with worker(block,'native','readonly') as model:
                run_both(block,definition,model,'native','readonly',companion,manifest=manifest)
            write_json(block/'all_episodes_complete.json',dict(frozen_manifest_sha256=manifest))
            mark('independent_audit')
            command = [sim_python,'-u','-m','scripts.audit_dreamzero_droid_pilot','--root',str(block)]
            log = block/'independent_audit.log'
            with process(command, dict(sim_env,CUDA_VISIBLE_DEVICES=''), log) as child:
                watch(child, log, check_space)
            audit = read_json(block/'independent_audit.json')
            row = summarize(block,audit,definition)
            write_json(block/'block_summary.json',row)
            verified_rows.append(row)
            mark('start_audited',completed_starts=len(verified_rows),rates=rates(verified_rows))
        mark('cohort_audited',status='complete')
    except BaseException as error:
        mark(progress['stage'],status='stopped',error=str(error))
        raise


if __name__=='__main__':
    main()
