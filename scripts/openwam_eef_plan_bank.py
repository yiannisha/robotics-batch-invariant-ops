"""Record actual cuRobo EEF plans by exact input within a cold-reset block.

Each new input is planned normally. The bank freezes before repeat episodes;
each subsequent lookup must match an existing input and retained plan bytes.
RoboTwin still executes every plan and renders the resulting live physics.
"""

from functools import wraps
import hashlib
import json
from pathlib import Path
import random
import shutil

import numpy as np
import torch

if __package__:
    from .qualify_simpler_fixed_action_replay import digest
else:
    from qualify_simpler_fixed_action_replay import digest


class PlanBank:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir()
        self.plans = {}
        self.frozen = False
        self.hits = 0
        self.misses = 0

    def install(self, robot):
        if robot.communication_flag:
            raise ValueError('Plan bank requires RoboTwin’s in-process cuRobo controller')
        for arm in ('left', 'right'):
            self._install_arm(getattr(robot, f'{arm}_planner'), arm)

    def _install_arm(self, planner, arm):
        plan = planner.plan_path
        base = planner.robot_origion_pose
        # RoboTwin's pinned controller constructs the collision world from a
        # static table and this base pose. Capture the configuration on every
        # cold setup and reject dynamic changes to the planning world.
        identity = {
            'arm': arm,
            'config_sha256': hashlib.sha256(Path(planner.yml_path).read_bytes()).hexdigest(),
            'base_p': np.asarray(base.p),
            'base_q': np.asarray(base.q),
            'frame_bias': planner.frame_bias,
            'active_joints': list(planner.active_joints_name),
            'all_joints': list(planner.all_joints),
        }

        def reject_world_update(*args, **kwargs):
            raise RuntimeError('Plan bank cannot be used with a mutable collision world')

        planner.motion_gen.update_world = reject_world_update
        planner.motion_gen_batch.update_world = reject_world_update

        @wraps(plan)
        def checked_plan(joints, target, constraint_pose=None, arms_tag=None):
            key = digest(dict(identity, joints=np.asarray(joints), target_p=np.asarray(target.p),
                              target_q=np.asarray(target.q), constraint=constraint_pose,
                              arms_tag=arms_tag))
            if key in self.plans:
                self.hits += 1
                return self._load(key)
            if self.frozen:
                raise RuntimeError(f'Frozen EEF plan bank miss for {arm}: {key}')
            # Make memoization transparent to episode-global RNG state. The
            # solver's own generators are reset by the worker per EEF request.
            python_rng, numpy_rng = random.getstate(), np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    result = plan(joints, target, constraint_pose=constraint_pose, arms_tag=arms_tag)
            finally:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
            if result['status'] == 'Success':
                for name in ('position', 'velocity'):
                    array = result[name]
                    if not isinstance(array, np.ndarray) or array.ndim != 2 or not np.isfinite(array).all():
                        raise ValueError(f'Invalid cuRobo {name} output')
            elif result['status'] != 'Fail' or set(result) != {'status'}:
                raise ValueError(f'Unexpected cuRobo result: {result.keys()}')
            path = self.folder / f'{key}.npz'
            with path.open('xb') as stream:
                np.savez_compressed(stream, **result)
            self.plans[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.misses += 1
            return self._load(key)

        planner.plan_path = checked_plan

    def _load(self, key):
        path = self.folder / f'{key}.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.plans[key]:
            raise RuntimeError(f'Changed retained EEF plan: {path}')
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name].item() if name == 'status' else data[name].copy() for name in data.files}

    def freeze(self):
        if self.frozen or not self.plans:
            raise ValueError('Plan bank must be populated and unfrozen')
        manifest = self.folder / 'manifest.json'
        with manifest.open('x') as stream:
            json.dump({'schema': 'exact_input_curobo_path_v1', 'plans': self.plans,
                       'prime_misses': self.misses, 'prime_hits': self.hits}, stream, indent=2)
            stream.write('\n')
        self.frozen = True
        return self.status()

    def status(self):
        return {'frozen': self.frozen, 'plans': len(self.plans), 'hits': self.hits, 'misses': self.misses}


def instrument_worker(path):
    """Add worker-local start and freeze controls to the frozen RoboTwin template."""
    source = path.read_text()
    shutil.copy2(Path(__file__).resolve(), path.parent / 'openwam_eef_plan_bank.py')
    reset = "                    env.set_instruction(instruction=instruction)\n                    result=capture()"
    close = "                elif req['op'] == 'close':"
    if source.count(reset) != 1 or source.count(close) != 1 or source.count('    sequence = 0') != 1:
        raise ValueError('Unexpected RoboTwin worker template')
    source = source.replace('    sequence = 0', '    sequence = 0\n    plan_bank = None')
    source = source.replace(reset, "                    env.set_instruction(instruction=instruction)\n"
                            "                    from openwam_eef_plan_bank import PlanBank\n"
                            "                    if plan_bank is None:\n"
                            "                        plan_bank = PlanBank(args.output.parent / 'eef_plans')\n"
                            "                    plan_bank.install(env.robot)\n"
                            "                    result=capture()")
    source = source.replace(close, "                elif req['op'] == 'freeze_openwam_plans':\n"
                            "                    result=plan_bank.freeze()\n"
                            "                elif req['op'] == 'openwam_plan_status':\n"
                            "                    result=plan_bank.status()\n" + close)
    compile(source, str(path), 'exec')
    path.write_text(source)
