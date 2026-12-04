"""CPU fixtures for Figure 3. Values generated here are synthetic."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import compare_dreamzero_action_trace as figure


def write_json(path, value):
    path.write_text(json.dumps(value))
    return figure.sha(path.read_bytes())


class ActionTraceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.evidence = self.root / 'evidence'
        self.evidence.mkdir()
        refs = {}
        for mode in figure.MODES:
            (self.root / mode).mkdir()
            artifacts = []
            cases = {}
            for index, (label, (archive_index, batch)) in enumerate(figure.CASES.items()):
                files, ref = self.make_run(mode, index, batch)
                for suffix, digest in files.items():
                    artifacts.append({'path': f'/original/queue/{archive_index:06d}.{suffix}', 'sha256': digest})
                cases[label] = ref
            report = self.evidence / f'{mode}_two_chunk_qualification.json'
            commands = {key: {'exact': key == figure.COMMANDS[1] or mode == 'invariant',
                              'max_abs': .125 if key == figure.COMMANDS[0] and mode == 'native' else 0.}
                        for key in figure.COMMANDS}
            digest = write_json(report, {
                'mode': mode, 'compile': 'eager', 'all_required_checks_pass': True, 'artifacts': artifacts,
                'comparisons': [{'left': 'singleton/chunk0', 'right': 'batch2/chunk0', 'pass': True,
                                 'inputs_exact': True, 'noise_exact': True, 'outputs': commands}],
            })
            refs[mode] = {'qualification_sha256': digest, 'cases': cases}
        write_json(self.evidence / 'figure3_chunk0_reference.json',
                   {'source_revision': figure.SOURCE_REVISION, 'modes': refs})

    def make_run(self, mode, index, batch):
        stem = self.root / mode / f'{index:06d}'
        positions = np.arange(batch, dtype=np.float32)[:, None, None]
        raw_targets = {'state.joint_position': figure.array_digest(positions[:1])}
        request = stem.with_suffix('.request.npz')
        np.savez(request, _reset=True, _target_slot=0, _sample_seeds=np.full(batch, 1140),
                 **{'state.joint_position': positions, 'annotation.language.action_text': ['cube'] * batch})
        joints = np.zeros((batch, 2, 1), dtype=np.float32)
        if mode == 'native' and batch == 2:
            joints[0] = .125
        commands = dict(zip(figure.COMMANDS, (joints, np.ones_like(joints))))
        result = stem.with_suffix('.result.npz')
        np.savez(result, **commands)
        action = np.zeros((3, 2, 2), dtype=np.float32)
        if batch == 2:
            action[:, 0, 1] = [.25, .5, .125] if mode == 'native' else [0., .0625, 0.]
        trace = stem.with_suffix('.action_trace.npz')
        np.savez(trace, step=np.arange(3, dtype=np.int64), timestep=np.asarray([900, 470, 63]), action=action)
        noise = [{'shape': [batch, *shape], 'target_sha256': figure.sha(bytes([i])),
                  'sample_sha256': [figure.sha(bytes([i]))] * batch}
                 for i, shape in enumerate(((1, 3, 3), (2, 2)))]
        meta = {'index': index, 'mode': mode, 'compile': 'eager', 'target_slot': 0,
                'sample_seeds': [1140] * batch, 'finite': True,
                'raw_target_sha256': raw_targets, 'normalized_target_sha256': raw_targets, 'noise': noise,
                'action_trace': {'stage': 'post_action_scheduler_step', 'reset': True, 'scheduler_steps': 3,
                                 'dtype': 'torch.bfloat16', 'sha256': figure.sha(trace.read_bytes())}}
        meta_hash = write_json(stem.with_suffix('.json'), meta)
        files = {'json': meta_hash, 'request.npz': figure.sha(request.read_bytes()),
                 'result.npz': figure.sha(result.read_bytes())}
        ref = {'archive_sha256': files, 'raw_target_sha256': raw_targets, 'normalized_target_sha256': raw_targets,
               'noise': figure.noise_identity(meta, batch),
               'commands': figure.command_fingerprints({k: a[0] for k, a in commands.items()})}
        return files, ref

    def mutate_trace(self, field, value):
        stem = self.root / 'native/000002'
        path = stem.with_suffix('.action_trace.npz')
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        arrays[field] = value
        np.savez(path, **arrays)
        meta_path = stem.with_suffix('.json')
        meta = json.loads(meta_path.read_text())
        meta['action_trace']['sha256'] = figure.sha(path.read_bytes())
        write_json(meta_path, meta)

    def rejected(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            figure.compare(self.root, self.evidence)
        self.assertFalse((self.root / 'figure3.csv').exists())

    def test_actual_trace_length_and_intermediate_maxima(self):
        path = figure.compare(self.root, self.evidence)
        with path.open(newline='') as stream:
            read = list(csv.reader(stream))
        self.assertEqual(read, [['step', 'timestep', 'native_max_abs', 'invariant_max_abs'],
                                ['0', '900', '0.25', '0.0'], ['1', '470', '0.5', '0.0625'],
                                ['2', '63', '0.125', '0.0']])

    def test_trace_repeat_differs(self):
        self.mutate_trace('action', np.ones((3, 2, 2), dtype=np.float32))
        self.rejected('same-condition action-state repeat differs')

    def test_scheduler_timestep_differs(self):
        self.mutate_trace('timestep', np.asarray([900, 471, 63]))
        self.rejected('scheduler timesteps or dtype differ')

    def test_trace_is_short(self):
        self.mutate_trace('step', np.arange(2, dtype=np.int64))
        self.rejected('incomplete or invalid scheduler trace')

    def test_noise_differs(self):
        path = self.root / 'native/000001.json'
        meta = json.loads(path.read_text())
        meta['noise'][1]['target_sha256'] = meta['noise'][1]['sample_sha256'][0] = 'bad'
        write_json(path, meta)
        self.rejected('initial noise differs from archive')

    def test_normalized_input_differs(self):
        path = self.root / 'invariant/000001.json'
        meta = json.loads(path.read_text())
        meta['normalized_target_sha256']['state.joint_position'] = 'bad'
        write_json(path, meta)
        self.rejected('normalized_target_sha256 differs from archive')

    def test_final_commands_differ(self):
        path = self.root / 'native/000001.result.npz'
        with np.load(path, allow_pickle=False) as data:
            commands = dict(data)
        commands[figure.COMMANDS[0]][0] += .25
        np.savez(path, **commands)
        self.rejected('final commands differ from archived replay')

    def test_committed_archive_has_expected_final_joint_delta(self):
        _, reports = figure.read_reference()
        self.assertEqual(reports['native']['outputs'][figure.COMMANDS[0]]['max_abs'], 0.03703993558883667)
        self.assertTrue(reports['invariant']['outputs'][figure.COMMANDS[0]]['exact'])


if __name__ == '__main__':
    unittest.main()
