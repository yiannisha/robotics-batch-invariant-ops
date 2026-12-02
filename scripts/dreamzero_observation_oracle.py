"""Finite, condition-blind observation oracle for controlled DROID evaluations.

This canonicalizes genuine rendered camera samples at exactly matching full
state keys. It does not make native RTX deterministic. Read-only evaluation
rejects every missing state, changed configuration, or corrupted artifact.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import os

import numpy as np


CAMERAS = ('external_cam', 'external_cam_2', 'wrist_cam')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def array_identity(value):
    a = np.ascontiguousarray(value)
    assert not a.dtype.hasobject
    if a.dtype.kind in 'fc':
        assert np.isfinite(a).all()
    header = canonical({'shape': list(a.shape), 'dtype': str(a.dtype)})
    return hashlib.sha256(header + a.tobytes()).hexdigest()


def state_key(configuration_sha256, arrays):
    identities = {name: array_identity(value) for name, value in sorted(arrays.items())}
    return hashlib.sha256(canonical({'configuration': configuration_sha256, 'arrays': identities})).hexdigest(), identities


class OracleMiss(RuntimeError):
    pass


class FrozenObservationOracle:
    def __init__(self, directory, configuration, mode, expected_manifest_sha256=None):
        assert mode in ('prime', 'read-only')
        # Experimental labels belong in an episode receipt, never the sensor key.
        forbidden = {'policy', 'policy_mode', 'condition', 'checkpoint', 'model_mode'}
        assert not forbidden.intersection(configuration)
        configuration = json.loads(canonical(configuration))
        self.directory = Path(directory)
        self.mode = mode
        self.configuration_sha256 = hashlib.sha256(canonical(configuration)).hexdigest()
        header = {'schema': 'dreamzero_frozen_render_oracle_v1', 'configuration': configuration,
                  'configuration_sha256': self.configuration_sha256,
                  'scope': 'finite_cached_render_configuration_not_native_RTX_determinism'}
        if mode == 'prime':
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / 'objects').mkdir(exist_ok=True)
            if not (self.directory / 'configuration.json').exists():
                with (self.directory / 'configuration.json').open('xb') as f:
                    f.write(canonical(header))
        actual = json.loads((self.directory / 'configuration.json').read_text())
        assert actual == header, 'Observation configuration changed; do not reuse this bank'
        manifest = self.directory / 'frozen_manifest.json'
        self.manifest = json.loads(manifest.read_text()) if manifest.exists() else None
        if mode == 'read-only':
            assert expected_manifest_sha256 is not None, 'Bind read-only runs to the frozen manifest digest'
            assert file_sha(manifest) == expected_manifest_sha256, 'Frozen manifest identity changed'
            assert self.manifest is not None and self.manifest['frozen']
            assert self.manifest['configuration_sha256'] == self.configuration_sha256
        else:
            assert self.manifest is None, 'Cannot prime a frozen observation bank'

    def lookup(self, arrays, images=None):
        key, identities = state_key(self.configuration_sha256, arrays)
        data_path = self.directory / 'objects' / f'{key}.npz'
        meta_path = self.directory / 'objects' / f'{key}.json'
        if self.mode == 'read-only':
            if key not in self.manifest['entries']:
                raise OracleMiss(f'Frozen observation bank misses full state: {key}')
            expected = self.manifest['entries'][key]
            assert file_sha(data_path) == expected['npz_sha256'], 'Corrupt cached observation'
            assert file_sha(meta_path) == expected['metadata_sha256'], 'Corrupt cached state binding'
        else:
            with (self.directory / 'writer.lock').open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                assert not (self.directory / 'frozen_manifest.json').exists(), 'Bank froze during priming'
                if not meta_path.exists():
                    assert not data_path.exists(), 'Incomplete prior cache write; preserve and audit it'
                    assert images is not None and set(images) == set(CAMERAS)
                    images = {k: np.ascontiguousarray(v) for k, v in images.items()}
                    assert all(v.dtype == np.uint8 and v.ndim == 4 and v.shape[0] == 1 and
                               v.shape[-1] in (3, 4) for v in images.values())
                    temporary = self.directory / 'objects' / f'{key}.{os.getpid()}.tmp.npz'
                    np.savez_compressed(temporary, **{'input/' + k: v for k, v in arrays.items()},
                        **{'camera/' + k: v for k, v in images.items()})
                    temporary.replace(data_path)
                    meta = {'key': key, 'configuration_sha256': self.configuration_sha256,
                            'input_identities': identities, 'npz_sha256': file_sha(data_path),
                            'camera_identities': {k: array_identity(v) for k, v in images.items()},
                            'source': 'first_genuine_render_at_this_exact_full_state',
                            'policy_or_condition_in_key': False}
                    with meta_path.open('xb') as f:
                        f.write(canonical(meta))
        meta = json.loads(meta_path.read_text())
        assert meta['key'] == key and meta['input_identities'] == identities
        assert meta['configuration_sha256'] == self.configuration_sha256
        assert file_sha(data_path) == meta['npz_sha256']
        with np.load(data_path, allow_pickle=False) as d:
            actual_inputs = {k.removeprefix('input/'): d[k] for k in d.files if k.startswith('input/')}
            recomputed, _ = state_key(self.configuration_sha256, actual_inputs)
            assert recomputed == key, 'Cached physics/camera state does not bind the image'
            result = {k: d['camera/' + k].copy() for k in CAMERAS}
        assert {k: array_identity(v) for k, v in result.items()} == meta['camera_identities']
        return result, {'key': key, 'npz_sha256': meta['npz_sha256'],
                        'camera_identities': meta['camera_identities'], 'mode': self.mode}


def freeze(directory):
    directory = Path(directory)
    with (directory / 'writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert not (directory / 'frozen_manifest.json').exists()
        config = json.loads((directory / 'configuration.json').read_text())
        entries = {}
        for path in sorted((directory / 'objects').glob('*.json')):
            m = json.loads(path.read_text())
            key = path.stem
            data = path.with_suffix('.npz')
            assert m['key'] == key and m['configuration_sha256'] == config['configuration_sha256']
            assert file_sha(data) == m['npz_sha256']
            with np.load(data, allow_pickle=False) as d:
                arrays = {k.removeprefix('input/'): d[k] for k in d.files if k.startswith('input/')}
                computed, identities = state_key(config['configuration_sha256'], arrays)
                assert computed == key and identities == m['input_identities']
                assert {k: array_identity(d['camera/' + k]) for k in CAMERAS} == m['camera_identities']
            entries[key] = {'npz_sha256': m['npz_sha256'], 'metadata_sha256': file_sha(path),
                            'bytes': data.stat().st_size}
        assert entries
        assert len(list((directory / 'objects').glob('*.npz'))) == len(entries), 'Incomplete cache entries'
        manifest = {'schema': config['schema'], 'configuration_sha256': config['configuration_sha256'],
                    'frozen': True, 'entries': entries,
                    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    'native_RTX_determinism_claimed': False}
        with (directory / 'frozen_manifest.json').open('xb') as f:
            f.write(canonical(manifest))
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=('freeze',))
    p.add_argument('--directory', type=Path, required=True)
    args = p.parse_args()
    result = freeze(args.directory)
    print('OBSERVATION_BANK_FROZEN', len(result['entries']))
