"""Observation-oracle semantic controls: changed state never receives old images."""
import hashlib
import json

import numpy as np
import pytest

from scripts.dreamzero_observation_oracle import (
    CAMERAS, FrozenObservationOracle, OracleMiss, file_sha, freeze,
)


def sample():
    arrays = {name: np.asarray([0.], dtype=np.float32) for name in
              ('physics/object', 'controller/target', 'camera/pose', 'camera/intrinsics', 'lights', 'renderer')}
    arrays['control_step'] = np.asarray(0, dtype=np.int64)
    images = {name: np.arange(80, dtype=np.uint8).reshape(1, 4, 5, 4) for name in CAMERAS}
    return arrays, images


def frozen(tmp_path):
    cfg = {'simulation_identity': 'fixed_fixture', 'renderer': 'genuine_first_render'}
    arrays, images = sample()
    writer = FrozenObservationOracle(tmp_path, cfg, 'prime')
    writer.lookup(arrays, images)
    freeze(tmp_path)
    reader = FrozenObservationOracle(tmp_path, cfg, 'read-only', file_sha(tmp_path / 'frozen_manifest.json'))
    return reader, arrays, images, cfg


def test_read_only_returns_exact_genuine_images_without_writing(tmp_path):
    reader, arrays, images, _ = frozen(tmp_path)
    before = {str(p.relative_to(tmp_path)): file_sha(p) for p in tmp_path.rglob('*') if p.is_file()}
    result, _ = reader.lookup(arrays)
    assert all(result[k].tobytes() == images[k].tobytes() for k in CAMERAS)
    after = {str(p.relative_to(tmp_path)): file_sha(p) for p in tmp_path.rglob('*') if p.is_file()}
    assert before == after


@pytest.mark.parametrize('field', ('physics/object', 'controller/target', 'camera/pose',
                                  'camera/intrinsics', 'lights', 'renderer', 'control_step'))
def test_even_one_ulp_or_step_change_is_a_miss(tmp_path, field):
    reader, arrays, _, _ = frozen(tmp_path)
    if field == 'control_step':
        arrays[field] = arrays[field] + 1
    else:
        arrays[field] = np.nextafter(arrays[field], np.float32(1.))
    with pytest.raises(OracleMiss):
        reader.lookup(arrays)


def test_changed_configuration_and_condition_keys_are_rejected(tmp_path):
    _, _, _, cfg = frozen(tmp_path)
    with pytest.raises(AssertionError):
        FrozenObservationOracle(tmp_path, dict(cfg, renderer='changed'), 'read-only',
                                file_sha(tmp_path / 'frozen_manifest.json'))
    with pytest.raises(AssertionError):
        FrozenObservationOracle(tmp_path, dict(cfg, condition='native'), 'prime')
    with pytest.raises(AssertionError):
        FrozenObservationOracle(tmp_path, cfg, 'prime')


def test_corrupt_image_and_changed_frozen_manifest_are_rejected(tmp_path):
    reader, arrays, _, cfg = frozen(tmp_path)
    data = next((tmp_path / 'objects').glob('*.npz'))
    with data.open('ab') as f:
        f.write(b'corrupt')
    with pytest.raises(AssertionError):
        reader.lookup(arrays)
    digest = file_sha(tmp_path / 'frozen_manifest.json')
    (tmp_path / 'frozen_manifest.json').write_text('{}')
    with pytest.raises(AssertionError):
        FrozenObservationOracle(tmp_path, cfg, 'read-only', digest)
