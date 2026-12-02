"""Bind cached DROID images to physics, controls, optics, lights and USD geometry."""
from __future__ import annotations

import hashlib
import importlib.metadata
from pathlib import Path
import pickle
import platform
import random

import numpy as np
import torch

from scripts.dreamzero_observation_oracle import canonical
from scripts.qualify_dreamzero_droid_reset import flatten


def scalar(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, 'path'):
        return {'asset_path': value.path}
    if hasattr(value, 'GetReal'):
        return [float(value.GetReal()), *map(float, value.GetImaginary())]
    try:
        return [scalar(v) for v in value]
    except TypeError:
        return str(value)


class DroidOracleState:
    def __init__(self, base, scene, simulation_identity):
        import omni.usd
        from pxr import Tf, Usd
        self.base, self.scene = base, scene
        self.stage = omni.usd.get_context().get_stage()
        self.dirty = True
        self.world_sha = None
        self.notice = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self.changed, self.stage)
        import carb
        self.settings = carb.settings.get_settings()
        camera_config = {}
        for name in ('external_cam', 'external_cam_2', 'wrist_cam'):
            c = base.scene[name].cfg
            camera_config[name] = {'width': c.width, 'height': c.height,
                                  'prim_path': c.prim_path, 'data_types': list(c.data_types)}
        self.configuration = {
            'schema': 'droid_full_state_frozen_native_render_v2',
            'scene': scene, 'simulation_identity': simulation_identity,
            'initial_composed_world_sha256': self.world_identity(),
            'camera_config': camera_config, 'physics_dt': base.physics_dt,
            'control_decimation': base.cfg.decimation, 'controls': 450, 'fixed_warmup_controls': 8,
            'python': platform.python_version(),
            'packages': {name: importlib.metadata.version(name) for name in
                         ('torch', 'numpy', 'isaaclab', 'isaacsim', 'warp-lang', 'opencv-python')},
            'source_files': {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                             for name in ('dreamzero_droid_runtime.py', 'dreamzero_droid_oracle_state.py',
                                          'dreamzero_observation_oracle.py', 'run_dreamzero_droid_pairs.py',
                                          'run_dreamzero_droid_episode.py')},
            'scope': 'finite_cached_native_RGBA_map_not_native_RTX_determinism',
            'renderer_controls': self.renderer_controls(),
        }

    def renderer_controls(self):
        keys = ('/rtx/rendermode', '/rtx/post/aa/op', '/rtx/post/dlss/execMode',
                '/rtx/directLighting/enabled', '/rtx/directLighting/sampledLighting/enabled',
                '/rtx/directLighting/sampledLighting/samplesPerPixel', '/rtx/shadows/enabled',
                '/rtx/indirectDiffuse/enabled', '/rtx/ambientOcclusion/enabled', '/rtx/reflections/enabled',
                '/rtx/translucency/enabled', '/rtx/post/histogram/enabled', '/rtx/post/tonemap/op',
                '/rtx/post/tonemap/dither', '/rtx/post/tonemap/exposureTime', '/rtx/post/tonemap/filmIso',
                '/rtx/post/tonemap/fNumber', '/rtx/post/motionblur/enabled', '/rtx/post/tvNoise/enabled',
                '/rtx/sceneDb/ambientLightIntensity', '/rtx/sceneDb/ambientLightColor',
                '/rtx/directLighting/sampledLighting/denoisingTechnique',
                '/rtx/directLighting/domeLight/denoisingTechnique', '/rtx/domeLight/upperLowerStrategy')
        return {key: scalar(self.settings.get(key)) for key in keys}

    def changed(self, notice, sender):
        paths = list(notice.GetResyncedPaths()) + list(notice.GetChangedInfoOnlyPaths())
        if any(str(p).startswith('/World') for p in paths):
            self.dirty = True

    def world_identity(self):
        if self.dirty:
            from pxr import Sdf, Usd
            # A direct Flatten preserves instance geometry in root prototypes
            # with process-dependent names. Expand instances on a detached
            # stage before hashing, retaining every mesh/collider/material and
            # the original instance layout rather than dropping prototype IDs.
            layout = [(str(p.GetPath()), p.IsInstanceable()) for p in self.stage.Traverse()
                      if str(p.GetPath()).startswith('/World') and p.IsInstanceable()]
            expanded = Usd.Stage.Open(self.stage.Flatten())
            for _ in range(20):
                instances = [p for p in expanded.Traverse() if p.IsInstance()]
                if not instances:
                    break
                for prim in instances:
                    prim.SetInstanceable(False)
            else:
                raise RuntimeError('Could not expand all USD instance geometry')
            flat = expanded.Flatten()
            layer = Sdf.Layer.CreateAnonymous()
            assert Sdf.CopySpec(flat, '/World', layer, '/World')
            layer.customLayerData = {'source_instance_layout': canonical(sorted(layout)).decode()}
            self.world_layer_bytes = layer.ExportToString().encode()
            assert b'/Flattened_Prototype_' not in self.world_layer_bytes, 'Unbound prototype geometry'
            self.world_sha = hashlib.sha256(self.world_layer_bytes).hexdigest()
            self.dirty = False
        return self.world_sha

    def arrays(self, control_step, seed):
        from pxr import UsdGeom
        b = self.base
        arrays = {'physics/' + k: v for k, v in flatten(b.scene.get_state()).items()}
        arrays.update(control_step=np.asarray(control_step, dtype=np.int64),
                      seed=np.asarray(seed, dtype=np.int64),
                      world_configuration_sha256=np.frombuffer(bytes.fromhex(self.world_identity()), dtype=np.uint8),
                      episode_length_buf=b.episode_length_buf.detach().cpu().numpy().copy())
        for name in ('action', 'prev_action'):
            value = getattr(b.action_manager, name)
            arrays['controller/manager/' + name] = value.detach().cpu().numpy().copy()
        for name, term in b.action_manager._terms.items():
            for key, value in vars(term).items():
                if torch.is_tensor(value):
                    arrays[f'controller/{name}/{key}'] = value.detach().cpu().numpy().copy()
        for name, asset in b.scene.articulations.items():
            for actuator_name, actuator in asset.actuators.items():
                for key, value in vars(actuator).items():
                    if torch.is_tensor(value):
                        arrays[f'actuator/{name}/{actuator_name}/{key}'] = value.detach().cpu().numpy().copy()
        for name in ('external_cam', 'external_cam_2', 'wrist_cam'):
            camera = b.scene[name]
            for key in ('pos_w', 'quat_w_world', 'intrinsic_matrices'):
                arrays[f'camera/{name}/{key}'] = getattr(camera.data, key).detach().cpu().numpy().copy()
        cache = UsdGeom.XformCache()
        lights = {}
        for prim in self.stage.Traverse():
            if str(prim.GetTypeName()).endswith('Light'):
                lights[str(prim.GetPath())] = {
                    'type': prim.GetTypeName(),
                    'world_matrix': np.asarray(cache.GetLocalToWorldTransform(prim)).tolist(),
                    'inputs': {str(attr.GetName()): scalar(attr.Get()) for attr in prim.GetAttributes()
                               if str(attr.GetName()).startswith('inputs:')},
                }
        arrays['light_state'] = np.frombuffer(canonical(lights), dtype=np.uint8)
        arrays['renderer_controls'] = np.frombuffer(canonical(self.renderer_controls()), dtype=np.uint8)
        arrays['rng/torch_cpu'] = torch.get_rng_state().numpy().copy()
        arrays['rng/torch_cuda'] = torch.cuda.get_rng_state(b.device).cpu().numpy().copy()
        arrays['rng/numpy'] = np.frombuffer(pickle.dumps(np.random.get_state(), protocol=4), dtype=np.uint8)
        arrays['rng/python'] = np.frombuffer(pickle.dumps(random.getstate(), protocol=4), dtype=np.uint8)
        return arrays
