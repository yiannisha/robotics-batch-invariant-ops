"""Separate render-only nondeterminism from unchanged DROID physics/cameras."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.dreamzero_droid_runtime import boot
from scripts.qualify_dreamzero_droid_reset import array_hash, flatten


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, default=8)
    p.add_argument('--schema-only', action='store_true')
    p.add_argument('--reset-only', action='store_true')
    p.add_argument('--denoiser-only', action='store_true')
    p.add_argument('--capture-only', action='store_true')
    p.add_argument('--pathtracing-only', action='store_true')
    p.add_argument('--pt-reset-only', action='store_true')
    p.add_argument('--low-resolution', action='store_true')
    p.add_argument('--usd-delegate', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    app, env = boot(1, 42, a.gpu_uuid, camera_resolution=(320, 180) if a.low_resolution else None,
                    use_fabric=not a.usd_delegate)
    env.reset(seed=42)
    env.reset(seed=42)
    base = env.unwrapped
    import carb
    settings = carb.settings.get_settings()
    keys = ['/rtx/post/tonemap/dither', '/rtx/post/aa/op', '/rtx/shadows/enabled',
            '/rtx/shadows/constantSeed', '/rtx/raytracing/caustics/enabled',
            '/rtx/raytracing/caustics/useFrameSeed', '/rtx/translucency/enabled',
            '/rtx/translucency/randomisedSamplingScale', '/rtx/raytracing/subpixel/uniformSubpixelJittering',
            '/rtx/directLighting/sampledLighting/enabled', '/rtx/indirectDiffuse/enabled',
            '/rtx/ambientOcclusion/enabled', '/rtx/reflections/enabled',
            '/rtx/post/tvNoise/enabled', '/rtx/raytracing/fractionalCutoutOpacity',
            '/rtx/raytracing/subpixel/filterRadius', '/rtx/raytracing/subpixel/mode',
            '/rtx/rendermode', '/rtx/renderMode', '/persistent/rtx/modes/rt2/enabled',
            '/persistent/rtx/modes/rt/enabled', '/rtx/rtpt/cached/enabled',
            '/rtx/directLighting/sampledLighting/irradiance/denoiser/enabled',
            '/rtx/post/histogram/enabled', '/rtx/post/aa/autoExposureMode', '/rtx/post/motionblur/enabled',
            '/rtx/directLighting/sampledLighting/denoisingTechnique',
            '/rtx/directLighting/domeLight/denoisingTechnique', '/rtx/domeLight/upperLowerStrategy']
    modes = [('baseline', {}), ('no_tonemap_dither', {'/rtx/post/tonemap/dither': 0.}),
        ('constant_sampling', {'/rtx/shadows/constantSeed': True,
          '/rtx/raytracing/caustics/enabled': False, '/rtx/raytracing/caustics/useFrameSeed': False,
          '/rtx/translucency/randomisedSamplingScale': 0., '/rtx/translucency/sampleRoughness': False,
          '/rtx/post/tvNoise/enabled': False, '/rtx/raytracing/fractionalCutoutOpacity': False}),
        ('analytic_direct', {'/persistent/rtx/modes/rt2/enabled': False,
             '/persistent/rtx/modes/rt/enabled': True, '/rtx/rendermode': 'RaytracedLighting',
             '/rtx/directLighting/sampledLighting/enabled': False,
             '/rtx/directLighting/sampledLighting/ris/enabled': False,
             '/rtx/directLighting/sampledLighting/ris/enableSpatioTemporalRis': False,
             '/rtx/directLighting/sampledLighting/irradiance/denoiser/enabled': False,
             '/rtx/shadows/denoiser/enable': False}),
        ('pixel_center', {'/rtx/raytracing/subpixel/filterRadius': 0.,
                          '/rtx/raytracing/subpixel/mode': 0,
                          '/rtx/raytracing/subpixel/uniformSubpixelJittering': False}),
        ('official_visual_test_settings', {
            '/rtx-transient/resourcemanager/enableTextureStreaming': False,
            '/rtx-transient/directLighting/sampledLighting/enforced': False,
            '/rtx/directLighting/sampledLighting/autoEnable': False,
            '/rtx/directLighting/sampledLighting/enabled': False,
            '/rtx/newDenoiser/enabled': False,
            '/rtx/pathtracing/lightcache/cached/enabled': False,
            '/rtx/raytracing/lightcache/spatialCache/enabled': False,
            '/rtx/materialDb/syncLoads': True,
            '/rtx/hydra/materialSyncLoads': True,
            '/ngx/enabled': False}),
        ('no_auto_exposure', {'/rtx/post/histogram/enabled': False,
            '/rtx/post/aa/autoExposureMode': 0, '/rtx/post/motionblur/enabled': False,
            '/rtx/post/lensFlares/enabled': False}),
        ('point_light_scene', {'/rtx/directLighting/sampledLighting/enabled': False}),
        ('schema_explicit', {}), ('reset_accumulation', {}),
        ('no_light_denoiser', {'/rtx/directLighting/sampledLighting/denoisingTechnique': 0,
            '/rtx/directLighting/domeLight/denoisingTechnique': 0,
            '/rtx/directLighting/sampledLighting/ris/historyLength': 0,
            '/rtx/domeLight/upperLowerStrategy': 4}),
        ('fixed_capture_frame', {}), ('pathtracing_capture', {}), ('pathtracing_reset', {})]
    if a.schema_only:
        modes = [(label, values) for label, values in modes if label in ('baseline', 'schema_explicit')]
    if a.reset_only:
        modes = [(label, values) for label, values in modes if label in ('baseline', 'reset_accumulation')]
    if a.denoiser_only:
        modes = [(label, values) for label, values in modes if label in ('baseline', 'no_light_denoiser')]
    if a.capture_only:
        modes = [(label, values) for label, values in modes if label in ('baseline', 'no_light_denoiser', 'fixed_capture_frame')]
    if a.pathtracing_only:
        modes = [(label, values) for label, values in modes if label in ('baseline', 'pathtracing_capture')]
    if a.pt_reset_only:
        modes = [(label, values) for label, values in modes if label in ('baseline', 'pathtracing_reset')]
    report = {'physics_before': {k: array_hash(v) for k, v in flatten(base.scene.get_state()).items()},
              'settings_before': {k: settings.get(k) for k in keys}, 'modes': []}
    for label, changes in modes:
        applied = {}
        if label == 'schema_explicit':
            import omni.usd
            from pxr import Sdf
            stage = omni.usd.get_context().get_stage()
            values = {
                'omni:rtx:post:aa:op': 'off',
                'omni:rtx:directLighting:sampledLighting:enabled': False,
                'omni:rtx:directLighting:sampledLighting:autoEnable': False,
                'omni:rtx:directLighting:sampledLighting:denoisingTechnique': 'None',
                'omni:rtx:directLighting:domeLight:denoisingTechnique': 'None',
                'omni:rtx:lights:dome:samplingStrategy': 'approximatedImageBasedLighting',
                'omni:rtx:shadows:enabled': False,
                'omni:rtx:ambientOcclusion:enabled': False,
                'omni:rtx:post:tonemap:dither': 0.,
                'omni:rtx:autoExposure:enabled': False,
                'omni:rtx:material:db:syncLoads': True,
                'omni:rtx:scene:hydra:materialSyncLoads': True,
            }
            for key in ('external_cam', 'external_cam_2', 'wrist_cam'):
                for path in base.scene[key].render_product_paths:
                    prim = stage.GetPrimAtPath(path)
                    assert prim.IsValid(), path
                    schemas = list(prim.GetAppliedSchemas())
                    for schema in ('OmniRtxSettingsCommonAPI_1', 'OmniRtxSettingsCommonAdvancedAPI_1',
                                   'OmniRtxSettingsRtAPI_1', 'OmniRtxSettingsRtAdvancedAPI_1',
                                   'OmniRtxCameraAutoExposureAPI_1', 'OmniRtxPostTonemapAPI_1',
                                   'OmniRtxDebugSettingsAPI_1', 'OmniRtxPostDebugSettingsAPI_1'):
                        if schema not in schemas:
                            schemas.append(schema)
                    prim.SetMetadata('apiSchemas', Sdf.TokenListOp.CreateExplicit(schemas))
                    before = {}
                    for name, value in values.items():
                        attr = prim.GetAttribute(name)
                        before[name] = attr.Get() if attr else None
                        if not attr:
                            kind = Sdf.ValueTypeNames.Token if isinstance(value, str) else (
                                Sdf.ValueTypeNames.Bool if isinstance(value, bool) else Sdf.ValueTypeNames.Float)
                            attr = prim.CreateAttribute(name, kind)
                        attr.Set(value)
                    applied[path] = {'before': before, 'after': values}
        if label == 'point_light_scene':
            import omni.usd
            from pxr import UsdLux, Sdf
            stage = omni.usd.get_context().get_stage()
            for prim in stage.Traverse():
                if prim.IsA(UsdLux.DomeLight):
                    for name in ('inputs:diffuse', 'inputs:specular'):
                        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(0.)
                elif prim.IsA(UsdLux.SphereLight):
                    prim.CreateAttribute('inputs:radius', Sdf.ValueTypeNames.Float).Set(0.)
                    prim.CreateAttribute('inputs:treatAsPoint', Sdf.ValueTypeNames.Bool).Set(True)
        if label in ('fixed_capture_frame', 'pathtracing_capture', 'pathtracing_reset'):
            import omni.renderer_capture
            omni.renderer_capture.acquire_renderer_capture_interface().set_capture_sync(True)
            settings.set('/app/asyncRendering', False)
            settings.set('/rtx-transient/resetPtAccumOnlyWhenExternalFrameCounterChanges', label != 'pathtracing_reset')
        if label in ('pathtracing_capture', 'pathtracing_reset'):
            import omni.replicator.core as rep
            rep.settings.set_render_pathtraced(samples_per_pixel=16)
            settings.set('/rtx/pathtracing/spp', 16)
            settings.set('/rtx/pathtracing/totalSpp', 16)
            settings.set('/rtx/pathtracing/optixDenoiser/enabled', False)
        for k, v in changes.items():
            if settings.get(k) is not None:
                settings.set(k, v)
                applied[k] = settings.get(k)
        rows, images = [], {}
        for frame in range(a.frames):
            if label in ('reset_accumulation', 'fixed_capture_frame', 'pathtracing_capture', 'pathtracing_reset'):
                import omni.usd
                omni.usd.get_context().reset_renderer_accumulation()
            if label in ('fixed_capture_frame', 'pathtracing_capture'):
                import omni.kit.app
                import carb.events
                settings.set_int('/rtx/externalFrameCounter', 1)
                settings.set_int('/rtx/externalFrameCounter', 0)
                bus = omni.kit.app.get_app().get_message_bus_event_stream()
                for event in ('omni.rtx.ForceResetAccumulation', 'omni.rtx.ForceResetAccumulation:immediate'):
                    bus.dispatch(carb.events.type_from_string(event))
            base.sim.render()
            if label in ('fixed_capture_frame', 'pathtracing_capture', 'pathtracing_reset'):
                for _ in range(3):
                    base.sim.render()
            row = {}
            for k in ('external_cam', 'external_cam_2', 'wrist_cam'):
                camera = base.scene[k]
                camera.update(0., force_recompute=True)
                value = camera.data.output['rgb'][0, ..., :3].detach().cpu().numpy().copy()
                row[k] = {'rgb': array_hash(value),
                          'position': array_hash(camera.data.pos_w.detach().cpu().numpy()),
                          'quaternion': array_hash(camera.data.quat_w_world.detach().cpu().numpy())}
                images.setdefault(k, []).append(value)
            rows.append(row)
        changes = {}
        for k, values in images.items():
            errors = [int(np.count_nonzero(x != values[-1])) for x in values]
            changes[k] = {'different_values_vs_last': errors,
                          'last_two_equal': errors[-2] == 0}
        report['modes'].append({'mode': label, 'applied': applied, 'settings_after': {k: settings.get(k) for k in keys},
                                'frames': rows, 'comparisons': changes})
        np.savez_compressed(a.output / f'{label}.npz', **{k: np.stack(v) for k, v in images.items()})
        print('RENDER_MODE', label, changes, flush=True)
    report['physics_after'] = {k: array_hash(v) for k, v in flatten(base.scene.get_state()).items()}
    (a.output / 'probe.json').write_text(json.dumps(report, indent=2)+'\n')
    env.close()
    app.close()


if __name__ == '__main__':
    main()
