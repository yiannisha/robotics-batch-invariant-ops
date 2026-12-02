"""DROID simulator boot with explicit CUDA/Vulkan UUID agreement."""
from __future__ import annotations

import os
import subprocess


def boot(scene, seed, gpu_uuid, renderer="no-temporal", defer_timeout=False, camera_resolution=None, use_fabric=True):
    import torch
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    matches = [int(x.split(",")[0]) for x in devices.splitlines() if x.split(",")[1].strip() == gpu_uuid]
    assert len(matches) == 1
    physical = matches[0]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        assert visible == gpu_uuid, "Expose exactly the requested UUID or leave CUDA visibility unset"
    logical = 0 if visible else physical
    torch.cuda.set_device(logical)
    assert str(torch.cuda.get_device_properties(logical).uuid) in (gpu_uuid, gpu_uuid.removeprefix("GPU-"))
    import warp
    warp.init()
    from isaaclab.app import AppLauncher

    class PhysicalGraphicsAppLauncher(AppLauncher):
        def _create_app(self):
            # Graphics ordinals remain physical even when CUDA ordinals are
            # remapped. Physics tensor operations use the CUDA logical ordinal.
            self._sim_app_config["active_gpu"] = physical
            self._sim_app_config["physics_gpu"] = logical
            super()._create_app()

    device = f"cuda:{logical}"
    kit_args = f"--/renderer/multiGpu/enabled=false --/renderer/activeGpu={physical} --/app/settings/persistent=false"
    if not use_fabric:
        kit_args += " --/app/useFabricSceneDelegate=false --/rtx/hydra/readTransformsFromFabricInRenderDelegate=false"
    app = PhysicalGraphicsAppLauncher(headless=True, enable_cameras=True, device=device,
        kit_args=kit_args).app
    import gymnasium as gym
    import sim_evals.environments  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    cfg = parse_env_cfg("DROID", device=device, num_envs=1, use_fabric=use_fabric)
    cfg.set_scene(scene)
    cfg.seed = seed
    if camera_resolution is not None:
        for name in ('external_cam', 'external_cam_2', 'wrist_cam'):
            camera = getattr(cfg.scene, name)
            camera.width, camera.height = camera_resolution
    if defer_timeout:
        # The outer runner still executes exactly the official 450 controls.
        # Defer automatic reset one control so the terminal physical state and
        # images can be recorded before the environment replaces them.
        cfg.episode_length_s = 30. + 1. / 15.
    if renderer == "no-temporal":
        cfg.sim.render.antialiasing_mode = "Off"
        cfg.sim.render.enable_dlssg = False
        cfg.sim.render.enable_dl_denoiser = False
        cfg.sim.render.enable_reflections = False
        cfg.sim.render.enable_global_illumination = False
        cfg.sim.render.enable_ambient_occlusion = False
        cfg.sim.render.enable_shadows = False
        cfg.sim.render.samples_per_pixel = 1
        cfg.sim.render.carb_settings = {
            "/rtx/directLighting/sampledLighting/enabled": False,
        }
    elif renderer == "native":
        # Make the selected native renderer independent of settings left by
        # exploratory GUI/probe processes. Keep the released camera geometry.
        cfg.sim.render.antialiasing_mode = "DLSS"
        cfg.sim.render.enable_dlssg = False
        cfg.sim.render.enable_reflections = False
        cfg.sim.render.enable_global_illumination = False
        cfg.sim.render.enable_ambient_occlusion = False
        cfg.sim.render.enable_shadows = True
        cfg.sim.render.samples_per_pixel = 1
    else:
        raise ValueError(renderer)
    env = gym.make("DROID", cfg=cfg)
    return app, env
