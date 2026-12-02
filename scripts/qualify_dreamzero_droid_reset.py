"""Cold-process DROID fixed-action qualification; never runs a neural policy.

Run each replicate in a NEW process, then compare the resulting NPZ/JSON files.
The official DROID environment has no success predicate: this script makes no
success claim. Render and physics identities are reported separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch


def array_hash(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.shape, str(value.dtype))).encode() + value.tobytes()).hexdigest()


def flatten(tree, prefix=""):
    out = {}
    for key, value in sorted(tree.items()):
        name = prefix + key
        if isinstance(value, dict):
            out.update(flatten(value, name + "/"))
        else:
            out[name] = value.detach().cpu().numpy().copy()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scene", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=450)
    p.add_argument("--actions", type=Path, help="Historical native trajectory JSON; hold final action after its end")
    p.add_argument("--renderer", choices=("native", "no-temporal"), default="native")
    p.add_argument("--gpu-uuid", required=True, help="Resolve physical ordinal for CUDA/Vulkan agreement")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    # Omniverse uses physical Vulkan ordinals. Hiding CUDA devices can make
    # every graphics adapter fail CUDA interoperability. Resolve the requested
    # UUID and use that same physical ordinal throughout; do not initialize a
    # context on the default GPU first.
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Launch without CUDA_VISIBLE_DEVICES; use --gpu-uuid for CUDA/Vulkan agreement")
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    matches = [int(line.split(",")[0]) for line in devices.splitlines() if line.split(",")[1].strip() == a.gpu_uuid]
    assert len(matches) == 1, (a.gpu_uuid, devices)
    ordinal = matches[0]
    torch.cuda.set_device(ordinal)
    assert str(torch.cuda.get_device_properties(ordinal).uuid) in (a.gpu_uuid, a.gpu_uuid.removeprefix("GPU-"))
    import warp
    warp.init()
    from isaaclab.app import AppLauncher
    device = f"cuda:{ordinal}"
    extra = f"--/renderer/multiGpu/enabled=false --/renderer/activeGpu={ordinal}"
    app = AppLauncher(headless=True, enable_cameras=True, device=device, kit_args=extra).app
    import carb
    import gymnasium as gym
    import sim_evals.environments  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    if a.renderer == "no-temporal":
        settings = carb.settings.get_settings()
        for key, value in {
            "/rtx/post/aa/op": 0,
            "/rtx-transient/dlssg/enabled": False,
            "/rtx/dlss/enabled": False,
            "/rtx/raytracing/denoising/enabled": False,
            "/rtx/ambientOcclusion/enabled": False,
            "/rtx/indirectDiffuse/enabled": False,
        }.items():
            settings.set(key, value)
    cfg = parse_env_cfg("DROID", device=device, num_envs=1, use_fabric=True)
    if a.renderer == "no-temporal":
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
            "/rtx/raytracing/denoising/enabled": False,
            "/rtx/post/tonemap/dither": 0.0,
        }
    cfg.set_scene(a.scene)
    cfg.seed = a.seed
    env = gym.make("DROID", cfg=cfg)
    base = env.unwrapped
    obs, _ = env.reset(seed=a.seed)
    obs, _ = env.reset(seed=a.seed)
    # Identical fixed warmup count on every cold process, including rendering.
    initial_q = obs["policy"]["arm_joint_pos"].detach().cpu().numpy().reshape(7)
    hold = np.concatenate([initial_q, [0.0]]).astype(np.float32)
    for _ in range(8):
        obs, *_ = env.step(torch.tensor(hold, device=base.device)[None])
    base.episode_length_buf.zero_()
    actions = None
    if a.actions:
        actions = np.asarray([x["action"] for x in json.loads(a.actions.read_text())["trajectory"]], dtype=np.float32)
        assert actions.ndim == 2 and actions.shape[1] == 8 and len(actions)
    records, state_arrays, camera_arrays = [], {}, {}
    initial_state = flatten(base.scene.get_state())
    for key, value in initial_state.items():
        state_arrays["initial/" + key] = value
    for step in range(a.steps):
        state = flatten(base.scene.get_state())
        state_hashes = {key: array_hash(value) for key, value in state.items()}
        cameras = {}
        for key in ("external_cam", "external_cam_2", "wrist_cam"):
            image = obs["policy"][key][0, ..., :3].detach().cpu().numpy().copy()
            cameras[key] = array_hash(image)
            if step % 8 == 0:
                import cv2
                camera_arrays.setdefault(key, []).append(cv2.resize(image, (320, 180)))
        for key, value in state.items():
            state_arrays.setdefault("frames/" + key, []).append(value)
        action = hold if actions is None else actions[min(step, len(actions) - 1)]
        records.append({"step": step, "state": state_hashes, "cameras": cameras, "action": array_hash(action)})
        obs, reward, term, trunc, _ = env.step(torch.tensor(action, device=base.device)[None])
        if bool(term.item()):
            raise RuntimeError("Unexpected non-timeout termination in official environment")
        if bool(trunc.item()) and step != a.steps - 1:
            raise RuntimeError(f"Premature timeout at {step}")
        if step % 50 == 0:
            print("FIXED_ACTION_STEP", step, flush=True)
    final_state = flatten(base.scene.get_state())
    for key, value in final_state.items():
        state_arrays["final/" + key] = value
    np.savez_compressed(a.output / "states.npz", **{k: np.asarray(v) for k, v in state_arrays.items()})
    np.savez_compressed(a.output / "policy_cameras.npz", **{k: np.stack(v) for k, v in camera_arrays.items()})
    report = {"scene": a.scene, "seed": a.seed, "steps": a.steps, "cold_process": True,
              "fixed_warmup_steps": 8, "renderer": a.renderer, "actions": str(a.actions),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "gpu_uuid": a.gpu_uuid,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "initial_state": {k: array_hash(v) for k, v in initial_state.items()},
              "frames": records, "final_state": {k: array_hash(v) for k, v in final_state.items()},
              "neural_inference": False, "success_evaluation": False}
    (a.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print("FIXED_ACTION_QUALIFICATION_RECORDED", a.output, flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
