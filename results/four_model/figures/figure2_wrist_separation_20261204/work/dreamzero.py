import hashlib
import io
import json
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parent.parent / 'dreamzero-recovery-20261201'
CAMPAIGN = ROOT / 'success_campaign001'
ASSET = ROOT / 'sources/sim-evals/assets/franka_robotiq_2f_85_flattened.usd'
TASKS = {1: 'cube_into_bowl', 3: 'banana_into_bin'}
ROBOT = '/World/envs/env_0/robot'
WRIST_LINK = ROBOT + '/panda_link8'
CAMERA = ROBOT + '/Gripper/Robotiq_2F_85/base_link/wrist_cam'
JOINT_KEY = 'articulation/robot/joint_position'
ROOT_KEY = 'articulation/robot/root_pose'
POSE_TOLERANCE_M = .001
WORLDS = {}


def bytes_at(path):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return path.read_bytes()


def read_json(path):
    return json.loads(bytes_at(path))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_hash(value):
    arr = np.ascontiguousarray(value)
    return sha(str((arr.shape, str(arr.dtype))).encode() + arr.tobytes())


def transform(rotation, xyz):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = xyz
    return result


def joint_frames(joint):
    frames = []
    for p,q in ((joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                (joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())):
        rot = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
        frames.append(transform(rot,p))
    return frames[0], np.linalg.inv(frames[1])


def geometry():
    for scene in TASKS:
        identity = read_json(CAMPAIGN / f'scene{scene}' / 'simulation_identity.json')
        assert sha(bytes_at(ASSET)) == next(
            r['sha256'] for r in identity['retained_files'] if r['path'] == str(ASSET))
    stage = Usd.Stage.Open(str(ASSET))
    assert UsdGeom.StageHasAuthoredMetersPerUnit(stage)
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    joints = []
    for index in range(1,9):
        parent = f'/panda/panda_link{index-1}'
        child = f'/panda/panda_link{index}'
        joint = UsdPhysics.Joint(stage.GetPrimAtPath(parent + f'/panda_joint{index}'))
        assert joint.GetBody0Rel().GetTargets() == [Sdf.Path(parent)]
        assert joint.GetBody1Rel().GetTargets() == [Sdf.Path(child)]
        if index == 8:
            assert joint.GetPrim().IsA(UsdPhysics.FixedJoint)
            axis = None
        else:
            revolute = UsdPhysics.RevoluteJoint(joint.GetPrim())
            axis = np.eye(3)['XYZ'.index(revolute.GetAxisAttr().Get())]
        joints.append((*joint_frames(joint), axis))
    hand = UsdPhysics.FixedJoint(stage.GetPrimAtPath('/panda/panda_link8/panda_hand_joint'))
    assert hand.GetBody0Rel().GetTargets() == [Sdf.Path('/panda/panda_link8')]
    assert hand.GetBody1Rel().GetTargets() == [Sdf.Path('/panda/Gripper/Robotiq_2F_85/base_link')]
    from_wrist, to_gripper = joint_frames(hand)
    return joints, from_wrist @ to_gripper


def world_pose(episode, grip, expected_hash):
    path = episode / 'world_configuration.usda'
    content = bytes_at(path)
    assert sha(content) == expected_hash, f'Audited snapshot geometry differs: {path}'
    if expected_hash not in WORLDS:
        # Omniverse exported an Sdf text header. Convert only the header in memory.
        assert content.startswith(b'#sdf ')
        layer = Sdf.Layer.CreateAnonymous('campaign_pose.usda')
        assert layer.ImportFromString('#usda 1.0\n' + content.partition(b'\n')[2].decode())
        stage = Usd.Stage.Open(layer)
        wrist = stage.GetPrimAtPath(WRIST_LINK)
        camera = stage.GetPrimAtPath(CAMERA)
        assert wrist and camera and camera.GetParent().GetName() == 'base_link'
        cache = UsdGeom.XformCache()
        wrist_xyz = np.asarray(cache.GetLocalToWorldTransform(wrist).ExtractTranslation())
        gripper_from_camera = np.asarray(UsdGeom.Xformable(camera).GetLocalTransformation()).T
        WORLDS[expected_hash] = wrist_xyz, grip @ gripper_from_camera
    return WORLDS[expected_hash]


def fk(q, root, joints):
    assert q.shape == (len(root), 13) and root.shape[1] == 7
    assert np.isfinite(q).all() and np.isfinite(root).all()
    assert np.allclose(np.linalg.norm(root[:, 3:7], axis=-1), 1., atol=1e-6)
    link = np.repeat(np.eye(4)[None,:,:], len(q), axis=0)
    link[:, :3, :3] = Rotation.from_quat(root[:, [4,5,6,3]]).as_matrix()
    link[:, :3, 3] = root[:, :3]
    for index,(anchor, unanchor, axis) in enumerate(joints):
        if axis is None:
            link = link @ anchor @ unanchor
        else:
            spin = np.repeat(np.eye(4)[None,:,:], len(q), axis=0)
            spin[:, :3, :3] = Rotation.from_rotvec(q[:, index, None] * axis).as_matrix()
            link = link @ anchor @ spin @ unanchor
    return link


def check_batch(folder, b, block, audit, joints, grip):
    name = f'readonly_native_b{b}'
    episode = folder / name
    raw = bytes_at(episode / 'episode.json')
    info = json.loads(raw)
    repeat_name = f'prime_native_b{b}'
    repeat = read_json(folder / repeat_name / 'episode.json')
    assert info['mode'] == 'native' and info['batch_size'] == b and info['target_slot'] == 0
    assert info['scene'] == block['scene'] and info['seed'] == block['seed']
    assert info['start_definition_sha256'] == block['start_sha256']
    assert info['oracle_manifest_sha256'] == audit['frozen_manifest_sha256'] == block['frozen_manifest_sha256']
    assert info['initial_state'] == repeat['initial_state'] and info['initial_input'] == repeat['initial_input']
    assert info['success'] == repeat['success'] == block['success']['native'][str(b)]
    assert all(audit['success_outcomes_qualification_only'][k] == info['success'] for k in (name, repeat_name))
    rows, repeats = info['trajectory'], repeat['trajectory']
    assert len(rows) == len(repeats) == info['steps'] == audit['controls_per_episode'] == 450
    assert info['success'] == rows[-1]['success_metric']['success']
    q = []
    root = []
    for index,(row,duplicate) in enumerate(zip(rows,repeats)):
        assert row['step'] == duplicate['step'] == index
        assert row['state_hashes'] == duplicate['state_hashes'] and row['action'] == duplicate['action']
        for key, retained in ((JOINT_KEY,q), (ROOT_KEY,root)):
            arr = np.asarray(row['state'][key], dtype=np.float32)
            assert arr.shape[0] == 1 and array_hash(arr) == row['state_hashes'][key]
            retained.append(arr[0])
    q,root = np.asarray(q),np.asarray(root)
    motion = fk(q.astype(np.float64),root.astype(np.float64),joints)

    config = read_json(episode / 'oracle_configuration.json')
    stage_hash = config['initial_composed_world_sha256']
    recorded_initial_link, camera_from_link = world_pose(episode, grip, stage_hash)
    camera_checks = []
    for index in range(0,450,8):
        snap_path = episode / 'oracle_inputs' / f'{index:06d}.npz'
        snap_bytes = bytes_at(snap_path)
        reference = rows[index]['policy_observation_oracle']
        assert reference['control_step'] == index and sha(snap_bytes) == reference['input_snapshot_sha256']
        with np.load(io.BytesIO(snap_bytes)) as snap:
            assert int(snap['control_step']) == index
            joint,pose = snap['physics/'+JOINT_KEY],snap['physics/'+ROOT_KEY]
            assert np.isfinite(snap['camera/wrist_cam/pos_w']).all()
            camera_xyz = snap['camera/wrist_cam/pos_w'][0]
            if index == 0:
                assert snap['world_configuration_sha256'].tobytes().hex() == stage_hash
                with np.load(io.BytesIO(bytes_at(episode/'initial_state.npz'))) as initial:
                    for key,value in ((JOINT_KEY,joint),(ROOT_KEY,pose)):
                        assert np.array_equal(initial[key], value) and array_hash(value) == info['initial_state'][key]
                initial_link = fk(joint.astype(np.float64),pose.astype(np.float64),joints)[0]
                initial_link_error = np.linalg.norm(initial_link[:3,3]-recorded_initial_link)
                reconstructed = initial_link @ camera_from_link
            else:
                assert np.array_equal(joint[0],q[index-1]) and np.array_equal(pose[0],root[index-1])
                reconstructed = motion[index-1] @ camera_from_link
            camera_checks.append((camera_xyz, reconstructed[:3,3]))
    observed, inferred = (np.asarray(a) for a in zip(*camera_checks))
    camera_errors = np.linalg.norm(observed-inferred, axis=-1)
    recorded_motion = np.linalg.norm(observed-observed[0], axis=-1).max()
    inferred_motion = np.linalg.norm(inferred-inferred[0], axis=-1).max()
    result = {
        'episode_sha256': sha(raw), 'world_snapshot_sha256': stage_hash,
        'recorded_initial_link_error_mm': float(initial_link_error*1000),
        'recorded_initial_camera_error_mm': float(camera_errors[0]*1000),
        'sampled_camera_reference_max_displacement_mm': float(recorded_motion*1000),
        'sampled_camera_fk_max_displacement_mm': float(inferred_motion*1000),
        'sampled_camera_max_residual_mm': float(camera_errors.max()*1000),
        'sampled_camera_poses': len(camera_checks),
        'initial_pose_checked': bool(max(initial_link_error,camera_errors[0]) <= POSE_TOLERANCE_M),
        'motion_pose_reference_usable': bool(recorded_motion > POSE_TOLERANCE_M and camera_errors.max() <= POSE_TOLERANCE_M),
    }
    return info,motion[:, :3,3],result


def extract(folder, scene, start, joints, grip):
    audit_path = folder / 'independent_audit.json'
    result = dict(model='DreamZero', task=TASKS[scene], start=start, audit=str(audit_path),
                  episodes=[str(folder/f'readonly_native_b{b}'/'episode.json') for b in (1,2)],
                  missing=[],errors=[],outcome_flip=None,peaks=None)
    try:
        a_bytes = bytes_at(audit_path)
        audit = json.loads(a_bytes)
        block = read_json(folder/'block_summary.json')
        assert block['scene'] == scene and block['start'] == start
        assert sha(a_bytes) == block['audit_sha256']
        assert audit['status'] == 'bounded_full_horizon_frozen_sensor_map_qualified'
        assert audit['episodes'] == 8 and audit['all_same_condition_repeats_exact']
        assert audit['all_invariant_cross_batch_trajectories_exact']
    except FileNotFoundError as exc:
        result['missing'].append(str(exc))
        return result
    except (AssertionError, KeyError, RuntimeError, ValueError, OSError) as exc:
        result['errors'].append(f'{audit_path}: {type(exc).__name__}: {exc}')
        return result
    batches = []
    for b in (1,2):
        try:
            batches.append(check_batch(folder,b,block,audit,joints,grip))
        except FileNotFoundError as exc:
            result['missing'].append(str(exc))
        except (AssertionError, KeyError, RuntimeError, ValueError, OSError) as exc:
            result['errors'].append(f'B{b}: {type(exc).__name__}: {exc}')
    if len(batches) != 2:
        return result
    a,xyz_a,check_a = batches[0]
    b,xyz_b,check_b = batches[1]
    assert a['initial_state'] == b['initial_state'] and a['initial_input'] == b['initial_input']
    assert len(xyz_a) == len(xyz_b)
    flip = a['success'] != b['success']
    assert audit['native_one_start_stability_qualification']['success_flip'] == flip
    result.update(seed=block['seed'], audit_sha256=sha(a_bytes), matched_steps=len(xyz_a),
                  successes=[a['success'], b['success']], outcome_flip=flip, pose_checks=[check_a,check_b])
    if all(c['initial_pose_checked'] for c in (check_a,check_b)):
        result['peaks'] = {'single': float(100*np.linalg.norm(xyz_a-xyz_b,axis=-1).max())}
        result['validation_status'] = ('fk_sampled_moving_pose_checked'
                                       if all(c['motion_pose_reference_usable'] for c in (check_a,check_b))
                                       else 'fk_initial_pose_only')
    else:
        result['errors'].append('Initial recorded wrist or camera position exceeds FK tolerance')
    return result


def main():
    joints,grip = geometry()
    results = []
    for scene in TASKS:
        for start in range(10):
            folder = CAMPAIGN/f'scene{scene}'/'blocks'/f'scene{scene}_start{start:03d}'
            res = extract(folder,scene,start,joints,grip)
            results.append(res)
            print(scene,start,res.get('peaks'),res.get('validation_status'),res['missing'],res['errors'],flush=True)
    (OUTPUT/'dreamzero.json').write_text(json.dumps({
        'starts': results, 'asset': str(ASSET), 'asset_sha256': sha(bytes_at(ASSET)),
        'wrist_link': WRIST_LINK, 'camera_link': CAMERA, 'coordinates': 'Isaac Sim world (/World), meters',
        'pose_tolerance_mm': POSE_TOLERANCE_M*1000,
    },indent=2)+'\n')


if __name__ == '__main__':
    main()
