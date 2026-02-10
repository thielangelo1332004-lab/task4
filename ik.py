# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# SPDX-License-Identifier: BSD-3-Clause

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Spawn a custom robot in Isaac Lab.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument("--env_spacing", type=float, default=2.0, help="Environment spacing.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms


# ============================================================
#  Friction materials (Isaac Sim 5.1.0)
# ============================================================
ROBOT_MAT = sim_utils.RigidBodyMaterialCfg(
    static_friction=2.5,
    dynamic_friction=2.0,
    restitution=0.0,
    friction_combine_mode="max",
    restitution_combine_mode="average",
)

CUBE_MAT = sim_utils.RigidBodyMaterialCfg(
    static_friction=2,
    dynamic_friction=2,
    restitution=0.0,
    friction_combine_mode="average",
)

TABLE_MAT = sim_utils.RigidBodyMaterialCfg(
    static_friction=1.0,
    dynamic_friction=0.9,
    restitution=0.0,
    friction_combine_mode="average",
)


# -------------------------------
# Robot config (保持你原来的；注意：UsdFileCfg 这里不要再塞 CollisionPropertiesCfg(physics_material=...)
# -------------------------------
G1_CONFIG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/xixi/IsaacLab/assets/G1_omnipicker/G1_omnipicker.usda",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        # ❌ 删掉：CollisionPropertiesCfg(physics_material=ROBOT_MAT) —— 你这版接口不支持
        # ✅ 想给抓夹摩擦力：需要在 USD 内绑定 material，或运行时按 prim path 绑定
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            "idx01_body_joint1": 0.35,
            "idx02_body_joint2": 0.449,
            "idx11_head_joint1": 0.0,
            "idx12_head_joint2": 0.384,
            "idx21_arm_l_joint1": -0.6696,
            "idx61_arm_r_joint1": 0.6699,
            "idx22_arm_l_joint2": 0.201,
            "idx62_arm_r_joint2": -0.201,
            "idx23_arm_l_joint3": 0.27,
            "idx63_arm_r_joint3": -0.27,
            "idx24_arm_l_joint4": -1.2,
            "idx64_arm_r_joint4": 1.2,
            "idx25_arm_l_joint5": 0.8,
            "idx65_arm_r_joint5": -0.8,
            "idx26_arm_l_joint6": 1.57,
            "idx66_arm_r_joint6": -1.57,
            "idx27_arm_l_joint7": -0.18,
            "idx67_arm_r_joint7": 0.18,
            "idx31_gripper_l_inner_joint1": 0.4,
            "idx41_gripper_l_outer_joint1": 0.4,
            "idx71_gripper_r_inner_joint1": 0.4,
            "idx81_gripper_r_outer_joint1": 0.4,
            "idx32_gripper_l_inner_joint3": 0.1,
            "idx42_gripper_l_outer_joint3": 0.1,
            "idx72_gripper_r_inner_joint3": -0.1,
            "idx82_gripper_r_outer_joint3": 0.1,
            "idx33_gripper_l_inner_joint4": 0.0,
            "idx43_gripper_l_outer_joint4": 0.0,
            "idx73_gripper_r_inner_joint4": 0.0,
            "idx83_gripper_r_outer_joint4": 0.0,
            "idx54_gripper_l_inner_joint0": 0.0,
            "idx53_gripper_l_outer_joint0": 0.0,
            "idx94_gripper_r_inner_joint0": 0.0,
            "idx93_gripper_r_outer_joint0": 0.0,
        },
    ),
    actuators={
        "body_joints": ImplicitActuatorCfg(
            joint_names_expr=["idx0[1-2]_body_joint.*"],
            stiffness=100000.0,
            damping=100.0,
            velocity_limit_sim=None,
        ),
        "arm_joints": ImplicitActuatorCfg(
            joint_names_expr=["idx[26][1-7]_arm_[lr]_joint.*"],
            stiffness=None,
            damping=None,
            velocity_limit_sim=None,
            effort_limit_sim=None,
        ),
        "gripper_joints": ImplicitActuatorCfg(
            joint_names_expr=[".*gripper.*"],
            stiffness=None,
            damping=None,
            velocity_limit_sim=None,
            effort_limit_sim=None,
        ),
        "head_joints": ImplicitActuatorCfg(
            joint_names_expr=["idx1[1-2]_head_joint.*"],
            stiffness=None,
            damping=None,
            velocity_limit_sim=None,
            effort_limit_sim=None,
        ),
    },
)


@configclass
class NewRobotsSceneCfg(InteractiveSceneCfg):
    # ✅ 地面摩擦力：用 GroundPlaneCfg(physics_material=...)
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(physics_material=TABLE_MAT),
    )

    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/xixi/IsaacLab/assets/scene/table.usd",
            scale=(0.004, 0.006, 0.008),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                kinematic_enabled=False,
                rigid_body_enabled=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
            # ❌ 删掉：CollisionPropertiesCfg(physics_material=TABLE_MAT) —— 你这版接口不支持
            # ✅ 想给桌子摩擦力：同样建议在 table.usd 里绑定 material
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, 0.0), rot=(0.70711, 0.0, 0.0, 0.70711)),
    )

    cube = AssetBaseCfg(
        prim_path="/World/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, 0.03, 0.1),
            # ✅ 物块摩擦力：用 CuboidCfg(physics_material=...)
            physics_material=CUBE_MAT,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            # CollisionPropertiesCfg 这里保留默认即可（别塞 physics_material）
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(2.0, 0.0, 0.0),
                metallic=0.0,
                roughness=0.5,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, 0.83), rot=(0, 0, 0, 1)),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    G1bot: ArticulationCfg = G1_CONFIG.replace(prim_path="{ENV_REGEX_NS}/G1bot")


# -------------------------------
# Math helpers (wxyz quat)
# -------------------------------
def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-8)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qn = quat_normalize(q)
    zeros = torch.zeros_like(v[..., :1])
    vq = torch.cat([zeros, v], dim=-1)
    return quat_mul(quat_mul(qn, vq), quat_conj(qn))[..., 1:4]


def quat_from_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    half = 0.5 * angle
    sin_half = torch.sin(half)
    axis = rotvec / (angle + 1e-8)
    quat = torch.cat([torch.cos(half), axis * sin_half], dim=-1)
    small = angle < 1e-8
    if torch.any(small):
        quat = torch.where(
            small,
            torch.cat([torch.ones_like(half), 0.5 * rotvec], dim=-1),
            quat,
        )
    return quat_normalize(quat)


def pose_b_to_w(root_pos_w: torch.Tensor, root_quat_w: torch.Tensor, pos_b: torch.Tensor, quat_b: torch.Tensor):
    pos_w = root_pos_w + quat_rotate(root_quat_w, pos_b)
    quat_w = quat_mul(root_quat_w, quat_b)
    quat_w = quat_normalize(quat_w)
    return pos_w, quat_w


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene) -> None:
    robot = scene["G1bot"]
    sim_dt = sim.get_physics_dt()

    root_state = robot.data.default_root_state.clone()
    root_state[:, :3] += scene.env_origins
    robot.write_root_pose_to_sim(root_state[:, :7])
    robot.write_root_velocity_to_sim(root_state[:, 7:])
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    scene.reset()

    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    left_ik = DifferentialIKController(diff_ik_cfg, num_envs=scene.num_envs, device=sim.device)
    right_ik = DifferentialIKController(diff_ik_cfg, num_envs=scene.num_envs, device=sim.device)

    frame_marker_cfg = FRAME_MARKER_CFG.copy()
    frame_marker_cfg.markers["frame"].scale = (0.08, 0.08, 0.08)

    left_ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/World/Visuals/left_ee_current"))
    left_goal_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/World/Visuals/left_ee_goal"))
    right_ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/World/Visuals/right_ee_current"))
    right_goal_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/World/Visuals/right_ee_goal"))

    keyboard_cfg = Se3KeyboardCfg(sim_device=sim.device)
    se3_keyboard = Se3Keyboard(keyboard_cfg)
    print(se3_keyboard)

    left_arm_cfg = SceneEntityCfg(
        "G1bot",
        joint_names=[
            "idx21_arm_l_joint1",
            "idx22_arm_l_joint2",
            "idx23_arm_l_joint3",
            "idx24_arm_l_joint4",
            "idx25_arm_l_joint5",
            "idx26_arm_l_joint6",
            "idx27_arm_l_joint7",
        ],
        body_names=["arm_l_end_link"],
    )
    right_arm_cfg = SceneEntityCfg(
        "G1bot",
        joint_names=[
            "idx61_arm_r_joint1",
            "idx62_arm_r_joint2",
            "idx63_arm_r_joint3",
            "idx64_arm_r_joint4",
            "idx65_arm_r_joint5",
            "idx66_arm_r_joint6",
            "idx67_arm_r_joint7",
        ],
        body_names=["arm_r_end_link"],
    )
    left_arm_cfg.resolve(scene)
    right_arm_cfg.resolve(scene)

    if robot.is_fixed_base:
        left_ee_jac_idx = left_arm_cfg.body_ids[0] - 1
        right_ee_jac_idx = right_arm_cfg.body_ids[0] - 1
    else:
        left_ee_jac_idx = left_arm_cfg.body_ids[0]
        right_ee_jac_idx = right_arm_cfg.body_ids[0]

    trunk_cfg = SceneEntityCfg("G1bot", joint_names=["idx01_body_joint1", "idx02_body_joint2"])
    head_cfg = SceneEntityCfg("G1bot", joint_names=["idx11_head_joint1", "idx12_head_joint2"])
    trunk_cfg.resolve(scene)
    head_cfg.resolve(scene)

    left_gripper_cfg = SceneEntityCfg(
        "G1bot",
        joint_names=[
            "idx31_gripper_l_inner_joint1",
            "idx41_gripper_l_outer_joint1",
            "idx32_gripper_l_inner_joint3",
            "idx42_gripper_l_outer_joint3",
            "idx33_gripper_l_inner_joint4",
            "idx43_gripper_l_outer_joint4",
            "idx54_gripper_l_inner_joint0",
            "idx53_gripper_l_outer_joint0",
        ],
    )
    right_gripper_cfg = SceneEntityCfg(
        "G1bot",
        joint_names=[
            "idx71_gripper_r_inner_joint1",
            "idx81_gripper_r_outer_joint1",
            "idx72_gripper_r_inner_joint3",
            "idx82_gripper_r_outer_joint3",
            "idx73_gripper_r_inner_joint4",
            "idx83_gripper_r_outer_joint4",
            "idx94_gripper_r_inner_joint0",
            "idx93_gripper_r_outer_joint0",
        ],
    )
    left_gripper_cfg.resolve(scene)
    right_gripper_cfg.resolve(scene)

    left_gripper_open = robot.data.default_joint_pos[:, left_gripper_cfg.joint_ids].clone()
    right_gripper_open = robot.data.default_joint_pos[:, right_gripper_cfg.joint_ids].clone()
    left_gripper_close = torch.zeros_like(left_gripper_open)
    right_gripper_close = torch.zeros_like(right_gripper_open)

    POS_SCALE = 0.0020
    ROT_SCALE = 0.0300
    MAX_POS_STEP = 0.010
    MAX_ROT_STEP = 0.15
    SMOOTH_ALPHA = 0.25
    SHOW_ONLY_ACTIVE_GOAL = True

    control_mode = {"value": "both"}
    reset_targets = {"pending": True}
    teleop_target = {"value": "arm"}
    gripper_cmd = {"value": "open"}

    def set_mode_left():
        control_mode["value"] = "left"
        print("[INFO] Mode: left arm (1)")

    def set_mode_right():
        control_mode["value"] = "right"
        print("[INFO] Mode: right arm (2)")

    def set_mode_both():
        control_mode["value"] = "both"
        print("[INFO] Mode: both arms (3)")

    def reset_commands():
        se3_keyboard.reset()
        reset_targets["pending"] = True
        print("[INFO] Teleop reset (R)")

    def gripper_open():
        gripper_cmd["value"] = "open"
        print("[INFO] Gripper: open / relax (O)")

    def gripper_close():
        gripper_cmd["value"] = "close"
        print("[INFO] Gripper: close / tighten (M)")

    def set_target_arm():
        teleop_target["value"] = "arm"
        print("[INFO] Target: arms (0)")

    def set_target_trunk():
        teleop_target["value"] = "trunk"
        print("[INFO] Target: trunk up/down + pitch (4)")

    def set_target_head():
        teleop_target["value"] = "head"
        print("[INFO] Target: head pitch + yaw (5)")

    def set_target_base():
        teleop_target["value"] = "base"
        print("[INFO] Target: base move (x/y + yaw) (6)")

    def bind_many(keys, fn):
        for k in keys:
            try:
                se3_keyboard.add_callback(k, fn)
            except Exception:
                pass

    bind_many(["1", "KEY_1", "NUM_1", "KP_1", "NUMPAD_1"], set_mode_left)
    bind_many(["2", "KEY_2", "NUM_2", "KP_2", "NUMPAD_2"], set_mode_right)
    bind_many(["3", "KEY_3", "NUM_3", "KP_3", "NUMPAD_3"], set_mode_both)

    bind_many(["0", "KEY_0", "NUM_0", "KP_0", "NUMPAD_0"], set_target_arm)
    bind_many(["4", "KEY_4", "NUM_4", "KP_4", "NUMPAD_4"], set_target_trunk)
    bind_many(["5", "KEY_5", "NUM_5", "KP_5", "NUMPAD_5"], set_target_head)
    bind_many(["6", "KEY_6", "NUM_6", "KP_6", "NUMPAD_6"], set_target_base)

    bind_many(["R", "r", "KEY_R"], reset_commands)
    bind_many(["O", "o", "KEY_O"], gripper_open)
    bind_many(["M", "m", "KEY_M"], gripper_close)

    print(
        "\n[TELEOP HOTKEYS]\n\n"
        "  1: left arm only\n"
        "  2: right arm only\n"
        "  3: both arms\n"
        "  0: target = arms\n"
        "  4: target = trunk (up/down + pitch)\n"
        "  5: target = head (pitch + yaw)\n"
        "  6: target = base move (x/y + yaw)\n"
        "  R: reset targets\n"
        "  O: gripper open / relax\n"
        "  M: gripper close / tighten\n"
        "  (movement keys are shown above by print(se3_keyboard))\n"
    )

    left_target_pos_b = torch.zeros(scene.num_envs, 3, device=robot.device)
    left_target_quat_b = torch.tensor([1.0, 0.0, 0.0, 0.0], device=robot.device).repeat(scene.num_envs, 1)
    right_target_pos_b = torch.zeros(scene.num_envs, 3, device=robot.device)
    right_target_quat_b = torch.tensor([1.0, 0.0, 0.0, 0.0], device=robot.device).repeat(scene.num_envs, 1)

    smooth_delta_pos = torch.zeros(scene.num_envs, 3, device=robot.device)
    smooth_delta_rot = torch.zeros(scene.num_envs, 3, device=robot.device)

    trunk_q = robot.data.joint_pos[:, trunk_cfg.joint_ids].clone()
    head_q = robot.data.joint_pos[:, head_cfg.joint_ids].clone()

    base_target_pos_w = robot.data.root_pose_w[:, 0:3].clone()
    base_target_quat_w = robot.data.root_pose_w[:, 3:7].clone()

    TRUNK_MIN = 0.0
    TRUNK_MAX = 0.8
    HEAD_PITCH_MIN = -1.2
    HEAD_PITCH_MAX = 1.2
    HEAD_YAW_MIN = -2.5
    HEAD_YAW_MAX = 2.5

    while simulation_app.is_running():
        jac = robot.root_physx_view.get_jacobians()
        left_jac = jac[:, left_ee_jac_idx, :, left_arm_cfg.joint_ids]
        right_jac = jac[:, right_ee_jac_idx, :, right_arm_cfg.joint_ids]

        left_ee_pose_w = robot.data.body_pose_w[:, left_arm_cfg.body_ids[0]]
        right_ee_pose_w = robot.data.body_pose_w[:, right_arm_cfg.body_ids[0]]
        root_pose_w = robot.data.root_pose_w

        left_joint_pos = robot.data.joint_pos[:, left_arm_cfg.joint_ids]
        right_joint_pos = robot.data.joint_pos[:, right_arm_cfg.joint_ids]

        left_ee_pos_b, left_ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], left_ee_pose_w[:, 0:3], left_ee_pose_w[:, 3:7]
        )
        right_ee_pos_b, right_ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], right_ee_pose_w[:, 0:3], right_ee_pose_w[:, 3:7]
        )

        if reset_targets["pending"]:
            left_target_pos_b = left_ee_pos_b.clone()
            left_target_quat_b = left_ee_quat_b.clone()
            right_target_pos_b = right_ee_pos_b.clone()
            right_target_quat_b = right_ee_quat_b.clone()
            left_ik.reset()
            right_ik.reset()

            smooth_delta_pos.zero_()
            smooth_delta_rot.zero_()

            trunk_q = robot.data.joint_pos[:, trunk_cfg.joint_ids].clone()
            head_q = robot.data.joint_pos[:, head_cfg.joint_ids].clone()

            base_target_pos_w = robot.data.root_pose_w[:, 0:3].clone()
            base_target_quat_w = robot.data.root_pose_w[:, 3:7].clone()

            reset_targets["pending"] = False

        teleop = se3_keyboard.advance()
        raw_pos = teleop[0:3] * POS_SCALE
        raw_rot = teleop[3:6] * ROT_SCALE

        raw_pos = raw_pos.clamp(min=-MAX_POS_STEP, max=MAX_POS_STEP)
        raw_rot = raw_rot.clamp(min=-MAX_ROT_STEP, max=MAX_ROT_STEP)

        if SMOOTH_ALPHA > 0.0:
            smooth_delta_pos = (1 - SMOOTH_ALPHA) * smooth_delta_pos + SMOOTH_ALPHA * raw_pos
            smooth_delta_rot = (1 - SMOOTH_ALPHA) * smooth_delta_rot + SMOOTH_ALPHA * raw_rot
            delta_pos = smooth_delta_pos
            delta_rot = smooth_delta_rot
        else:
            delta_pos = raw_pos
            delta_rot = raw_rot

        delta_quat = quat_from_rotvec(delta_rot)

        if teleop_target["value"] == "arm":
            if control_mode["value"] in ["left", "both"]:
                left_target_pos_b = left_target_pos_b + delta_pos
                left_target_quat_b = quat_mul(delta_quat, left_target_quat_b)
                left_target_quat_b = quat_normalize(left_target_quat_b)

            if control_mode["value"] in ["right", "both"]:
                right_target_pos_b = right_target_pos_b + delta_pos
                right_target_quat_b = quat_mul(delta_quat, right_target_quat_b)
                right_target_quat_b = quat_normalize(right_target_quat_b)

        elif teleop_target["value"] == "trunk":
            dz = delta_pos[:, 2]
            dpitch = delta_rot[:, 1]
            trunk_q[:, 0] = (trunk_q[:, 0] + dz).clamp(min=TRUNK_MIN, max=TRUNK_MAX)
            trunk_q[:, 1] = (trunk_q[:, 1] + dpitch).clamp(min=-1.5, max=1.5)

        elif teleop_target["value"] == "head":
            dpitch = delta_rot[:, 1]
            dyaw = delta_rot[:, 2]
            head_q[:, 1] = (head_q[:, 1] + dpitch).clamp(min=HEAD_PITCH_MIN, max=HEAD_PITCH_MAX)
            head_q[:, 0] = (head_q[:, 0] + dyaw).clamp(min=HEAD_YAW_MIN, max=HEAD_YAW_MAX)

        elif teleop_target["value"] == "base":
            base_target_pos_w[:, 0] += delta_pos[:, 0]
            base_target_pos_w[:, 1] += delta_pos[:, 1]
            yaw_rotvec = torch.zeros_like(delta_rot)
            yaw_rotvec[:, 2] = delta_rot[:, 2]
            dq = quat_from_rotvec(yaw_rotvec)
            base_target_quat_w = quat_mul(dq, base_target_quat_w)
            base_target_quat_w = quat_normalize(base_target_quat_w)
            robot.write_root_pose_to_sim(torch.cat([base_target_pos_w, base_target_quat_w], dim=-1))
            robot.write_root_velocity_to_sim(torch.zeros(scene.num_envs, 6, device=robot.device))

        left_cmd = torch.cat([left_target_pos_b, left_target_quat_b], dim=-1)
        right_cmd = torch.cat([right_target_pos_b, right_target_quat_b], dim=-1)
        left_ik.set_command(left_cmd)
        right_ik.set_command(right_cmd)

        left_q_des = left_ik.compute(left_ee_pos_b, left_ee_quat_b, left_jac, left_joint_pos)
        right_q_des = right_ik.compute(right_ee_pos_b, right_ee_quat_b, right_jac, right_joint_pos)

        all_q_des = robot.data.default_joint_pos.clone()
        all_q_des[:, left_arm_cfg.joint_ids] = left_q_des
        all_q_des[:, right_arm_cfg.joint_ids] = right_q_des
        all_q_des[:, trunk_cfg.joint_ids] = trunk_q
        all_q_des[:, head_cfg.joint_ids] = head_q

        if gripper_cmd["value"] == "open":
            lgt = left_gripper_open
            rgt = right_gripper_open
        else:
            lgt = left_gripper_close
            rgt = right_gripper_close

        if control_mode["value"] in ["left", "both"]:
            all_q_des[:, left_gripper_cfg.joint_ids] = lgt
        if control_mode["value"] in ["right", "both"]:
            all_q_des[:, right_gripper_cfg.joint_ids] = rgt

        robot.set_joint_position_target(all_q_des)

        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)

        left_ee_pose_w7 = robot.data.body_pose_w[:, left_arm_cfg.body_ids[0], 0:7]
        right_ee_pose_w7 = robot.data.body_pose_w[:, right_arm_cfg.body_ids[0], 0:7]
        left_ee_marker.visualize(left_ee_pose_w7[:, 0:3], left_ee_pose_w7[:, 3:7])
        right_ee_marker.visualize(right_ee_pose_w7[:, 0:3], right_ee_pose_w7[:, 3:7])

        root_pos_w = root_pose_w[:, 0:3]
        root_quat_w = root_pose_w[:, 3:7]
        left_goal_pos_w, left_goal_quat_w = pose_b_to_w(root_pos_w, root_quat_w, left_target_pos_b, left_target_quat_b)
        right_goal_pos_w, right_goal_quat_w = pose_b_to_w(root_pos_w, root_quat_w, right_target_pos_b, right_target_quat_b)

        if SHOW_ONLY_ACTIVE_GOAL:
            if control_mode["value"] in ["left", "both"]:
                left_goal_marker.visualize(left_goal_pos_w, left_goal_quat_w)
            else:
                left_goal_marker.visualize(
                    left_goal_pos_w * 0.0,
                    torch.tensor([1, 0, 0, 0], device=robot.device).repeat(scene.num_envs, 1),
                )

            if control_mode["value"] in ["right", "both"]:
                right_goal_marker.visualize(right_goal_pos_w, right_goal_quat_w)
            else:
                right_goal_marker.visualize(
                    right_goal_pos_w * 0.0,
                    torch.tensor([1, 0, 0, 0], device=robot.device).repeat(scene.num_envs, 1),
                )
        else:
            left_goal_marker.visualize(left_goal_pos_w, left_goal_quat_w)
            right_goal_marker.visualize(right_goal_pos_w, right_goal_quat_w)


def main() -> None:
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device, dt=1.0 / 240.0)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view((3.5, 0.0, 3.2), (0.0, 0.0, 0.5))

    scene_cfg = NewRobotsSceneCfg(num_envs=args_cli.num_envs, env_spacing=args_cli.env_spacing)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    print("[INFO] Setup complete...")
    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
