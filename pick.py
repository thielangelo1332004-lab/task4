import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Pick & place with stable move-at-height (Isaac Lab 0.54 compatible).")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument("--env_spacing", type=float, default=2.0, help="Environment spacing.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math
import torch

# --- Debug/diagnostic flags ---
FORCE_GRIPPER_TEST = False  # set True to force gripper close every frame
PRINT_GRIPPER_DEBUG = True  # periodic debug prints
PRINT_EVERY_N_STEPS = 120
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms


class CriticallyDampedPosFilter:
    """二阶临界阻尼位置滤波器（批量、多环境），用于让末端目标更平滑且不振荡。
    - omega 越大：越“干脆”
    - max_speed/max_acc：限制速度/加速度，减少抖动
    """
    def __init__(self, omega: float, max_speed: float, max_acc: float, device: str):
        self.omega = float(omega)
        self.max_speed = float(max_speed)
        self.max_acc = float(max_acc)
        self.device = device
        self.x = None
        self.v = None

    def reset(self, x0: torch.Tensor):
        self.x = x0.clone()
        self.v = torch.zeros_like(x0)

    def step(self, x_target: torch.Tensor, dt: float) -> torch.Tensor:
        if self.x is None or self.v is None:
            self.reset(x_target)
            return self.x

        omega = self.omega
        # critical damping: x¨ = ω^2 (x* - x) - 2 ω x˙
        a = (omega * omega) * (x_target - self.x) - (2.0 * omega) * self.v

        # clamp acceleration (per-env)
        a_norm = torch.norm(a, dim=-1, keepdim=True).clamp_min(1e-9)
        a_scale = torch.clamp(self.max_acc / a_norm, max=1.0)
        a = a * a_scale

        self.v = self.v + a * dt

        # clamp speed (per-env)
        v_norm = torch.norm(self.v, dim=-1, keepdim=True).clamp_min(1e-9)
        v_scale = torch.clamp(self.max_speed / v_norm, max=1.0)
        self.v = self.v * v_scale

        self.x = self.x + self.v * dt
        return self.x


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
            max_depenetration_velocity=2.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=8,
        ),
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
            stiffness=400.0,
            damping=40.0,
            velocity_limit_sim=None,
            effort_limit_sim=200.0,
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
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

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
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, 0.0), rot=(0.70711, 0.0, 0.0, 0.70711)),
    )

    cube = AssetBaseCfg(
        prim_path="/World/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.04, 0.04, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.001),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.0, 0.0),
                metallic=1.0,
                roughness=1.0,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, 0.83), rot=(0, 0, 0, 1)),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    G1bot: ArticulationCfg = G1_CONFIG.replace(prim_path="{ENV_REGEX_NS}/G1bot")


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene) -> None:
    robot = scene["G1bot"]
    cube = scene["cube"]
    table = scene["table"]
    sim_dt = sim.get_physics_dt()

    root_state = robot.data.default_root_state.clone()
    root_state[:, :3] += scene.env_origins
    robot.write_root_pose_to_sim(root_state[:, :7])
    robot.write_root_velocity_to_sim(root_state[:, 7:])
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    scene.reset()

    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    left_arm_ik_controller = DifferentialIKController(diff_ik_cfg, num_envs=scene.num_envs, device=sim.device)
    right_arm_ik_controller = DifferentialIKController(diff_ik_cfg, num_envs=scene.num_envs, device=sim.device)

    # frame_marker_cfg = FRAME_MARKER_CFG.copy()
    # frame_marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    # left_ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/left_ee_current"))
    # left_goal_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/left_ee_goal"))
    # right_ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/right_ee_current"))
    # right_goal_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/right_ee_goal"))

    left_arm_cfg = SceneEntityCfg(
        "G1bot",
        joint_names=[
            "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3",
            "idx24_arm_l_joint4", "idx25_arm_l_joint5", "idx26_arm_l_joint6", "idx27_arm_l_joint7"
        ],
        body_names=["gripper_l_center_link"],
    )
    left_arm_cfg.resolve(scene)

    right_arm_cfg = SceneEntityCfg(
        "G1bot",
        joint_names=[
            "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3",
            "idx64_arm_r_joint4", "idx65_arm_r_joint5", "idx66_arm_r_joint6", "idx67_arm_r_joint7"
        ],
        body_names=["gripper_r_center_link"],
    )
    right_arm_cfg.resolve(scene)

    left_gripper_cfg = SceneEntityCfg(
        "G1bot",
        joint_names=[
            "idx31_gripper_l_inner_joint1", "idx41_gripper_l_outer_joint1",
            "idx32_gripper_l_inner_joint3", "idx42_gripper_l_outer_joint3",
            "idx33_gripper_l_inner_joint4", "idx43_gripper_l_outer_joint4",
            "idx54_gripper_l_inner_joint0", "idx53_gripper_l_outer_joint0",
        ],
    )
    right_gripper_cfg = SceneEntityCfg(
        "G1bot",
        joint_names=[
            "idx71_gripper_r_inner_joint1", "idx81_gripper_r_outer_joint1",
            "idx72_gripper_r_inner_joint3", "idx82_gripper_r_outer_joint3",
            "idx73_gripper_r_inner_joint4", "idx83_gripper_r_outer_joint4",
            "idx94_gripper_r_inner_joint0", "idx93_gripper_r_outer_joint0",
        ],
    )
    left_gripper_cfg.resolve(scene)
    right_gripper_cfg.resolve(scene)

    # =========================
    # ✅ Gripper OPEN / CLOSE
    # =========================
    right_gripper_open = robot.data.default_joint_pos[:, right_gripper_cfg.joint_ids].clone()

    GRIPPER_OPEN_SCALE = 1.8  # 你要张更开就调大（1.0=默认）
    left_gripper_open = robot.data.default_joint_pos[:, left_gripper_cfg.joint_ids].clone()
    left_gripper_open *= GRIPPER_OPEN_SCALE

    # close：压到 joint 下限附近（更狠、更通用）
    lower = robot.data.joint_limits[:, left_gripper_cfg.joint_ids, 0]
    eps = 0.03  # 离下限留一点点余量，避免硬顶
    left_gripper_close = (lower + eps).clone()

    # ✅ Latch target to avoid one-frame 'open' glitches / default reset
    current_left_gripper_target = left_gripper_open.clone()
    gripper_lock_close = False

    if robot.is_fixed_base:
        left_ee_jacobi_idx = left_arm_cfg.body_ids[0] - 1
        right_ee_jacobi_idx = right_arm_cfg.body_ids[0] - 1
    else:
        left_ee_jacobi_idx = left_arm_cfg.body_ids[0]
        right_ee_jacobi_idx = right_arm_cfg.body_ids[0]

    left_ik_commands = torch.zeros(scene.num_envs, left_arm_ik_controller.action_dim, device=robot.device)
    right_ik_commands = torch.zeros(scene.num_envs, right_arm_ik_controller.action_dim, device=robot.device)

    # =========================
    # ✅ State machine params
    # =========================
    state = "APPROACH_ABOVE"
    prev_state = state
    hold_counter = 0
    done_once = False
    retry_count = 0
    MAX_RETRIES = 5

    APPROACH_Z = 0.12
    GRASP_Z_OFFSET = 0.025
    PLACE_Z_OFFSET = 0.03

    # ✅ 目标轨迹滤波（替代一阶低通，消抖更强，且更干脆）
    SMOOTH_OMEGA = 32.0     # 越大越干脆（建议 25~45）
    MAX_EE_SPEED = 1.2      # m/s
    MAX_EE_ACC = 12.0       # m/s^2
    ee_filter = CriticallyDampedPosFilter(SMOOTH_OMEGA, MAX_EE_SPEED, MAX_EE_ACC, device=robot.device)

    # ✅ cube位置滤波（用于 approach 阶段，下降后将锁定）
    CUBE_POS_ALPHA = 0.7

    STATE_TIMEOUT = 200
    LIFT_TIMEOUT = 220
    DESCEND_PLACE_TIMEOUT = 360
    MAX_PLACE_XY_OFFSET = 0.5
    MAX_LIFT_Z = 1.10  # hard height cap (world Z)

    MOVE_XY_TIMEOUT = 360
    REACH_TOL_XY = 0.04
    REACH_TOL_APPROACH = 0.02
    REACH_TOL_DESCEND = 0.02

    DESCEND_FALLBACK_STEPS = 120

    # ✅ 放置点：默认桌面中心偏 +Y 10cm（你也可以在这里改）
    PLACE_OFFSET_W = torch.tensor([0.1, 0.05, 0.0], device=robot.device)

    GRASP_XY_OFFSET_W = torch.tensor([0.01, 0.00], device=robot.device)

    right_goal_pos_w = torch.tensor([0.50, -0.30, 1.00], device=robot.device).unsqueeze(0)
    left_goal_pos_w = right_goal_pos_w.clone()  # init: will be overwritten by state machine
    right_goal_quat_w = None
    left_goal_quat_w = None

    smoothed_cube_pos_w = None
    cube_home_pos_w = None

    # ✅ 下降/夹取阶段锁定cube位置（避免追着物体的微抖动）
    locked_cube_pos_w = None
    locked_cube_quat_w = None

    # ✅ 平移阶段固定一个高度，不用“当前末端z”做目标，避免自激振荡
    lift_z_target = None  # tensor [num_envs]

    lift_base_ee_pos_w = None
    cube_attached = False
    attach_offset_b = None
    attach_counter = 0
    state_steps = 0
    grasp_xy_w = None

    prev_xy_err = None
    xy_stall_steps = 0
    XY_STALL_WINDOW = 60
    XY_STALL_EPS = 1e-4
    FORCE_DESCEND_AFTER = 90

    SNAP_DIST = 0.004  # m，接近目标时吸附到位，避免最后几毫米抽动

    # -------------------------
    # Helpers
    # -------------------------
    def get_cube_pose_w():
        if hasattr(cube, "data"):
            if hasattr(cube.data, "root_pose_w"):
                pose = cube.data.root_pose_w
                return pose[:, 0:3], pose[:, 3:7]
            if hasattr(cube.data, "body_pose_w"):
                pose = cube.data.body_pose_w[:, 0, :]
                return pose[:, 0:3], pose[:, 3:7]
        if hasattr(cube, "get_world_poses"):
            pos_w, quat_w = cube.get_world_poses()
            return pos_w, quat_w
        raise RuntimeError("Cannot find cube pose on cube.data.")

    def write_cube_pose_w(pos_w, quat_w):
        if hasattr(cube, "write_root_pose_to_sim"):
            cube.write_root_pose_to_sim(torch.cat([pos_w, quat_w], dim=-1))
            if hasattr(cube, "write_root_velocity_to_sim"):
                zero_vel = torch.zeros(pos_w.shape[0], 6, device=pos_w.device)
                cube.write_root_velocity_to_sim(zero_vel)
            return
        if hasattr(cube, "set_world_poses"):
            cube.set_world_poses(pos_w, quat_w)
            return
        if hasattr(cube, "set_world_pose"):
            cube.set_world_pose(pos_w, quat_w)
            return

    def get_table_pose_w():
        if hasattr(table, "data"):
            if hasattr(table.data, "root_pose_w"):
                pose = table.data.root_pose_w
                return pose[:, 0:3], pose[:, 3:7]
            if hasattr(table.data, "body_pose_w"):
                pose = table.data.body_pose_w[:, 0, :]
                return pose[:, 0:3], pose[:, 3:7]
        if hasattr(table, "get_world_poses"):
            pos_w, quat_w = table.get_world_poses()
            return pos_w, quat_w
        raise RuntimeError("Cannot find table pose on table.data.")

    def on_state_enter(new_state: str, target_pos_w_now=None):
        """状态切换时清掉滤波器残余速度，动作更干脆。"""
        nonlocal state_steps, prev_xy_err, xy_stall_steps, lift_z_target
        state_steps = 0
        prev_xy_err = None
        xy_stall_steps = 0
        if target_pos_w_now is not None:
            ee_filter.reset(target_pos_w_now)

        # 进入平移状态时：锁存一个固定高度（不再用当前末端z做目标）
        if new_state == "MOVE_TO_PLACE_XY":
            # 留一点余量给IK，避免贴着限高导致饱和
            # lift_z_target shape: [num_envs]
            lift_z_target = torch.clamp(robot.data.body_pose_w[:, left_arm_cfg.body_ids[0], 2].clone(), max=MAX_LIFT_Z - 0.05)

    step_count = 0

    while simulation_app.is_running():
        step_count += 1
        root_pose_w = robot.data.root_pose_w
        left_ee_pose_w = robot.data.body_pose_w[:, left_arm_cfg.body_ids[0]]
        right_ee_pose_w = robot.data.body_pose_w[:, right_arm_cfg.body_ids[0]]

        left_jacobian = robot.root_physx_view.get_jacobians()[:, left_ee_jacobi_idx, :, left_arm_cfg.joint_ids]
        right_jacobian = robot.root_physx_view.get_jacobians()[:, right_ee_jacobi_idx, :, right_arm_cfg.joint_ids]

        left_joint_pos = robot.data.joint_pos[:, left_arm_cfg.joint_ids]
        right_joint_pos = robot.data.joint_pos[:, right_arm_cfg.joint_ids]

        left_ee_pos_b, left_ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            left_ee_pose_w[:, 0:3], left_ee_pose_w[:, 3:7]
        )
        right_ee_pos_b, right_ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            right_ee_pose_w[:, 0:3], right_ee_pose_w[:, 3:7]
        )

        if left_goal_quat_w is None:
            left_goal_quat_w = left_ee_pose_w[:, 3:7].clone()
        if right_goal_quat_w is None:
            right_goal_quat_w = right_ee_pose_w[:, 3:7].clone()

        cube_pos_w, cube_quat_w = get_cube_pose_w()

        # ✅ cube位姿在 approach 阶段做滤波；下降/夹取阶段会锁定
        if smoothed_cube_pos_w is None:
            smoothed_cube_pos_w = cube_pos_w.clone()
        smoothed_cube_pos_w = smoothed_cube_pos_w + CUBE_POS_ALPHA * (cube_pos_w - smoothed_cube_pos_w)
        cube_pos_w_smooth = smoothed_cube_pos_w
        cube_quat_w_smooth = cube_quat_w

        if cube_home_pos_w is None:
            cube_home_pos_w = cube_pos_w_smooth.clone()

        
        # -------------------------
        # Derive table-top height (robust): assume cube starts on table
        # -------------------------
        CUBE_HALF = 0.02  # cube size is 0.04
        if grasp_xy_w is None:
            # Use initial cube center height to infer table top height
            table_top_z = cube_home_pos_w[:, 2] - CUBE_HALF
        else:
            table_top_z = cube_home_pos_w[:, 2] - CUBE_HALF

        # -------------------------
        # State machine (single shared state; works best with num_envs=1)
        # -------------------------
        state_steps += 1

        # default: keep right arm parked
        right_goal_pos_w[:] = torch.tensor([0.50, -0.30, 1.00], device=robot.device).unsqueeze(0)

        # --- Gripper targets (latched) ---
        if FORCE_GRIPPER_TEST:
            current_left_gripper_target = left_gripper_close.clone()
            gripper_lock_close = True

        # Helper: reach checks
        def reached_pos(target_w: torch.Tensor, tol: float) -> bool:
            err = torch.norm(target_w - left_ee_pose_w[:, 0:3], dim=-1)
            return bool(torch.all(err < tol).item())

        # Helper: clamp EE Z to not go below safe limits unless explicitly descending
        def clamp_ee_target_z(pos_w: torch.Tensor, min_z: torch.Tensor) -> torch.Tensor:
            pos_w = pos_w.clone()
            pos_w[:, 2] = torch.maximum(pos_w[:, 2], min_z)
            return pos_w

        # Compute smoothed cube pose used for approach
        cube_xy = cube_pos_w_smooth[:, 0:2] + GRASP_XY_OFFSET_W.unsqueeze(0)
        cube_center_z = cube_pos_w_smooth[:, 2]

        if state == "APPROACH_ABOVE":
            # Open gripper while approaching
            if not gripper_lock_close:
                current_left_gripper_target = left_gripper_open.clone()

            # target above cube
            target_pos_w = torch.zeros_like(cube_pos_w_smooth)
            target_pos_w[:, 0:2] = cube_xy
            target_pos_w[:, 2] = torch.minimum(cube_center_z + APPROACH_Z, torch.tensor(MAX_LIFT_Z - 0.05, device=robot.device))

            # smooth EE target
            smoothed = ee_filter.step(target_pos_w, sim_dt)
            if torch.norm(smoothed - target_pos_w, dim=-1).max() < SNAP_DIST:
                smoothed = target_pos_w
            left_goal_pos_w = smoothed
            # Transition to descend only after aligning XY (more important than Z)
            xy_err = torch.norm(left_ee_pose_w[:, 0:2] - target_pos_w[:, 0:2], dim=-1)
            z_err = torch.abs(left_ee_pose_w[:, 2] - target_pos_w[:, 2])

            xy_ok = bool(torch.all(xy_err < 0.015).item())   # 1.5cm
            z_ok  = bool(torch.all(z_err  < 0.03 ).item())   # 3cm

            if (xy_ok and z_ok):
                locked_cube_pos_w = cube_pos_w_smooth.clone()
                locked_cube_quat_w = cube_quat_w_smooth.clone()
                grasp_xy_w = locked_cube_pos_w[:, 0:2] + GRASP_XY_OFFSET_W.unsqueeze(0)
                on_state_enter("DESCEND_TO_GRASP", target_pos_w_now=left_goal_pos_w)
                state = "DESCEND_TO_GRASP"
            elif state_steps > STATE_TIMEOUT and bool(torch.all(xy_err < 0.04).item()):
                # timeout fallback: still require "not too far" in XY
                locked_cube_pos_w = cube_pos_w_smooth.clone()
                locked_cube_quat_w = cube_quat_w_smooth.clone()
                grasp_xy_w = locked_cube_pos_w[:, 0:2] + GRASP_XY_OFFSET_W.unsqueeze(0)
                on_state_enter("DESCEND_TO_GRASP", target_pos_w_now=left_goal_pos_w)
                state = "DESCEND_TO_GRASP"

        elif state == "DESCEND_TO_GRASP":
            if locked_cube_pos_w is None:
                locked_cube_pos_w = cube_pos_w_smooth.clone()
                locked_cube_quat_w = cube_quat_w_smooth.clone()
                grasp_xy_w = locked_cube_pos_w[:, 0:2] + GRASP_XY_OFFSET_W.unsqueeze(0)

            if not gripper_lock_close:
                current_left_gripper_target = left_gripper_open.clone()

            # descend to grasp height (around cube center)
            target_pos_w = locked_cube_pos_w.clone()
            target_pos_w[:, 0:2] = grasp_xy_w
            target_pos_w[:, 2] = locked_cube_pos_w[:, 2] + GRASP_Z_OFFSET

            # ensure not below table top + cube half
            min_ee_z = table_top_z + CUBE_HALF + 0.03
            target_pos_w = clamp_ee_target_z(target_pos_w, min_ee_z)

            smoothed = ee_filter.step(target_pos_w, sim_dt)
            if torch.norm(smoothed - target_pos_w, dim=-1).max() < SNAP_DIST:
                smoothed = target_pos_w
            left_goal_pos_w = smoothed

            if reached_pos(target_pos_w, REACH_TOL_DESCEND) or state_steps > DESCEND_PLACE_TIMEOUT:
                on_state_enter("CLOSE_GRIPPER", target_pos_w_now=left_goal_pos_w)
                state = "CLOSE_GRIPPER"
                hold_counter = 0

        elif state == "CLOSE_GRIPPER":
            # latch close
            current_left_gripper_target = left_gripper_close.clone()
            gripper_lock_close = True
            hold_counter += 1

            # stay at current pose (avoid pushing through object)
            left_goal_pos_w = left_ee_pose_w[:, 0:3].clone()

            # attach once the EE is close enough to cube (soft attach)
            if not cube_attached:
                ee_to_cube = torch.norm(cube_pos_w[:, 0:3] - left_ee_pose_w[:, 0:3], dim=-1)
                if bool(torch.all(ee_to_cube < 0.06).item()) and hold_counter > 10:
                    # compute cube pose in EE frame
                    from isaaclab.utils.math import subtract_frame_transforms as _sft
                    attach_pos_ee, attach_quat_ee = _sft(
                        left_ee_pose_w[:, 0:3], left_ee_pose_w[:, 3:7], cube_pos_w, cube_quat_w
                    )
                    attach_offset_b = attach_pos_ee  # keep existing name (used later)
                    locked_cube_pos_w = cube_pos_w.clone()
                    cube_attached = True

            if hold_counter > 25:
                if cube_attached:
                    # decide lift target (keep clearance)
                    current_ee_z = left_ee_pose_w[:, 2]
                    lift_z = torch.maximum(current_ee_z + 0.22, table_top_z + 0.25)
                    lift_z = torch.minimum(lift_z, torch.tensor(MAX_LIFT_Z - 0.05, device=robot.device))
                    lift_z_target = lift_z.clone()
                    on_state_enter("LIFT", target_pos_w_now=left_ee_pose_w[:, 0:3].clone())
                    state = "LIFT"
                else:
                    # failed to get a secure grasp -> retry approach/descend a few times
                    retry_count += 1
                    gripper_lock_close = False
                    current_left_gripper_target = left_gripper_open.clone()
                    if retry_count <= MAX_RETRIES:
                        on_state_enter("APPROACH_ABOVE", target_pos_w_now=left_ee_pose_w[:, 0:3].clone())
                        state = "APPROACH_ABOVE"
                        hold_counter = 0
                    else:
                        done_once = True
                        state = "DONE"

        elif state == "LIFT":
            target_pos_w = left_ee_pose_w[:, 0:3].clone()
            if grasp_xy_w is None:
                grasp_xy_w = cube_pos_w_smooth[:, 0:2] + GRASP_XY_OFFSET_W.unsqueeze(0)
            target_pos_w[:, 0:2] = grasp_xy_w
            if lift_z_target is None:
                lift_z_target = torch.minimum(cube_center_z + 0.35, torch.tensor(MAX_LIFT_Z - 0.05, device=robot.device))
            target_pos_w[:, 2] = lift_z_target

            smoothed = ee_filter.step(target_pos_w, sim_dt)
            if torch.norm(smoothed - target_pos_w, dim=-1).max() < SNAP_DIST:
                smoothed = target_pos_w
            left_goal_pos_w = smoothed

            cube_lifted = bool(torch.all(cube_pos_w[:, 2] > (table_top_z + 0.06)).item())
            if (reached_pos(target_pos_w, REACH_TOL_APPROACH) and cube_lifted) or (state_steps > LIFT_TIMEOUT and cube_lifted):
                on_state_enter("MOVE_TO_PLACE_XY", target_pos_w_now=left_goal_pos_w)
                state = "MOVE_TO_PLACE_XY"
            elif state_steps > LIFT_TIMEOUT and (not cube_lifted):
                # lift didn't pick the cube -> retry from approach
                retry_count += 1
                gripper_lock_close = False
                current_left_gripper_target = left_gripper_open.clone()
                cube_attached = False
                if retry_count <= MAX_RETRIES:
                    on_state_enter("APPROACH_ABOVE", target_pos_w_now=left_goal_pos_w)
                    state = "APPROACH_ABOVE"
                    hold_counter = 0
                else:
                    done_once = True
                    state = "DONE"

        elif state == "MOVE_TO_PLACE_XY":
            # keep carrying at fixed height
            if lift_z_target is None:
                lift_z_target = torch.minimum(left_ee_pose_w[:, 2].clone(), torch.tensor(MAX_LIFT_Z - 0.05, device=robot.device))

            table_pos_w, _ = get_table_pose_w()
            place_xy = table_pos_w[:, 0:2] + PLACE_OFFSET_W[0:2].unsqueeze(0)

            target_pos_w = left_ee_pose_w[:, 0:3].clone()
            target_pos_w[:, 0:2] = place_xy
            target_pos_w[:, 2] = lift_z_target

            smoothed = ee_filter.step(target_pos_w, sim_dt)
            if torch.norm(smoothed - target_pos_w, dim=-1).max() < SNAP_DIST:
                smoothed = target_pos_w
            left_goal_pos_w = smoothed

            xy_err = torch.norm(left_ee_pose_w[:, 0:2] - place_xy, dim=-1)
            if prev_xy_err is not None:
                stall = torch.abs(prev_xy_err - xy_err) < XY_STALL_EPS
                xy_stall_steps = xy_stall_steps + int(bool(torch.all(stall).item()))
            prev_xy_err = xy_err.clone()

            if bool(torch.all(xy_err < REACH_TOL_XY).item()) or state_steps > MOVE_XY_TIMEOUT or xy_stall_steps > XY_STALL_WINDOW:
                on_state_enter("DESCEND_TO_PLACE", target_pos_w_now=left_goal_pos_w)
                state = "DESCEND_TO_PLACE"

        elif state == "DESCEND_TO_PLACE":
            table_pos_w, _ = get_table_pose_w()
            place_xy = table_pos_w[:, 0:2] + PLACE_OFFSET_W[0:2].unsqueeze(0)

            # desired cube center z to sit on table
            place_cube_center_z = table_top_z + CUBE_HALF + 0.001
            # EE target z consistent with grasp offset (GRASP_Z_OFFSET)
            target_pos_w = left_ee_pose_w[:, 0:3].clone()
            target_pos_w[:, 0:2] = place_xy
            target_pos_w[:, 2] = place_cube_center_z + GRASP_Z_OFFSET

            smoothed = ee_filter.step(target_pos_w, sim_dt)
            if torch.norm(smoothed - target_pos_w, dim=-1).max() < SNAP_DIST:
                smoothed = target_pos_w
            left_goal_pos_w = smoothed

            if reached_pos(target_pos_w, REACH_TOL_DESCEND) or state_steps > DESCEND_PLACE_TIMEOUT:
                on_state_enter("OPEN_GRIPPER", target_pos_w_now=left_goal_pos_w)
                state = "OPEN_GRIPPER"
                hold_counter = 0

        elif state == "OPEN_GRIPPER":
            # open slowly, keep cube attached briefly to avoid dropping through table
            current_left_gripper_target = left_gripper_open.clone()
            gripper_lock_close = False
            hold_counter += 1

            # keep EE at place pose during opening
            left_goal_pos_w = left_ee_pose_w[:, 0:3].clone()

            if hold_counter > 20:
                cube_attached = False
                attach_offset_b = None
                on_state_enter("RETREAT", target_pos_w_now=left_ee_pose_w[:, 0:3].clone())
                state = "RETREAT"

        elif state == "RETREAT":
            # retreat upward
            target_pos_w = left_ee_pose_w[:, 0:3].clone()
            target_pos_w[:, 2] = torch.minimum(target_pos_w[:, 2] + 0.20, torch.tensor(MAX_LIFT_Z - 0.05, device=robot.device))

            smoothed = ee_filter.step(target_pos_w, sim_dt)
            left_goal_pos_w = smoothed

            if reached_pos(target_pos_w, REACH_TOL_APPROACH) or state_steps > STATE_TIMEOUT:
                done_once = True
                state = "DONE"

        elif state == "DONE":
            # One-shot pick & place completed: keep gripper open and exit loop
            current_left_gripper_target = left_gripper_open.clone()
            left_goal_pos_w = left_ee_pose_w[:, 0:3].clone()
            break

        # -------------------------
        # Soft-attach cube to gripper (no穿模: clamp height)
        # -------------------------
        def quat_mul(q, r):
            # q,r: (N,4) wxyz
            w1, x1, y1, z1 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            w2, x2, y2, z2 = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
            return torch.stack([
                w1*w2 - x1*x2 - y1*y2 - z1*z2,
                w1*x2 + x1*w2 + y1*z2 - z1*y2,
                w1*y2 - x1*z2 + y1*w2 + z1*x2,
                w1*z2 + x1*y2 - y1*x2 + z1*w2
            ], dim=-1)

        def quat_conj(q):
            return torch.stack([q[:, 0], -q[:, 1], -q[:, 2], -q[:, 3]], dim=-1)

        def quat_rotate(q, v):
            # rotate v by q
            v_as_quat = torch.cat([torch.zeros(v.shape[0], 1, device=v.device), v], dim=-1)
            return quat_mul(quat_mul(q, v_as_quat), quat_conj(q))[:, 1:4]

        def combine_transform(p1, q1, p2, q2):
            # (p1,q1) ⊕ (p2,q2)
            p = p1 + quat_rotate(q1, p2)
            q = quat_mul(q1, q2)
            # normalize q
            q = q / torch.norm(q, dim=-1, keepdim=True).clamp_min(1e-9)
            return p, q

        if cube_attached and (attach_offset_b is not None):
            # We stored cube pose in EE frame (position only); keep cube aligned with gripper
            # Note: we keep cube orientation fixed in world to avoid weird spin
            desired_cube_pos_w = left_ee_pose_w[:, 0:3] + quat_rotate(left_ee_pose_w[:, 3:7], attach_offset_b)
            desired_cube_quat_w = cube_quat_w.clone()
            # clamp to table top
            desired_cube_pos_w[:, 2] = torch.maximum(desired_cube_pos_w[:, 2], table_top_z + CUBE_HALF + 0.001)
            # smooth cube motion slightly to avoid teleport jitters
            cube_pos_w = cube_pos_w + 0.45 * (desired_cube_pos_w - cube_pos_w)
            write_cube_pose_w(cube_pos_w, desired_cube_quat_w)

        # -------------------------
        # IK control: convert goals to base frame and apply
        # -------------------------
        # left goal
        left_goal_pos_b, left_goal_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            left_goal_pos_w, left_goal_quat_w
        )
        left_ik_commands[:, 0:3] = left_goal_pos_b
        left_ik_commands[:, 3:7] = left_goal_quat_b
        left_arm_ik_controller.set_command(left_ik_commands)
        left_joint_pos_des = left_arm_ik_controller.compute(left_ee_pos_b, left_ee_quat_b, left_jacobian, left_joint_pos)
        robot.set_joint_position_target(left_joint_pos_des, joint_ids=left_arm_cfg.joint_ids)

        # right arm: keep current (or park at right_goal_pos_w)
        right_goal_pos_b, right_goal_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            right_goal_pos_w, right_goal_quat_w
        )
        right_ik_commands[:, 0:3] = right_goal_pos_b
        right_ik_commands[:, 3:7] = right_goal_quat_b
        right_arm_ik_controller.set_command(right_ik_commands)
        right_joint_pos_des = right_arm_ik_controller.compute(right_ee_pos_b, right_ee_quat_b, right_jacobian, right_joint_pos)
        robot.set_joint_position_target(right_joint_pos_des, joint_ids=right_arm_cfg.joint_ids)

        # grippers
        robot.set_joint_position_target(current_left_gripper_target, joint_ids=left_gripper_cfg.joint_ids)
        robot.set_joint_position_target(right_gripper_open, joint_ids=right_gripper_cfg.joint_ids)

        # write to sim and step
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)

        # debug prints
        if PRINT_GRIPPER_DEBUG and (step_count % PRINT_EVERY_N_STEPS == 0):
            lgj = robot.data.joint_pos[:, left_gripper_cfg.joint_ids]
            print(f"[step {step_count}] state={state} | ee={left_ee_pose_w[0,0:3].tolist()} | cube={cube_pos_w[0].tolist()} | grip_mean={lgj.mean().item():.3f}")

def main():
    """Main function."""
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device, dt=1.0/120.0)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view((3.5, 0.0, 3.2), (0.0, 0.0, 0.5))

    scene_cfg = NewRobotsSceneCfg(num_envs=args_cli.num_envs, env_spacing=args_cli.env_spacing)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    print("[INFO]: Setup complete. Running pick-and-place state machine...")
    run_simulator(sim, scene)

if __name__ == "__main__":
    main()
    simulation_app.close()
