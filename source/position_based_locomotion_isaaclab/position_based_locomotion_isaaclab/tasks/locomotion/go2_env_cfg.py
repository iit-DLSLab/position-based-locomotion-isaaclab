import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import (
    ContactSensorCfg,
    RayCasterCfg,
    MultiMeshRayCasterCfg,
    patterns,
)
from isaaclab.sim import SimulationCfg
from isaaclab_tasks.utils import PresetCfg

from isaaclab_newton.physics import (
    KaminoPADMMSolverCfg,
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab.envs import ViewerCfg
from isaaclab.terrains import FlatPatchSamplingCfg, TerrainImporterCfg
import isaaclab.terrains as terrain_gen
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.sensors import ImuCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import GaussianNoiseCfg, NoiseModelWithAdditiveBiasCfg

from position_based_locomotion_isaaclab.assets.go2_asset import GO2_CFG 
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

import position_based_locomotion_isaaclab.tasks.custom_events as custom_events
import position_based_locomotion_isaaclab.tasks.custom_curriculums as custom_curriculums

@configclass
class EventCfg:
    """Configuration for randomization."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.2, 1.25),
            "dynamic_friction_range": (0.2, 1.25),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-5.0, 5.0),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        },
    )

    scale_all_link_masses = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "mass_distribution_params": (0.9, 1.1),
                "operation": "scale"},
    )

    
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (-5.0, 5.0),
            "torque_range": (-5.0, 5.0),
        },
    )
    
    
    joint_parameters = EventTerm(
        func=custom_events.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]), 
            "friction_distribution_params": (0.8, 1.2),
            "armature_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    pace_actuator_delay = EventTerm(
        func=custom_events.randomize_pace_actuator_delay,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "min_delay": 0,
        },
    )
    
    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
                                   "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5)}},
    )



@configclass
class PhysicsCfg(PresetCfg):
    isaacsim_physx = PhysxCfg(gpu_max_rigid_patch_count=2**23)
    ovphysx = OvPhysxCfg(gpu_max_rigid_patch_count=2**23)
    physx = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=1000,
            nconmax=300,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=2,
        debug_mode=False,
        default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0),
    )
    newton_kamino = NewtonCfg(solver_cfg=KaminoPADMMSolverCfg(max_contacts_per_world=64))
    default = newton_mjwarp


@configclass
class CommandsCfg:
    """Position-goal command of the policy: one goal per episode, the desired heading follows the line connecting
    the current base position to the goal."""

    goal_distance_range = (1.0, 2.2)
    goal_bearing_range = (-3.141592653589793, 3.141592653589793)
    goal_command_distance_clip = 2.0
    goal_radius = 0.2
    goal_forward_heading_tolerance = 0.35
    # The desired heading locks once the base is within goal_radius and unlocks only
    # beyond this distance. It also gates the heading reward (AME-2 uses 0.5 m).
    goal_heading_radius = 0.5
    # Fraction of episodes that start at the goal with a random heading to track,
    # i.e. rotation in place as commanded by the joystick at deploy time.
    near_goal_episode_probability = 0.12
    # Fraction of the near-goal episodes whose desired heading is the initial yaw of the base, so the goal is already
    # reached at the start and the robot only has to stand still (the others rotate in place)
    near_goal_stand_fraction = 0.5

    visualize_goal = True
    goal_visualization_radius = 0.12
    goal_visualization_height_offset = 0.15


@configclass
class ActionsCfg:
    """Policy actions: joint position offsets from the default joint positions, scaled by action_scale."""

    action_space = 12
    action_scale = 0.5

    # Desired clip actions
    desired_clip_actions = 6.0
    use_filter_actions = True
    action_filter_alpha = 0.8 # exponential moving average, lower is smoother but adds delay

    # at every time-step add gaussian noise + bias. The bias is a gaussian sampled at reset
    action_noise_model: NoiseModelWithAdditiveBiasCfg = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.05, operation="add"),
        bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.015, operation="abs"),
    )


@configclass
class RewardsCfg:
    """Reward scales and parameters (custom_rewards.py). Some parameters are also used elsewhere, as noted next to them."""

    # Desired tracking variables
    desired_base_height = 0.30 # also used by the privileged observations of the critic
    desired_feet_height = 0.05
    foot_radius = 0.022 # radius of the foot collision sphere

    # Periodic gait: a clock signal in the observation and the phase-based rewards impose the gait (contact timing
    # and foot sequence). Aperiodic: no clock, the gait emerges from feet_air_time, feet_swing_trajectory_aperiodic
    # and feet_min_stance_contacts. The foot sequence is then left to the policy.
    # Also sets the clock signal of the observations (observations_cfg.use_clock_signal)
    use_periodic_gait = True

    # Gait: step frequency, duty factor and phase offset of each leg for the periodic rewards. Also used by the clock
    # signal of the observations and read by the deploy
    desired_gait = "trot"  # "trot" or "crawl"
    if(desired_gait == "trot"):
        # Desired step freq and duty factor (if periodic gait contact suggestion is used)
        desired_step_freq = 1.4
        desired_duty_factor = 0.65
        desired_phase_offset = [0.0, 0.5, 0.5, 0.0] #FL, FR, RL, RR
    else:
        desired_step_freq = 1.0
        desired_duty_factor = 0.75
        desired_phase_offset = [0.5, 1.0, 0.75, 1.25] #FL, FR, RL, RR

    # AME-2 goal-reaching reward parameters.
    goal_position_tracking_window_s = 4.0
    goal_heading_tracking_window_s = 2.0
    # Width of the 1 / (1 + (error / std)^2) kernels (AME-2: 2 m and 1 rad, too flat near the goal, see
    # goal_position_tracking and goal_heading_tracking)
    goal_position_kernel_std = 0.25
    goal_heading_kernel_std = 0.25
    goal_moving_velocity_range = (0.2, 0.4)
    goal_velocity_alignment_cosine = 0.5


    # Position-based task rewards from AME-2 (Table I).
    goal_position_tracking_reward_scale = 20.0
    goal_heading_tracking_reward_scale = 10.0
    moving_to_goal_reward_scale = 2.0
    # Squared excess of the horizontal base speed over goal_moving_velocity_range[1], in every phase of the episode
    # (also inside the goal radius and in the final window), so the robot never runs to the goal
    base_speed_excess_reward_scale = -50.0


    # Tracking reward scale
    yaw_rate_reward_scale = 0.2
    z_vel_reward_scale = -2.0
    ang_vel_reward_scale = -0.25
    orientation_reward_scale = -10.0
    height_reward_scale = 2.0


    # Joint reward scale
    joints_torque_reward_scale = -2.5e-6
    joints_accel_reward_scale = -2.5e-7
    joints_energy_reward_scale = -1e-4
    joints_hip_position_reward_scale = 0.0
    joints_thigh_position_reward_scale = 0.0
    joints_calf_position_reward_scale = 0.0


    # Undesired contacts reward scale (bodies penalized according to the contact curriculum, see curriculum_cfg)
    undersired_contact_reward_scale = -1.0
    action_rate_reward_scale = -0.01
    action_smoothness_reward_scale = -0.001


    # Feet reward scale
    # Desired contact and air times follow desired_duty_factor / desired_step_freq
    feet_air_time_reward_scale = 1.0
    feet_air_time_variance_reward_scale = -1.0  * 0.0

    feet_height_clearance_aperiodic_reward_scale = 0.25 * 0.0
    feet_height_clearance_periodic_reward_scale = 0.25 * 0.0

    feet_height_clearance_mujoco_aperiodic_reward_scale = 0.25 * 0.0
    feet_swing_trajectory_aperiodic_reward_scale = 0.0 if use_periodic_gait else 0.25

    feet_height_clearance_mujoco_periodic_reward_scale = 0.25 * 0.0
    # Rewards the swing height only where the phase says swing, so it imposes the gait as well: periodic gait only
    feet_swing_trajectory_periodic_reward_scale = 0.25 if use_periodic_gait else 0.0

    feet_slide_reward_scale = -0.25

    feet_landing_vel_reward_scale = -0.1
    feet_landing_height = 0.02 # foot height above terrain below which the downward velocity is penalized

    feet_to_hip_distance_reward_scale = -3.0
    # This is used in loocmotion_env.py for the above reward
    desired_hip_offset = 0.095

    feet_edge_stance_reward_scale = -0.0
    feet_edge_swing_reward_scale = -0.0
    feet_edge_swing_margin = 0.04 # desired horizontal distance of the swing foot from a riser face [m]
    feet_edge_swing_height_margin = 0.01 # the foot bottom has to be this much below the riser top to be penalized, and this much above its base to count as touching it [m]
    feet_edge_height_threshold = 0.05 # height jump between two neighboring points of the edge height grid that counts as an edge, shared by feet_edge_stance, feet_edge_swing and feet_vertical_surface_contacts [m]
    feet_edge_stance_margin = 0.04 # desired horizontal distance of the stance foot sphere from an edge (step lip or riser base) [m]
    visualize_feet_edge_stance_zone = False # black dots on the edge height grid where a stance foot is penalized by feet_edge_stance, white elsewhere (for play with a few envs)
    visualize_feet_edge_swing_zone = False # transparent red cylinders where a swing foot is penalized by feet_edge_swing

    feet_vertical_surface_contacts_reward_scale = -2.5

    # Contact suggestion reward scale (the periodic one follows the phase of the clock: periodic gait only)
    periodic_contact_suggestion_reward_scale = 1.0 if use_periodic_gait else 0.0
    stance_contact_suggestion_reward_scale = 2.0

    # Maximum number of feet in the air at the same time: every foot beyond it is penalized. A crawl keeps at least
    # 3 feet on the ground (1 in the air), a trot at least the stance diagonal (2 in the air), so no flight phase.
    # Without the clock this is what shapes the emergent gait. No support polygon term: in a dynamic crawl the CoM
    # may leave the support triangle.
    max_feet_in_air = 1 if desired_gait == "crawl" else 2
    feet_min_stance_contacts_reward_scale = -0.0
    # [s] air time before a foot counts as lifted: ignores the swing hand-over overlaps of a crawl. None for a trot,
    # where it would leave a short flight phase free
    feet_min_stance_contacts_grace = 0.05 if desired_gait == "crawl" else 0.0


@configclass
class ObservationsCfg:
    """Observations of the actor and of the critic (asymmetric ppo): terms, history, noise and sizes."""

    # clock signal for periodic gait (sin and cos of the phase of each leg), only with a periodic gait
    use_clock_signal = RewardsCfg().use_periodic_gait

    # observation history
    use_observation_history = True
    if(use_observation_history):
        history_length = 5
    else:
        history_length = 1

    # asymmetric ppo: the critic gets privileged observations
    use_asymmetric_ppo = True

    # Sizes of the actor observation (single step and with the history) and of the critic observation, computed in
    # the __post_init__ of the env cfg from the terms above and RMA
    single_observation_space: int = 0
    observation_space: int = 0
    state_space: int = 0

    # at every time-step add gaussian noise + bias. The bias is a gaussian sampled at reset.
    # The std is set separately for each observation term with observation_noise_std below
    observation_noise_model: NoiseModelWithAdditiveBiasCfg = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=GaussianNoiseCfg(mean=0.0, operation="add"),
        bias_noise_cfg=GaussianNoiseCfg(mean=0.0, operation="abs"),
    )
    # (noise std, bias std) for each observation term
    observation_noise_std = {
        "base_linear": (0.05, 0.01),
        "base_ang_vel": (0.05, 0.01),
        "projected_gravity": (0.05, 0.01),
        "commands": (0.01, 0.01),
        "joint_pos": (0.01, 0.01),
        "joint_vel": (0.1, 0.01),
        "actions": (0.01, 0.01),
        "clock": (0.01, 0.01),
        "height_map": (0.02, 0.01),
        "rma": (0.02, 0.01),
    }


@configclass
class ConcurrentStateEstimatorCfg:
    """Concurrent state estimator: network trained alongside the policy that predicts the base linear velocity
    from the history of the proprioceptive observations."""

    concurrent_state_est_network_type = "tcn" # "mlp" or "tcn"

    concurrent_state_est_output_space = 3 #lin_vel_b

    #single_concurrent_state_est_observation_space = 3 # base linear acceleration
    single_concurrent_state_est_observation_space = 3 # base angular velocity
    single_concurrent_state_est_observation_space += 3 # projected gravity in base frame
    single_concurrent_state_est_observation_space += 4 # position/heading goal command
    single_concurrent_state_est_observation_space += 12 # joint positions
    single_concurrent_state_est_observation_space += 12 # joint velocities
    single_concurrent_state_est_observation_space += 12 # last actions
    concurrent_state_est_history_length = 5
    concurrent_state_est_observation_space = single_concurrent_state_est_observation_space*concurrent_state_est_history_length

    concurrent_state_est_batch_size = 512
    concurrent_state_est_train_epochs = 1000
    concurrent_state_est_lr = 1e-3
    concurrent_state_est_ep_saving_interval = 1000
    concurrent_state_est_ep_saving_start = 6000
    # If True, between ep_saving_start and ep_saving_start + ep_saving_interval the velocity
    # fed to the policy blends ground truth and SE prediction with a decreasing alpha on ground truth
    concurrent_state_est_blend_transition = True


@configclass
class RMACfg:
    """Rapid Motor Adaptation: network that estimates the privileged parameters (or their latent encoding) from
    the history of the proprioceptive observations."""

    rma_network_type = "mlp" # "mlp" or "tcn"
    rma_use_latent_space = False
    if(rma_use_latent_space):
        rma_latent_space = 8
        rma_latent_encoder_hidden_features = 128
        rma_latent_encoder_seed = 0

    rma_privileged_observation_space = 12 # P gain
    rma_privileged_observation_space += 12 # D gain
    rma_privileged_observation_space += 3 # clean linear velocity
    rma_privileged_observation_space += 1 # base height error
    rma_privileged_observation_space += 1 # terrain pitch
    rma_privileged_observation_space += 4 # foot contacts

    rma_output_space = rma_latent_space if rma_use_latent_space else rma_privileged_observation_space

    #single_rma_observation_space = 3 # base linear acceleration
    single_rma_observation_space = 3 # base angular velocity
    single_rma_observation_space += 3 # projected gravity in base frame
    single_rma_observation_space += 4 # position/heading goal command
    single_rma_observation_space += 12 # joint positions
    single_rma_observation_space += 12 # joint velocities
    single_rma_observation_space += 12 # last actions
    rma_history_length = 5
    rma_observation_space = single_rma_observation_space*rma_history_length

    rma_batch_size = 512
    rma_train_epochs = 1000
    rma_lr = 1e-3
    rma_ep_saving_interval = 1000
    rma_ep_saving_start = 6000


@configclass
class CurriculumCfg:
    """Contact curriculum and terrain curriculum (the latter only for the rough envs, no effect on flat ground).
    Terrain curriculum:
    - "none": tiles of random type and difficulty, each env stays on the tile assigned at the start
    - "goal": tiles laid out by difficulty (rows) and type (cols), each env moves one level up when it reaches the goal
      and one down when it ends far from it, with a random replay of the easier levels
    - "sgs": same layout, the tile and the direction of the goal of each episode are drawn by Success-Guided Sampling"""

    # The undesired contacts reward always penalizes trunk, hips, thighs and calves (the head is part of the trunk body).
    # Contact curriculum, in learning iterations. Before it ends, trunk and hip contacts terminate the episode.
    # Afterwards contacts do not terminate the episode, and the head contacts against the terrain (shape-level
    # head_contact_sensor) are penalized as well. Without the curriculum contacts never terminate the episode and the
    # head is not penalized separately.
    use_contact_curriculum = False
    contact_curriculum_iterations = 2000

    terrain_curriculum = "sgs" # "none" | "goal" | "sgs"

    # goal: with this probability an episode replays a random level between curriculum_start_level and the reached
    # one (see custom_curriculums.update_terrain_levels_with_replay)
    curriculum_replay_probability = 0.2
    curriculum_start_level = 0

    # sgs (see sgs.py and arXiv:2610.12465). An episode is a success if the robot does not fall and ends within
    # 1.2 x goal_radius of the goal (as Episode_Metrics/goal_reached). The near-goal episodes are not recorded
    sgs_num_directions = 4 # goal direction bins (world-frame bearing), configurations = rows x cols x sgs_num_directions of the terrain
    # Outcomes kept for each configuration: few, so that the success rate follows the policy (with 10 x 20 tiles and
    # 4 directions each configuration is visited about every 10 iterations with 4096 envs)
    sgs_history_length = 16
    sgs_target_success = 0.66 # success rate with the highest sampling probability (paper 0.66, reference code 0.8)
    sgs_kappa = 5.0 # concentration of the Beta-shaped score around sgs_target_success
    sgs_temperature = 2.0 # softmax temperature
    sgs_eps = 1e-8
    sgs_neighbor = 0.25 # the success rate of a level is lifted to at least sgs_neighbor x the one of the level below


@configclass
class Go2FlatEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 15.0
    decimation = 4


    # an imu sensor in case we don't want any state estimator (for now we can't use sites from the xml)
    imu = ImuCfg(
        prim_path="/World/envs/env_.*/Robot/Geometry/base",
        offset=ImuCfg.OffsetCfg(
            pos=(-0.02557, 0, 0.04232)
        ),
        debug_vis=False)


    base_state_source = "ground_truth"  # "ground_truth" | "imu" | "concurrent_se"
    # Concurrent state estimator of the base linear velocity (only with base_state_source == "concurrent_se")
    concurrent_state_est_cfg: ConcurrentStateEstimatorCfg | None = (
        ConcurrentStateEstimatorCfg() if base_state_source == "concurrent_se" else None
    )

    # Rapid Motor Adaptation: estimate of the privileged parameters (gains, contacts) from the proprioceptive history
    use_rma = False
    rma_cfg: RMACfg | None = RMACfg() if use_rma else None

    # Contact curriculum and terrain curriculum: none, goal reaching based (with replay) or Success-Guided Sampling
    curriculum_cfg: CurriculumCfg = CurriculumCfg()

    # The episode terminates when the base tilts more than this angle from the vertical [rad], in every phase of the
    # contact curriculum, so that a fallen robot does not keep collecting penalties until the time out.
    # pi/2: the trunk is upside down (its up axis points below the horizontal)
    tilt_termination_angle = 1.5708


    # Base-centered height scanner for pose-related rewards and privileged observations.
    pose_height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/Geometry/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.2, 0.0, 2.0)),
        ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=0.2, size=[0.6, 0.6]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )

    # Template copied onto each foot link to measure the terrain immediately around that foot.
    foot_height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/Geometry/base/FL_hip/FL_thigh/FL_calf/FL_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.1, 0.1]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        render_interval=decimation,
        #disable_contact_processing=True,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            # "max" (not "multiply"): Newton/MJWarp ignores "multiply" and always uses max (IsaacLab PR #8877).
            # With max + low ground mu, effective mu = max(0.2, robot mu) -> spans the full randomized range on all backends.
            friction_combine_mode="max",
            restitution_combine_mode="multiply",
            static_friction=0.2,
            dynamic_friction=0.2,
            restitution=0.0,
        ),
        physics=PhysicsCfg(),
        use_newton_actuators=False,
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            # "max" (not "multiply"): Newton/MJWarp ignores "multiply" and always uses max (IsaacLab PR #8877).
            # With max + low ground mu, effective mu = max(0.2, robot mu) -> spans the full randomized range on all backends.
            friction_combine_mode="max",
            restitution_combine_mode="multiply",
            static_friction=0.2,
            dynamic_friction=0.2,
            restitution=0.0,
        ),
        debug_vis=False,
    )


    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    # events
    events: EventCfg = EventCfg()

    # commands: position goal
    commands_cfg: CommandsCfg = CommandsCfg()

    # actions: size, scale, clip, filter and noise
    actions_cfg: ActionsCfg = ActionsCfg()

    # observations: terms, history, noise and sizes of the actor and critic observations
    observations_cfg: ObservationsCfg = ObservationsCfg()

    # rewards: scales and parameters
    rewards_cfg: RewardsCfg = RewardsCfg()


    # robot
    robot: ArticulationCfg = GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, update_period=0.005, track_air_time=True
    )
    # Contacts of the head (the head_upper and head_lower collision geoms of the base in go2.xml) against the
    # terrain, used by the undesired contacts reward. Shape-level contact sensing is Newton only.
    head_contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/Geometry/base",
        sensor_shape_prim_expr=[
            "/World/envs/env_.*/Robot/Geometry/base/head_upper",
            "/World/envs/env_.*/Robot/Geometry/base/head_lower",
        ],
        filter_shape_prim_expr=["/World/ground/.*"],
        history_length=3,
        update_period=0.005,
    )

    desired_joints_order = ['FL_hip_joint', 'FR_hip_joint', 'RL_hip_joint', 'RR_hip_joint',
                           'FL_thigh_joint', 'FR_thigh_joint', 'RL_thigh_joint', 'RR_thigh_joint',
                           'FL_calf_joint', 'FR_calf_joint', 'RL_calf_joint', 'RR_calf_joint']

    # Sign of each joint type after the left-right reflection (agents/rsl_rl_symmetry.py), from the MJCF kinematics:
    # the hip axes are along +x on both sides, so the hips change sign
    symmetry_joint_signs = {"hip": -1.0, "thigh": 1.0, "calf": 1.0}


    def __post_init__(self) -> None:
        obs = self.observations_cfg

        # Size of the actor observation
        obs.observation_space = 3 # base linear velocity
        obs.observation_space += 3 # base angular velocity
        obs.observation_space += 3 # projected gravity in base frame
        obs.observation_space += 4 # goal in base frame (x/y) and relative heading (sin/cos)
        obs.observation_space += 12 # joint positions
        obs.observation_space += 12 # joint velocities
        obs.observation_space += 12 # last actions
        if(obs.use_clock_signal):
            obs.observation_space += 8 # clock signal for periodic gait (sin and cos of the phase of each leg)
        obs.single_observation_space = obs.observation_space # Usefull for concatenating history
        obs.observation_space *= obs.history_length # observation history
        if(self.use_rma):
            obs.observation_space += self.rma_cfg.rma_output_space

        # Size of the critic observation (asymmetric ppo)
        if(obs.use_asymmetric_ppo):
            obs.state_space = obs.observation_space
            obs.state_space += 5 # full position/heading goal command and remaining seconds
            obs.state_space += 12 #P gain
            obs.state_space += 12 #D gain
            obs.state_space += 2 #base pitch and height
            obs.state_space += 3 #clean lin vel b
            obs.state_space += 4 #contacts foot
            obs.state_space += 8 #feet air and contact time
            obs.state_space += 4 #foot error

            pattern_cfg = self.pose_height_scanner.pattern_cfg
            height_map_x_points = int(round(pattern_cfg.size[0] / pattern_cfg.resolution)) + 1
            height_map_y_points = int(round(pattern_cfg.size[1] / pattern_cfg.resolution)) + 1
            obs.state_space += height_map_x_points * height_map_y_points
            if getattr(self, "edge_height_scanner", None) is not None:
                obs.state_space += 4 # feet distance from the closest edge (only with the edge height scanner)
        else:
            obs.state_space = 0

        # Isaac Lab (DirectRLEnv) reads the spaces and the noise models from the env cfg
        self.action_space = self.actions_cfg.action_space
        self.action_noise_model = self.actions_cfg.action_noise_model
        self.observation_space = obs.observation_space
        self.state_space = obs.state_space
        self.observation_noise_model = obs.observation_noise_model


@configclass
class Go2RoughBlindEnvCfg(Go2FlatEnvCfg):

    ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
        # set by the env from curriculum_cfg.terrain_curriculum: with a terrain curriculum ("goal" or "sgs") the
        # tiles are laid out by difficulty (rows) and type (cols, by proportion), otherwise randomly
        curriculum=False,
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(
                proportion=0.1
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.1, noise_range=(0.02, 0.06), noise_step=0.02, border_width=0.25
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.2, grid_width=1.5, grid_height_range=(0.05, 0.30), platform_width=2.0,
                flat_patch_sampling={
                    "box_spawn": FlatPatchSamplingCfg(
                        num_patches=128,
                        patch_radius=[0.0, 0.2, 0.45],
                        x_range=(-3.0, 3.0),
                        y_range=(-3.0, 3.0),
                        # Heights are relative to the elevated central platform.
                        # Exclude it so episodes can start on lower grid cells.
                        z_range=(-1.0, -0.01),
                        max_height_diff=0.001,
                    ),
                },
            ),
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.1, slope_range=(0.2, 0.4), platform_width=2.0, border_width=0.25
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.1, slope_range=(0.2, 0.4), platform_width=2.0, border_width=0.25
            ),
            "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.2, step_height_range=(0.05, 0.22), step_width=0.3,
                platform_width=3.0, border_width=1.0, holes=False,
            ),
            "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.2, step_height_range=(0.05, 0.22), step_width=0.3,
                platform_width=3.0, border_width=1.0, holes=False,
            ),
        },
    )

    def __post_init__(self) -> None:
        super().__post_init__()

        # same ground (physics material) of the flat env, but with the rough terrain generator
        self.terrain.terrain_type = "generator"
        self.terrain.terrain_generator = self.ROUGH_TERRAINS_CFG
        self.terrain.max_init_terrain_level = 10
        self.terrain.visual_material = sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        )


    # we add a height scanner for the feet edge rewards (only used in the rewards, so also for blind locomotion)
    # The critic always gets the distance of each foot from the closest edge of the edge height grid (privileged, see
    # custom_observations._get_privileged_observation_asymmetric)
    edge_height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/Geometry/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[1.2, 1.2]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@configclass
class Go2RoughVisionEnvCfg(Go2RoughBlindEnvCfg):

    def __post_init__(self) -> None:
        super().__post_init__()

        pattern_cfg = self.perceptive_height_scanner.pattern_cfg
        height_map_x_points = int(round(pattern_cfg.size[0] / pattern_cfg.resolution)) + 1
        height_map_y_points = int(round(pattern_cfg.size[1] / pattern_cfg.resolution)) + 1
        self.observations_cfg.observation_space += height_map_x_points * height_map_y_points
        self.observation_space = self.observations_cfg.observation_space
        if self.observations_cfg.use_asymmetric_ppo:
            self.observations_cfg.state_space += height_map_x_points * height_map_y_points # the critic also gets the actor obs
            self.state_space = self.observations_cfg.state_space

        self.rewards_cfg.feet_edge_stance_reward_scale = -0.0
        self.rewards_cfg.feet_edge_swing_reward_scale = -0.0

    # green dots on the terrain hit by the perceptive height scanner, red dots on the height map seen by the policy
    # (with the observation noise)
    visualize_perceptive_height_with_noise = False

    # we add a height scanner for perceptive locomotion
    perceptive_height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/Geometry/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 2.0)),
        ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.0, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
