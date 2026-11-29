"""Bridge the shared ManiSkill environment to the Graph–Mamba policy."""

from envs.maniskill.gt_state import _finger_pad_origin, _LEFT_TIP_LOCAL, _RIGHT_TIP_LOCAL
from graph.scene_geometry import scene_graph
from recurrent.common import CONTROL_MODE, to_action_tensor
from recurrent.surface_state import robot15_from_values


def main_camera(observation):
    """Read only the shared factory's base-camera observation."""
    sensor = observation["sensor_data"]["base_camera"]
    calibration = observation["sensor_param"]["base_camera"]
    return {
        **{key: sensor[key][0].cpu().numpy() for key in ("rgb", "depth")},
        **{key: calibration[key][0].cpu().numpy()
           for key in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl")},
    }


def measured_robot15(env):
    """Use current Panda kinematics with the legacy Robot15 pad origins."""
    agent = env.unwrapped.agent
    return robot15_from_values(*[
        value[0].detach().cpu().numpy()
        for value in (
            agent.tcp.pose.raw_pose,
            _finger_pad_origin(agent.finger1_link, _LEFT_TIP_LOCAL),
            _finger_pad_origin(agent.finger2_link, _RIGHT_TIP_LOCAL),
            agent.robot.get_qpos()[..., -2:],
        )
    ])


def graph_from_observation(observation, *, max_nodes, neighbors):
    camera = main_camera(observation)
    return scene_graph(camera["depth"], camera["intrinsic_cv"], camera["extrinsic_cv"],
                       max_nodes=max_nodes, neighbors=neighbors)


def reset_episode(env, controller, *, seed):
    task = env.unwrapped
    if (task.control_mode != CONTROL_MODE or task.num_envs != 1
            or env.action_space.shape not in ((7,), (1, 7))):
        raise ValueError("Graph–Mamba requires the Panda pd_ee_delta_pose Action7 controller")
    observation, _ = env.reset(seed=seed)
    controller.reset()
    return observation


def policy_step(env, observation, controller, *, max_nodes, neighbors):
    graph = graph_from_observation(observation, max_nodes=max_nodes, neighbors=neighbors)
    action = controller.act(graph, measured_robot15(env))
    result = env.step(to_action_tensor(action, env))
    return graph, action, result
