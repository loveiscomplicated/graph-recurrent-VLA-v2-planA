"""Simulator-independent configuration for the Panda benchmark."""
from dataclasses import dataclass, field

ENV_ID = "PegInsertionSide-v1"
CONTROL_MODE = "pd_ee_delta_pose"
ROBOT_SCHEMA = "panda_qpos_qvel_tcp_world_v1"
ROBOT_DIM = 25
ACTION_DIM = 7
SHARED_CAMERA_PROFILE = "shared_peg_v1"
SHARED_CAMERA_EYE = (0.65, -0.30, 0.65)
SHARED_CAMERA_TARGET = (0.065, 0.297, 0.11)
SHARED_CAMERA_VERTICAL_FOV = 90.0


@dataclass(frozen=True)
class EnvConfig:
    camera: str = "base_camera"
    device: str = "cpu"
    render_backend: str | None = None
    horizon: int = 250
    sensor_configs: dict = field(default_factory=dict)
    camera_profile: str | None = SHARED_CAMERA_PROFILE

    def __post_init__(self):
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("env.horizon must be a positive integer")
        if self.device not in {"cpu", "cuda"} or not isinstance(self.sensor_configs, dict):
            raise ValueError("Expected env.device cpu/cuda and env.sensor_configs mapping")
        if not isinstance(self.camera, str) or not self.camera:
            raise ValueError("env.camera must be a nonempty sensor name")
        if self.camera_profile not in {None, SHARED_CAMERA_PROFILE}:
            raise ValueError(f"Unknown camera profile: {self.camera_profile}")
        if self.camera_profile == SHARED_CAMERA_PROFILE and self.camera != "base_camera":
            raise ValueError("The shared camera profile requires base_camera")
        if self.camera_profile == SHARED_CAMERA_PROFILE:
            overrides = dict(self.sensor_configs)
            overrides.update(overrides.get("base_camera", {}))
            if "pose" in overrides or "fov" in overrides:
                raise ValueError("The shared camera profile fixes base_camera pose and field of view")


def observation_contract(config: EnvConfig) -> dict:
    contract = {
        "environment": ENV_ID,
        "control_mode": CONTROL_MODE,
        "action_schema": "normalized_delta_pose_rot_norm_v1",
        "camera": config.camera,
        "sensor_configs": config.sensor_configs,
        "robot_schema": ROBOT_SCHEMA,
        "depth_unit": "m",
        "camera_transform": "world_to_camera_cv",
    }
    if config.camera_profile is not None:
        contract["camera_profile"] = config.camera_profile
    return contract
