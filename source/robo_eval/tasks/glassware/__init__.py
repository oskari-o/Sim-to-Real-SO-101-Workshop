"""Our custom SO-101 task family: a transparent bottle and a cut-crystal tumbler (pouring).

The gym ids keep their original Lerobot-So101-Teleop-* names so existing commands and recorded
datasets keep working. See docs/glassware.md.
"""
import gymnasium as gym

_ENVS = {
    # Vials-to-rack scene plus the transparent bottle prop
    "Lerobot-So101-Teleop-Vials-Bottle": "vials_bottle_env_cfg:VialsBottleEnvCfg",
    "Lerobot-So101-Teleop-Vials-Bottle-DR": "vials_bottle_env_cfg:VialsBottleDREnvCfg",
    # Mat + bottle (with pour spout) + tumbler only
    "Lerobot-So101-Teleop-Glassware": "glassware_env_cfg:GlasswareEnvCfg",
    "Lerobot-So101-Teleop-Glassware-DR": "glassware_env_cfg:GlasswareDREnvCfg",
}

for _id, _entry in _ENVS.items():
    if _id not in gym.registry:
        gym.register(
            id=_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}.{_entry}"},
        )
