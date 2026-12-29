"""Task catalog: every task we can run, on which embodiments, under which gym ids.

Pure Python (no Isaac imports). The gym ids themselves are registered by the workshop package
(sim_to_real_so101.tasks) and by robo_eval.tasks.*.
"""
from robo_eval.core import Registry, TaskSpec

TASKS: Registry[TaskSpec] = Registry("task")


def register_task(spec: TaskSpec) -> TaskSpec:
    return TASKS.register(spec.id, spec)


def get_task(task_id: str) -> TaskSpec:
    return TASKS.get(task_id)


register_task(
    TaskSpec(
        id="vials_to_rack",
        source="workshop",
        description="Pick up a vial lying on the mat and stand it in the rack (one of three vials).",
        instructions=("Pick up the vial and place it in the rack",),
        envs={
            "so101": {
                "default": "Lerobot-So101-Teleop-Vials-To-Rack-Eval",
                "dr": "Lerobot-So101-Teleop-Vials-To-Rack-DR-Eval",
            }
        },
        teleop_envs={
            "so101": {
                "default": "Lerobot-So101-Teleop-Vials-To-Rack",
                "dr": "Lerobot-So101-Teleop-Vials-To-Rack-DR",
            }
        },
        success_term="success",
    )
)

register_task(
    TaskSpec(
        id="glassware_pour",
        source="robo_eval",
        description="Pick up the bottle (with pour spout) and pour into the cut-crystal tumbler.",
        instructions=("Pour into the tumbler",),
        envs={
            "so101": {
                "default": "Lerobot-So101-Teleop-Glassware",
                "dr": "Lerobot-So101-Teleop-Glassware-DR",
            }
        },
        success_term=None,  # no success check yet: teleop/recording only (see docs/ROADMAP.md)
    )
)
