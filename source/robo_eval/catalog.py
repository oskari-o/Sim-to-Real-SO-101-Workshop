"""One import for everything registered: `from robo_eval.catalog import get_task, get_embodiment`."""
from robo_eval.embodiments import EMBODIMENTS, get_embodiment
from robo_eval.tasks.specs import TASKS, get_task, register_task

__all__ = ["EMBODIMENTS", "TASKS", "get_embodiment", "get_task", "register_task"]
