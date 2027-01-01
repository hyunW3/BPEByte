"""lm-eval version shims so the AU-Net perturbation helpers (written for an older
lm-eval) also run under lm-eval 0.4.10 (the H-Net env). No-ops on older lm-eval.

  - TaskManager.load(name)      : removed in 0.4.10 -> reimplement via load_task_or_group
  - get_task_dict pretty-printer: 0.4.10 looks up yaml_path in task_index, which
    KeyErrors on the dynamically-built noise/typo ConfigurableTasks. safe_task_manager()
    returns a TaskManager whose _task_index tolerates unregistered names.
"""
from lm_eval.tasks import TaskManager

if not hasattr(TaskManager, "load"):
    TaskManager.load = lambda self, name: {"tasks": self.load_task_or_group([name])}


class _DefIdx(dict):
    def __missing__(self, k):
        return {"yaml_path": "-", "type": "task"}


def safe_task_manager(include_path=None):
    tm = TaskManager(include_path=include_path) if include_path else TaskManager()
    try:
        tm._task_index = _DefIdx(tm._task_index)   # backing attr of the read-only property
    except AttributeError:
        pass
    return tm
