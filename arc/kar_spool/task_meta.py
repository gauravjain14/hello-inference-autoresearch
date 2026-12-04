"""The task-metadata job of the data-only task layer (data_only.py): a task's data, evaluated where its code may run.

    python -I task_meta.py KAR_REPO TASK_DIR

It runs in a narrower view of kar's driver sandbox (arc/sandbox_nest.py: everything read-only, kar's run hidden),
never in the driver. It loads the task with kar's own spec loader and writes one JSON object to its original
standard output:
    {"task_sha": kar's hash of the task files,
     "values": {ref: what the task defines there}              the scored and nearby shape lists,
     "calls":  {ref: [{"args": {...}, "value": ...}, ...]}}     the op model's bytes and flops functions, called on
                                                               every scored and nearby shape
Whatever the task's code prints goes to standard error. Standard library and kar only.
"""
import json
import os
import sys


def main(argv):
    kar_repo, task_dir = argv
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.path.insert(0, kar_repo)
    from kar.task import spec
    task = spec.load(task_dir)
    shapes = task.shape_list("scored") + task.shape_list("nearby")
    values = {ref: task.attr(ref) for ref in (task.shapes, task.nearby) if ref}
    calls = {}
    for ref in (task.opmodel.get("bytes"), task.opmodel.get("flops")):
        if ref:
            fn = task.attr(ref)
            calls[ref] = [{"args": s["args"], "value": fn(**s["args"])} for s in shapes]
    json.dump({"task_sha": task.sha(), "values": values, "calls": calls}, out)
    out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
