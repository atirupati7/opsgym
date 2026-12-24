"""Inspect AI tasks for opsgym (experimental; needs the ``inspect`` extra).

``inspect eval opsgym_inspect/opsgym`` (installed package) or
``inspect eval src/opsgym_inspect/tasks.py`` (checkout). See :mod:`opsgym_inspect.tasks`.
"""

from .tasks import (  # noqa: F401
    ROLES_PREFIX,
    check_feedback,
    check_solution,
    opsgym,
    opsgym_dataset,
    opsgym_repair,
    opsgym_repair_scorer,
    opsgym_roles_scorer,
    opsgym_scorer,
)

__all__ = [
    "opsgym",
    "opsgym_repair",
    "opsgym_scorer",
    "opsgym_repair_scorer",
    "opsgym_roles_scorer",
    "check_solution",
    "check_feedback",
    "opsgym_dataset",
    "ROLES_PREFIX",
]
