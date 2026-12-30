"""Legal job transitions. Terminal states have no outgoing transitions."""

from __future__ import annotations

from enum import StrEnum

from .exceptions import InvalidTransition


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    def transition(self, target: JobStatus) -> JobStatus:
        if target not in _TRANSITIONS.get(self, set()):
            raise InvalidTransition(f"Cannot move from {self} to {target}")
        return target


_TRANSITIONS = {
    JobStatus.PENDING: {JobStatus.RUNNING, JobStatus.CANCELLED},
    JobStatus.RUNNING: {
        JobStatus.SUCCEEDED,
        JobStatus.FAILED,
        JobStatus.PENDING,
    },
}
