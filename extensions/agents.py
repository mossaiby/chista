"""
Autonomous research agent extension.

Provides:
  TaskStatus          — lifecycle states of a research task
  ResearchTask        — unit of work assigned to an agent
  ResearchFinding     — result produced for a single task
  AgentReport         — summary of all findings for a research goal
  AgentError          — domain error
  ResearchAgent       — Protocol (structural subtype)
  RuleBasedResearchAgent — concrete stub implementation
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ResearchTask:
    """A discrete unit of work for a research agent."""

    task_id: str
    description: str
    priority: int = 0  # higher = more urgent
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResearchFinding:
    """An evidence-backed finding produced for a single task."""

    finding_id: str
    task_id: str
    content: str
    confidence: float  # [0, 1]
    sources: list[str] = field(default_factory=list)
    produced_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentReport:
    """Aggregated report over all findings produced by an agent."""

    goal: str
    tasks: list[ResearchTask]
    findings: list[ResearchFinding]
    overall_confidence: float  # mean confidence across findings
    produced_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class AgentError(Exception):
    """Raised when an agent operation fails."""


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ResearchAgent(Protocol):
    """Autonomously plans, executes, and reports on research tasks."""

    def plan(self, goal: str) -> list[ResearchTask]:
        """
        Decompose *goal* into an ordered list of research tasks.

        Args:
            goal: High-level research objective (natural language).

        Returns:
            Ordered list of ResearchTask objects, highest priority first.

        Raises:
            AgentError: If the goal is empty or planning fails.
        """
        ...

    def execute(self, task: ResearchTask) -> ResearchFinding:
        """
        Execute a single research task and return a finding.

        Args:
            task: The task to execute.

        Returns:
            ResearchFinding with content, confidence, and sources.

        Raises:
            AgentError: If the task cannot be executed.
        """
        ...

    def report(self, goal: str, findings: list[ResearchFinding]) -> AgentReport:
        """
        Produce a structured report from a list of findings.

        Args:
            goal: The original research goal.
            findings: Findings produced by ``execute`` calls.

        Returns:
            AgentReport with overall confidence and full finding list.
        """
        ...


# ---------------------------------------------------------------------------
# Concrete stub implementation
# ---------------------------------------------------------------------------


class RuleBasedResearchAgent:
    """
    Stub research agent.

    ``plan`` splits the goal into sub-tasks (one per sentence / clause).
    ``execute`` returns a placeholder finding with confidence 0.5.
    ``report`` aggregates findings into an AgentReport.

    Real implementations would call retrieval, reasoning, and synthesis
    subsystems to produce evidence-grounded findings.
    """

    metric = "research_agent"

    def __init__(self, max_tasks: int = 10) -> None:
        if max_tasks <= 0:
            raise AgentError(f"max_tasks must be > 0, got {max_tasks}")
        self._max_tasks = max_tasks
        self._findings: list[ResearchFinding] = []

    # ------------------------------------------------------------------
    # ResearchAgent implementation
    # ------------------------------------------------------------------

    def plan(self, goal: str) -> list[ResearchTask]:
        if not goal.strip():
            raise AgentError("Goal must not be empty.")
        # Split on sentence boundaries ('.', '?', '!') as a naive planner
        import re
        clauses = [s.strip() for s in re.split(r"[.?!]+", goal) if s.strip()]
        tasks: list[ResearchTask] = []
        for idx, clause in enumerate(clauses[: self._max_tasks]):
            tasks.append(
                ResearchTask(
                    task_id=str(uuid.uuid4()),
                    description=clause,
                    priority=self._max_tasks - idx,
                    status=TaskStatus.PENDING,
                )
            )
        return tasks

    def execute(self, task: ResearchTask) -> ResearchFinding:
        if not task.description.strip():
            raise AgentError("Task description must not be empty.")
        task.status = TaskStatus.IN_PROGRESS
        finding = ResearchFinding(
            finding_id=str(uuid.uuid4()),
            task_id=task.task_id,
            content=f"Stub finding for: {task.description}",
            confidence=0.5,
            sources=["stub-source"],
        )
        task.status = TaskStatus.COMPLETED
        self._findings.append(finding)
        return finding

    def report(self, goal: str, findings: list[ResearchFinding]) -> AgentReport:
        if not findings:
            overall_conf = 0.0
        else:
            overall_conf = sum(f.confidence for f in findings) / len(findings)
        return AgentReport(
            goal=goal,
            tasks=[],  # tasks not stored; pass them separately if needed
            findings=findings,
            overall_confidence=overall_conf,
        )

    # ------------------------------------------------------------------
    # Extras
    # ------------------------------------------------------------------

    @property
    def all_findings(self) -> list[ResearchFinding]:
        """Return all findings produced so far by this agent instance."""
        return list(self._findings)
