"""
Temporal simulation extension.

Provides:
  SimulationVariable    — named scalar tracked across steps
  SimulationState       — snapshot of all variables at a single time step
  SimulationResult      — full trajectory produced by a simulation run
  TemporalSimulationError — domain error
  TemporalSimulator     — Protocol (structural subtype)
  DiscreteEventSimulator — concrete Euler-step stub implementation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class SimulationVariable:
    """A named scalar quantity in the simulation state."""

    name: str
    value: float
    unit: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimulationState:
    """Snapshot of the simulation at a single discrete time step."""

    step: int
    time: float  # simulation time (seconds, arbitrary units, etc.)
    variables: dict[str, SimulationVariable] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def get(self, name: str) -> float:
        """Return the scalar value of a variable by name.

        Raises:
            KeyError: If the variable is not in this state.
        """
        return self.variables[name].value

    def set(self, name: str, value: float) -> None:
        """Update the scalar value of an existing variable."""
        if name not in self.variables:
            raise KeyError(f"Variable '{name}' not in simulation state.")
        self.variables[name] = SimulationVariable(
            name=name,
            value=value,
            unit=self.variables[name].unit,
            metadata=self.variables[name].metadata,
        )


@dataclass
class SimulationResult:
    """Complete trajectory produced by a simulation run."""

    states: list[SimulationState]
    final_state: SimulationState
    n_steps: int
    dt: float  # time step size
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class TemporalSimulationError(Exception):
    """Raised when temporal simulation fails."""


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class TemporalSimulator(Protocol):
    """Advances a simulation forward in time step by step."""

    def step(self, state: SimulationState) -> SimulationState:
        """
        Advance the simulation by one time step.

        Args:
            state: The current simulation state.

        Returns:
            The next simulation state.

        Raises:
            TemporalSimulationError: If the step cannot be computed.
        """
        ...

    def run(
        self,
        initial_state: SimulationState,
        n_steps: int,
    ) -> SimulationResult:
        """
        Run the simulation for *n_steps* steps starting from *initial_state*.

        Returns:
            SimulationResult containing the full trajectory.

        Raises:
            TemporalSimulationError: If n_steps <= 0 or simulation diverges.
        """
        ...


# ---------------------------------------------------------------------------
# Concrete stub implementation
# ---------------------------------------------------------------------------

# A dynamics function maps (state) -> dict of variable deltas per unit time.
DynamicsFn = Callable[[SimulationState], dict[str, float]]


class DiscreteEventSimulator:
    """
    Simple forward-Euler simulator.

    Accepts a *dynamics* callable that returns the time-derivative (dx/dt)
    for each named variable.  Each step advances time by *dt*.

    If no dynamics function is supplied the simulator returns an unchanged
    copy of the state at each step (identity dynamics — useful for testing).
    """

    metric = "temporal_simulation"

    def __init__(
        self,
        dt: float = 1.0,
        dynamics: DynamicsFn | None = None,
    ) -> None:
        if dt <= 0.0:
            raise TemporalSimulationError(f"dt must be > 0, got {dt}")
        self._dt = dt
        self._dynamics: DynamicsFn = dynamics if dynamics is not None else lambda s: {}

    # ------------------------------------------------------------------
    # TemporalSimulator implementation
    # ------------------------------------------------------------------

    def step(self, state: SimulationState) -> SimulationState:
        """Advance state by dt using forward Euler integration."""
        deltas = self._dynamics(state)
        new_vars: dict[str, SimulationVariable] = {}
        for name, var in state.variables.items():
            delta = deltas.get(name, 0.0)
            new_vars[name] = SimulationVariable(
                name=name,
                value=var.value + delta * self._dt,
                unit=var.unit,
                metadata=var.metadata,
            )
        return SimulationState(
            step=state.step + 1,
            time=state.time + self._dt,
            variables=new_vars,
            metadata=state.metadata,
        )

    def run(
        self,
        initial_state: SimulationState,
        n_steps: int,
    ) -> SimulationResult:
        """Run for *n_steps* and return the full trajectory."""
        if n_steps <= 0:
            raise TemporalSimulationError(
                f"n_steps must be > 0, got {n_steps}"
            )
        states: list[SimulationState] = [initial_state]
        current = initial_state
        for _ in range(n_steps):
            current = self.step(current)
            states.append(current)

        # Compute simple summary metrics
        metrics: dict[str, float] = {"n_steps": float(n_steps), "dt": self._dt}
        for name in initial_state.variables:
            values = [s.variables[name].value for s in states if name in s.variables]
            if values:
                metrics[f"{name}_final"] = values[-1]
                metrics[f"{name}_mean"] = sum(values) / len(values)

        return SimulationResult(
            states=states,
            final_state=current,
            n_steps=n_steps,
            dt=self._dt,
            metrics=metrics,
        )
