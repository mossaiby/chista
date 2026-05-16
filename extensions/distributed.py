"""
Distributed graph storage extension.

Provides:
  GraphShard             — logical partition of the graph on a host
  ShardStatus            — health status of a shard
  DistributedQueryResult — aggregated query results from one or more shards
  DistributedGraphError  — domain error
  DistributedGraphStore  — Protocol (structural subtype)
  LocalDistributedGraphStore — in-memory single-node stub implementation
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class ShardStatus(str, Enum):
    ONLINE = "online"
    OFFLINE = "offline"
    DEGRADED = "degraded"


@dataclass
class GraphShard:
    """A logical partition of graph data."""

    shard_id: str
    host: str
    node_ids: list[str] = field(default_factory=list)
    edge_ids: list[str] = field(default_factory=list)
    status: ShardStatus = ShardStatus.ONLINE
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.node_ids) + len(self.edge_ids)


@dataclass
class DistributedQueryResult:
    """Aggregated results from a distributed graph query."""

    query_id: str
    results: list[dict[str, Any]]
    shards_queried: list[str]  # shard IDs that contributed
    total_hits: int
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Error
# ---------------------------------------------------------------------------


class DistributedGraphError(Exception):
    """Raised when a distributed graph operation fails."""


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class DistributedGraphStore(Protocol):
    """Manages a distributed collection of graph shards."""

    def add_shard(self, shard: GraphShard) -> str:
        """
        Register a new shard with the store.

        Returns:
            The shard_id of the registered shard.

        Raises:
            DistributedGraphError: If a shard with the same ID already exists.
        """
        ...

    def remove_shard(self, shard_id: str) -> None:
        """
        Remove a shard from the store.

        Raises:
            DistributedGraphError: If the shard is not found.
        """
        ...

    def get_shard(self, shard_id: str) -> GraphShard:
        """
        Retrieve a shard by ID.

        Raises:
            DistributedGraphError: If the shard is not found.
        """
        ...

    def query(
        self,
        node_ids: list[str] | None = None,
        edge_ids: list[str] | None = None,
    ) -> DistributedQueryResult:
        """
        Query the store for nodes and/or edges across all online shards.

        Returns:
            DistributedQueryResult aggregating hits from each shard.
        """
        ...

    def rebalance(self) -> list[GraphShard]:
        """
        Rebalance data across shards to equalise shard sizes.

        Returns:
            Updated list of all shards after rebalancing.
        """
        ...


# ---------------------------------------------------------------------------
# Concrete stub implementation
# ---------------------------------------------------------------------------


class LocalDistributedGraphStore:
    """
    Single-node (in-memory) implementation of DistributedGraphStore.

    All shards are held in a local dictionary.  ``rebalance`` redistributes
    node/edge IDs across shards to equalize their sizes.  ``query``
    performs a linear scan across all online shards.
    """

    metric = "distributed_graph"

    def __init__(self) -> None:
        self._shards: dict[str, GraphShard] = {}

    # ------------------------------------------------------------------
    # DistributedGraphStore implementation
    # ------------------------------------------------------------------

    def add_shard(self, shard: GraphShard) -> str:
        if shard.shard_id in self._shards:
            raise DistributedGraphError(
                f"Shard '{shard.shard_id}' already registered."
            )
        self._shards[shard.shard_id] = shard
        return shard.shard_id

    def remove_shard(self, shard_id: str) -> None:
        if shard_id not in self._shards:
            raise DistributedGraphError(f"Shard '{shard_id}' not found.")
        del self._shards[shard_id]

    def get_shard(self, shard_id: str) -> GraphShard:
        if shard_id not in self._shards:
            raise DistributedGraphError(f"Shard '{shard_id}' not found.")
        return self._shards[shard_id]

    def query(
        self,
        node_ids: list[str] | None = None,
        edge_ids: list[str] | None = None,
    ) -> DistributedQueryResult:
        node_set = set(node_ids) if node_ids else set()
        edge_set = set(edge_ids) if edge_ids else set()
        results: list[dict[str, Any]] = []
        shards_queried: list[str] = []
        t0 = time.monotonic()

        for shard in self._shards.values():
            if shard.status != ShardStatus.ONLINE:
                continue
            shards_queried.append(shard.shard_id)
            matched_nodes = [n for n in shard.node_ids if n in node_set]
            matched_edges = [e for e in shard.edge_ids if e in edge_set]
            if matched_nodes or matched_edges:
                results.append(
                    {
                        "shard_id": shard.shard_id,
                        "node_ids": matched_nodes,
                        "edge_ids": matched_edges,
                    }
                )

        latency_ms = (time.monotonic() - t0) * 1000
        return DistributedQueryResult(
            query_id=str(uuid.uuid4()),
            results=results,
            shards_queried=shards_queried,
            total_hits=sum(
                len(r["node_ids"]) + len(r["edge_ids"]) for r in results
            ),
            latency_ms=latency_ms,
        )

    def rebalance(self) -> list[GraphShard]:
        """
        Round-robin redistribution of node/edge IDs across online shards.
        """
        online = [s for s in self._shards.values() if s.status == ShardStatus.ONLINE]
        if not online:
            return list(self._shards.values())

        all_nodes: list[str] = []
        all_edges: list[str] = []
        for shard in online:
            all_nodes.extend(shard.node_ids)
            all_edges.extend(shard.edge_ids)
            shard.node_ids = []
            shard.edge_ids = []

        n = len(online)
        for i, nid in enumerate(all_nodes):
            online[i % n].node_ids.append(nid)
        for i, eid in enumerate(all_edges):
            online[i % n].edge_ids.append(eid)

        return list(self._shards.values())

    # ------------------------------------------------------------------
    # Extras
    # ------------------------------------------------------------------

    @property
    def shards(self) -> dict[str, GraphShard]:
        return dict(self._shards)

    def shard_count(self) -> int:
        return len(self._shards)
