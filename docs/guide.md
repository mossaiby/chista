# Chista — Probabilistic Structural Memory Architecture

## Developer Guide

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Installation and Bootstrap](#2-installation-and-bootstrap)
3. [Document Ingestion](#3-document-ingestion)
4. [Semantic Chunking](#4-semantic-chunking)
5. [Probabilistic Semantic Extraction](#5-probabilistic-semantic-extraction)
6. [Property Hypergraph Store](#6-property-hypergraph-store)
7. [Process Graph Layer](#7-process-graph-layer)
8. [Structural Pattern Engine](#8-structural-pattern-engine)
9. [Probabilistic Reasoning Layer](#9-probabilistic-reasoning-layer)
10. [Embedding Layer](#10-embedding-layer)
11. [Hybrid Retrieval Engine](#11-hybrid-retrieval-engine)
12. [Analogical Reasoning Engine](#12-analogical-reasoning-engine)
13. [LLM Synthesis and REST API](#13-llm-synthesis-and-rest-api)
14. [Interactive Assistant Memory](#14-interactive-assistant-memory)
15. [Evaluation Framework](#15-evaluation-framework)
16. [Future Extensions](#16-future-extensions)
17. [End-to-End Pipeline Example](#17-end-to-end-pipeline-example)
18. [Running Tests](#18-running-tests)

---

## 1. Architecture Overview

Chista is a **modular probabilistic semantic memory and analogical reasoning
system**.  It ingests research documents, extracts structured knowledge, stores
it in a property hypergraph, and exposes the knowledge through hybrid retrieval
and analogical reasoning.

```
Documents
   │
   ▼
┌─────────────────────────────────────────────────────────────────┐
│  ingestion/   — parse PDF / Markdown / HTML / plain text        │
│  extractors/  — entity, relation, claim, process, analogy, …    │
└───────────────────────┬─────────────────────────────────────────┘
                        │ ParsedDocument + Chunks + ExtractionResult
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  graphs/      — property hypergraph (SQLite + in-memory index)  │
│  processes/   — process graph layer (state machines, FSMs)      │
│  patterns/    — structural pattern engine (motifs, analogies)   │
└───────────────────────┬─────────────────────────────────────────┘
                        │ Nodes / Edges / ProcessNodes / Motifs
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  embeddings/  — FAISS-backed auxiliary vector index             │
│  reasoning/   — probabilistic reasoning + analogical engine     │
│  retrieval/   — hybrid query (symbolic + semantic + analogy)    │
└───────────────────────┬─────────────────────────────────────────┘
                        │ RetrievalResult list
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│  api/         — evidence-grounded synthesis + FastAPI service   │
│  memory/      — conversational memory (SQLite)                  │
└─────────────────────────────────────────────────────────────────┘
```

**Core design principles** (from `PLAN.md`):

| Principle | Decision |
|---|---|
| Structural reasoning over keyword retrieval | Process nodes + motif matching |
| Process-centric representations | `ProcessGraph`, `ProcessNode` |
| Probabilistic semantics | Every node, edge, and claim carries a `confidence` ∈ [0, 1] |
| Explainability | Every result exposes `provenance` and reasoning path |
| No commercial dependencies | All models are local; no OpenAI/OpenRouter calls |

---

## 2. Installation and Bootstrap

### Prerequisites

- Python 3.12+
- [Poetry](https://python-poetry.org/) ≥ 1.8

### Install

```bash
git clone <repo-url> chista
cd chista

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install all dependencies
poetry install
```

### Verify

```bash
python -m pytest tests/ -q
# Expected: 851 passed
```

### Minimal bootstrap script

```python
from pathlib import Path

# Graphs — SQLite-backed; use ":memory:" for ephemeral sessions
from graphs.store import PropertyHypergraphStore
from processes.graph import ProcessGraph
from embeddings.hash_model import HashEmbeddingModel
from embeddings.index import FaissIndex
from retrieval.engine import HybridRetrievalEngine

# 1. Persistent graph (or ":memory:" for tests)
graph_store = PropertyHypergraphStore(Path("archive/graph.db"))

# 2. Process graph backed by same store
process_graph = ProcessGraph(graph_store)

# 3. Embedding model (deterministic hash projection — no download required)
model = HashEmbeddingModel(dimension=128)

# 4. FAISS index
index = FaissIndex(dimension=128)

# 5. Hybrid retrieval engine — wire everything together
engine = HybridRetrievalEngine(
    graph_store=graph_store,
    embedding_index=index,
    embedding_model=model,
    process_graph=process_graph,
)
```

> **Note on embedding models**: `HashEmbeddingModel` requires no file
> downloads and is suitable for development and testing.  For
> production-quality retrieval, swap it with `SentenceTransformerModel`:
>
> ```python
> from embeddings.sentence_model import SentenceTransformerModel
> model = SentenceTransformerModel("all-MiniLM-L6-v2")
> ```

---

## 3. Document Ingestion

`IngestionDispatcher` is the single entry point.  It inspects the file
extension, routes to the correct ingester, and optionally archives the result.

### Supported formats

| Extension | Ingester | Notes |
|---|---|---|
| `.pdf` | `PDFIngester` | Text extraction via PyMuPDF; section hierarchy, citations, figures |
| `.md`, `.markdown` | `MarkdownIngester` | Heading hierarchy preserved |
| `.html`, `.htm` | `HTMLIngester` | Tags stripped via BeautifulSoup; sections from headings |
| `.txt`, `.text`, `.rst`, `.csv` | `PlainTextIngester` | Line-boundary section detection |

### Basic usage

```python
from pathlib import Path
from ingestion import IngestionDispatcher

dispatcher = IngestionDispatcher()

# Ingest — returns a ParsedDocument
doc = dispatcher.ingest(Path("papers/attention_is_all_you_need.pdf"))

print(doc.document_id)        # stable sha256-based ID
print(len(doc.sections))      # hierarchical Section objects
print(len(doc.citations))     # Citation objects (inline + bibliography)
print(len(doc.chunks))        # pre-chunked Chunk objects
```

### Persist to archive

```python
# Save the raw document bytes + parsed metadata to archive/
doc = dispatcher.ingest(Path("paper.pdf"), save=True)
```

### ParsedDocument structure

```python
from ingestion.models import ParsedDocument

doc: ParsedDocument  # returned by dispatcher.ingest(...)

doc.document_id       # str — stable document identifier
doc.source_path       # str — original file path
doc.content_type      # "pdf" | "markdown" | "html" | "text"
doc.sections          # list[Section]
doc.citations         # list[Citation]
doc.figure_refs       # list[FigureRef]
doc.table_refs        # list[TableRef]
doc.chunks            # list[Chunk]  (pre-chunked)
doc.metadata          # dict — title, authors, abstract, page_count, …
```

### Accessing the section hierarchy

```python
for section in doc.sections:
    indent = "  " * (section.level - 1)
    print(f"{indent}[L{section.level}] {section.title}")
    # section.text      — full section text
    # section.page_start / .page_end
    # section.parent_id / .child_ids
```

### Working with a plain-text string

```python
from ingestion.text import PlainTextIngester
from pathlib import Path

ingester = PlainTextIngester()
doc = ingester.ingest(Path("notes.txt"))
```

---

## 4. Semantic Chunking

`SemanticChunker` splits a document's sections into fixed-size overlapping
chunks that respect paragraph and equation boundaries.

```python
from ingestion import SemanticChunker
from extractors import Chunk

chunker = SemanticChunker(max_tokens=512, overlap=64)
chunks: list[Chunk] = chunker.chunk(doc)

for chunk in chunks:
    print(chunk.chunk_id)       # str — stable ID
    print(chunk.document_id)    # parent document
    print(chunk.section_path)   # list[str] — breadcrumb, e.g. ["Introduction", "Motivation"]
    print(chunk.text[:200])     # chunk text
    print(chunk.semantic_tags)  # auto-detected tags
```

The `chunks` attribute on `ParsedDocument` is already populated by the
ingester with default chunker settings (512 tokens, 64 token overlap).  Call
`SemanticChunker` directly when you need custom parameters.

---

## 5. Probabilistic Semantic Extraction

`ExtractionPipeline` runs ten extractors over a list of chunks in parallel and
returns a typed `ExtractionResult`.

```python
from extractors import default_pipeline, ExtractionPipeline

pipeline: ExtractionPipeline = default_pipeline()
result = pipeline.run(doc.chunks)

# Extracted structures — all include confidence scores
result.entities             # list[Entity]
result.relations            # list[Relation]
result.claims               # list[Claim]
result.hypotheses           # list[Hypothesis]
result.events               # list[Event]
result.processes            # list[Process]
result.analogical_structures # list[AnalogicalStructure]
result.causal_chains        # list[CausalChain]
result.feedback_loops       # list[FeedbackLoop]
result.uncertainty_indicators # list[UncertaintyIndicator]
```

### Inspecting extracted entities

```python
for entity in result.entities:
    print(f"{entity.name} ({entity.entity_type})  conf={entity.confidence:.2f}")
    print(f"  chunk: {entity.chunk_id}  text: '{entity.text[:60]}'")
```

### Inspecting extracted claims

```python
for claim in result.claims:
    print(f"[conf={claim.confidence:.2f}] {claim.statement}")
    for hedge in claim.hedge_words:
        print(f"  hedge: {hedge}")
```

### Running a single extractor

```python
from extractors.entity_extractor import EntityExtractor

extractor = EntityExtractor()
entities = extractor.extract(doc.chunks)
```

---

## 6. Property Hypergraph Store

All extracted knowledge is materialised into a SQLite-backed property
hypergraph.  Nodes represent entities, processes, events, and claims; edges
represent relations.  Both carry arbitrary property dicts, confidence scores,
and provenance metadata.

### Creating / opening a store

```python
from pathlib import Path
from graphs.store import PropertyHypergraphStore
from graphs import Node, Edge

# Persistent (survives restarts)
store = PropertyHypergraphStore(Path("archive/graph.db"))

# Ephemeral (for tests / notebooks)
store = PropertyHypergraphStore(Path(":memory:"))
```

### Adding nodes and edges

```python
import uuid
from graphs import Node, Edge

# Add an entity node
neuron = Node(
    node_id="node-001",
    node_type="entity",
    properties={"name": "neuron", "domain": "neuroscience"},
    confidence=0.95,
    provenance={"document_id": doc.document_id, "chunk_id": "chunk-001"},
)
store.add_node(neuron)

# Add a process node
apoptosis = Node(
    node_id="node-002",
    node_type="process",
    properties={"name": "apoptosis", "domain": "cell biology"},
    confidence=0.88,
)
store.add_node(apoptosis)

# Add a probabilistic edge
edge = Edge(
    edge_id="edge-001",
    relation="triggers",
    source_ids=["node-001"],
    target_ids=["node-002"],
    confidence=0.72,
    provenance={"document_id": doc.document_id},
)
store.add_edge(edge)
```

### Querying the graph

```python
# Retrieve a node by ID
node = store.get_node("node-001")
print(node.properties["name"])   # "neuron"
print(node.confidence)           # 0.95

# All edges connecting to a node
edges = store.get_edges_for_node("node-001")

# All edges with a specific relation
triggers_edges = store.get_edges_by_relation("triggers")

# All nodes of a given type
entities = store.get_nodes_by_type("entity")
```

### Graph traversal

```python
from graphs.traversal import bfs, dfs, shortest_path, k_hop_neighborhood

# Breadth-first search from a start node
visited = bfs(store, start_id="node-001", max_depth=3)

# K-hop neighbourhood
neighborhood = k_hop_neighborhood(store, node_id="node-001", k=2)

# Shortest path between two nodes
path = shortest_path(store, source_id="node-001", target_id="node-042")
```

### Populating from extraction results

```python
from graphs.store import PropertyHypergraphStore
from extractors import default_pipeline

pipeline = default_pipeline()
result = pipeline.run(doc.chunks)

store = PropertyHypergraphStore(Path("archive/graph.db"))

# Persist all extracted entities as nodes
for entity in result.entities:
    node = Node(
        node_id=entity.entity_id,
        node_type="entity",
        properties={"name": entity.name, "type": entity.entity_type},
        confidence=entity.confidence,
        provenance={"chunk_id": entity.chunk_id, "document_id": entity.document_id},
    )
    store.add_node(node)

# Persist relations as edges
for relation in result.relations:
    edge = Edge(
        edge_id=relation.relation_id,
        relation=relation.relation_type,
        source_ids=[relation.source_id],
        target_ids=[relation.target_id],
        confidence=relation.confidence,
    )
    store.add_edge(edge)
```

---

## 7. Process Graph Layer

The process graph represents state machines, feedback loops, threshold events,
and cascading dynamics.  It is backed by the same hypergraph store.

```python
from processes import (
    ProcessGraph, ProcessNode, ProcessState, ProcessType, Transition,
    compose_process, abstract_over, specialize_process,
    REL_TRANSITION, REL_CAUSES, REL_FEEDBACK,
)
from pathlib import Path
from graphs.store import PropertyHypergraphStore

store = PropertyHypergraphStore(Path(":memory:"))
pg = ProcessGraph(store)
```

### Defining a process

```python
# Define states
states = [
    ProcessState(state_id="s0", name="resting",   properties={}),
    ProcessState(state_id="s1", name="activated",  properties={}),
    ProcessState(state_id="s2", name="refractory", properties={}),
]

# Define transitions between states
transitions = [
    Transition(from_state="s0", to_state="s1", trigger="stimulus",    probability=0.9),
    Transition(from_state="s1", to_state="s2", trigger="exhaustion",  probability=1.0),
    Transition(from_state="s2", to_state="s0", trigger="recovery",    probability=0.85),
]

# Build the process node
neuron_firing = ProcessNode(
    process_id="proc-neuron-firing",
    name="Neuron action potential",
    process_type=ProcessType.THRESHOLD,
    states=states,
    transitions=transitions,
    confidence=0.92,
    properties={"domain": "neuroscience"},
)

pid = pg.add_process(neuron_firing)
```

### Hierarchical composition

```python
# Compose child processes into a parent
parent = compose_process(
    process_id="proc-synaptic-transmission",
    name="Synaptic transmission",
    children=[neuron_firing, another_process],
    process_type=ProcessType.ACCUMULATION,
)
pg.add_process(parent)

# Create an abstraction spanning multiple concrete processes
abstract = abstract_over(
    process_id="proc-excitability",
    name="Neural excitability (abstract)",
    source_processes=[neuron_firing, another_process],
)
pg.add_process(abstract)
```

### Process types

| `ProcessType` value | Meaning |
|---|---|
| `THRESHOLD` | Fires when a variable crosses a threshold |
| `ACCUMULATION` | Gradual buildup toward a tipping point |
| `FEEDBACK` | Output feeds back as input (positive or negative) |
| `CASCADE` | Downstream propagation once triggered |
| `STABILIZATION` | Converges to a fixed point |
| `GENERIC` | Uncategorised / catch-all |

---

## 8. Structural Pattern Engine

The pattern engine discovers recurring structural motifs and computes
structural similarity between processes across domains.

```python
from patterns import (
    extract_motifs, find_analogies, map_processes,
    process_similarity, cluster_by_similarity,
)
```

### Extract motifs from the graph

```python
from patterns import extract_motifs

motifs = extract_motifs(store, min_frequency=2)

for motif in motifs:
    print(f"Motif {motif.motif_id}: freq={motif.frequency}  "
          f"fingerprint={motif.fingerprint[:16]}…")
```

### Compute structural similarity between two processes

```python
from patterns import process_similarity

score = process_similarity(neuron_firing, another_process)
# → float in [0, 1]
```

### Find analogous processes

```python
from patterns import find_analogies

# Find the top-5 processes structurally similar to neuron_firing
analogies = find_analogies(
    source=neuron_firing,
    process_graph=pg,
    top_k=5,
)

for mapping in analogies:
    print(f"{mapping.source_id} ↔ {mapping.target_id}  "
          f"score={mapping.similarity_score:.3f}")
    print(f"  matched states:       {mapping.matched_states}")
    print(f"  matched transitions:  {mapping.matched_transitions}")
```

### Cluster processes by similarity

```python
from patterns import cluster_by_similarity

all_processes = [pg.get_process(pid) for pid in pg.list_processes()]
clusters = cluster_by_similarity(all_processes, threshold=0.6)

for cluster in clusters:
    print(f"Cluster: {[item for item in cluster.members]}")
```

---

## 9. Probabilistic Reasoning Layer

The reasoning package propagates uncertainty, aggregates conflicting evidence,
tracks contradictions, and generates probabilistic analogies.

```python
from reasoning import (
    Evidence,
    Hypothesis,
    propagate_confidence,
    bayesian_update,
    detect_contradiction,
    track_contradictions,
    update_hypothesis,
    rank_hypotheses,
)
```

### Build an evidence-backed hypothesis

```python
from reasoning.models import Evidence, Hypothesis

evidence_for = [
    Evidence(
        evidence_id="ev-001",
        source="paper-A",
        statement="Neurons show threshold-like firing",
        confidence=0.88,
        polarity=1,             # +1 = supporting
        reliability=0.9,
    ),
    Evidence(
        evidence_id="ev-002",
        source="paper-B",
        statement="Action potentials are all-or-nothing",
        confidence=0.95,
        polarity=1,
        reliability=0.85,
    ),
]

evidence_against = [
    Evidence(
        evidence_id="ev-003",
        source="paper-C",
        statement="Some neurons exhibit graded potentials",
        confidence=0.60,
        polarity=-1,            # -1 = opposing
        reliability=0.75,
    ),
]

hyp = Hypothesis(
    hypothesis_id="hyp-001",
    statement="Neurons fire in an all-or-nothing fashion",
    confidence=0.5,             # initial prior
    supporting_evidence=evidence_for,
    contradicting_evidence=evidence_against,
)
```

### Update confidence from evidence

```python
from reasoning import update_hypothesis

updated = update_hypothesis(hyp, evidence_for + evidence_against)
print(f"Updated confidence: {updated.confidence:.3f}")
```

### Bayesian update

```python
from reasoning import bayesian_update

# Single-step Bayesian update: prior + new evidence → posterior
posterior = bayesian_update(prior=0.5, likelihood=0.88, base_rate=0.3)
```

### Detect contradictions

```python
from reasoning import detect_contradiction, track_contradictions

# Compare two hypotheses directly
contradiction = detect_contradiction(hyp_a, hyp_b)
if contradiction:
    print(f"Conflict: {contradiction.description}  severity={contradiction.severity:.2f}")

# Find all pairwise contradictions in a list
contradictions = track_contradictions([hyp_a, hyp_b, hyp_c])
```

---

## 10. Embedding Layer

Embeddings are **auxiliary signals only** — they augment symbolic retrieval and
never replace it.

```python
from embeddings import HashEmbeddingModel, FaissIndex, EmbeddingRecord
from embeddings.encoders import encode_chunk, encode_process
import numpy as np
```

### Embed and index chunks

```python
model = HashEmbeddingModel(dimension=128)
index = FaissIndex(dimension=128)

records: list[EmbeddingRecord] = []
for chunk in doc.chunks:
    text = encode_chunk(chunk)          # canonical text representation
    vector = model.embed(text)          # np.ndarray shape (128,)
    records.append(EmbeddingRecord(
        source_id=chunk.chunk_id,
        vector=vector,
        metadata={"document_id": chunk.document_id},
    ))

index.add(records)
```

### Embed and index process nodes

```python
from embeddings.encoders import encode_process

for process in all_processes:
    text = encode_process(process)
    vector = model.embed(text)
    index.add([EmbeddingRecord(source_id=process.process_id, vector=vector)])
```

### Nearest-neighbour search

```python
query_text = "threshold-based neural activation"
query_vector = model.embed(query_text)

hits: list[tuple[str, float]] = index.search(query_vector, top_k=10)
for source_id, distance in hits:
    print(f"{source_id}  distance={distance:.4f}")
```

---

## 11. Hybrid Retrieval Engine

`HybridRetrievalEngine` decomposes a single query into up to four modalities,
executes them in parallel, and merges results using confidence-weighted
re-ranking.

```python
from retrieval import HybridRetrievalEngine, Query, RetrievalResult

engine = HybridRetrievalEngine(
    graph_store=store,
    embedding_index=index,
    embedding_model=model,
    process_graph=pg,
)
```

### Issuing a query

```python
query = Query(
    query_id="q-001",
    text="threshold-based activation in neural circuits",
    query_types=["symbolic", "semantic", "process", "analogy"],
    top_k=10,
    min_confidence=0.4,
)

results: list[RetrievalResult] = engine.search(query)

for r in results:
    print(f"[{r.retrieval_type:8s}] {r.result_id}  score={r.score:.3f}")
    print(f"  content:    {r.content}")
    print(f"  provenance: {r.provenance}")
```

### Modality-specific queries

```python
# Symbolic only (property hypergraph keyword search)
symbolic_query = Query(
    query_id="q-sym",
    text="apoptosis",
    query_types=["symbolic"],
    filters={"node_type": "entity"},
)

# Semantic only (embedding nearest-neighbour)
semantic_query = Query(
    query_id="q-sem",
    text="programmed cell death",
    query_types=["semantic"],
    top_k=5,
)

# Analogy search (requires a source process)
analogy_query = Query(
    query_id="q-ana",
    text="find processes analogous to neuron firing",
    query_types=["analogy"],
    filters={"source_process_id": "proc-neuron-firing"},
)
```

### Re-ranking results

```python
from retrieval import rank_results

ranked = rank_results(results, min_confidence=0.5)
```

### Merging results from multiple modalities

```python
from retrieval import merge_results, DEFAULT_WEIGHTS

# DEFAULT_WEIGHTS = {"symbolic": 1.0, "semantic": 0.8, "process": 0.9, "analogy": 0.7}
merged = merge_results(
    modality_results={
        "symbolic": symbolic_hits,
        "semantic": semantic_hits,
    },
    weights=DEFAULT_WEIGHTS,
    top_k=10,
)
```

---

## 12. Analogical Reasoning Engine

`AnalogicalReasoningEngine` takes a natural-language process description,
parses it into a `ProcessNode`, finds structural analogues across all indexed
processes, and returns a rich explanation.

```python
from reasoning import AnalogicalReasoningEngine

engine = AnalogicalReasoningEngine(process_graph=pg, top_k=3)

explanation = engine.explain(
    "A system that builds up pressure gradually until it crosses "
    "a threshold and releases energy rapidly, then recovers slowly."
)

# Top-k analogical matches
for match in explanation.matches:
    print(f"Match: {match.source_process_id} ↔ {match.target_process_id}")
    print(f"  similarity:   {match.similarity_score:.3f}")
    print(f"  confidence:   {match.confidence:.3f}")
    print(f"  topology:     {match.topology_explanation}")
    print(f"  stage map:    {match.stage_mapping}")
    print()

# Explanation text
print(explanation.narrative)
```

### Fine-grained control

```python
from reasoning import parse_description, find_matches, explain_match

# Step 1 — parse natural language into a ProcessNode
parsed = parse_description(
    "A feedback loop where output amplifies input until saturation."
)

# Step 2 — find structural matches
matches = find_matches(parsed, process_graph=pg, top_k=5)

# Step 3 — explain the best match in detail
explanation = explain_match(parsed, matches[0], process_graph=pg)
print(explanation.narrative)
```

---

## 13. LLM Synthesis and REST API

`EvidenceGroundedSynthesizer` composes a structured natural-language response
from retrieval results and reasoning outputs.  It **does not call any external
LLM** — responses are constructed deterministically from the evidence graph,
with explicit uncertainty labels and provenance citations.

### Programmatic synthesis

```python
from api import (
    EvidenceGroundedSynthesizer,
    SynthesisRequest,
    FactItem,
    AnalogyItem,
    EvidenceCitation,
    HypothesisItem,
    facts_from_retrieval,
    build_request,
    confidence_label,
)

synthesizer = EvidenceGroundedSynthesizer()

# Build from retrieval results directly
facts = facts_from_retrieval(results)   # list[RetrievalResult] → list[FactItem]

request = SynthesisRequest(
    query="How do neurons integrate inputs?",
    facts=facts,
    analogies=[
        AnalogyItem(
            source_domain="neuroscience",
            target_domain="electronics",
            description="A neuron integrates inputs like a leaky integrator circuit.",
            confidence=0.75,
        )
    ],
    hypotheses=[
        HypothesisItem(
            statement="Dendritic computation enables non-linear integration",
            confidence=0.68,
            status="under review",
        )
    ],
    citations=[
        EvidenceCitation(
            source_id="paper-A",
            excerpt="Action potentials are all-or-nothing events.",
            polarity="supporting",
            confidence=0.92,
        )
    ],
)

response = synthesizer.synthesize(request)

print(response.text)          # full formatted response
print(response.confidence)    # overall response confidence
print(response.sections)      # dict of named sections
```

### Confidence labels

```python
from api import confidence_label, confidence_qualifier

confidence_label(0.90)     # → "certain"
confidence_label(0.70)     # → "probable"
confidence_label(0.50)     # → "uncertain"
confidence_label(0.20)     # → "speculative"

confidence_qualifier(0.85) # → "It is established that"
confidence_qualifier(0.65) # → "Evidence suggests that"
confidence_qualifier(0.45) # → "It is possible that"
```

### REST API server

```bash
# Start the server
source .venv/bin/activate
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe → `{"status": "ok"}` |
| `POST` | `/synthesize` | Submit a `SynthesisRequest` JSON body |
| `GET` | `/docs` | Interactive Swagger UI |

**Example HTTP request:**

```bash
curl -X POST http://localhost:8000/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is synaptic plasticity?",
    "facts": [
      {
        "statement": "LTP strengthens synaptic connections",
        "confidence": 0.91,
        "source_id": "paper-001",
        "retrieval_type": "symbolic"
      }
    ],
    "analogies": [],
    "hypotheses": [],
    "citations": []
  }'
```

---

## 14. Interactive Assistant Memory

`AssistantMemoryEngine` provides SQLite-backed conversational memory:
interactions are persisted, retrieved by semantic similarity, and
periodically summarised and consolidated.

```python
from memory import AssistantMemoryEngine, Interaction, ConversationTurn

# Persistent memory (or ":memory:" for tests)
engine = AssistantMemoryEngine(db_path=":memory:")
```

### Record an interaction

```python
from memory.models import Interaction, ConversationTurn

turn_user = ConversationTurn(
    turn_id="turn-001",
    role="user",
    text="What are the main functions of the hippocampus?",
)
turn_assistant = ConversationTurn(
    turn_id="turn-002",
    role="assistant",
    text="The hippocampus is involved in memory consolidation and spatial navigation.",
)

interaction = Interaction(
    interaction_id="int-001",
    session_id="session-abc",
    query="What are the main functions of the hippocampus?",
    response="The hippocampus is involved in memory consolidation and spatial navigation.",
    turns=[turn_user, turn_assistant],
    topics=["hippocampus", "memory", "spatial navigation"],
    confidence=0.88,
)

engine.record(interaction)
```

### Retrieve prior interactions

```python
# Returns list of (Interaction, relevance_score) tuples
results = engine.retrieve("memory consolidation", top_k=5)

for interaction, score in results:
    print(f"[score={score:.2f}] {interaction.query}")
    print(f"  → {interaction.response[:100]}…")
```

### Summarise and consolidate

```python
# Summarise all interactions in a session
summary = engine.summarize(session_id="session-abc")
print(summary.headline)
print(summary.key_topics)

# Merge overlapping summaries
merged = engine.consolidate(overlap_threshold=0.3)
print(f"Consolidated into {len(merged)} summaries")
```

### Discover recurring patterns

```python
from memory import find_patterns

patterns = find_patterns(engine._store.list_interactions(), min_frequency=2)
for pattern in patterns:
    print(f"Pattern: {pattern.topic}  freq={pattern.frequency}")
```

---

## 15. Evaluation Framework

`BenchmarkRunner` measures five dimensions of system quality and produces an
aggregated `BenchmarkReport`.

### Individual evaluators

```python
from evaluation import (
    RetrievalRelevanceEvaluator,
    AnalogyQualityEvaluator,
    ConfidenceCalibrationEvaluator,
    HallucinationRateEvaluator,
    StructuralMatchQualityEvaluator,
    EvaluationMetric,
)
```

#### Retrieval relevance (NDCG@K / Precision@K / Recall@K / MRR)

```python
ev = RetrievalRelevanceEvaluator(k=10)

# predictions: list of ranked retrieved-ID lists (one per query)
# ground_truth: list of relevant-ID lists (one per query)
predictions  = [["doc-A", "doc-B", "doc-C"], ["doc-X", "doc-Y"]]
ground_truth = [["doc-A", "doc-C"],           ["doc-X"]]

result = ev.evaluate(predictions, ground_truth)
print(f"NDCG@10 = {result.score:.3f}")
print(result.details)
# → {'ndcg_at_k': 0.868, 'precision_at_k': 0.667, 'recall_at_k': 1.0, 'mrr': 1.0, 'k': 10}
```

#### Analogy quality (Average Precision)

```python
ev = AnalogyQualityEvaluator(threshold=0.5)

# predictions: similarity scores [0,1] for each candidate analogy
# ground_truth: binary labels (1=correct analogy, 0=incorrect)
result = ev.evaluate(
    predictions=[0.92, 0.81, 0.35, 0.20],
    ground_truth=[1,    1,    0,    0],
)
print(f"Analogy AP = {result.score:.3f}")
```

#### Confidence calibration (1 − ECE)

```python
ev = ConfidenceCalibrationEvaluator(n_bins=10)

result = ev.evaluate(
    predictions=[0.9,  0.8,  0.7,  0.6],   # confidence scores
    ground_truth=[1.0, 1.0,  0.0,  1.0],   # actual correctness
)
print(f"Calibration score = {result.score:.3f}")
print(f"ECE = {result.details['ece']:.4f}")
```

#### Hallucination rate (1 − hallucination_rate)

```python
ev = HallucinationRateEvaluator(threshold=0.5)

result = ev.evaluate(
    predictions=[0.9,  0.8,  0.7,  0.3],   # assertion confidence
    ground_truth=[1,   1,    0,    0],      # 1=grounded, 0=ungrounded
)
print(f"Hallucination score = {result.score:.3f}")
print(f"Rate = {result.details['hallucination_rate']:.3f}")
```

#### Structural match quality (1 − MAE)

```python
ev = StructuralMatchQualityEvaluator()

result = ev.evaluate(
    predictions=[0.85, 0.62, 0.41],    # predicted structural similarity
    ground_truth=[0.80, 0.70, 0.45],   # true structural similarity
)
print(f"Structural match score = {result.score:.3f}")
print(f"Pearson r = {result.details['pearson_r']:.3f}")
```

### Running a full benchmark

```python
from evaluation import BenchmarkRunner, EvaluationMetric

runner = BenchmarkRunner()

report = runner.run([
    (
        EvaluationMetric.RETRIEVAL_RELEVANCE,
        [["doc-A", "doc-B"], ["doc-X"]],
        [["doc-A"],           ["doc-X"]],
    ),
    (
        EvaluationMetric.HALLUCINATION_RATE,
        [0.9, 0.8, 0.3],
        [1,   1,   0],
    ),
    (
        EvaluationMetric.CONFIDENCE_CALIBRATION,
        [0.8] * 10,
        [1.0] * 8 + [0.0] * 2,
    ),
])

print(f"Overall score: {report.overall_score:.3f}")
print("Per-metric scores:")
for metric, score in report.summary.items():
    print(f"  {metric}: {score:.3f}")

# Verbose report
full = runner.full_report(report)
```

### Metric functions (standalone)

```python
from evaluation import (
    precision_at_k, recall_at_k, ndcg_at_k, reciprocal_rank,
    average_ndcg, mean_reciprocal_rank,
    expected_calibration_error, mean_absolute_error, pearson_correlation,
)

precision_at_k(["a", "b", "c"], {"a", "c"}, k=3)   # → 0.667
ndcg_at_k(["a", "b", "c"], {"a"}, k=3)             # → 1.0 (relevant at rank 1)
```

---

## 16. Future Extensions

The `extensions` package provides **Protocol-first stubs** for six planned
capabilities.  Each stub is a real implementation that can be used in
prototypes; production systems should replace the stub with a model-backed
or distributed implementation.

### Autonomous hypothesis generation

```python
from extensions import RuleBasedHypothesisGenerator, HypothesisGenerator

gen = RuleBasedHypothesisGenerator(confidence_decay=0.05)

hypotheses = gen.generate(
    context=[
        "Hebbian plasticity strengthens active synapses",
        "Dopamine modulates reward learning",
        "Cortical columns process information in parallel",
    ],
    max_hypotheses=5,
)

for h in gen.rank(hypotheses):
    print(f"[{h.confidence:.2f}] {h.statement}")
```

### Ontology evolution

```python
from extensions import (
    IncrementalOntologyEvolver, OntologyConcept, EvolutionEventType,
)

evolver = IncrementalOntologyEvolver()

evolver.add_concept(OntologyConcept(
    concept_id="c001", name="synapse", confidence=0.9,
))
evolver.add_concept(OntologyConcept(
    concept_id="c002", name="neurotransmitter", confidence=0.85,
))

# Merge two concepts into one
event = evolver.merge_concepts(
    source_ids=["c001", "c002"],
    merged_concept=OntologyConcept(
        concept_id="c003",
        name="synaptic signalling",
        confidence=0.87,
    ),
)
print(event.event_type)   # EvolutionEventType.MERGE

# Auto-evolve from raw observations
events = evolver.evolve(["axon hillock", "dendritic spine"])
```

### Temporal simulation

```python
from extensions import DiscreteEventSimulator, SimulationState, SimulationVariable

# Define a simple exponential decay: dx/dt = -0.1 * x
def decay(state):
    return {"x": -0.1 * state.get("x")}

sim = DiscreteEventSimulator(dt=0.5, dynamics=decay)

initial = SimulationState(
    step=0,
    time=0.0,
    variables={"x": SimulationVariable(name="x", value=10.0, unit="mV")},
)

result = sim.run(initial, n_steps=20)
print(f"Initial x: {result.states[0].get('x'):.2f}")
print(f"Final x:   {result.final_state.get('x'):.2f}")
print(f"x_mean:    {result.metrics['x_mean']:.2f}")
```

### Causal inference

```python
from extensions import (
    CorrelationCausalEngine, CausalGraph, CausalEdge,
)

# Discover causal structure from observational data
engine = CorrelationCausalEngine(correlation_threshold=0.7)
graph = engine.discover({
    "stress":   [0.2, 0.4, 0.6, 0.8, 1.0],
    "cortisol": [0.3, 0.5, 0.7, 0.9, 1.1],
    "sleep":    [8.0, 7.0, 6.0, 5.0, 4.0],
})

for edge in graph.edges:
    print(f"{edge.cause} → {edge.effect}  r={edge.strength:.2f}")

# Query a known causal graph
result = engine.infer("stress", "cortisol", graph)
print(f"Direct effect: {result.direct_effect:.3f}")
print(f"Total effect:  {result.total_effect:.3f}")
```

### Distributed graph storage

```python
from extensions import LocalDistributedGraphStore, GraphShard, ShardStatus

store = LocalDistributedGraphStore()

store.add_shard(GraphShard(
    shard_id="shard-0", host="node-0",
    node_ids=["n1", "n2", "n3", "n4"],
))
store.add_shard(GraphShard(
    shard_id="shard-1", host="node-1",
    node_ids=[],
))

# Rebalance node IDs evenly across shards
store.rebalance()

# Query across shards
result = store.query(node_ids=["n1", "n3"])
print(f"Hits: {result.total_hits}  latency: {result.latency_ms:.2f} ms")
```

### Autonomous research agents

```python
from extensions import RuleBasedResearchAgent

agent = RuleBasedResearchAgent(max_tasks=5)

tasks = agent.plan(
    "Investigate the role of dopamine in reward learning. "
    "Determine whether serotonin modulates the same pathways."
)

findings = [agent.execute(task) for task in tasks]

report = agent.report(
    goal="Investigate reward neurotransmitter pathways",
    findings=findings,
)

print(f"Overall confidence: {report.overall_confidence:.2f}")
for finding in report.findings:
    print(f"  [{finding.confidence:.2f}] {finding.content}")
```

---

## 17. End-to-End Pipeline Example

The following script wires all phases together into a single ingestion-to-query
workflow.  Paste it into a file such as `scripts/full_pipeline.py` and run it
from the project root with the virtual environment active.

```python
#!/usr/bin/env python3
"""
Full Chista pipeline: ingest → extract → store → retrieve → synthesize.

Usage:
    source .venv/bin/activate
    python scripts/full_pipeline.py papers/my_paper.pdf "What is the main claim?"
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

# ── Phase 2/3: Ingestion ────────────────────────────────────────────────────
from ingestion import IngestionDispatcher

dispatcher = IngestionDispatcher()
doc = dispatcher.ingest(Path(sys.argv[1]))
print(f"[1] Ingested '{doc.metadata.get('title', doc.document_id)}'")
print(f"    {len(doc.chunks)} chunks, {len(doc.sections)} sections")

# ── Phase 4: Extraction ─────────────────────────────────────────────────────
from extractors import default_pipeline

pipeline = default_pipeline()
extraction = pipeline.run(doc.chunks)
print(f"[2] Extracted {len(extraction.entities)} entities, "
      f"{len(extraction.relations)} relations, "
      f"{len(extraction.processes)} processes")

# ── Phase 5/6: Graph population ─────────────────────────────────────────────
from graphs import Node, Edge
from graphs.store import PropertyHypergraphStore
from processes import ProcessGraph, ProcessNode, ProcessType, ProcessState, Transition

store = PropertyHypergraphStore(Path(":memory:"))
pg = ProcessGraph(store)

for entity in extraction.entities:
    store.add_node(Node(
        node_id=entity.entity_id,
        node_type="entity",
        properties={"name": entity.name, "type": entity.entity_type},
        confidence=entity.confidence,
        provenance={"document_id": doc.document_id},
    ))

for relation in extraction.relations:
    store.add_edge(Edge(
        edge_id=relation.relation_id,
        relation=relation.relation_type,
        source_ids=[relation.source_id],
        target_ids=[relation.target_id],
        confidence=relation.confidence,
    ))

for process in extraction.processes:
    pnode = ProcessNode(
        process_id=process.process_id,
        name=process.name,
        process_type=ProcessType.GENERIC,
        states=[],
        transitions=[],
        confidence=process.confidence,
    )
    pg.add_process(pnode)

print(f"[3] Graph: {len(store.list_nodes())} nodes, {len(store.list_edges())} edges, "
      f"{len(pg.list_processes())} processes")

# ── Phase 9/10: Embeddings + Retrieval ─────────────────────────────────────
from embeddings import HashEmbeddingModel, FaissIndex, EmbeddingRecord
from embeddings.encoders import encode_chunk
from retrieval import HybridRetrievalEngine, Query

model = HashEmbeddingModel(dimension=128)
index = FaissIndex(dimension=128)

records = [
    EmbeddingRecord(source_id=c.chunk_id, vector=model.embed(encode_chunk(c)))
    for c in doc.chunks
]
index.add(records)

engine = HybridRetrievalEngine(
    graph_store=store,
    embedding_index=index,
    embedding_model=model,
    process_graph=pg,
)

query_text = sys.argv[2] if len(sys.argv) > 2 else "main contribution"
query = Query(
    query_id=str(uuid.uuid4()),
    text=query_text,
    query_types=["symbolic", "semantic", "process"],
    top_k=5,
    min_confidence=0.3,
)

results = engine.search(query)
print(f"[4] Retrieved {len(results)} results for '{query_text}'")

# ── Phase 12: Synthesis ──────────────────────────────────────────────────────
from api import (
    EvidenceGroundedSynthesizer,
    facts_from_retrieval,
    SynthesisRequest,
)

synthesizer = EvidenceGroundedSynthesizer()

request = SynthesisRequest(
    query=query_text,
    facts=facts_from_retrieval(results),
    analogies=[],
    hypotheses=[],
    citations=[],
)

response = synthesizer.synthesize(request)
print(f"\n[5] Synthesized response (confidence={response.confidence:.2f}):\n")
print(response.text)

# ── Phase 14: Evaluate ──────────────────────────────────────────────────────
from evaluation import RetrievalRelevanceEvaluator

ev = RetrievalRelevanceEvaluator(k=5)
predicted_ids = [[r.result_id for r in results]]
# Use top-3 as pseudo ground truth for illustration
ground_truth_ids = [[r.result_id for r in results[:3]]]

eval_result = ev.evaluate(predicted_ids, ground_truth_ids)
print(f"\n[6] Retrieval NDCG@5 = {eval_result.score:.3f}")

# ── Phase 14: Memory ────────────────────────────────────────────────────────
from memory import AssistantMemoryEngine
from memory.models import Interaction

memory_engine = AssistantMemoryEngine(db_path=":memory:")
interaction = Interaction(
    interaction_id=str(uuid.uuid4()),
    session_id="demo-session",
    query=query_text,
    response=response.text[:500],
    topics=[query_text],
    confidence=response.confidence,
)
memory_engine.record(interaction)
prior = memory_engine.retrieve(query_text, top_k=3)
print(f"\n[7] Memory: {len(prior)} prior interaction(s) retrieved")
```

Run it:

```bash
source .venv/bin/activate
python scripts/full_pipeline.py papers/attention.pdf \
    "What problem does the Transformer architecture solve?"
```

---

## 18. Running Tests

```bash
# Full test suite
source .venv/bin/activate
python -m pytest tests/ -q

# With coverage
python -m pytest tests/ --cov=. --cov-report=term-missing -q

# Single package
python -m pytest tests/test_ingestion.py -v

# One test by name
python -m pytest tests/ -k "test_ndcg_at_k_perfect" -v
```

Expected output:

```
851 passed in ≈ 8s
```

### Test files per phase

| File | Phase | Tests |
|---|---|---|
| `tests/test_ingestion.py` | 2 — Ingestion | 28 |
| `tests/test_chunker.py` | 3 — Chunking | 50 |
| `tests/test_extractors.py` | 4 — Extraction | 69 |
| `tests/test_graphs.py` | 5 — Hypergraph | 65 |
| `tests/test_processes.py` | 6 — Process Graph | 45 |
| `tests/test_patterns.py` | 7 — Patterns | 58 |
| `tests/test_reasoning.py` | 8 — Reasoning | 86 |
| `tests/test_embeddings.py` | 9 — Embeddings | 46 |
| `tests/test_retrieval.py` | 10 — Retrieval | 54 |
| `tests/test_analogy.py` | 11 — Analogy | 46 |
| `tests/test_synthesis.py` | 12 — Synthesis | 60 |
| `tests/test_memory.py` | 13 — Memory | 73 |
| `tests/test_evaluation.py` | 14 — Evaluation | 94 |
| `tests/test_extensions.py` | 15 — Extensions | 75 |

---

*Chista — Probabilistic Structural Memory Architecture*
*All components are open-source. No commercial LLM dependencies.*
