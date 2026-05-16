# Chista: A Probabilistic Structural Memory Architecture

Build a modular probabilistic semantic memory and analogical reasoning system capable of ingesting research papers and extracting:

* entities,
* events,
* processes,
* structural patterns,
* analogical motifs,
* uncertainty-aware relations.

The system must support:

* probabilistic reasoning,
* hybrid symbolic/neural retrieval,
* latent pattern discovery,
* provenance tracking,
* interactive assistant memory.

Avoid commercial dependencies.

Use only open-source tooling.

---

# CORE PRINCIPLES

The architecture must prioritize:

1. Structural reasoning over keyword retrieval.
2. Process-centric representations over entity-centric representations.
3. Probabilistic semantics over binary facts.
4. Explainability over opaque embeddings.
5. Provenance-preserving retrieval.
6. Modular extensibility toward autonomous research capabilities.

---

# PHASE 1 — Core Repository

Create monorepo structure:

```text
/project-root
    /archive
    /ingestion
    /extractors
    /graphs
    /patterns
    /reasoning
    /retrieval
    /embeddings
    /api
    /ui
    /evaluation
    /tests
    /docs
```

Use:

* Python 3.12+
* Poetry
* SQLite
* FAISS
* NetworkX

All modules must expose clean interfaces.

---

# PHASE 2 — Research Paper Ingestion

Support:

* PDF,
* markdown,
* HTML,
* plain text.

Implement:

* PDF text extraction,
* section hierarchy extraction,
* citation extraction,
* figure/table references,
* semantic chunking.

Preserve:

* document provenance,
* page references,
* section references.

---

# PHASE 3 — Semantic Chunking

Implement hierarchical chunking.

Chunks must preserve:

* section context,
* paragraph boundaries,
* equation boundaries,
* citation locality.

Each chunk must contain:

```json
{
  "chunk_id": "",
  "document_id": "",
  "section_path": [],
  "text": "",
  "semantic_tags": []
}
```

---

# PHASE 4 — Probabilistic Semantic Extraction

Implement LLM extraction pipelines.

Extract:

* entities,
* relations,
* claims,
* hypotheses,
* events,
* processes,
* analogical structures,
* causal chains,
* feedback loops,
* uncertainty indicators.

All extracted structures must include confidence scores.

Example:

```json
{
  "relation": "causes",
  "confidence": 0.73
}
```

---

# PHASE 5 — Property Hypergraph Store

Implement property hypergraph architecture.

Requirements:

* multi-node relations,
* temporal edges,
* probabilistic edges,
* provenance tracking,
* hierarchical process nodes.

Do NOT use RDF triples as primary storage abstraction.

Implement:

* adjacency indexing,
* graph traversal,
* subgraph extraction,
* provenance propagation.

---

# PHASE 6 — Process Graph Layer

Implement process-centric graph subsystem.

Represent:

* state transitions,
* accumulation processes,
* threshold events,
* feedback systems,
* cascading failures,
* stabilization dynamics.

Processes must support:

* hierarchical composition,
* abstraction,
* inheritance.

---

# PHASE 7 — Structural Pattern Engine

Implement latent pattern discovery.

Requirements:

* graph motif extraction,
* canonical process normalization,
* topology similarity,
* analogical mapping.

Support:

* approximate graph matching,
* motif clustering,
* process abstraction.

The system must discover hidden similarities between unrelated domains.

---

# PHASE 8 — Probabilistic Reasoning Layer

Implement uncertainty-aware reasoning.

Support:

* confidence propagation,
* conflicting evidence,
* evidence aggregation,
* source reliability weighting,
* contradiction tracking.

Represent:

* competing hypotheses,
* uncertain claims,
* probabilistic analogies.

---

# PHASE 9 — Embedding Layer

Implement embeddings as auxiliary retrieval signals only.

Use:

* local embedding models,
* FAISS indexing.

Generate embeddings for:

* chunks,
* processes,
* patterns,
* graph neighborhoods.

Embeddings must never replace symbolic memory.

---

# PHASE 10 — Hybrid Retrieval Engine

Implement query decomposition.

Queries must generate:

* symbolic graph searches,
* probabilistic searches,
* embedding searches,
* process searches,
* pattern analogy searches.

Merge results using:

* confidence weighting,
* provenance ranking,
* structural similarity.

---

# PHASE 11 — Analogical Reasoning Engine

Implement analogy generation.

Input:
natural language process descriptions.

Output:
structurally similar systems.

The engine must explain:

* matching topology,
* matched process stages,
* confidence levels,
* abstraction mappings.

---

# PHASE 12 — LLM Synthesis

Implement evidence-grounded response generation.

Responses must:

* distinguish facts from analogies,
* preserve uncertainty,
* expose provenance,
* cite evidence,
* explain confidence.

---

# PHASE 13 — Interactive Assistant Memory

Implement conversational memory integration.

Requirements:

* persistent semantic memory,
* retrieval from prior interactions,
* memory summarization,
* memory consolidation,
* pattern reuse across conversations.

---

# PHASE 14 — Evaluation Framework

Implement benchmark system.

Measure:

* retrieval relevance,
* analogy quality,
* confidence calibration,
* hallucination rate,
* structural matching quality.

---

# PHASE 15 — Future Extensions

Architect for:

* autonomous hypothesis generation,
* ontology evolution,
* temporal simulation,
* causal inference,
* distributed graph storage,
* autonomous research agents.

## Important Notes
* Do not start the next phase, if the previous phase is not completed.
* Use `venv` before installing Python packages.