# Chista

**A Probabilistic Structural Memory Architecture**

Chista ingests research papers and builds a probabilistic semantic memory
capable of structural reasoning, analogical retrieval, and uncertainty-aware
inference — without commercial dependencies.

---

## Project structure

```
archive/       Raw document storage
ingestion/     Document ingestion pipeline
extractors/    Structured knowledge extraction
graphs/        Property hypergraph store
patterns/      Structural motif and analogy engine
reasoning/     Probabilistic reasoning layer
retrieval/     Hybrid symbolic/neural retrieval engine
embeddings/    Local embedding models and FAISS indices
api/           FastAPI service
ui/            User interface (future)
evaluation/    Benchmark and evaluation framework
tests/         Test suite
docs/          Documentation
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install poetry
poetry install
```

## Run tests

```bash
pytest tests/
```

## Run API server

```bash
uvicorn api:app --reload
```
