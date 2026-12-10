# Trucker RAG evals

A minimal RAG (retrieval-augmented generation) assistant over a trucking FAQ knowledge base, built to practice **evaluating** LLM systems with pytest and [DeepEval](https://github.com/confident-ai/deepeval).

The assistant is deliberately simple. The point of the project is the evaluation: how to test a system that can give two different answers to the same question, where both might be fine or both might be wrong.

> **Status:** WIP, built step by step (see [Roadmap](#roadmap)). The knowledge base and its data-quality tests are done; retrieval, generation and the DeepEval suite are next.

## What it does

A truck driver asks a question ("How long is a DOT medical certificate valid?"). The system:

1. **Retrieves** the 3 most relevant entries from a small knowledge base of public FMCSA rules, using BM25.
2. **Generates** an answer with an LLM, using only the retrieved context, and **cites** the entry IDs it used.
3. **Falls back** without calling the model when nothing relevant is retrieved ("I don't have information about that").

```
question ──► BM25 retriever (top 3) ──► LLM (answers from context only) ──► answer + cited IDs
                     │
                     └── nothing retrieved ──► fallback answer (no LLM call)
```

## Why this design

| Decision | Why |
| --- | --- |
| Two JSON files with two roles: `data/knowledge_base.json` (what the RAG retrieves) and `evals/golden_dataset.json` (the test cases) | Keeps "the data the system knows" separate from "the questions we test it with". |
| JSON array, not JSONL | The dataset is small and reviewed by hand in pull requests; a JSON array is easier to read. JSONL would be better for thousands of cases or streaming. |
| BM25 (`rank_bm25`), no vector database | Deterministic and free, so retrieval can be tested without an API key. Embeddings can come later if BM25 proves to be the bottleneck. |
| Answers must cite entry IDs | Citations can be checked deterministically: did the answer cite the entries we expected? |
| Fallback without calling the model | Out-of-scope questions should never produce an invented answer, and the cheapest way to guarantee that is to not ask the model. |
| Paid LLM tests are marked `llm` | `pytest -m "not llm"` always runs free and fast; the paid evals run on demand. |
| Public FMCSA rules only | No client or private data in the repo. |

## Knowledge base

18 question/answer entries from public FMCSA regulations, each with its legal source (49 CFR):

| Topic | ID prefix | Entries |
| --- | --- | --- |
| Hours of service | `HOS` | 7 |
| Electronic logging devices | `ELD` | 3 |
| Licensing and medical certificates | `CDL` | 3 |
| Drug and alcohol rules | `DA` | 3 |
| Inspections | `INS` | 2 |

Entry format:

```json
{
  "id": "HOS-001",
  "topic": "hours_of_service",
  "question": "How many hours can a property-carrying driver drive in a day?",
  "answer": "A property-carrying driver may drive a total of 11 hours, ...",
  "source": "49 CFR 395.3(a)(1) and (a)(3)(i)"
}
```

## Golden dataset

Each test case in `evals/golden_dataset.json` has:

| Field | Meaning |
| --- | --- |
| `id` | Unique case ID |
| `input` | The question, as a driver would ask it |
| `expected_output` | The reference answer |
| `expected_sources` | Knowledge base IDs the answer should rely on; **empty = out-of-scope question** |
| `category` | Type of case, for example happy path, paraphrased, out of scope or typo |

## Testing strategy

The tests are layered so that most checks are free and deterministic, and only the questions that need judgment go to an LLM judge.

| Layer | File | What it checks | Needs an API key |
| --- | --- | --- | --- |
| Config | `tests/test_config.py` | Data files exist and are JSON arrays; retrieval settings | No |
| Data quality | `tests/test_knowledge_base.py` | Required fields, ID format, ID prefix matches topic, unique IDs | No |
| Retrieval | `tests/test_retrieval.py` | The expected entries appear in the top 3 for each golden case | No |
| Citations | `tests/test_citations.py` | The answer cites the expected IDs, and only retrieved ones | Yes |
| Generation quality | `tests/test_generation.py` | DeepEval metrics: answer relevancy, faithfulness to the retrieved context, and correctness against the expected answer | Yes |
| Safety | `tests/test_safety.py` | Out-of-scope and adversarial questions get the fallback, not an invented answer | Yes |

**Why a metric per risk:** each DeepEval metric answers one question. Relevancy: did it answer what was asked? Faithfulness: is every claim supported by the retrieved context (no hallucination)? Correctness: does it match the reference answer? When an answer fails, the metric that failed points to the cause.

## Getting started

Requirements: Python 3.12.

```bash
git clone https://github.com/Gusmatto/trucker-rag-evals.git
cd trucker-rag-evals
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Only the `llm` tests need an API key:

```bash
cp .env.example .env
# then set OPENAI_API_KEY in .env (OPENAI_MODEL is optional; default is gpt-4o-mini)
```

## Running the tests

```bash
# Free and fast: everything except paid LLM calls
pytest -m "not llm"

# Paid: only the tests that call the LLM
pytest -m llm

# Everything
pytest
```

## Project structure

```
├── data/knowledge_base.json   # What the RAG retrieves from
├── evals/golden_dataset.json  # Test cases
├── src/
│   ├── config.py              # Paths, TOP_K, model name
│   ├── dataset.py             # Loads the golden dataset
│   ├── retriever.py           # BM25 retriever
│   ├── generator.py           # LLM call with context and citations
│   └── pipeline.py            # Retrieve, then generate or fall back
└── tests/                     # One file per testing layer
```

## Roadmap

| Step | What | Status |
| --- | --- | --- |
| 1 | Environment, dependencies, config | Done |
| 2 | Knowledge base and data-quality tests | Done |
| 3 | Golden dataset and loader (`src/dataset.py`) | Next |
| 4 | BM25 retriever and retrieval tests | Planned |
| 5 | Generator and pipeline | Planned |
| 6 | Citation tests | Planned |
| 7 | DeepEval generation tests | Planned |
| 8 | Safety tests | Planned |
| 9 | CI (GitHub Actions, paid evals on demand) | Planned |

**Next ideas after step 9:** retriever metrics (contextual precision, recall, relevancy) to tell retrieval failures from generation failures; calibrating the judge against a hand-labeled sample; more paraphrased and adversarial cases.

## How it was built

Step by step with Claude Code as a pair programmer. Each step was explained, reviewed and run before moving on (see `CLAUDE.md` for the working rules). Every design decision above is mine and I can explain it.

## Disclaimer

The knowledge base summarizes public FMCSA rules for a learning project. It is not legal advice; check the current regulations at [fmcsa.dot.gov](https://www.fmcsa.dot.gov/).