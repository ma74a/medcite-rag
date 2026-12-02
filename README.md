# MedCite

MedCite is a retrieval-augmented medical question-answering system built over a
local collection of medical textbooks. It combines **BM25 lexical retrieval**,
**MedCPT dense embeddings + FAISS**, **reciprocal-rank fusion**, and **Gemini**
for grounded answer generation. It ships with:

- a **Streamlit chat UI** (`ui/app.py`),
- a **Rich terminal UI** (`cli_rag.py`),
- a **reproducible MCQ evaluation harness** (`evaluation/`).

> **Status (2026-12-02).** The pipeline, UI, and evaluation harness run, but the
> FAISS index in this workspace is only **10,000 / 125,847 chunks (8%)** built.
> BM25 is complete. Hybrid and semantic retrieval are therefore not
> representative yet. See [Known limits](#known-limits).
>
> **Safety.** This is a research/education project, not a medical device. It does
> not provide diagnosis or personalized treatment advice.

---

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Data sources](#data-sources)
- [Stack choices and why](#stack-choices-and-why)
- [Evaluation design](#evaluation-design)
- [Scores](#scores)
- [Known limits](#known-limits)
- [Repository layout](#repository-layout)
- [Troubleshooting](#troubleshooting)
- [Citations and licensing](#citations-and-licensing)

---

## What it does

Given a free-text clinical question, MedCite:

1. Retrieves candidate passages from 18 medical textbooks using two independent
   retrievers.
2. Fuses the two ranked lists with reciprocal-rank fusion (RRF).
3. Sends the top passages to Gemini with a strict "use only these passages; if
   they are insufficient, refuse" prompt.
4. Returns the answer, the source books, and the retrieved chunks.

If retrieval returns nothing — or the model judges the evidence insufficient —
the system returns an explicit refusal instead of guessing.

### Two ways to use it

| Interface | Command | Best for |
|---|---|---|
| Streamlit chat UI | `uv run streamlit run ui/app.py` | Interactive questions, inspecting sources |
| Rich CLI | `uv run python cli_rag.py` | Headless/debug use, quick checks |

The UI exposes retrieval mode (`hybrid`, `bm25`, `semantic`) and top-k. Evaluation
is CLI-only; the former Evaluation tab was intentionally removed so the UI stays
focused on asking questions.

**Why a chat UI plus a CLI, rather than one interface?** The chat UI is the
demo-friendly path; the CLI is faster to script and survives UI/runtime changes.
Alternatives considered were a single React frontend (too much build/tooling for
this project) and a notebook (poor for repeated interactive use).

---

## Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline - build_index.py"]
        T["dataset/textbooks/en/*.txt"] --> L["DocumentLoader (TXT)"]
        L --> S["RecursiveCharacterTextSplitter<br/>1000 chars / 200 overlap"]
        S --> A["MedCPT Article Encoder"]
        S --> B["SQLite FTS5 (BM25)"]
        A --> F["FAISS IndexFlatIP<br/>768-d"]
    end

    subgraph Online["Online - RAGPipeline.ask()"]
        R["User question"] --> QE["MedCPT Query Encoder"]
        QE --> F
        R --> B
        F --> H["HybridRetriever<br/>RRF k=60, 20 candidates to 4"]
        B --> H
        H --> G["Generator<br/>Gemini, temp 0.1, strict grounding"]
        G --> U["Streamlit UI / Rich CLI"]
    end

    Q["dataset/questions/US/*.jsonl"] --> E["MCQ evaluator<br/>closed-book vs RAG"]
    H --> E
    E --> M["Metrics<br/>accuracy, refusal rate"]
```

### Request lifecycle

1. **Ingestion (offline).** Textbooks are loaded as whole-file `Document`s,
   split into 1,000-character chunks with 200-character overlap, and written to
   both a FAISS vector index and a SQLite FTS5 index. IDs are deterministic
   (`{source}_{chunk_index}`), so both indexes refer to the same chunk.
2. **Retrieval (online).** MedCPT embeds the question with its query encoder;
   FAISS returns 10 chunks. The same query is sent to SQLite FTS5 for 10 BM25
   chunks. RRF merges both lists and keeps the top 4.
3. **Generation (online).** Gemini receives the question and the 4 passages. The
   prompt forbids outside knowledge and requires an exact refusal string when
   evidence is insufficient.
4. **Rendering.** The UI shows the answer/refusal, citations, timings, and the
   retrieved passages.

**Why two retrievers instead of one?** Dense retrieval handles paraphrase and
semantic similarity but can miss exact drug names, scores, and rare entities.
BM25 handles exact terminology but misses paraphrase. Fusing them is the
standard remedy and costs little at this corpus size. A single retriever would
be simpler, but the failure modes are complementary and the evaluation is
specifically about retrieval quality.

---

## Quick start

### 0. Prerequisites

| Requirement | Why this choice |
|---|---|
| Python **3.13+** (tested on 3.15.2) | `pyproject.toml` requires `>=3.13`; the ML stack (PyTorch, Transformers, FAISS) is Python-first. A non-Python service would add a second runtime for no benefit. |
| ~3 GB RAM | Two MedCPT encoders plus FAISS/SQLite working set. CPU is sufficient; indexing is the slow part. |
| ~400 MB disk for the current indexes | 297 MB BM25 + 38 MB partial FAISS; the full FAISS index will be larger. |
| `GEMINI_API_KEY` | Generation is API-backed; there is no local LLM fallback. |
| Optional GPU | Not used by the current code (`device="cpu"` is hardcoded in `MedCPTEmbeddings`). A GPU would make indexing much faster but requires a code change. |

### 1. Install dependencies with uv

[uv](https://docs.astral.sh/uv/) reads `pyproject.toml` and `uv.lock`, creates a
project-local `.venv`, and installs the resolved dependency set:

```bash
uv sync
```

Run every project command through `uv run`, so it uses that environment:

```bash
uv run python build_index.py
uv run streamlit run ui/app.py
```

`pyproject.toml` is configured as an **application** (`[tool.uv] package =
false`), not a library. `uv sync` therefore installs dependencies but does not
try to build a wheel for the repo itself. That is deliberate: the code is run
from the repository root and imports `src.*`, and there is no reason to publish
a `src` package.

**Why uv instead of pip + venv?** `uv.lock` already exists, so uv gives a
reproducible resolution and a project-local environment without polluting the
system Python. `uv run` also guarantees that the CLI, UI, builder, and evaluator
all use the same interpreter. The alternatives are workable but weaker here:

- **pip + venv** — fine, but it ignores `uv.lock`, so versions can drift between
  machines; it also requires manually activating the environment.
- **conda** — heavier and slower for a pure-Python project.
- **Docker** — the most reproducible option, but overkill for a local
  single-user app and it hides the local data/index layout.

If uv is not installed, follow the
[official installation instructions](https://docs.astral.sh/uv/getting-started/installation/).
The first `uv sync` will refresh `uv.lock` if `pyproject.toml` has changed.

On a CPU-only Linux machine, the default `torch` wheel may also pull CUDA
runtime libraries. That is a download-size trade-off, not a runtime requirement;
point uv at the PyTorch CPU index if the extra size matters.

### 2. Configure the API key

```bash
cp .env.example .env
# edit .env and set GEMINI_API_KEY=...
```

`.env.example` also documents `GEMINI_MODEL` and `INGEST_CHUNK_BATCH_SIZE`.

**Why `.env` instead of constants in code?** Secrets must not be committed; the
repository already ignores `.env`. A YAML/Pydantic settings layer would be
cleaner for many settings, but this project only needs one secret and three
optional knobs.

### 3. Provide the data

The data is **not committed** (size + copyright). Place it here:

```text
dataset/
├── questions/US/
│   ├── dev.jsonl
│   ├── test.jsonl
│   ├── train.jsonl
│   └── US_qbank.jsonl
└── textbooks/en/
    └── *.txt
```

- Questions are MedQA US JSONL (see [Data sources](#data-sources)).
- Textbooks are plain `.txt` files, one book per file. The loader currently
  reads `.txt` only; `PyPDFLoader` is imported but not wired up.

### 4. Build the indexes

```bash
uv run python build_index.py
```

This loads and splits the textbooks once, then builds:

1. the FAISS dense index (slow: local MedCPT article encoder on CPU), and
2. the SQLite BM25 index (fast by comparison).

Progress is saved every `INGEST_CHUNK_BATCH_SIZE` (default **500**) chunks, and
the loader skips IDs already present, so the command is **resumable**. In this
workspace, roughly 10,000 chunks took about 15 minutes on CPU; a full run is
therefore a multi-hour job. Re-running completes the remaining FAISS vectors,
then quickly no-ops the BM25 inserts.

**Why one build script for both indexes?** It guarantees that both indexes are
built from the same chunking pass and the same chunk IDs. Building them
separately would risk drift if the splitter or book set changed between runs.

**Why persist every 500 chunks?** The slow part is embedding; losing hours of
work to one transient model/API failure is unacceptable. 500 is a compromise
between write overhead and lost work.

**Why is BM25 built second?** The script was written FAISS-first because that is
the expensive, failure-prone step. BM25 can be rebuilt quickly, so it is the
cheap tail of the pipeline.

### 5. Run the Streamlit UI

```bash
uv run streamlit run ui/app.py
```

Open <http://localhost:8501>.

In the sidebar you can choose:

- **Retrieval**: `hybrid` (default), `bm25`, or `semantic`.
- **Passages (top-k)**: 1–12.
- **Reload index**: drop the cached FAISS index after a rebuild.
- **Clear chat**: reset the session.

While FAISS is partial, choose **BM25** for meaningful answers. The sidebar warns
when the FAISS vector count is below the BM25 chunk count.

**Why Streamlit instead of FastAPI + React?** Streamlit provides chat messages,
chat input, sidebars, sliders, caching, and reruns in pure Python. A React
frontend would give more layout control but adds a build toolchain, an API
layer, and state management for a single-page demo. Gradio was the closest
alternative; Streamlit was chosen for its finer layout/state control and because
it was already available.

### 6. Run the CLI

```bash
uv run python cli_rag.py
```

Type a question, or `exit` to quit. The CLI uses the same `RAGPipeline` as the
UI (hybrid retrieval, top-4).

**Why keep the CLI?** It is the fastest way to verify retrieval/generation
without a browser, and it documents the minimal calling pattern for scripts.
Textual would be prettier but is a much heavier dependency for a debugging tool.

### 7. Run the evaluation

```bash
uv run python -m evaluation.evaluate
```

Use the module form (`-m`) rather than `python evaluation/evaluate.py`: the
latter puts `evaluation/` at the front of `sys.path`, so `from src.config ...`
fails. The module form puts the repository root on `sys.path`.

Outputs land in `evaluation/results/`:

- `evaluation_sample.jsonl` — the exact sampled questions (reproducibility),
- `detailed_results.jsonl` — per-question baseline/RAG responses and chunks,
- `summary.json` — accuracy, refusal rates, and the comparison.

The checked-in script hardcodes:

```python
TEST_DATA_PATH = config.EVALUATION_DATA_DIR / "test.jsonl"
SAMPLE_SIZE = 2
RANDOM_SEED = 42
```

Change `SAMPLE_SIZE` for a real run. For iteration, point `TEST_DATA_PATH` at
`dev.jsonl`; for a final held-out number, keep `test.jsonl`.

**Why JSONL/JSON artifacts instead of a database?** They are human-readable,
diffable, easy to inspect, and require no schema. CSV cannot represent nested
retrieved chunks cleanly; SQLite would be overkill for a handful of runs.

---

## Data sources

### Questions: MedQA (USMLE)

The question files come from the **MedQA** dataset (USMLE portion), the
multiple-choice question-answering dataset introduced by Jin et al. (2021).

| Split | Questions | Options per question | Categories |
|---|---:|---|---|
| `dev.jsonl` | 1,272 | 5 (A–E) | `step1` 701, `step2&3` 571 |
| `test.jsonl` | 1,273 | 5 (A–E) | `step1` 679, `step2&3` 594 |
| `train.jsonl` | 10,178 | 5 (A–E) | `step1` 5,629, `step2&3` 4,549 |
| `US_qbank.jsonl` | 14,369 | variable (4–13) | `step1` 7,803, `step2` 6,566 |

Each record has `question`, `options` (letter → text), `answer` (gold text),
`answer_idx` (gold letter), and `meta_info` (exam step). The evaluator prefers
`answer_idx`, falling back to `answer` when needed.

**Why MedQA?** It is public, expert-written, USMLE-style, and has a single gold
option letter — ideal for deterministic scoring. Alternatives considered:

- **MedMCQA** — large and public, but Indian medical entrance exams; less aligned
  with the US textbook corpus and USMLE-style vignettes.
- **PubMedQA** — yes/no/maybe over abstracts, not clinical management vignettes.
- **MMLU medical subsets** — broad but not USMLE-style multi-step reasoning.
- **A hand-written set** — high quality but too small to measure anything.

**Why the US split and five-option files?** They match the target domain (USMLE)
and the local data format. The `4_options/` subdirectory in this dataset contains
phrase files, not an alternate question set, so it is not used. `US_qbank` has
variable option counts and is not used by the checked-in eval.

**Why `test.jsonl` for the checked-in run?** It is held out. However, a 2-question
sample is a smoke test, not a benchmark; `dev.jsonl` is the better split for
iterative debugging. Use `test.jsonl` only for a final number.

**Contamination caveat.** MedQA is public and may appear in LLM pretraining data.
Closed-book accuracy is therefore an upper bound on genuine reasoning, not proof
that the model learned from the textbooks.

### Textbooks: 18 local medical books

The corpus contains 18 plain-text books, split into **125,847 chunks**:

| Book | Chunks | Size |
|---|---:|---:|
| `InternalMed_Harrison.txt` | 32,628 | 21.3 MB |
| `Surgery_Schwartz.txt` | 14,349 | 10.9 MB |
| `Neurology_Adams.txt` | 12,370 | 8.0 MB |
| `Obstentrics_Williams.txt` | 9,166 | 6.3 MB |
| `Gynecology_Novak.txt` | 7,947 | 5.4 MB |
| `Pharmacology_Katzung.txt` | 7,356 | 4.9 MB |
| `Cell_Biology_Alberts.txt` | 7,070 | 4.7 MB |
| `Pathology_Robbins.txt` | 5,297 | 3.6 MB |
| `Immunology_Janeway.txt` | 4,852 | 3.2 MB |
| `Histology_Ross.txt` | 4,411 | 2.9 MB |
| `Physiology_Levy.txt` | 4,370 | 2.9 MB |
| `Pediatrics_Nelson.txt` | 4,260 | 2.9 MB |
| `Psichiatry_DSM-5.txt` | 4,057 | 2.8 MB |
| `Anatomy_Gray.txt` | 3,017 | 2.2 MB |
| `Biochemistry_Lippincott.txt` | 1,973 | 1.3 MB |
| `First_Aid_Step2.txt` | 1,369 | 1.0 MB |
| `First_Aid_Step1.txt` | 850 | 0.6 MB |
| `Pathoma_Husain.txt` | 505 | 0.4 MB |

Total textbook text: ~86 MB; average chunk length ~778 characters.

**Why textbooks instead of web pages or abstracts?** Textbooks are coherent,
authoritative, and contain the explanatory context needed for USMLE-style
questions. Wikipedia is noisy and inconsistent; PubMed abstracts are short and
often lack management details; UpToDate is paywalled. Textbooks also give stable
citations (`book + chunk id`).

**Why this 18-book mix?** It covers the major USMLE disciplines and organ
systems, from basic science (Gray, Lippincott, Alberts, Ross, Janeway, Levy) to
clinical specialties (Harrison, Schwartz, Adams, Williams, Novak, Nelson,
Katzung, Robbins, DSM-5), plus First Aid and Pathoma for high-yield review. A
single book would leave large coverage gaps; a web crawl would add licensing and
noise problems.

**Why `.txt` instead of PDFs?** The corpus is already text; plain text avoids
PDF layout extraction, OCR errors, and table corruption. The trade-off is that
tables and figures are flattened or lost. `document_loader.py` still imports
`PyPDFLoader` but does not use it.

**Licensing warning.** These books are copyrighted. Keep them local; do not
commit or redistribute them. `dataset/` is currently untracked but **not
ignored** by `.gitignore`, so be careful with `git add .`.

---

## Stack choices and why

| Layer | Choice | Alternatives considered | Why this choice |
|---|---|---|---|
| Language | Python 3.13+ | Node/TypeScript, Go, Java | The retrieval/ML ecosystem (PyTorch, Transformers, FAISS, LangChain) is Python-first. A second runtime would add integration cost for no gain. |
| Environment | **uv** + `uv.lock` | pip + venv, conda, Poetry, Docker | Fast resolver, committed lockfile, project-local `.venv`, and `uv run` for every entry point. `[tool.uv] package = false` treats the repo as an app rather than a library, so sync does not fail on a nonexistent wheel target. pip/venv ignores the lock; conda is heavier; Docker is more reproducible but unnecessary for local use. |
| Orchestration | LangChain Core/Community/Text Splitters (`langchain-core`, `langchain-community`, `langchain-text-splitters`) | LlamaIndex, Haystack, raw PyTorch | Thin wrappers for document loading, recursive splitting, the FAISS store, and the `Embeddings` interface. No agent framework or hosted orchestration is needed. The cost is dependency churn: `langchain-community` already prints a sunset warning. `langchain-google-genai` is kept only for the legacy Gemini embedding module. |
| Embeddings | **MedCPT** article/query dual encoder, local | Gemini/OpenAI embeddings, general MiniLM/BGE, TF-IDF | Biomedical domain model with separate article and query encoders; no per-query API cost or quota; 768-d vectors. General models are strong but not biomedical-specialized; API embeddings add latency/cost and send text off-machine. `gemini_embeddings.py` remains as a legacy alternative but is not wired into the pipeline. |
| Vector index | **FAISS** `IndexFlatIP` (inner product), persisted locally | Chroma, Qdrant, pgvector, NumPy brute force | In-process, fast, and persistent with no server. Chroma was used earlier (its directory is still present) but adds a heavier local store for this single-collection workload. Qdrant/pgvector require a service; NumPy brute force is too slow at 125k × 768. |
| Lexical index | **SQLite FTS5** BM25 | `rank_bm25`, Elasticsearch/OpenSearch, Whoosh | SQLite is in the standard library, persistent, transactional, and needs no service. `rank_bm25` would rebuild the index in memory on every start; Elasticsearch adds a JVM/server; Whoosh is effectively unmaintained. FTS5 also gives us a single-file artifact for backup. |
| Fusion | **RRF** with `k=60`, equal weights | Weighted score addition, cross-encoder rerank, learned fusion | BM25 scores and inner-product scores are on different scales. RRF uses only ranks, so it needs no score calibration. `k=60` is the standard robust default. The trade-off is that a noisy retriever still contributes; a reranker is the next improvement. |
| Generation | **Gemini 3.5 Flash Lite** (`gemini-3.5-flash-lite` by default) | Local Llama/Mistral, GPT-4-class, Claude | Low latency/cost, long context for 4 passages, and strong instruction-following for strict grounding/refusal. A local 7B model would need a GPU and tends to be weaker at refusing; larger frontier models cost more per question. The model is configurable via `GEMINI_MODEL`. |
| Prompting | Strict "use only the passages; refuse otherwise" prompt, `temperature=0.1` | Few-shot, chain-of-thought, self-consistency, RAGAS-style prompting | Auditable and cheap. Refusal is a first-class outcome, and low temperature reduces paraphrasing of facts. The trade-off is over-refusal when retrieval is noisy — visible in the current scores. |
| Chunking | `RecursiveCharacterTextSplitter`, 1,000 chars, 200 overlap | Token-based, semantic/section-aware, sentence windows | Preserves paragraph boundaries and keeps chunks within MedCPT's 512-token limit; 200 overlap carries context across boundaries. Token-based splitting would be more precise but requires tokenizer work at ingestion; semantic splitting is slower and less predictable. |
| Retrieval depth | 10 semantic + 10 BM25 → 4 final | top-20, MMR, rerank | Four passages fit the prompt without burying the answer; 10+10 gives RRF enough candidates. MMR/cross-encoder reranking would improve precision but adds a model and latency; not implemented. |
| UI | **Streamlit** | FastAPI + React, Gradio, stdlib `http.server`, Textual | Pure Python, built-in chat primitives, sidebar widgets, caching, no JS build. Gradio is similar but less flexible; React adds a build toolchain; stdlib would mean hand-writing HTML/JS/CSS. |
| CLI | **Rich** | plain `print`, argparse-only, Textual | Panels, tables, spinners, and colors with very little code. Plain `print` is harder to scan; Textual is a heavier TUI framework than a debug CLI needs. |
| Evaluation | MCQ **exact letter match** + explicit refusal | LLM judge, RAGAS, BLEU/ROUGE | Deterministic, cheap, and objective because each question has one gold letter. Refusal is scored explicitly instead of being silently parsed as a wrong letter. LLM judges add bias/variance and cost; BLEU/ROUGE are poor fits for single-letter answers. A judge for rationale/grounding is a useful extension but is not in the checked-in harness. |
| Eval artifacts | JSON + JSONL | CSV, SQLite | Human-readable, nested chunks survive, easy to inspect/diff. CSV cannot represent nested retrieved passages; SQLite is overkill. |
| Config | `python-dotenv` + a small `Config` class | Pydantic Settings, YAML, CLI flags | One secret plus a few constants; no extra dependency or schema. The earlier unused settings were removed to keep the surface honest. Validation is minimal (a known limit). |

### Non-obvious trade-offs

- **Why not a hosted vector database?** The corpus is 125k chunks and the app is
  single-user/local. A local index removes network latency, operational cost,
  and data-egress concerns. If this became multi-tenant, pgvector or Qdrant
  would be the natural upgrade.
- **Why not a cross-encoder reranker?** It is the single highest-value retrieval
  improvement, but it adds another model, more CPU latency, and another
  evaluation dimension. The project first needs a complete FAISS index and a
  larger eval set; reranking after that is cheap to add.
- **Why not a local LLM?** A local model would remove the API dependency and
  data-egress concern, but a CPU-friendly 7B model is weaker at strict
  instruction-following and refusal, and a GPU is not assumed. Gemini Flash
  Lite is the pragmatic accuracy/latency point.
- **Why keep `gemini_embeddings.py`?** It documents the original Gemini
  embedding path and keeps `EMBEDDING_MODEL` meaningful. It is not used by the
  active FAISS build, but removing it would erase a working alternative.

---

## Evaluation design

### Conditions

| Condition | Input | What it measures |
|---|---|---|
| **Closed-book** | Question + options only | The model's parametric medical knowledge. |
| **RAG** | Question + options + top-4 retrieved passages | Whether retrieved textbook evidence improves the answer. |

Both conditions ask for **exactly one option letter**. The RAG prompt additionally
allows the exact token `REFUSE` when the passages are insufficient. The same
model and temperature (`0.0` for evaluation) are used in both conditions.

**Why a closed-book baseline?** Without it, a high RAG score could simply mean
the model already knew the answer. The baseline isolates the contribution of
retrieval. Alternatives — RAG-only, human upper bound, oracle retrieval — are
either uninformative, expensive, or impossible here because the dataset has no
gold evidence passages.

### Scoring

The checked-in scorer is deliberately simple:

1. Parse the response. If it contains `REFUSE`, mark it refused.
2. Otherwise, take the first valid option letter (A–E).
3. Primary metric: `predicted_option == correct_option`.
4. Report:
   - **accuracy** — correct / total, with refusals counted as incorrect;
   - **refusal_rate** — refusals / total;
   - **accuracy_on_answered** — correct / (total − refusals);
   - **accuracy_improvement** — RAG accuracy − closed-book accuracy.

**Why count refusals as incorrect in the primary metric?** It keeps the
comparison honest: a system that refuses everything should not look good. The
separate `accuracy_on_answered` and `refusal_rate` show whether a low score is
due to wrong answers or abstention. The trade-off is that calibrated abstention
is penalized; that is intentional for an MCQ benchmark.

**Why not an LLM judge?** Exact match is deterministic and reproducible, which
matters when the sample is small. An LLM judge would be needed to assess the
quality of explanations or whether retrieved passages actually support the gold
answer, but it introduces judge bias, cost, and variance. The checked-in harness
does **not** include a judge; this is a known gap, not a hidden claim.

**Why random seed 42?** It makes the sample reproducible and the saved
`evaluation_sample.jsonl` lets anyone re-run exactly the same questions. A single
seed does not measure sampling variance; a real benchmark should report multiple
seeds or a confidence interval.

### Reproducing and extending

Current defaults:

```python
# evaluation/evaluate.py
TEST_DATA_PATH = config.EVALUATION_DATA_DIR / "test.jsonl"
SAMPLE_SIZE = 2
RANDOM_SEED = 42
```

Run:

```bash
uv run python -m evaluation.evaluate
cat evaluation/results/summary.json
```

For a meaningful run, raise `SAMPLE_SIZE` to at least 50 (200+ is better) and
decide the split deliberately:

- **`dev.jsonl`** for prompt/retrieval iteration (you are allowed to look).
- **`test.jsonl`** for the final held-out number (look once).

The harness is wired to `RAGPipeline`, which always uses **hybrid** retrieval.
The UI exposes BM25/semantic, but the evaluator does not have a `--retrieval`
flag. Running a BM25-only evaluation therefore requires a small code change; this
is a known limitation.

---

## Scores

### Checked-in run (`evaluation/results/`)

| Property | Value |
|---|---|
| Split | `test.jsonl` |
| Sample size | **2** |
| Seed | 42 |
| Retrieval | hybrid (FAISS **10,000 / 125,847** + BM25) |
| Model | `gemini-3.5-flash-lite` |

| Metric | Closed-book | RAG |
|---|---:|---:|
| Correct | 2 / 2 | 0 / 2 |
| **Accuracy** | **100.0%** | **0.0%** |
| Refusals | 0 | 2 |
| Refusal rate | 0.0% | 100.0% |
| Accuracy on answered | 100.0% | 0.0% |

**Accuracy improvement (RAG − closed-book): −100.0 percentage points.**

### How to read this

- **This is a 2-question smoke test, not a benchmark.** With n=2, a 95% Wilson
  interval is roughly **34–100%** for 2/2 and **0–66%** for 0/2. The result is
  statistically uninformative.
- **Both RAG answers were refusals.** The retrieved chunks were unrelated case
  vignettes: for the Chikungunya question, the top passages were a biochemistry
  skin-rash case and a hypokalemia case; the aldosterone question likewise
  retrieved unrelated cases. The failure is therefore a **retrieval failure**,
  not evidence that the generator cannot answer.
- **The closed-book model answered both correctly.** That is consistent with a
  strong model, but also with possible pretraining contamination on public MedQA
  questions.
- **Do not conclude "RAG is worse than closed-book" from this run.** The correct
  conclusion is: the current partial FAISS index + long-vignette retrieval is not
  ready, and the evaluation sample is too small.

### What would count as a real score

After the FAISS build reaches 125,847 vectors, run at least 50 questions on
`dev.jsonl` for iteration, then a final run on `test.jsonl`. Report accuracy,
refusal rate, accuracy on answered, and a confidence interval. A useful target
is not "beat closed-book" alone; it is "improve accuracy while keeping refusals
low and citations relevant."

---

## Known limits

Ordered by impact on the current results.

| # | Limit | Impact | Mitigation |
|---|---|---|---|
| 1 | **FAISS is 10,000 / 125,847 chunks (8%).** The build is not currently running. | Hybrid/semantic retrieval sees only the first 8% of the corpus; the checked-in RAG score is not representative. | Re-run `uv run python build_index.py`; it resumes by skipping existing IDs. Use BM25 in the UI until then. |
| 2 | **Evaluation is n=2.** | No statistical power; cannot compare systems. | Run 50–200 questions; report confidence intervals and multiple seeds/splits. |
| 3 | **No gold evidence passages.** | Cannot compute retrieval precision/recall or judge whether the retrieved evidence truly supports the answer. | Add an LLM support judge or manually annotate a small set; keep it separate from accuracy. |
| 4 | **Long vignettes are truncated by the query encoder (64 tokens).** | The query embedding sees only the opening of a long clinical vignette, so dense retrieval can miss the key finding. | Use a longer-context query encoder, summarize/extract the key findings before embedding, or retrieve with the final question sentence. |
| 5 | **BM25 tokenizes the whole vignette as OR-ed terms.** | Common words ("patient", "year", "pain") dominate; a long question can retrieve unrelated chunks. | Remove stopwords, use AND/phrase/NEAR queries, or extract key terms before searching. |
| 6 | **Inner product is used without L2 normalization.** | FAISS ranks by dot product, not cosine similarity; vector magnitude can distort ranking. | Normalize MedCPT vectors before indexing/querying, or use a cosine index. |
| 7 | **No reranker or MMR.** | RRF can keep redundant or noisy chunks in the final top-4. | Add a cross-encoder reranker or MMR; this is the highest-value retrieval upgrade. |
| 8 | **Strict refusal prompt over-refuses when retrieval is noisy.** | RAG accuracy drops to zero even when the model could answer. | Calibrate the prompt after retrieval is fixed; consider a two-stage "answer if supported, else refuse" check. |
| 9 | **Parser takes the first valid letter anywhere in the response.** | A long explanation can be misparsed; `REFUSE` anywhere also triggers refusal. | Require a single letter/JSON or parse only the final answer span. |
| 10 | **Chunking is character-based (1,000 / 200).** | Tables, equations, and lists can split awkwardly; no section metadata. | Token-based or section-aware splitting; preserve headings and table boundaries. |
| 11 | **App-only packaging and a potentially stale lock.** | There is no installable `medcite` console script; `uv sync --locked` fails if `pyproject.toml` changed without refreshing `uv.lock`. | Use `uv run ...` for all entry points; run `uv sync` or `uv lock` after dependency edits. |
| 12 | **Copyrighted textbooks; `dataset/` is untracked but not gitignored.** | A careless `git add .` could commit copyrighted books and large data. | Add `dataset/` to `.gitignore`; ship a download/setup script instead of the corpus. |
| 13 | **CPU-only, hardcoded `device="cpu"`.** | Full indexing takes hours; generation retrieval latency is CPU-bound. | Make device/batch size configurable; use a GPU if available. |
| 14 | **Gemini API dependency.** | Requires network, a key, quota, and cost; outputs can vary despite low temperature. | Add a local-model backend or cache; log model/version per run. |
| 15 | **No auth/TLS; Streamlit is a local dev server.** | Not safe to expose publicly. | Put it behind a reverse proxy with auth/TLS, or keep it bound to localhost. |
| 16 | **SQLite single-writer connection.** | The UI serializes access; multi-user concurrency would contend. | Use a server DB or a connection pool if this becomes multi-user. |
| 17 | **No incremental document updates.** | Adding a book requires re-running ingestion; there is no delete/update path. | Add document-level versioning and index deletion. |
| 18 | **No automated tests or CI.** | Regressions in parsing, retrieval, or config can go unnoticed. | Add unit tests for chunking, BM25 query prep, parsing, and metrics; run in CI. |
| 19 | **Citations are retrieved-chunk lists, not parsed from the answer.** | The UI may show sources the model did not actually cite; the prompt asks for chunk IDs but they are not validated. | Parse and validate cited IDs against the retrieved set. |
| 20 | **Public-benchmark contamination risk.** | Closed-book accuracy may overstate genuine reasoning. | Treat closed-book as an upper bound; add a private/held-out set. |

---

## Repository layout

```text
medcite-rag/
├── build_index.py              # Build FAISS + BM25 (resumable)
├── cli_rag.py                  # Rich terminal UI
├── trace.py                    # FAISS load/retrieval benchmark (psutil)
├── pyproject.toml              # App deps; [tool.uv] package = false
├── uv.lock                     # Locked dependency versions
├── .env.example                # Environment template
├── dataset/                    # Not committed: questions + textbooks
│   ├── questions/US/*.jsonl
│   └── textbooks/en/*.txt
├── src/
│   ├── config.py               # Paths, model names, chunk/top-k settings
│   ├── document_loader.py      # TXT → LangChain Document
│   ├── text_splitter.py        # Recursive splitting → Chunk objects
│   ├── schemas.py              # Pydantic Chunk/Question/Citation/RAGResponse
│   ├── medcpt_embeddings.py    # MedCPT article/query encoders
│   ├── gemini_embeddings.py    # Legacy Gemini embedding path (unused)
│   ├── vector_store.py         # FAISS persistence + batched add
│   ├── bm25_store.py           # SQLite FTS5 BM25
│   ├── retriever.py            # Hybrid RRF retriever
│   ├── generator.py            # Gemini grounded generation
│   └── rag_pipeline.py         # End-to-end ask()
├── evaluation/
│   ├── dataset.py              # Load/normalize MedQA questions
│   ├── runner.py               # Closed-book + RAG MCQ evaluator
│   ├── metrics.py              # Accuracy/refusal metrics
│   ├── evaluate.py             # CLI entry point
│   └── results/                # summary.json, detailed_results.jsonl, sample
├── ui/
│   ├── app.py                  # Streamlit chat UI
│   └── service.py              # Lazy backend (BM25/FAISS/generator)
├── faiss_db/                   # Generated (gitignored)
├── bm25_db/                    # Generated (gitignored)
└── chroma_db/                  # Legacy, unused
```

**Why this layout?** `src/` holds the reusable pipeline; `evaluation/` and `ui/`
are thin entry points over it. That keeps the CLI, UI, and evaluator on the same
retrieval/generation code path, so a fix in one place benefits all three. A
`packages/` monorepo split would be overkill for a single app.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ValueError: GEMINI_API_KEY is missing from .env` | No key in `.env` | Copy `.env.example` to `.env` and set the key. |
| `No FAISS index found` / hybrid fails | FAISS index absent | Run `uv run python build_index.py`, or choose **BM25** in the UI. |
| Sidebar says "FAISS is still building" | `faiss_vectors < bm25_chunks` | Expected while the build is partial; resume it. |
| `ModuleNotFoundError: streamlit` / `faiss` / `rich` / `psutil` | The project environment is missing dependencies | Run `uv sync`. |
| `uv: command not found` | uv is not installed | Install it from <https://docs.astral.sh/uv/getting-started/installation/>. |
| `uv sync --locked` fails after editing dependencies | `uv.lock` is older than `pyproject.toml` | Run `uv sync` (updates the lock) or `uv lock` first. |
| `No TXT files found in ...` | Textbooks are missing or in the wrong directory | Put `.txt` files in `dataset/textbooks/en/`. |
| `database is locked` | Another process is writing the SQLite DB | Close the UI/build process and retry; SQLite is single-writer. |
| Indexing is very slow | MedCPT runs on CPU with batch size 8 | Let it resume; use a GPU and make `device` configurable if you need speed. |
| RAG answers `REFUSE` often | Retrieval is noisy (partial FAISS, long-vignette BM25) | Use BM25 until FAISS completes; then re-evaluate. |
| `langchain-community` sunset warning | The package is being deprecated | Expected for the pinned version; migrate to standalone integrations later. |

---

## Citations and licensing

### Dataset

If you use MedQA, cite:

> Jin, D., Pan, E., Oufattole, N., Weng, W.-H., Fang, H., & Szolovits, P. (2021).
> What disease does this patient have? A large-scale open domain question
> answering dataset from medical exams. *Applied Sciences, 11*(14), 6421.
> <https://doi.org/10.3390/app11146421>

Project: <https://github.com/jind11/MedQA>

Check the upstream repository for the dataset license before redistributing.

### Embeddings

MedCPT:

> Jin, D., Kim, S., Chen, Q., Comeau, D. C., Yeganova, L., Wilbur, W. J., & Lu, Z.
> (2023). MedCPT: Contrastive pre-trained transformers with large-scale PubMed
> search logs for zero-shot biomedical information retrieval.
> *Bioinformatics, 39*(11), btad651.

### Code and textbooks

No `LICENSE` file is currently included for this repository. Add one before
publishing or redistributing the code. The textbooks are copyrighted and are
**not** part of the intended distribution; keep them local.

### Acknowledgements

Built with [LangChain](https://www.langchain.com/),
[MedCPT](https://github.com/ncbi/MedCPT),
[FAISS](https://github.com/facebookresearch/faiss),
[Gemini](https://ai.google.dev/),
[Streamlit](https://streamlit.io/), and [Rich](https://github.com/Textualize/rich).
