# Agentic-LLM-Research-Assistant

A master's-level AI engineering portfolio project for local research-paper
question answering. The current CLI demo extracts PDF text, creates page-aware
chunks, compares keyword and semantic retrieval, optionally reranks passages, and
uses local Qwen to produce an answer with a model-selected source reference.

Implemented: PDF inspection, overlapping chunks, BM25, CPU MiniLM/FAISS search,
Reciprocal Rank Fusion (RRF), CPU cross-encoder reranking, retrieval evaluation,
CUDA Qwen question answering, and a bounded local LangGraph QA workflow.
LoRA/QLoRA training, FastAPI,
Streamlit, and Docker are roadmap items, not implemented features.

## Windows PowerShell quickstart

Use 64-bit Python 3.11 and an NVIDIA GPU with a driver compatible with the CUDA
12.8 PyTorch wheel for generation. Development used Windows 11, Python 3.11.9,
an RTX 4060 Laptop GPU with 8 GB VRAM, and 32 GB RAM. Retrieval models run on CPU;
Qwen generation requires CUDA and has no CPU fallback.

Obtain the project source and open PowerShell at its root. For a **fresh checkout
without a virtual environment**, run:

```powershell
# From the directory containing your checkout:
Set-Location .\Agentic-LLM-Research-Assistant
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" "torch==2.11.0+cu128" "transformers==5.23.0" "numpy==2.4.6" "safetensors==0.8.0"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B scripts/check_environment.py --check-torch
```

Change the first path if your checkout is elsewhere. If `.venv` already exists,
keep it; do not recreate it just to follow this guide. Activation is unnecessary
because every command names the virtual environment's interpreter explicitly.
The PyTorch command follows the official
[2.11.0 CUDA 12.8 wheel instructions](https://pytorch.org/get-started/previous-versions/),
installing the `2.11.0+cu128` build verified during development. Torchvision and
torchaudio are not imported by this demo and are not needed. Confirm the
checker reports CUDA available before attempting Qwen generation.

### Dependency coverage

`pip install -e ".[dev]" installs this src-layout package, its declared runtime
requirements, and optional pytest/Ruff development tools. The demo's unittest
suite itself uses the Python standard library as its test runner.

| Demo import | How the quickstart supplies it |
| --- | --- |
| `pypdf` | Declared `pypdf>=5,<8` |
| `rank_bm25` | Declared `rank-bm25>=0.2.2,<0.3` |
| `sentence_transformers` | Declared `sentence-transformers==6.3.0` |
| `faiss` | Declared `faiss-cpu==1.16.0` |
| `langgraph` | Declared `langgraph==1.2.22` |
| `torch` | Explicit CUDA wheel installation and version constraint |
| `transformers` | Sentence Transformers dependency; explicit `5.23.0` constraint |
| `numpy` | Sentence Transformers/FAISS dependency; explicit `2.4.6` constraint |
| `safetensors` | Transformers dependency; explicit `0.8.0` constraint |

These constraints match installed development versions; `pypdf` was `7.1.0` and
`rank-bm25` was `0.2.2`. Sentence Transformers 6.3.0 requires Transformers
`>=5,<6`: do not use the old Transformers 4.x setup commands. Generation uses
`dtype=torch.float16`. PyTorch, Transformers, NumPy, and safetensors are supplied
transitively by declared dependencies as well, but the explicit constraints
reproduce the observed demo stack and select CUDA PyTorch before resolution.
This is not a complete lockfile: other transitive versions can still change.

No fresh environment was created during release preparation. The commands were
reviewed against project metadata, installed package requirements, and imports;
clean installation, wheel availability on another machine, `pip check` in that
fresh environment, downloads, and end-to-end reproduction remain unverified.

## Obtain the sample paper

The demo uses Sertac Karaman and Emilio Frazzoli's
[*Sampling-based Algorithms for Optimal Motion Planning*, arXiv:1105.1186](https://arxiv.org/abs/1105.1186).
Download the versioned PDF and save it locally as `data/example.pdf`:

```powershell
New-Item -ItemType Directory -Force -Path .\data | Out-Null
Invoke-WebRequest -Uri 'https://arxiv.org/pdf/1105.1186v1' -OutFile '.\data\example.pdf'
.\.venv\Scripts\python.exe -B scripts/inspect_pdf.py --pdf '.\data\example.pdf'
```

Alternatively, open the arXiv page, select View PDF, and save to that path. The
paper is not included in the repository. Evidence locations refer to **physical,
1-based PDF page positions**, not printed page labels. The benchmark labels were
verified against the locally extracted paper with default chunking; a different
PDF revision or extraction version can alter the locations.

## First-run model downloads

All three model caches are placed in the project's ignored `hf_cache/` directory.
No API key or real `.env` file is required for these public models. `.env.example`
is documentation only; automatic environment-file loading is not implemented.

| Model | Role and device | Approximate initial weights |
| --- | --- | --- |
| `Qwen/Qwen2.5-1.5B-Instruct` | Answer generation, float16 on `cuda:0` | 3.1 GB |
| `sentence-transformers/all-MiniLM-L6-v2` | Embeddings, CPU | 90 MB |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | Reranking, CPU | 90 MB |

Tokenizer/configuration files add to these estimates. First downloads need
network access and local disk space. Download-capable paths can check for updates
on later runs. To prepare the caches, run these commands in order:

```powershell
# Downloads Qwen if needed, then performs a short standalone generation.
.\.venv\Scripts\python.exe -B scripts/run_inference.py --prompt 'Define retrieval-augmented generation briefly.'
# Downloads the embedding model if needed, then performs semantic retrieval.
.\.venv\Scripts\python.exe -B scripts/search_pdf.py --pdf '.\data\example.pdf' --query 'probabilistic completeness' --method semantic --top-k 5
# Uses cached embeddings and downloads the cross-encoder if needed.
.\.venv\Scripts\python.exe -B scripts/benchmark_retrieval.py --pdf '.\data\example.pdf' --questions '.\evaluation\motion_planning_questions.json' --rerank
```

PDF QA loads Qwen **cached-only**, so prepare that cache first. The benchmark and
reranked QA use the cached-only MiniLM index; prepare embeddings via semantic
search before either. The cross-encoder loads lazily for benchmark `--rerank` or
QA `--method hybrid_reranked`, with download allowed if missing. No model download
or real-model command above was executed as part of release preparation.

## Verified demo examples

These are the developer-reported observations from local runs on one paper,
recorded here rather than rerun during release preparation. The following exact
commands express the three demo cases. Generated wording and selected source IDs
can vary with dependencies, model revisions, hardware, and prompt details.

### Definition: semantic retrieval with local QA

```powershell
.\.venv\Scripts\python.exe -B scripts/ask_pdf.py --pdf '.\data\example.pdf' --question 'What does probabilistic completeness mean in this paper?' --method semantic --top-k 5
```

Observed: the answer describes the probability of finding a feasible path tending
to 1 as samples grow, for a probabilistically complete algorithm on a robustly
feasible problem, and cites **PDF page 17, chunk 2**. The source passage explicitly
defines probabilistic completeness and states that the limit equals 1.

### Theorem 23: reranked hybrid QA

```powershell
.\.venv\Scripts\python.exe -B scripts/ask_pdf.py --pdf '.\data\example.pdf' --question 'In one sentence, are RRG and RRT* probabilistically complete according to Theorem 23?' --method hybrid_reranked --top-k 5
```

Observed: a one-sentence affirmative answer citing **PDF page 20, chunk 3**, which
states Theorem 23 and includes its probability bounds and proof discussion.

### Unsupported physical-robot battery question

```powershell
.\.venv\Scripts\python.exe -B scripts/ask_pdf.py --pdf '.\data\example.pdf' --question 'What battery was used in the physical test robot in this paper?' --method semantic --top-k 5
```

Observed: semantic QA abstains because the retrieved passages do not establish
the requested battery details. The explicit abstention response is:
`The provided passages are insufficient to answer this question.`
This example does not establish a general guarantee of abstention on all
unsupported questions.

## Retrieval and citation behavior

The loader skips blank/whitespace-only pages without renumbering later pages.
It reports missing, unreadable, malformed, and encrypted files clearly. Image-only
PDFs may need OCR; OCR is not implemented. The chunker uses 200 whitespace-separated
words and 40 words of overlap, stays within each page, resets chunk numbering
on every page, and stops when a window reaches that page's end.

```powershell
.\.venv\Scripts\python.exe -B scripts/inspect_pdf.py --pdf '.\data\example.pdf' --chunks
.\.venv\Scripts\python.exe -B scripts/search_pdf.py --pdf '.\data\example.pdf' --query 'probabilistic completeness' --method bm25 --top-k 5
.\.venv\Scripts\python.exe -B scripts/search_pdf.py --pdf '.\data\example.pdf' --query 'probabilistic completeness' --method hybrid --top-k 5
```

The search CLI supports `bm25`, `semantic`, and `hybrid`; BM25 is its default.
QA additionally supports `hybrid_reranked`; hybrid remains its default, with
`top_k=5`. Results retain filename, PDF page number, and page-local chunk number.

BM25 casefolds and splits punctuation identically for documents and queries. It
requires token overlap for hits even when scores are zero or negative. Ties retain
input order. Semantic search uses normalized float32 vectors and FAISS
`IndexFlatIP` to rank cosine similarity, without a minimum similarity threshold.
[MiniLM truncates inputs longer than 256 wordpieces](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2);
200 whitespace words can exceed that limit. The chunking settings are unchanged.

Hybrid requests `max(20, top_k)` candidates per retriever and uses RRF:
`score = sum(1 / (60 + rank))`, with ranks starting at 1. Citation keys deduplicate
results; ties use page and chunk order. Reranked hybrid uses 20 hits from each
retriever, fuses up to 20 candidates, then scores full question/passage pairs in
one CPU cross-encoder batch. Ties preserve fused order. Its candidate selection
and ordering at top five are shared with the benchmark. It returns at most 20
chunks even for larger `top_k`. The cross-encoder tokenizer may truncate long
pairs; previews are not used as scoring input. Indexes are in memory only.

Source IDs are assigned **after final retrieval/reranking**. Qwen receives full
chunk text as untrusted evidence, followed by the question and response format:

```text
Source: <SOURCE_ID>
Answer: <one concise sentence supported by that source>
```

The model must choose a real retrieved ID. The code validates that choice, renders
`<answer> [S#]`, and maps it to the original PDF location. Missing/unknown IDs or
malformed substantive responses are rejected; no source is chosen on the model's
behalf. Exact abstention needs no citation. No retrieved evidence skips generation.
**Valid source IDs do not prove that the cited passage supports the answer.**
There is no entailment verifier, and source-material instructions can still affect
generation despite the prompt's instruction to ignore them.

For diagnostics, append `--debug` to an `ask_pdf.py` command. On rejection it prints
only the raw model continuation to stderr, clearly labeled rejected/unvalidated;
it does not print the full evidence prompt. The error and nonzero exit status
are retained. QA generates at most 256 new tokens; standalone inference retains
its 96-token limit. Both use greedy decoding.

## Three-question smoke benchmark

```powershell
.\.venv\Scripts\python.exe -B scripts/benchmark_retrieval.py --pdf '.\data\example.pdf' --questions '.\evaluation\motion_planning_questions.json' --rerank
```

Observed results supplied from the local run, **three questions on one paper**:

| Method | Hit@5 | MRR@5 |
| --- | --- | --- |
| BM25 | 2/3 | 0.4000 |
| Semantic | 2/3 | 0.6667 |
| Hybrid | 1/3 | 0.3333 |
| Hybrid reranked | 3/3 | 0.4833 |

This is a three-question smoke benchmark, not a statistically reliable quality
estimate or a general claim that reranking always wins. Hit@5 is the fraction of
questions with any accepted evidence in the first five hits. MRR@5 averages the
reciprocal rank of the first accepted passage, with misses contributing zero.
Multiple accepted locations count once at their earliest rank.

The benchmark loads/chunks once, builds BM25 and FAISS indexes once, and reuses
corpus embeddings across questions. It reports each method's first supporting
rank or `miss`. With `--rerank`, it also reports accepted-evidence presence in the
20 fused candidates before reranking, distinguishing candidate misses from
reranking misses. Omitting the flag evaluates only the three baselines.

Labels in `evaluation/motion_planning_questions.json` were checked against full
chunks: the first two questions accept page 17/chunk 2; Theorem 23 accepts page
20/chunk 2 or 3. The paraphrased second question assumes probabilistic completeness
and robust feasibility; it does not assert finite-sample monotonicity for every
planner. Labels depend on the PDF and default chunker.

**Observed QA failure:** reranked hybrid retrieved the general definition, but
Qwen selected a theorem passage for the definition question. Its source ID was
valid while the selected passage did not establish that general definition.
Retrieval success and valid citation syntax therefore do not establish correct
evidence selection or factual support. The semantic definition example above
worked in the reported run; this does not remove that limitation.

## Tests and release checks

After editable installation, run the existing suite without weights or a GPU:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B scripts/ask_pdf.py --help
.\.venv\Scripts\python.exe -B scripts/benchmark_retrieval.py --help
```

Without installing the package, temporarily set `PYTHONPATH` to `src` for tests
and restore its previous value afterward. Direct CLI scripts add `src` themselves.
Tests use synthetic PDFs, controlled vectors/rankings, and mocked model scoring
and generation. They check extraction, chunking, retrieval, metrics, source
mapping, abstention, and rejected-output handling, not real-model factuality.

The existing development environment passed 58 tests in the preceding milestone.
A clean Windows install and end-to-end demo reproduction have not yet been
verified. Release-preparation checks do not install packages, download models or
the paper, rerun generation, or initialize/stage/commit/push a Git repository.

`.gitignore` already covers `.env` and environment variants, `.venv/`,
`/hf_cache/`, `/data/` (including `data/example.pdf`), model/checkpoint directories
and weight extensions, plus `/indexes/`, `/vector_indexes/`, `*.faiss`, and
`*.index`. It excludes caches, logs, and outputs as well. `!.env.example` keeps the
placeholder configuration shareable; it contains no actual credentials. These
rules govern untracked files; they do not remove anything already tracked.
No gaps were found for the requested artifacts during this review.

## Opt-in local LangGraph workflow

```powershell
.\.venv\Scripts\python.exe -B scripts/ask_pdf.py --pdf '.\data\example.pdf' --question 'What does probabilistic completeness mean in this paper?' --workflow --debug
```

`--workflow` overrides `--method`: the first attempt always uses
`hybrid_reranked`, followed by **one** semantic fallback only when the first
attempt has no evidence, abstains, or fails source-ID validation. A cited answer
ends execution immediately. If the fallback also fails to produce a cited
answer, the CLI returns a clear no-supported-answer message without Sources.
Unexpected loading, retrieval, and model runtime errors are surfaced as errors,
not converted into abstention. Without `--workflow`, existing CLI behavior and
the hybrid default are unchanged.

The local `StateGraph` loads/chunks the PDF once per invocation and reuses those
page-aware chunks on both attempts. It delegates to the existing retrievers,
Qwen generation, and citation parser. Source IDs are reassigned for each attempt's
evidence. `--debug` reports which methods ran and whether fallback was used; any
rejected continuations retain the existing unvalidated-output labeling. Answer
and Sources formatting is unchanged. No evidence prompt is printed.

**Citation validation checks source IDs. Checking whether the cited passage
supports the claim is a separate task.** The workflow accepts a cited answer
without an entailment check and cannot guarantee correctness. The graph is
bounded to two attempts; it has no cloud service, checkpointer, or persistent
state. It uses the existing local model caches and their current loading policies.
`langgraph==1.2.22` is declared to match the installed version; no packages or
models were installed or downloaded for this milestone. Tests mock retrieval and
generation while executing the real graph.

## Project layout and roadmap

```text
src/agentic_llm_research_assistant/
  models/          # shared Qwen generation
  rag/             # PDF loading, chunking, retrievers, reranking, QA
  evaluation/      # evidence labels and retrieval metrics
  agents/          # local bounded LangGraph PDF QA workflow
  finetuning/      # planned LoRA/QLoRA experiments
  api/             # planned FastAPI service
  frontend/        # planned Streamlit UI
scripts/           # inspection, search, QA, generation, benchmark, diagnostics
evaluation/        # shareable question/evidence-location JSON
tests/             # offline unittest suite
```

Next work: broader retrieval and citation-support evaluation, bounded research
workflows beyond the initial LangGraph graph, reproducible LoRA/QLoRA experiments within 8 GB VRAM,
FastAPI/Streamlit interfaces, and Docker packaging. GitHub publication is a
separate step; this milestone prepares documentation and checks only.
