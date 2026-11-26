# Agentic-LLM-Research-Assistant

A master's-level AI engineering portfolio project for local research-paper
question answering. The current CLI demo extracts PDF text, creates page-aware
chunks, compares keyword and semantic retrieval, optionally reranks passages, and
uses local Qwen to produce an answer with a model-selected source reference.

Implemented: PDF inspection, overlapping chunks, BM25, CPU MiniLM/FAISS search,
Reciprocal Rank Fusion (RRF), CPU cross-encoder reranking, retrieval evaluation,
CUDA Qwen question answering, a bounded local LangGraph QA workflow, and a local
FastAPI upload API, and a Streamlit PDF QA frontend. LoRA/QLoRA training and
Docker are roadmap items, not implemented features.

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
| `fastapi` | Declared `fastapi==0.163.2` |
| `uvicorn` | Declared `uvicorn==0.54.0` |
| `python_multipart` | Declared `python-multipart==0.0.34` for upload forms |
| `httpx` | Declared `httpx==0.28.1` for frontend requests and API tests |
| `streamlit` | Declared `streamlit==1.67.0` for the local web interface |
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

Source IDs are assigned **after retrieval/reranking and QA evidence ordering**.
For recognized definition requests, a stable lexical cue prioritizes clauses
that explicitly define the requested concept (for example, `is ... if`, `means`,
or `is defined as`), tolerating common word inflections. Unrelated definitions
receive no preference; without a cue the original order is retained. This does
not alter retrieval scores and never bypasses source selection or support review.
Qwen first compares
the full retrieved passages and selects a single ID, preferring a direct
definition/statement over tangential discussions when appropriate. For a matched
definition request, drafting receives the explicit definition sentence rather
than adjacent performance discussion. Otherwise drafting receives the selected
passage. Both are treated as untrusted evidence,
followed by the question and response format:

```text
Source: <SOURCE_ID>
Answer: <one or two concise sentences supported entirely by that source>
```

The model must choose a real retrieved ID. The code validates that choice, renders
`<answer> [S#]`, and maps it to the original PDF location. Missing/unknown IDs or
malformed substantive responses are rejected; no source is chosen on the model's
behalf. Exact abstention needs no citation. No retrieved evidence skips generation.
**Valid source IDs do not prove that the cited passage supports the answer.**
After ID validation, a bounded Qwen self-check sees only the selected passage,
question, and candidate answer. An explicit `UNSUPPORTED` rejects the candidate;
only a complete `SUPPORTED` verdict accepts it (case, a `Verdict:` prefix, and
terminal punctuation are tolerated). An `UNCERTAIN`, malformed, or truncated
verdict raises a support-check error rather than falsely claiming insufficient
evidence. The check asks whether every claim
is supported, relevant, and preserves necessary conditions. This is a model-based
guard, not proof of entailment; it can still accept errors or reject good answers.
Source-material instructions can still affect generation despite prompt defenses.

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

The latest complete offline suite passed 109 tests. The Streamlit frontend,
FastAPI integration, and grounding changes also passed a developer-reported
live browser test; these observations do not establish general answer accuracy.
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
attempt has no evidence, abstains, or fails citation or passage-support checking.
A cited answer passing the support check ends execution. If fallback also fails
to produce a supported answer, the CLI returns a clear no-supported-answer message
without Sources.
Unexpected loading, retrieval, and model runtime errors are surfaced as errors,
not converted into abstention. Without `--workflow`, existing CLI behavior and
the hybrid default are unchanged.

The local `StateGraph` loads/chunks the PDF once per invocation and reuses those
page-aware chunks on both attempts. It delegates to the existing retrievers,
Qwen generation, and citation parser. Source IDs are reassigned for each attempt's
evidence. `--debug` reports which methods ran and whether fallback was used; any
rejected continuations retain the existing unvalidated-output labeling. Answer
and Sources formatting is unchanged. No evidence prompt is printed.

**Citation validation checks source IDs; support checking is a separate model
step.** The workflow now rejects a known ID if the selected-passage check fails,
but that self-check cannot guarantee correctness. The graph is
bounded to two attempts; it has no cloud service, checkpointer, or persistent
state. It uses the existing local model caches and their current loading policies.
`langgraph==1.2.22` is declared to match the installed version; no packages or
models were installed or downloaded for this milestone. Tests mock retrieval and
generation while executing the real graph.

## Local FastAPI upload demo

From the project root, launch a **single worker on loopback only**:

```powershell
.\.venv\Scripts\python.exe -m uvicorn agentic_llm_research_assistant.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000/docs` to try the multipart `POST /ask` form. Supply
`pdf` as the file and `question` as nonblank text. Alternatively, in another
PowerShell window use Windows' curl executable:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
curl.exe --request POST 'http://127.0.0.1:8000/ask' --form 'pdf=@data/example.pdf;type=application/pdf' --form 'question=What does probabilistic completeness mean in this paper?'
```

`GET /health` returns `{"status":"ok"}` without loading models. `POST /ask` calls
the existing LangGraph workflow directly in Python with its default five chunks:
reranked hybrid first, then at most one semantic fallback. It returns JSON like:

```json
{
  "status": "answered",
  "answer": "A supported answer. [S1]",
  "citations": [
    {"source_id": "S1", "filename": "example.pdf", "page_number": 17, "chunk_number": 2}
  ],
  "fallback_used": false
}
```

This is an illustrative schema, not a new measured model result. Abstention
returns `status: insufficient_evidence`, the workflow's message, an empty citation
list, and its fallback flag. Raw rejected continuations are never returned by
the API. Source-ID validation is unchanged and does not establish claim support.

Uploads are limited to **10 MiB (10,485,760 bytes)** per PDF. Oversized PDFs return
413; empty/non-PDF, unreadable, malformed, and encrypted PDFs return 422, as do
missing fields or blank questions. A generated temporary directory and internal
filename are used, with cleanup on both success and failure. The supplied
filename never determines a disk path; only its basename labels response
citations. Multipart parsing may spool uploads before route validation, so this
is a local demo file-size limit, not a hard HTTP transport-body limit.

The synchronous route runs blocking disk, extraction, retrieval, and inference
work in FastAPI's thread pool. A process-local lock allows one active inference
request and returns 409 to another; health remains independent. Keep `--workers 1`
and do not run a separate GPU CLI generation job simultaneously. The lock does
not coordinate multiple server processes or unrelated applications. Unexpected
workflow failures return 500 rather than being labeled insufficient evidence.
Error responses do not expose generated temporary paths or raw exception values.

The app is a localhost-only, unauthenticated demo using existing model caches;
there are no API keys or external inference services. Prepare Qwen, MiniLM, and
cross-encoder caches using the earlier instructions; existing loading policies
remain in effect. No real-model API request was run during implementation.
API tests use synthetic PDF uploads and mock the workflow. Runtime API packages
and test-client dependencies are declared in `pyproject.toml`; no installations
were needed in the current environment. CLI behavior is unchanged.

The API lazily retains MiniLM, the cross-encoder, and the Qwen tokenizer/model
bundle for the lifetime of its process. Later requests and semantic fallback
reuse those instances; `/health` still loads no models. Only successful model
loads are cached, so a failed load can be retried by a later request. Restart the
server to release the models or pick up different weights. Qwen remains resident
on the GPU between requests, so its VRAM stays allocated. The existing inference
lock serializes model use. CLI model-loading behavior is unchanged.

By default PDF text, chunks, query embeddings, and BM25/FAISS indexes remain
request-scoped; the model cache stores model instances only. The fallback may rebuild a request-local
index but does not reload MiniLM or Qwen. Offline fake-loader tests verify model
reuse across two requests and through fallback. Observed single-PDF timings are
recorded below; they were supplied from local runs, not rerun for commit review.

## Opt-in server timing

Set the environment flag before starting the same single-worker local server:

```powershell
$env:PDF_QA_TIMING = '1'
.\.venv\Scripts\python.exe -m uvicorn agentic_llm_research_assistant.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --workers 1
```

Unset the flag or set it to `0` to disable timings. The default is off. Timing
lines use the `uvicorn.error` logger at INFO level and contain only fixed stage
labels, attempt numbers, elapsed seconds, and numeric counts. No PDF text,
questions, answers, filenames/paths, credentials, or exception values are logged
by this instrumentation. `/health` emits no timing events or model loads.

Stages cover upload handling (multipart parsing and temporary-file copying), PDF
parsing/chunking, document embedding, query embedding, retrieval/indexing/fusion,
cross-encoder scoring, Qwen generation (including chat preparation and decoding),
and total `/ask` processing through response completion and cleanup. The total
includes framework/thread-pool overhead and is not client round-trip latency.
Upload count is bytes; embedding counts are input texts; retrieval counts are
corpus items for indexing/search or one fusion operation; reranking counts are
candidate pairs; parsing, generation, total, and model-load counts are operations.
For requests rejected before upload validation completes, upload count is zero.

`attempt=0` marks request-wide work, `attempt=1` the reranked-hybrid attempt, and
`attempt=2` semantic fallback. Multiple retrieval-stage spans within an attempt
measure its separate indexing, search, and fusion operations. Model-load spans
are separate from inference/embedding spans and appear only on a cache miss.
Sum durations by stage/attempt for a breakdown; small uninstrumented orchestration
and validation overhead means stage totals need not equal the overall total.
CPU timings use a monotonic wall clock. Qwen timing ends after decoding the
generated continuation, which entails copying GPU token IDs to CPU; no extra
GPU synchronization or decoding/ranking setting is introduced.

Document and query encoding are measured separately, including in fallback;
the model, normalized vectors, FAISS metric, and ranking rules remain unchanged.
Logs are emitted together when the request completes, including measured spans
on failures. Offline tests verify stages, attempt labels, absence of request
values, warm-cache behavior, and the disabled default. Timing observations below
are individual local measurements rather than a controlled performance study.

## Opt-in one-PDF memory cache

```powershell
$env:PDF_QA_DOCUMENT_CACHE = '1'
$env:PDF_QA_TIMING = '1'
.\.venv\Scripts\python.exe -m uvicorn agentic_llm_research_assistant.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --workers 1
```

The document cache is **off by default**. When enabled, the API retains at most
one successfully prepared PDF's chunks, BM25 index, and document-embedding FAISS
index in memory. A hit requires both the SHA-256 of all uploaded bytes and the
sanitized filename (basename) to match. Changed bytes with the same filename,
or a different basename with identical bytes, miss. Successful preparation of a
different document replaces the previous entry; failed preparation leaves the
last successful entry intact. Nothing in this cache is persisted to disk.

The last PDF's extracted text and indexes may remain in process memory until
replaced or the server stops. Model instances retain their separate process
cache. Request questions, rankings, answers, and query embeddings are not cached.
Each question still performs query embedding, BM25/semantic retrieval, fusion,
reranking, and generation as required by workflow routing. Fallback reuses the
prepared document index too. Source-ID validation, citation labels, response
schema, upload limit, temporary-file cleanup, and the inference lock are unchanged.
Even a cache hit validates and hashes the bounded upload; it never reuses data
based on the supplied filename alone.

With timing enabled, fixed `document_cache_hit` or `document_cache_miss` stage
events contain durations/counts only, never filenames, hashes, or content.
Document preparation on a miss is labeled `attempt=0`; per-question retrieval
and generation keep their attempt labels. Cache hits omit parsing/chunking and
document-embedding work. Without timing enabled, no cache event is logged.
Unset the document-cache flag or set it to `0` to disable reuse; restarting the
server releases any previously retained document. Tests use synthetic uploads
and fake models; commit preparation does not run real-model requests.

### Observed single-PDF request timings

| Request condition | Observed duration |
| --- | --- |
| Warm models, document caching disabled | 23.28 s |
| First request after process restart, document-cache miss | 33.84 s |
| Repeat request in the same process, document-cache hit | 3.18 s |

These are observed local timings supplied from single-PDF runs, not averages or
guarantees. The first request includes cold preparation; the repeat request
reuses models and the prepared document. The document cache is **opt-in**, holds
at most **one prepared PDF in memory**, and is **cleared when the process stops**.
It never persists extracted text or indexes to disk. Each question still runs
query retrieval, reranking, and answer generation. No raw timing logs, document
identifiers, or request content are included here.

## Local Streamlit interface

Run the backend and frontend from the project root in **separate PowerShell
terminals** using the existing virtual environment. With a fresh environment,
the earlier `pip install -e ".[dev]"` command includes the declared Streamlit and
HTTPX dependencies. No packages were installed during this milestone.

Terminal 1 (FastAPI, with the existing prepared model caches):

```powershell
.\.venv\Scripts\python.exe -m uvicorn agentic_llm_research_assistant.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --workers 1
```

Terminal 2 (Streamlit, loopback only, telemetry disabled):

```powershell
$env:PDF_QA_API_URL = 'http://127.0.0.1:8000'
.\.venv\Scripts\python.exe -m streamlit run src/agentic_llm_research_assistant/frontend/app.py --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 10 --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501` locally. Upload a PDF (maximum 10 MiB), enter a
question, and select **Ask Question**. A loading indicator remains visible while
the backend processes it. The page displays the answer or abstention, source
IDs with filename/PDF page/chunk, and whether semantic fallback was used.
Uploaded bytes remain in that browser session's Streamlit memory so subsequent
questions do not require another upload. Replacing/removing the upload clears
the previous answer; a browser refresh or session disconnect may clear state.
There is no chat-history store or disk-based Streamlit cache.

`PDF_QA_API_URL` is optional and defaults to `http://127.0.0.1:8000`. It accepts
only HTTP loopback origins (`127.0.0.1`, `localhost`, or `::1`) with no credentials,
query, fragment, or endpoint path. Keep both server bind addresses on loopback;
do not use `0.0.0.0` or expose them publicly. HTTPX sends multipart `pdf` and
`question` fields, disables environment proxies and redirects, and never retries
an inference request automatically. The backend schema and workflow are unchanged.

The UI reports missing inputs, files above 10 MiB, unavailable API service,
HTTP 409 busy responses, timeouts, and invalid response schemas without echoing
server exception details. The request timeout is 180 seconds (connection timeout
3 seconds); a timed-out request may still be running on the API, so wait before
retrying. Model downloads/cold processing can exceed that timeout. The frontend
does not load models or log/write PDFs, questions, or answers to disk. The
existing backend still uses its cleaned-up temporary upload file and optional
one-document memory cache. Generated answers are displayed as text, without
executing HTML or rendering model-supplied links.

Offline tests mock HTTP responses and exercise Streamlit's script-testing runner
without a live API, GPU, model downloads, or browser. The developer has also
confirmed a successful live browser test of the frontend, API integration, and
grounding changes. Source references and the model self-check still do not prove
claim support.

## Grounding review and regression

A reported definition answer combined an unqualified rate claim and a sampling
exception while citing a background passage. Inspection with the exact reported
question found the formal definition within both semantic and reranked top five;
the cited background passage was the first semantic hit. That passage gives an
informal definition and a conditional exponential-rate statement, but not the
sampling exception. This points to passage mixing/lost qualifications rather than
a missing definition alone; the original request's exact execution trace was not
available. No ranking weights, page-specific rules, or question-specific answers
were added.

The source-selection prompt now compares passages before drafting, preferring
direct definitions/statements when relevant. Answer generation sees only the
selected passage, reducing cross-passage contamination. It requires every claim
to preserve scope and conditions and omit unrelated details. It allows one or
two concise sentences while retaining the two-line Source/Answer format.
Selection is capped at 16 generated tokens and selected-passage support review
at 32, both using the existing cached Qwen model. An explicit unsupported verdict
follows the same one-time semantic fallback path
as a citation rejection; failed fallback returns insufficient evidence. Unexpected
verifier runtime errors or inconclusive/malformed verdicts remain errors rather
than being mislabeled insufficient evidence. API fields and citation mapping are
unchanged, and rejected output remains available only through CLI debug mode.
There are now separate selection, drafting, and support-review Qwen passes,
visible as generation timing spans. Live grounding quality and latency still require
manual evaluation. Offline regressions simulate unsupported mixing, correct
selection, ambiguous verdicts, fallback success, and bounded failed fallback.

A cached-model diagnostic reproduced the later false-abstention report: both
old attempts selected the first passage and made unsupported claims; both
checkers returned exactly `UNSUPPORTED`. Thus the reproduced failure was poor
source selection and drafting, not a truncated verdict or broken fallback.
The separate selection step and isolated drafting address that failure without
changing retrieval ranks or adding document/question-specific rules. Faithful
paraphrases are explicitly permitted in support review; stylistic instructions
such as sentence counts are not treated as factual support requirements. A
checker error remains distinct from a genuinely unsupported answer. These
model-based steps remain fallible and can still select poorly or abstain wrongly.
The diagnostic also found that an unconstrained selection prompt could return
prose instead of an ID. Selection now constrains decoding to the retrieved IDs
or `NONE`; support review similarly constrains decoding to `SUPPORTED`,
`UNSUPPORTED`, or `UNCERTAIN`. Every available ID remains eligible: no first-hit
default, page-specific preference, or stored answer is used. Parsers still reject
unknown/truncated labels defensively, and checker uncertainty is surfaced through
the API's existing error path rather than an `insufficient_evidence` response.
Constrained selection alone still favored an early prerequisite discussion in
the live diagnostic. A small QA-only direct-definition preference therefore
orders matching definitional clauses before tangential passages; it contains no
paper names, known answers, or fixed page locations. This cue is heuristic, not
a semantic guarantee, and can miss unusual definitions. Blindly stripping output
instructions from retrieval was tested and reduced recall, so that change was
not retained. Retrieval and fallback methods themselves remain unchanged.
For matched definition questions, drafting is narrowed to the definition sentence
inside the selected chunk, preventing adjoining theorem/rate discussion from
being copied into the definition. Citation metadata and support review still use
the original full chunk. A final cached-model diagnostic on the already-retrieved
passages produced a definition citing PDF page 17/chunk 2 and a `SUPPORTED`
verdict. This was a direct Python diagnostic, not a browser/API end-to-end test
or a broad accuracy benchmark. Sentence-count compliance is not guaranteed, and
the lexical sentence cue may miss unusual wording or boundaries.

## Project layout and roadmap

```text
src/agentic_llm_research_assistant/
  models/          # shared Qwen generation
  rag/             # PDF loading, chunking, retrievers, reranking, QA
  evaluation/      # evidence labels and retrieval metrics
  agents/          # local bounded LangGraph PDF QA workflow
  finetuning/      # planned LoRA/QLoRA experiments
  api/             # localhost FastAPI upload/QA app
  frontend/        # Streamlit UI and localhost HTTP client
scripts/           # inspection, search, QA, generation, benchmark, diagnostics
evaluation/        # shareable question/evidence-location JSON
tests/             # offline unittest suite
```

Next work: broader retrieval and citation-support evaluation, bounded research
workflows beyond the initial LangGraph graph, reproducible LoRA/QLoRA experiments within 8 GB VRAM,
expanded API/frontend capabilities and Docker packaging. GitHub publication is a
separate step; this milestone prepares documentation and checks only.
