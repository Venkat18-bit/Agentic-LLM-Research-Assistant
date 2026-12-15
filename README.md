# Agentic-LLM-Research-Assistant

A master's-level AI engineering portfolio project for local research-paper
question answering. The local application extracts PDF text, creates page-aware
chunks, compares keyword and semantic retrieval, optionally reranks passages, and
uses local Qwen to produce an answer with a validated source reference.

Implemented: PDF inspection, overlapping chunks, BM25, CPU MiniLM/FAISS search,
Reciprocal Rank Fusion (RRF), CPU cross-encoder reranking, retrieval evaluation,
CUDA Qwen question answering, a bounded local LangGraph QA workflow, a local
FastAPI upload API, a Streamlit PDF QA frontend, and Docker Compose packaging
with opt-in development source mounts. A separate offline-validated QLoRA
experiment has completed GPU training and held-out review. Adapters remain outside
the application; quality improvement is **NOT_ESTABLISHED**.

## V1 scope and evidence

This is a local, single-user portfolio demo, not a production deployment. The
default application uses the original FP16 Qwen model. It does not load the trained
adapter, benchmark workers, or human-review reports.

```mermaid
flowchart LR
    UI[Streamlit PDF upload] --> API[Local FastAPI]
    API --> PDF[Page-aware extraction and chunks]
    PDF --> RET[BM25 and CPU MiniLM / FAISS]
    RET --> RRF[RRF and CPU cross-encoder]
    RRF --> QA[Qwen source selection and selected-passage drafting]
    QA --> CHECK[Citation validation and model support review]
    CHECK --> OUT[Answer with sources or abstention]
    CHECK -->|One failed attempt| FALLBACK[Semantic retrieval once]
    FALLBACK --> QA
    OUT --> UI
```

The graph limits fallback to one attempt. Source IDs/page numbers are checked
mechanically; the same small model reviews claim support and can make mistakes.
A cited or reviewer-approved answer is not proof of factual correctness. There
is no OCR, multi-document knowledge base, durable document index, production
authentication, or independently calibrated correctness guarantee.

Task 20 verification used a hand-authored synthetic PDF, not held-out evaluation
data. The actual Streamlit script ran through AppTest, sent multipart HTTP to a
temporary localhost FastAPI server, and used cached MiniLM, cross-encoder and
FP16 Qwen. The supported request returned one citation, displayed at PDF page 3,
chunk 1; the missing-information request abstained after semantic fallback. Both
had zero UI errors/exceptions; cleanup passed. Downloads were disabled. This is
an executed native application smoke check, **not a new browser or Docker test**.
Previously reported native/Docker browser and CUDA checks remain historical
observations. Base and development Compose configurations validate, but a fresh
standalone image build and browser run of this release snapshot are pending.

### QLoRA results: small experiment, no established improvement

One isolated NF4/LoRA training run completed on 24 training and six validation
examples, with ten held-out examples excluded from training/validation. The
baseline-versus-adapter comparison used NF4 for both arms, not the FP16 application.
Twenty independent browser-review decisions were submitted across the two arms.

| Observation | Baseline | Adapter |
| --- | --- | --- |
| Automated response format | 6/10 | 9/10 |
| Automated abstention decision | 6/10 | 10/10 |
| Submitted human factual PASS grades | 6/10 | 10/10 |
| Automated acceptance gate | FAIL | FAIL |

The adapter factual labels include an unresolved completeness inconsistency on
held-out item 3. Item 9 has an unsupported citation. A factual PASS does not
override citation/format failures or establish that all conditions and claims
are correct. The browser review regenerated responses after the original raw
answers had been discarded; its labels are a separate run, not retroactive grades
for the original outputs. Conditions and unsupported additions remain separate
review dimensions. No reports or labels were changed to resolve discrepancies.
Overall improvement remains **NOT_ESTABLISHED**. This ten-example synthetic set
does not establish generalization to real research papers, and the adapter must
not be enabled in the application without separate integration and evaluation.
Only aggregate observations belong in public documentation; private reports,
human decisions, adapter weights, and model caches remain excluded from Git.

## Task 19: isolated QLoRA experiment

This opt-in experiment adapts the pinned local `Qwen/Qwen2.5-1.5B-Instruct`
checkpoint with PEFT, without modifying the base checkpoint or integrating adapters
into production QA. Training uses a fresh NF4 model, FP16 compute, double
quantization, LoRA rank 8/alpha 16/dropout 0.05 on `q_proj` and `v_proj`, microbatch
1, accumulation 8, sequence limit 384, gradient checkpointing, AdamW at 1e-4,
weight decay 0.01, clipping 1.0, three epochs, and seed 19. Only LoRA parameters may
receive gradients. The base is frozen; PEFT may upcast normalization parameters
for stability. There is no post-load conversion of the quantized model and no
CPU/disk offload. The configured run fit the 8 GB development GPU; deterministic
seeds and provenance do not guarantee byte-identical outputs across platforms.

`finetuning/fixtures` contains 24 original synthetic training records, six validation
records and ten held-out records. Training uses assistant-completion-only loss,
including the end-of-turn tokens; prompt labels are masked. Overlength examples
or unexpected chat-template boundaries fail rather than truncating conditions or
answers. Validation loss is evaluated per epoch with no validation gradients.
Held-out data is never encoded for training/validation loss. All twelve existing
quality fixtures are used only as a contamination exclusion reference, never as
training examples. See the fixture README for provenance and heuristic limitations.

The optional `qlora` extra records intended exact pins: torch 2.11.0+cu128,
Transformers 5.23.0, PEFT 0.21.0, bitsandbytes 0.50.2, Accelerate 1.16.0. The native
application environment is kept separate. A derived immutable Linux training
image supplied these pins, passed dependency/import and forward/backward preflight
checks, and completed the training experiment. Do not install training dependencies
into the working API image or native application environment.
The CUDA-specific torch build requires the corresponding PyTorch wheel source,
not an unconstrained dependency resolver. No TRL or datasets dependency is needed.
The original quantization image was preserved; PEFT was added only to a separate
training image. Task 20 did not rebuild images or repeat training.

Offline commands (no tokenizer/model load):

```powershell
.\.venv\Scripts\python.exe -B scripts/train_qlora.py --validate
.\.venv\Scripts\python.exe -B scripts/train_qlora.py --check-dependencies
```

The dependency check intentionally returns nonzero for missing/mismatched pins.
All real paths use offline Hub settings and `local_files_only=True`, safetensors,
and an immutable 40-character revision. Missing cache files fail; nothing downloads.
Stop every other GPU-loaded Qwen backend before any experiment. The exclusivity
flag is an operator assertion, not a scheduler or automatic competing-process check.

**Experiment reference commands, not part of the application quickstart.**
Use the experiment Python interpreter; `python` below must refer to that isolated
environment. Commands are PowerShell syntax and work in an approved native
experiment environment; inside Linux use the equivalent CLI arguments and paths.
The cached revision is the same pinned value from Task 18, not a moving branch:

```powershell
$runId = [guid]::NewGuid().ToString('N')
$revision = $env:QUALITY_REVIEW_REVISION
$codeVersion = (git rev-parse HEAD).Trim()

python -B scripts/train_qlora.py `
    --revision $revision --code-version $codeVersion `
    --output "adapters/task19-$runId" --confirm-exclusive-gpu

python -B scripts/evaluate_adapter.py `
    --revision $revision --code-version $codeVersion `
    --adapter "adapters/task19-$runId/final" `
    --output "outputs/task19-$runId.json" --confirm-exclusive-gpu
```

Pass `--image-id sha256:<immutable-id>` when running in a provisioned Docker
experiment. Do not run these commands through the production backend or review
Compose service. They use no network gateway or Windows security changes.

Adapter output contains PEFT adapter weights/config and `experiment.json` metadata,
not a merged/full model. Source/base commit, source and dataset hashes, package
versions, settings, image identity when supplied, validation losses, GPU/CUDA
identity, and adapter-weight hash are recorded. `adapters/` and `outputs/` are
already ignored by Git and excluded from Docker images. Paths must be fresh and
inside their project artifact roots. Existing reports are never overwritten.

Evaluation compares **NF4 base versus the same NF4 base plus adapter**, in fresh
serial worker processes with identical checkpoint, prompts, seed, greedy settings
and 96-token budgets. It tests fixed-evidence drafting, not retrieval, source
selection, model-based support review, or the integrated production workflow.
Those existing quality gates must still be rerun separately before deployment.
Metrics include exact reference match (a conservative automatic metric), abstention,
citation validity and expected-source selection. Factual correctness, conditions,
and absence of unsupported claims require independent human PASS/FAIL labels.
No Qwen self-verdict substitutes for those labels. Per-record metrics and counts
contain no questions, evidence, answers, rejected drafts, or exception text.

Human review is optional and local: launch one arm under an attached VS Code
Python debugger with `--review-in-memory --arm baseline` or `--arm adapter`, fresh
`--output`, and the same other arguments. Break on the return in
`finetuning/comparison.py:review_in_memory`; inspect `item` and `answer` only in
Variables. Set `grades` for factual_correctness, conditional_reasoning, and
unsupported_claims to PASS/FAIL (NOT_APPLICABLE is allowed only for nonconditional
conditional_reasoning). For missing information, PASS means an appropriate
abstention; for unsupported_claims, PASS means no unsupported claims. Never print,
export, or capture raw outputs. Run arms separately to avoid simultaneous models.
The dedicated held-out browser reviewer below is the simpler alternative to this
debugger-based review; it uses the same independent labels.

Ungraded factual outputs remain PENDING, even on exact match. Incorrect abstention,
invalid citations, failed independent grades or worker failures cannot pass. The
CLI returns 1 for FAIL, 3 for PENDING and 0 only for independently passing outputs.
Reports always state `improvement: NOT_ESTABLISHED`; passing this tiny set alone
does not justify a general improvement claim. Automatic comparison and separately
graded single-arm reports remain distinct artifacts. No historical reports or
human grades are used for training. The completed GPU run is summarized above;
these commands must use fresh paths and never overwrite earlier artifacts.

## Private held-out adapter human review

`scripts/review_adapter.py` reuses the existing authenticated review server,
controller-owned session, private worker capabilities, CSRF/nonces, Host/Origin
guards, no-store/CSP/framing headers and disabled access logs. It adds a held-out-only
session and three independent grade fields, leaving Task 18 review and production
QA unchanged. It never uses a model support verdict or exact-match score to fill
human grades. Reference answers and required/prohibited claims come only from the
canonical ten synthetic held-out records, independently authored before inference.

The previous 20 raw answers were discarded. They cannot be recovered or graded
retroactively. This flow regenerates ten baseline and ten adapter outputs in fresh
serial workers with the same image, revision, seed, prompts and 96-token greedy
settings. It creates a **new** review report linked by hash to the original
comparison; original results remain ungraded and unchanged. Identical settings
improve reproducibility but do not prove byte-identical answers without original
answer hashes, which were not recorded. No training occurs.

Each browser page shows one actual output, its arm/fixture, question, source mapping,
claimed/validated citation identity, synthetic evidence, independent reference,
required conditions and prohibited additions. All dynamic content uses text nodes.
There are no preselected grades. Choose all three decisions, or SKIP/CANCEL:

| Field | PASS | FAIL |
| --- | --- | --- |
| Factual correctness | Required facts agree with evidence/reference; abstention is appropriate when information is absent | Wrong/incomplete facts or abstention despite sufficient information |
| Condition preservation | All necessary qualifiers, limits and deadlines are preserved | A condition is dropped, changed, or made unconditional |
| Absence of unsupported additions | Every factual addition is supported by the cited passage; appropriate abstention invents nothing | Extra numbers, guarantees or claims are not supported |

For condition preservation, explicitly select NOT_APPLICABLE only when that fixture
is not conditional. Honest paraphrases are allowed. Unknown/invalid citations are
shown separately: do not repair the output, guess a source, or infer factual
correctness from an automated validity flag. If grounding cannot be assessed, SKIP
leaves all fields ungraded. Canonical versus paraphrased abstention can receive a
human content judgment while still failing unchanged automated format/outcome gates.
The interface supplies examples, including incorrect abstention and missing conditions.

All 20 rerun outputs can be independently reviewed (60 explicit field selections).
One raw answer is active in memory at a time and is cleared after submission or
timeout. Grade-only decisions are retained privately in controller memory so a
worker failure does not erase already submitted labels. SKIP is never a pass;
CANCEL stops later workers and preserves completed labels in the new report.
The default idle deadline is 600 seconds per item and worker deadline 7200 seconds
per arm, including generation and human waiting. Browser disconnection does not
cancel immediately: reload and authenticate before expiry, or explicitly CANCEL.
The shared supervisor kills/reaps timed-out workers before further GPU work.

Generated text travels only over authenticated container-loopback HTTP and the
authenticated browser connection, never terminal output or result JSON. Human
labels travel on captured private process pipes and are saved only in the new
Git-ignored local report; they are not printed. No raw answers, prompts, questions,
evidence, passphrases or capabilities are persisted. Local report privacy depends
on existing workspace access/backups; no Windows ACL, firewall or security changes
are made. Private browsing/no extensions is recommended. OS paging, crash dumps,
screenshots, privileged local processes and browser behavior remain outside this
application-level memory-only guarantee. The server is HTTP on localhost; the
gateway is not a general outbound firewall.

The reviewer was subsequently used for the 20 submitted decisions summarized
above. Task 20 does not repeat that review. Stop competing GPU-loaded Qwen services first and ensure
8765 is free. Use the working interactive VS Code PowerShell terminal. Do not use
the model-free smoke/network overrides or their probe against this review service.

```powershell
$env:QUALITY_REVIEW_IMAGE_ID = 'sha256:4e3a9100906174610703e21a249a21a74e56c8d3807092c16c66359506194647'
$env:QUALITY_MODEL_CACHE_VOLUME = 'pdf-research-assistant_model_cache'
$env:ADAPTER_REVIEW_SOURCE = (Resolve-Path 'adapters/task19-run-1a277ce74391ce6b9/final').Path
$env:ADAPTER_REVIEW_COMPARISON = (Resolve-Path 'outputs/task19-comparison-1a277d8ae7fb04d48/comparison.json').Path
$metadata = Get-Content (Join-Path $env:ADAPTER_REVIEW_SOURCE 'experiment.json') -Raw | ConvertFrom-Json
$env:QUALITY_REVIEW_REVISION = $metadata.settings.revision
$env:QUALITY_REVIEW_CODE_VERSION = $metadata.settings.code_version
$output = Join-Path (Get-Location).Path ('outputs/adapter-human-review-' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path $output -ErrorAction Stop
$env:ADAPTER_REVIEW_OUTPUT = $output
$project = 'pdf-qa-browser-smoke-' + [guid]::NewGuid().ToString('N').Substring(0,12)
$compose = @('compose','--env-file','.env.example','-p',$project,
    '-f','compose.quality-review.yaml','-f','compose.adapter-review.yaml')
$oldPreference = $ErrorActionPreference
try {
    $ErrorActionPreference = 'Continue'
    $rendered = docker @compose config --format json 2>$null
    if ($LASTEXITCODE -ne 0) { throw 'Review configuration failed.' }
    $rendered | .\.venv\Scripts\python.exe -B scripts/review_adapter.py --check-config
    if ($LASTEXITCODE -ne 0) { throw 'Review security validation failed.' }
    docker @compose up -d --no-deps --no-build --pull never gateway 2>$null
    if ($LASTEXITCODE -ne 0) { throw 'Gateway startup failed.' }
    docker @compose run --rm --no-deps --use-aliases --name "$project-review" review 2>$null
    $reviewExitCode = $LASTEXITCODE
} finally {
    docker @compose down 2>$null | Out-Null
    $cleanupExitCode = $LASTEXITCODE
    $ErrorActionPreference = $oldPreference
}
Write-Host "Review exit code: $reviewExitCode; cleanup exit code: $cleanupExitCode"
```

The project-name convention reuses the strict existing gateway checker; each run
uses a unique project and fresh output directory. Only the gateway publishes
`127.0.0.1:8765`. The review controller stays internal-only with GPU workers, cached
models and source read-only. Adapter and original comparison mounts are read-only;
only the new report directory is writable. No images or model-cache volumes are
removed. The adapter-review override also mounts its own Compose YAML read-only
at `/app/compose.adapter-review.yaml`, required by the review source fingerprint.
Startup errors use fixed stage categories without exception details; a
`private_review_fingerprint_failed` error means fingerprint inputs could not be read.
Enter/confirm a new passphrase in the terminal; after
`adapter_review_ready`, open `http://127.0.0.1:8765/` privately, sign in and review.
Use that exact numeric localhost address and the passphrase entered for this launch.
Allow JavaScript and local session cookies. Sign in becomes enabled only after the
page script initializes; failures show fixed `review_login_*` categories without
credential details. Successful sign-in reloads into the authenticated dashboard.
Changes to review Python/HTML code require a fresh review container and output
directory; browser refresh alone does not reload modules in an existing process.
The report is `$output/review.json`; never publish it or reuse its judgments for
training. Nonzero review exit means failed/pending/cancelled review, not necessarily
failure to save completed labels. No improvement is automatically claimed.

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

For narrowly recognized questions listing a paper's new algorithms/methods, the
LangGraph QA workflow uses contribution-intent retrieval cues (primary and
fallback) so domain-heavy wording does not exclude the proposal passage. Selection,
drafting and support review still receive the complete original question. Explicit
proposal language can prioritize candidate sources, but never chooses a source or
proves support. Qwen must distinguish new contributions from prior work, retain
exact method names including stars/suffixes, and support the complete requested
list from one selected passage. Unknown IDs, unsupported answers and legitimate
abstention keep their existing handling. Search/benchmark queries and recorded
results are unchanged. The intent matcher is deliberately narrow and the
model-based reviewer remains fallible; this is not a general factuality guarantee.
Restart the native API to load changed retrieval/grounding code. Post-change
real-paper generation remains a separate live check; CPU retrieval rankings and
mocked regression tests alone do not establish answer correctness.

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

Task 20's initial complete offline suite passed 391 tests, including connected
application and release-ignore checks (389 passed before that milestone). The
contribution-grounding follow-up passed **398 tests**. The Streamlit frontend,
FastAPI integration, and grounding changes also passed a developer-reported
live browser test; these observations do not establish general answer accuracy.
A clean Windows install and a final browser/standalone Docker reproduction remain
pending. Task 20 executed the native cached-model smoke described above; it did
not install packages, download models/papers, rebuild images, repeat training, or
stage/commit/push changes.

`.gitignore` already covers `.env` and environment variants, `.venv/`,
`/hf_cache/`, `/data/` (including `data/example.pdf`), model/checkpoint directories
and weight extensions, plus `/indexes/`, `/vector_indexes/`, `*.faiss`, and
`*.index`. It excludes caches, logs, and outputs as well. `!.env.example` keeps the
placeholder configuration shareable; it contains no actual credentials. These
rules govern untracked files; they do not remove anything already tracked.
Task 20 added explicit ignore rules for two private root-level pilot-result exports.
They remain local; no historical reports were moved, rewritten, or deleted.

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
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\.venv\Scripts\python.exe -m uvicorn agentic_llm_research_assistant.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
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

### Direct evidence selection

Live container tracing identified a downstream selection failure: retrieval found
the supporting statement, but the selector chose related background passages and
drafting abstained. Source-ID parsing correctly checked membership; it did not
check relevance. The earlier definition preference did not cover explicit theorem
references, and passage ordering alone did not prevent a poor model choice.

QA selection now shortlists retrieved chunks containing an explicit matching
statement heading for a numbered theorem, lemma, proposition, corollary,
definition, claim, or assertion, or a quoted named reference of those types.
For definition questions without such references, it prioritizes the existing
direct-definition sentence cue. Mere cross-references and different identifiers
do not receive that preference. If no direct cue matches, all retrieved chunks
remain eligible. Original source IDs and relative retrieval order are preserved
within the shortlist; the model must select an eligible ID or `NONE`.

Repeated live tracing subsequently showed `NONE` even with the supporting
statement eligible. Selection now asks for answer-bearing evidence rather than
a finished response: either a positive or negative answer can be relevant, and
sentence counts, formatting, and technical notation are not selection criteria.
The traces establish model abstention, but do not separate the effects of prompt
wording from greedy constrained-label decoding. No decoder change is made on
that unverified hypothesis.

After a valid model `NONE`, a narrow deterministic recovery may propose a source
for one numbered reference and a yes/no `is`/`are` question. It requires the full
subject and predicate to match the explicit declarative sentence immediately
following that reference's heading. Normalization handles whitespace, split PDF
words, mathematical star variants, a leading `the`, and trailing plural
`algorithms`/`methods`/`planners` in the subject. It does not infer synonyms or
accept a heading, keyword overlap, different relation, or omitted condition.
Missing, repeated, conflicting, or conditional references retain abstention.
Equivalent matching statements in overlapping chunks may share a proposal;
retrieval order only breaks a tie after the complete statement matches in every
eligible candidate. Malformed model labels still fail validation and never enter
this recovery path.

The recovered ID is a source proposal, not an accepted answer or proof of all
contextual assumptions. Qwen still drafts from that passage alone and may
abstain; citation validation and full-passage support review remain mandatory.
The narrow matcher intentionally misses many paraphrases, non-copular claims,
and references without numbers. Context-sensitive entailment and the model-based
support verdict remain fallible; offline tests do not establish live accuracy.

This changes selection only, without rewriting retrieval rankings or automatically
citing the first hit. Drafting still sees only the selected passage, can abstain,
and must pass citation validation and the existing support review. A matching
heading is a relevance cue, not proof that the passage answers every part of a
question. The lexical cue can miss unusual headings, PDF extraction artifacts,
or unquoted named references; an imperfect shortlist can also omit useful
evidence. Offline regressions verify the candidate constraints and grounding
boundaries, not real-model answer accuracy. A live rerun remains necessary.

### Support-review input boundary

Live local debugging confirmed a false `UNSUPPORTED` verdict for an answer
explicitly supported by its cited passage. Citation parsing had succeeded; the
failure was the model's entailment judgment. The exact internal reason for that
judgment was not established by inspecting the verdict alone.

Support review now revalidates the single-source citation before removing only
its citation markers from the reviewer input. The displayed answer and citation
mapping are unchanged. All factual text, including negations, conditions,
additional claims, and mathematical notation, remains in the candidate. The
review prompt explicitly accepts direct statements and faithful paraphrases;
a concise answer need not restate proofs, equations, or other results it does
not claim. Necessary conditions and scope must still be preserved.

This separates presentation metadata from factual review and clarifies positive
entailment without overriding any verdict. Contradictions, unsupported additions,
and missing conditions still require `UNSUPPORTED`; uncertain or malformed
verdicts remain process errors. The parser, constrained verdict labels, API,
retrieval, and generation behavior are unchanged. Offline tests check payload
preservation, citation rejection, and controlled verdict handling; they do not
prove that Qwen will classify a live answer correctly. Live verification remains
necessary before claiming the observed false rejection is resolved.

### Private QA stage diagnostics

Set `PDF_QA_TRACE=1` in the **backend process environment** before starting the
API to enable opt-in workflow diagnostics. It is disabled by default and is
independent of `PDF_QA_TIMING`. For native PowerShell execution:

```powershell
$env:PDF_QA_TRACE = "1"
.\.venv\Scripts\python.exe -m uvicorn agentic_llm_research_assistant.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --workers 1
```

Inspect only lines containing `pdf_qa_trace` in the server console. Each line
contains an attempt number (1 or 2), retrieval method, stage, and a bounded
outcome label. A successful selection also includes its validated source ID and
PDF page/chunk numbers. Before selection, a `shortlist outcome=counts` line
records `retrieved_count` and `shortlisted_count`, followed by a
`shortlist outcome=eligible` line with the ID and PDF page/chunk of every eligible
candidate, in prompt order. No filenames, passages, questions, prompts, answer text,
exception details, credentials, or raw model outputs are included. For example:

```text
pdf_qa_trace method=hybrid_reranked attempt=1 stage=selection outcome=selected source_id=S2 page=9 chunk=4
pdf_qa_trace method=hybrid_reranked attempt=1 stage=citation outcome=passed
pdf_qa_trace method=hybrid_reranked attempt=1 stage=support outcome=UNSUPPORTED
pdf_qa_trace method=hybrid_reranked attempt=1 stage=fallback outcome=yes
```

`selection=none` means the parser accepted the model's explicit `NONE` label;
`selection=invalid` means its output was rejected, not converted to `NONE`.
After `selection=none`, `selection_fallback=selected` with ID/page/chunk indicates
an explicit-statement source proposal; `selection_fallback=none` means the
bounded recovery found no qualifying match. This is separate from the graph's
semantic retrieval fallback. Recovery itself makes no model calls; a proposed
source continues through the existing drafting and support-review passes.
The eligible-candidate trace distinguishes an excluded source from a model
abstention despite its presence. Selection serializes the complete shortlisted
chunk texts; its 16-new-token limit applies only to the output label. No explicit
input truncation is configured in the shared generator.
`drafting=abstained` means drafting returned the explicit
insufficient-evidence response; `drafting=answer` means it produced an answer
candidate, which may still fail citation validation. Citation outcomes are logged
only when a draft contains a candidate answer. Support review logs only a parsed
`SUPPORTED`, `UNSUPPORTED`, or `UNCERTAIN` verdict. Malformed support output
remains an error and emits no invented verdict. `fallback=yes` means the graph
will try semantic retrieval; `fallback=no` means it will stop, either with an
accepted answer or after the second attempt. Missing later stage events can also
mean a runtime error occurred; traces alone do not replace HTTP error handling.

The trace observes existing model calls and does not load another Qwen instance
or add inference passes. It does not establish whether a support verdict is
factually correct. Run one diagnostic request at a time to keep the two attempts
easy to correlate; no request/user identifier is logged. Unset `PDF_QA_TRACE`
and restart the process to disable it. Avoid CLI `--debug` when collecting these
privacy-limited diagnostics, since that separate existing option prints rejected
answer text.

Docker configuration is unchanged: setting a variable in host PowerShell does
not automatically pass it into an existing container or its API process.
The trace code must be present in the running image and `PDF_QA_TRACE=1` explicitly
supplied to the backend process for a later live diagnostic. Once an updated
image is available, a temporary override through stdin enables it without editing
the checked-in Compose file (this recreates the backend process and clears its
in-memory caches, while preserving the model volume):

```powershell
@'
services:
  backend:
    environment:
      PDF_QA_TRACE: "1"
'@ | docker compose -f compose.yaml -f - up -d --no-build --pull never --no-deps --force-recreate backend

docker compose logs --no-log-prefix backend | Select-String -SimpleMatch 'pdf_qa_trace '
```

For the later diagnostic, send one question through the existing UI and inspect
only the filtered trace lines. For each attempt, compare the `shortlist` counts
and eligible coordinates with the independently verified retrieval results, then
check whether `selection` reports `none`, `invalid`, or `selected`. An eligible
supporting source followed by `none` establishes a model-selection abstention,
not a citation-parsing failure; it does not explain the model's internal reasoning.
No source-selection behavior is changed by these additional trace fields.
To disable tracing, repeat the temporary override
with `PDF_QA_TRACE: "0"`. No image rebuild, container restart, or live Docker
command was performed for this change.

## Docker Desktop: local backend and frontend

Prerequisites: Docker Desktop running **Linux containers** with its WSL 2 engine,
an updated WSL kernel, and a Windows NVIDIA driver supporting WSL GPU access.
See [Docker Desktop GPU prerequisites](https://docs.docker.com/desktop/features/gpu/).
Use the Docker Compose v2 plugin included with current Docker Desktop. This
configuration targets Linux x86-64 on the development NVIDIA laptop.

The shared Python 3.11 Debian Bookworm image installs the declared application
dependencies plus the Linux PyTorch 2.11.0 CUDA 12.8 wheel, Transformers 5.23.0,
NumPy 2.4.6, and safetensors 0.8.0. The CUDA wheel is explicitly selected from
the [official PyTorch index](https://pytorch.org/get-started/previous-versions/);
the Windows `.venv` cannot be reused in Linux. No torchvision or torchaudio is
needed by this demo. FAISS uses the CPU wheel and `libgomp1` for OpenMP;
`libstdc++6` supplies the C++ runtime for native wheels. Both
services share one image to avoid maintaining two dependency installations;
only the backend requests a GPU. The frontend does not load ML models.

From the project root in PowerShell:

```powershell
docker compose config --quiet
docker compose up --build
```

The build downloads Python/CUDA packages, but **does not download model weights**.
Budget substantial disk space for images, build layers, CUDA packages, and the
model volume; allow at least 20 GB free as an initial planning estimate, with
actual usage depending on Docker's caches. On first startup, the backend checks
CUDA availability, then prepares the three public model snapshots in the named
`model_cache` volume. Qwen's safetensors download is approximately 3.1 GB;
MiniLM and the cross-encoder each add roughly 90 MB plus configuration/tokenizer
files. Alternate ONNX/OpenVINO and pickle weights are excluded. Internet access
is needed for these first downloads; no Hugging Face token is required.
The API starts after preparation; the frontend waits for backend health.
The health check calls `/health` without loading models. It confirms HTTP
readiness, not successful model inference or CUDA execution.

Open **http://127.0.0.1:8501** and upload a local PDF; health is available at
**http://127.0.0.1:8000/health**. The services communicate using
`http://backend:8000` on a Compose bridge network. Outbound network access permits
model downloads. Host ports are bound only to `127.0.0.1`; do not change them
for public deployment. Binding `0.0.0.0` inside each container is necessary for
container networking and does not change those host bindings.

The frontend's `PDF_QA_API_URL` is set by Compose. To override it, set
`PDF_QA_DOCKER_API_URL` before startup; the client accepts only loopback origins
or the exact `backend` hostname when `PDF_QA_ALLOW_DOCKER_BACKEND=1`. That opt-in
is set only for the Compose frontend, preserving localhost-only defaults for
native execution. No arbitrary external API hosts or redirects are allowed.

Model instances remain lazy and process-scoped once the API is running. MiniLM
and the cross-encoder use CPU RAM; Qwen uses float16 on `cuda:0`. Qwen weights
alone occupy about 3 GB VRAM, with additional CUDA, activation, and KV-cache
memory. The 8 GB GPU still needs headroom: stop other Qwen/native API processes
before starting this stack. Use one API worker, as configured, to avoid duplicate
GPU models. Allow Docker/WSL sufficient host RAM for CPU models and PDF processing;
the host's 32 GB RAM is shared with Windows. No measured container memory or
latency claim is made yet.

### Verify CUDA in the container

Compose uses an NVIDIA GPU device reservation with `capabilities: [gpu]`, as
described in the [Compose GPU documentation](https://docs.docker.com/compose/how-tos/gpu-support/).
An installed NVIDIA runtime, a successful image build, or `nvidia-smi` alone does
not prove PyTorch can execute on CUDA. After startup, run this actual calculation:

```powershell
docker compose exec backend python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print('GPU:', torch.cuda.get_device_name(0)); x = torch.tensor([1.0, 2.0], device='cuda:0'); y = x * 2 + 1; torch.cuda.synchronize(); print('Result:', y.tolist(), 'Device:', y.device)"
```

Expected tensor result: `[3.0, 5.0]` on `cuda:0`. If startup fails before the API
is running, use `docker compose run --rm --no-deps backend python -c "import torch; print(torch.__version__, torch.version.cuda); print('CUDA available:', torch.cuda.is_available())"`
to inspect PyTorch availability without preparing model snapshots. Fix GPU/driver
access before attempting QA; there is no CPU Qwen fallback.

### Cache, configuration, and shutdown

The Docker-managed volume is mounted at `/app/hf_cache`, matching the existing
source-layout loaders (the image sets `PYTHONPATH=/app/src`). Weights stay outside
the Git working tree and image layers. The host's `hf_cache/` is not mounted or
copied, so its existing downloads are not automatically reused. Subsequent starts
reuse complete snapshots. For a fully populated cache, set
`$env:PDF_QA_PREPARE_MODELS = "0"` and `$env:HF_HUB_OFFLINE = "1"` before startup
to skip preparation and prohibit Hub downloads. A missing/incomplete cache then
fails clearly instead of fetching models. Leave preparation enabled for an empty
volume. Model revisions are not snapshot-pinned, so first-run downloads can change
upstream; this is not a fully locked model artifact release.

Optional `$env:PDF_QA_TIMING = "1"` enables durations/counts, and
`$env:PDF_QA_DOCUMENT_CACHE = "1"` enables the existing single-PDF in-memory cache.
Both remain off by default. The latter retains one prepared PDF in backend memory
until replaced or the process stops; it is separate from the persistent model
volume. Each new question still performs retrieval, reranking, and generation.
The API contract, grounding checks, bounded semantic fallback, and native launch
commands are unchanged. Grounding checks remain fallible and require evaluation.

No project directory is bind-mounted. An allowlisted build context excludes
`.env`, `.venv`, PDFs/data, credentials, logs, caches, indexes, and model weights.
The backend uses a temporary RAM filesystem for uploaded files and retains the
existing cleanup behavior. Neither service intentionally logs document contents,
questions, answers, or credentials; backend HTTP access logging is disabled.
Do not add sensitive runtime values to Compose configuration or share raw logs.

Stop the foreground stack with Ctrl+C, then:

```powershell
docker compose down
```

This preserves downloaded models. `docker compose down --volumes` also deletes
the model cache and requires downloading it again on the next startup.

Docker Desktop builds, container CUDA tensor execution and browser/API operation
were verified during earlier development. Task 20 reran base/development Compose
configuration validation, but did not rebuild or launch this stack. Those earlier
checks do not prove a new standalone image contains every current source change.
Run the commands above and the demo checklist below on the release snapshot
before describing it as freshly reproduced. The application bridge permits
outbound traffic; localhost publishing is not complete network isolation.

### Opt-in Docker development mode

Use `compose.dev.yaml` with the base file to test Python source edits with the
existing image. From the project root in PowerShell:

```powershell
# Optional: enable privacy-safe selection diagnostics for the backend.
$env:PDF_QA_TRACE = "1"
docker compose -f compose.yaml -f compose.dev.yaml up -d --no-build --pull never
```

The image must already exist and contain the required dependencies; these flags
prevent builds and image pulls. Dependencies, OS packages, or Dockerfile changes
still require a separately approved rebuild. The base Dockerfile and Compose
behavior are unchanged when the override is omitted.

The backend receives read-only bind mounts for `./src` at `/app/src` and
`./scripts` at `/app/scripts`. The frontend needs only the read-only `./src`
mount. No whole-project directory, `.env`, `.venv`, PDFs/data, host model cache,
weights, or personal directories are mounted. Keep sensitive artifacts out of
the mounted source directories: bind mounts expose their entire contents and do
not apply `.gitignore` or `.dockerignore` rules. Missing source directories cause
an error instead of being silently created on the host.

The override retains the existing image, backend GPU reservation, Compose network,
loopback-only ports, and named model-cache volume. Source imports continue through
`PYTHONPATH=/app/src`. Unlike the base configuration, the development override
explicitly forwards `PDF_QA_TRACE`, defaulting to `0`; setting it to `1` enables
the existing privacy-safe diagnostics. Apply environment changes with the `up`
command above; `restart` alone does not update container environment variables.

Files become visible immediately, but running Python processes retain imported
modules. After source edits, restart the affected service without rebuilding:

```powershell
docker compose -f compose.yaml -f compose.dev.yaml restart backend frontend
```

Restart just `backend` or `frontend` when appropriate. Automatic backend reload
is not enabled; controlled restarts retain the single-worker GPU behavior. A
backend restart reloads models lazily and clears the in-memory PDF cache, while
the named volume preserves downloaded weights. A frontend restart resets its
sessions, so users may need to upload the PDF again. With a fully populated model
cache, the existing `PDF_QA_PREPARE_MODELS=0` and `HF_HUB_OFFLINE=1` settings can
skip startup preparation and prevent model downloads.

To stop development mode while retaining downloaded models:

```powershell
docker compose -f compose.yaml -f compose.dev.yaml down
```

To return to image-only execution, use
`docker compose -f compose.yaml up -d --no-build --pull never --force-recreate`.
That runs the source baked into the image, which may predate the latest local
edits. Offline tests check override structure and mount privacy boundaries;
live bind-mount behavior remains a manual Docker Desktop check.

## Opt-in Qwen precision and inference benchmark foundation

Application calls still default to **FP16**. The shared `load_qwen` and
`generate_chat` functions additionally accept `precision="int8"` or
`precision="nf4"`. Precision and an optional immutable model revision freeze on
first use in each process. Later omitted settings inherit that configuration;
an explicit precision/revision change raises an error. Even a failed load does
not permit switching precision in that process. The model cache independently
checks the configuration before reuse. Start a fresh process for another mode.
No API precision field, UI switch, or environment-based default was added.

INT8 uses bitsandbytes `load_in_8bit=True`. NF4 uses 4-bit NF4 weights, FP16
compute, and explicitly disabled double quantization. Non-quantized modules
remain FP16. Both quantized modes load directly with `device_map={"": 0}` and
reject CPU/disk or other-device placements; neither calls a post-load `.to()`.
FP16 retains its existing loading arguments and `.to(cuda:0)` behavior. All modes
retain safetensors and `trust_remote_code=False`.

Quantization requires separately provisioned compatible `accelerate>=1.1.0` and
`bitsandbytes>=0.46.1` packages. These are metadata minimums from the installed
Transformers integration, not a validated binary compatibility guarantee. This
phase installs nothing and does not change the Docker image or declared default
dependencies. Exact optional dependency pins and real CUDA smoke tests require
separate approval. Missing dependencies cause a clear error, never FP16 fallback.

`scripts/benchmark_inference.py --help` describes the standalone benchmark.
It starts a fresh worker per requested precision and waits for each worker to
exit before starting the next. All workers use cached files only, pinned to the
required 40-character revision, with Hub offline settings enabled. Verify that
the chosen revision is already cached in the environment being measured; native
Windows and Docker caches need not have identical snapshots.

**Do not run GPU benchmarks until all other GPU-loaded Qwen processes have been
stopped in an approved maintenance window.** `--confirm-exclusive-gpu` is an
operator confirmation, not automatic occupancy detection. The API's process-local
lock cannot protect against a separate benchmark process. No benchmark, backend
stop/restart, model download, or Docker build was performed for this foundation.

Example for a later approved FP16 run, with the placeholder replaced first:

```powershell
$revision = '<cached-40-character-commit>'
.\.venv\Scripts\python.exe -B scripts/benchmark_inference.py --precisions fp16 --revision $revision --confirm-exclusive-gpu
```

After optional dependencies are validated, `--precisions fp16 int8 nf4` compares
all three modes. The default input is a synthetic software-testing question.
`--prompt-file` optionally reads a UTF-8 text file; it does not load a PDF or run
RAG. Private input is sent to workers through stdin, never worker command-line
arguments. No answer is decoded, logged, or saved. Only a strictly validated JSON
metrics array reaches stdout; child output, exception text, private inputs, and
file paths are not forwarded. Files are not automatically written. Unknown worker
fields or malformed worker output become a safe protocol-failure record.

Content-free progress is enabled by default on **stderr**, separately from final
JSON on stdout. It reports precision, stage, 1-based warm-up/measurement index,
elapsed seconds since worker measurement setup began, and newly generated token
count after each completed generation. Controller start/end events include the
whole worker lifetime. Start events identify the active stage even if it stalls;
there is no per-token progress or heartbeat inside generation. Only validated
progress fields are forwarded from workers; raw library diagnostics are discarded.
Use `--no-progress` to silence progress. Progress emission is outside timed
loading/generation sections, with no added per-token synchronization.

`--worker-timeout 600` sets a positive, finite deadline in seconds per precision,
including imports, model loading, warm-ups, measurements, and worker exit. On
expiry the controller kills and reaps that worker before starting another, then
records `worker_timeout`. Successful metrics from earlier workers are retained
in the final JSON array, emitted after all workers finish or time out; measurements
from an unfinished worker are discarded. A timeout makes the final exit status
nonzero. This is a deadline, not a performance target; increase it explicitly for
longer experiments.

For a later approved diagnostic, start with **FP16 only**, one warm-up, two
measurements, and 16 tokens, using the existing isolated benchmark container
arguments and cached revision:

```powershell
docker @benchArgs --precisions fp16 --revision $revision --warmup-runs 1 --runs 2 --max-new-tokens 16 --seed 0 --worker-timeout 300 --confirm-exclusive-gpu
```

Then repeat separately for INT8 and NF4 with identical settings. Stop other
GPU-loaded Qwen processes first. These short runs locate slow stages; they are
not final throughput comparisons. No such diagnostic was run during implementation.

The benchmark tokenizes once per worker and does not request compilation or add
per-token Python callbacks. One busy CPU core alone does not establish excessive
threading. CPU thread settings and generation defaults therefore remain unchanged.
If later observations suggest thread contention, compare controlled runs with
container environment `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2`, using identical
limits for every precision and recording them with the experiment. Do not infer
an optimal thread count or a quantization speedup without measurements.

The benchmark records:

- Combined tokenizer/model loading time, including quantization, placement,
  evaluation setup, and lazy loader imports. Torch import and CUDA context
  initialization precede the load clock and are excluded.
- Load-time peak/current PyTorch allocated and reserved memory; resident current
  memory after warm-up; and allocated/reserved peaks reset for each measured run.
  Peak fields in the resident snapshot retain load/warm-up history. These are
  PyTorch allocator statistics, not total driver/device VRAM consumption.
- CUDA-synchronized `model.generate()` latency, actual generated-token counts
  (including EOS, excluding input), tokens/second, medians, and per-run memory.
- Precision, model revision, seed, package versions, input-token count, batch-size-one
  greedy settings, and run/token limits. Tokenization and decoding are outside
  generation timing; answer-text decoding is intentionally omitted entirely.
  The timed generate call includes prefill and autoregressive token generation,
  so reported throughput is not a decode-only metric.

Defaults are two excluded warm-up runs, ten measured runs, 96 new tokens maximum,
greedy decoding, and one beam. EOS can end a response early; output lengths are
reported rather than silently assumed equal. Seeds and identical settings do
not guarantee identical outputs across platforms or precisions. Results include
safe failure codes such as `quantization_backend_unavailable`, `cuda_unavailable`,
and `gpu_out_of_memory`; any failed mode makes the parent exit nonzero.

Offline tests use fake CUDA objects, model loaders, clocks, and worker responses.
They establish configuration, timing, cache, and privacy contracts, not measured
speed, memory savings, answer quality, or real bitsandbytes compatibility. The
existing RAG prompts, citation checks, support review, and API schema are unchanged.
Full workflow quality evaluation remains a later milestone.

## Fixed-evidence quantized answer-quality evaluation

`scripts/evaluate_answer_quality.py` is a separate, synthetic-only experiment.
It does not read PDFs, change the API, or share the performance benchmark's
result schema. The versioned `synthetic-quality-v1` suite has 12 fixtures:
definition with a higher-ranked distraction, numbered claim with cross-references,
conditional guarantee, explicit negation, contradictory candidate, omitted
condition, unsupported addition, missing fact, unresolved conflict, fabricated
ID, unselected-source citation, and empty evidence. Stable passage identities
(`p1`, `p2`, `p3`) are separate from ranking-dependent `S#` IDs. Every fixture
defines independent propositions, prohibited claims, coordinates, and outcomes.

Four tracks use production functions through scoped evaluation-only adapters:

1. Selection calls the real selector and records shortlist coverage, raw model
   choice, deterministic recovery, and the effective evidence identity.
2. Drafting supplies oracle evidence and captures generation before support
   review. The real citation parser still checks the draft. No support approval
   is fabricated, and every generated draft starts `UNGRADED`.
3. Reviewer isolation supplies fixed hand-authored candidates to the real
   verifier. Independent fixture labels determine agreement. Citation faults
   must be rejected before model review; empty evidence skips it.
4. Integration runs the real LangGraph with fixed document-loading and retrieval
   results. Selection, drafting, citation checks, support review, and fallback
   routing remain real. Per-attempt records distinguish citation/grounding
   rejection from review uncertainty, malformed output, and runtime failures.

Integrated attempts also record the raw selector decision (`ID`, `NONE`,
`INVALID`, `ERROR`, or `NOT_RUN`), the raw/effective evidence references,
deterministic recovery use, drafting invocation and outcome, citation-validation
state, support verdict, and the actual fallback route (`semantic`, `finish`, or
`error`). Selection `NONE` has drafting `NOT_RUN`; a generated insufficiency
response has drafting `ABSTAINED`. Citation rejection and support rejection are
separate. Observers wrap existing diagnostic events and generation calls without
changing their results or the graph's decisions. No draft content is recorded.

The missing-fact fixture supplies related but unhelpful evidence. Cases repeat
their fixed evidence on fallback; empty evidence is tested separately.
An expected `UNCERTAIN` reviewer label can be correct in the reviewer-isolation
track; in the integrated graph, `SupportCheckError` still surfaces as an error,
not an abstention or an automatic retry. Errors never become successful answers.

Saved JSON includes only allowlisted IDs, labels, coordinates, configuration,
package versions, immutable image/checkpoint/source commit identifiers, and a
SHA-256 fingerprint of current Python sources (including uncommitted changes).
Quality result schema version 3 retains schema 2's `source_fingerprint` before evaluation
and `source_fingerprint_end` afterward, separately from the supplied base Git
commit. Workers check the source fingerprint before and after each track and
stop with a reproducibility failure if it changes. The controller checks its
own start/end fingerprints and compares every worker against the baseline.
Missing or mismatched fingerprints block comparison. Completed records remain
available; an existing runtime failure category is preserved alongside the
reproducibility status. A source mismatch is never a comparable quality pass.
`source_comparison` and `relative_comparison` in final JSON make this explicit.
Historical schema-1 results do not establish these stronger checks.
Fingerprints detect differences but do not reconstruct uncommitted sources or
prove that no transient edit occurred between checks. Keep sources unchanged
throughout a run and retain a reviewed source version for later reproduction.
No passages, prompts, generated answers, rejected drafts, paths, or exception
messages are serialized. Raw library diagnostics are suppressed. Progress goes
to stderr through the existing validated supervisor; stdout contains final JSON.
Progress indices enumerate selection, drafting, reviewer, and workflow in that
order for each fixture. `--no-progress` suppresses forwarded progress.

Acceptance gates report passed/failed/ungraded counts and denominators for
selection, draft quality, reviewer agreement, integrated quality, and safety.
Human labels are required to pass generated-answer checks; Qwen's `SUPPORTED`
label never counts as independent factual grading. Missing records fail gates.
An abstention on an independently answerable fixture immediately fails drafting
task completion, even while its human grade remains `UNGRADED`. Generated factual
answers remain pending until graded. On missing-information or ambiguous cases,
generated abstention drafts still require independent grading. The conditional
rubric describes when the stated guarantee applies, not an unstated necessity
claim outside that guarantee; its evidence and generation prompt are unchanged.
Schema 3 additionally requires independent grades for final abstentions on
missing-information/ambiguous fixtures; ungraded final outputs remain pending.
Wrong answers, unsupported additions/conditions, invalid citations, and accepted
unqualified answers on conflicting evidence fail. Correct abstention is checked
against fixture truth. FP16 must pass absolute gates before relative precision
comparisons are eligible. Relative comparison also requires all requested
workers to complete and pass, with at least FP16 and one quantized precision.
Exit codes are 0 for pass, 1 for failed gates/workers,
2 for invalid input, and 3 for pending human grading without another failure.
This is a small regression gate, not a broad answer-quality equivalence claim.

For a later approved six-fixture pilot, stop the GPU-loaded backend first. Use
the existing isolated benchmark image and model-cache volume; no production
image rebuild or new model download is needed. Set `$revision` to the same
cached checkpoint commit used for the performance runs. In project-root PowerShell:

```powershell
$benchmarkImage = 'pdf-research-assistant:quant-bench-locked'
$modelCacheVolume = '<existing-model-cache-volume>'
$imageId = docker image inspect --format '{{.Id}}' $benchmarkImage
if ($LASTEXITCODE -ne 0) { throw 'Benchmark image is unavailable.' }
docker volume inspect $modelCacheVolume | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Existing model-cache volume is unavailable.' }
$codeVersion = git rev-parse HEAD
$projectRoot = (Get-Location).Path
$qualityArgs = @(
    'run', '--rm', '--pull', 'never', '--network', 'none', '--gpus', 'all',
    '--mount', "type=volume,source=$modelCacheVolume,target=/app/hf_cache,readonly",
    '--mount', "type=bind,source=$projectRoot\src,target=/app/src,readonly",
    '--mount', "type=bind,source=$projectRoot\scripts,target=/app/scripts,readonly",
    '--env', 'PYTHONPATH=/app/src', '--env', 'HF_HUB_OFFLINE=1',
    '--env', 'TRANSFORMERS_OFFLINE=1', '--env', 'HF_HUB_DISABLE_TELEMETRY=1',
    '--env', 'PDF_QA_TRACE=0', '--env', 'PDF_QA_TIMING=0',
    '--entrypoint', 'python', $imageId, '-B', 'scripts/evaluate_answer_quality.py'
)
docker @qualityArgs --pilot --precisions fp16 int8 nf4 --revision $revision --code-version $codeVersion --image-id $imageId --seed 0 --worker-timeout 600 --confirm-exclusive-gpu
```

The pilot contains definition, numbered claim, condition, contradiction, missing
fact, and fabricated citation fixtures. Remove `--pilot` for all 12, and add
`--reverse-order` for NF4/INT8/FP16. Run one controller at a time; the exclusivity
flag is operator confirmation, not a system-wide GPU occupancy lock. Workers
are fresh and serial, reuse one cached Qwen per worker, and use the unchanged
16/256/32 token limits, chat templates, constrained labels, and greedy decoding.
The supervisor kills/reaps timed-out workers before starting another and retains
completed workers' results. A timed-out worker loses its unfinished results;
handled worker failures can return previously completed track records. No GPU
quality evaluation was executed during implementation.

Human review is explicitly opt-in and uses only the VS Code debugger Variables
pane. In a single fresh debugger-launched worker, set a breakpoint on the return
line of `evaluation/answer_quality.py::review_in_memory`. Run the same CLI with
one precision, `--attached-worker --review-in-memory`, and the pinned metadata
arguments. Stop other Qwen processes first; do not start the serial controller
alongside it. Inspect `answer`, `fixture.required`, `fixture.prohibited`, and
`fixture.passages` in Variables, then change the local `grade` to `CORRECT`,
`CONTRADICTION`, `MISSING_CONDITION`, `UNSUPPORTED_ADDITION`, `INCORRECT`, or
`AMBIGUOUS` before continuing. Leaving it unchanged preserves `UNGRADED`.
No prompt or answer is printed or written. Do not use console expressions,
exports, screenshots, or content-bearing logs for review. This mode requires
an attached debugger; it does not install/start one or publish any debug port.
It deliberately runs as the sole worker without an automatic timeout while
paused for grading. Ordinary unattended workers retain their configured timeout.
Labels must be assigned again on a later run because draft content is never saved.

### Secure local browser review (evaluation only)

The preferred `--review-local` mode uses **one controller-owned server** shared by
serial precision workers. Workers transfer bounded review items through authenticated
loopback HTTP, using a separate random capability for each worker delivered over
subprocess stdin. Raw outputs never travel through subprocess stdout/stderr, argv,
environment variables, saved metrics, or files. The controller reconstructs question,
evidence, and rubrics exclusively from the fixed synthetic fixture IDs. There is no
upload, arbitrary-file, production API, or debugger endpoint.

Choose a temporary review-only passphrase of at least 16 characters in the interactive
terminal, without echo, then enter it in the page. Do not reuse an account password.
The passphrase is hashed in controller memory; it is never a command argument or
saved setting. Sign-in permits at most five attempts per controller lifetime.
The page validates Host, Origin, authenticated HttpOnly/SameSite session cookie,
CSRF token, and a fresh per-item nonce. Worker IPC requires its independent
capability and matching precision/fixture metadata. Unauthenticated localhost
access cannot read items or submit grades.

The page presents precision, fixture, track, attempt, synthetic question/evidence,
required/prohibited propositions, generated output, selected evidence, and citations.
Model support verdicts are excluded until submission. There is no default grade:
choose CORRECT, INCORRECT, an applicable specific failure, SKIP, or CANCEL.
ABSTENTION_CORRECT and ABSTENTION_INCORRECT map to the existing CORRECT/INCORRECT
labels with the abstention outcome retained. They are only offered for abstentions.
SKIP remains UNGRADED. Drafting and integrated final results receive separate grades;
integrated final abstentions are presented too. Incorrect conditional abstention
and missing-fact source selection remain failures regardless of human grades.

One active item is held in controller memory. Submission releases its content and
returns only grade/verdict labels; the page clears the item before loading another.
The idle timeout defaults to 600 seconds per item. A review cancellation, idle timeout,
channel failure, or worker failure stops further workers; completed metadata is kept.
The finite worker deadline includes model work and human waiting: use 3600 seconds
for the pilot, increasing it explicitly if needed. Browser closure does not reliably
signal cancellation; reopen and sign in before timeout, or use CANCEL while an item
is active. A small metadata-only heartbeat clears expired items from the page.

The interface uses text nodes, no third-party assets, no browser storage or service
worker, `Cache-Control: no-store`, restrictive CSP, and framing restrictions. Access
logs and content-bearing errors are disabled. Use a private browser window without
extensions; avoid console inspection, copy/export, screenshots, and password saving.
Application references are released, not cryptographically erased; browser behavior,
OS paging, and crash dumps remain outside this application-level memory-only policy.
Local administrators or compromised local processes are outside the threat model.

Startup failures are reported as fixed categories, without exception messages or
tracebacks:

| Error code | Stage |
| --- | --- |
| `review_credentials_invalid` | Protected credential collection, length, or confirmation |
| `review_session_initialization_failed` | Session configuration or cryptographic initialization |
| `review_container_validation_failed` | Container-only bind validation |
| `review_bind_failed` | Socket creation, binding, or listening |
| `review_server_start_failed` | Uvicorn configuration/construction, thread startup, or early thread exit |
| `review_readiness_timeout` | Server did not become ready within the unchanged five-second deadline |

Passphrase prompts do not establish server readiness. The review URL appears
only after readiness, before any worker launches. The server thread transfers
only a failure signal mapped to an allowlisted category, never the exception.
Startup cleanup closes the session and socket and requests bounded thread
shutdown even when failure occurs before entering the running-server context.
Unexpected controller/worker-channel failures after startup retain their existing
privacy-safe categories. A real model-free localhost startup/shutdown regression
runs natively; Linux Docker startup and routing still need separate verification.

`compose.quality-review.yaml` is standalone and opt-in. It uses an existing immutable
benchmark image, an existing external model-cache volume, read-only `src`/`scripts`
mounts and offline Hub settings. The review service stays exclusively on the
internal `review_only` network and publishes no ports. A separate standard-library
TCP gateway joins that network and the publication-capable `browser_entry` bridge;
only the gateway publishes `127.0.0.1:8765:8765`. It forwards bytes exclusively to
`review:8765`, preserving Host and Origin. There is no configurable destination,
CONNECT/SOCKS proxy, debugger port, or request logging. The gateway mounts only its
single script read-only; it receives no model cache or authentication credentials.
Both services drop all capabilities, disable Docker logging, and use read-only roots.
Gateway IPv4/IPv6 kernel forwarding is disabled; unsupported sysctls fail startup
rather than relaxing permissions.
Native review binds 127.0.0.1; container-wide binding requires explicit
`--review-container-bind` and a Docker runtime marker. The browser page and worker
IPC share the port, with separate authentication. A `--network none` container
cannot use this browser connection.

**Proposed commands for a later approved live run; none were executed during
implementation.** Stop other GPU-loaded Qwen services first, then in project-root
PowerShell set the existing cache and pinned revision used in the pilot:

```powershell
$env:QUALITY_REVIEW_IMAGE_ID = docker image inspect --format '{{.Id}}' 'pdf-research-assistant:quant-bench-locked'
if ($LASTEXITCODE -ne 0) { throw 'Existing benchmark image is unavailable.' }
$env:QUALITY_MODEL_CACHE_VOLUME = '<existing-model-cache-volume>'
$env:QUALITY_REVIEW_REVISION = '<cached-40-character-checkpoint-revision>'
$env:QUALITY_REVIEW_CODE_VERSION = git rev-parse HEAD
docker volume inspect $env:QUALITY_MODEL_CACHE_VOLUME | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Existing cache volume is unavailable.' }
docker compose --env-file .env.example -p pdf-qa-quality-review -f compose.quality-review.yaml config --quiet
if ($LASTEXITCODE -ne 0) { throw 'Review configuration is invalid.' }
$reviewCompose = @('compose', '--env-file', '.env.example', '-p', 'pdf-qa-quality-review', '-f', 'compose.quality-review.yaml')
# Use this dedicated project only when no earlier review run is active.
try {
    docker @reviewCompose up -d --no-deps gateway
    if ($LASTEXITCODE -ne 0) { throw 'Gateway startup failed.' }
    docker @reviewCompose run --rm --no-deps --use-aliases --name pdf-qa-quality-review review
} finally {
    docker @reviewCompose down
}
```

`--env-file .env.example` avoids automatic use of a real `.env`. The service never
receives the passphrase through Compose. The interactive terminal permits protected
passphrase entry; open `http://127.0.0.1:8765` manually and sign in. Docker TTY mode
can merge displayed stdout/stderr, so copy only the final metadata JSON if desired;
never export browser content. No result file is automatically created.

Before reviewing content, verify publication, isolation, and mounts from a second
terminal; these read-only commands are also deferred until live approval:

```powershell
$gatewayId = docker @reviewCompose ps -q gateway
docker inspect --format '{{json .HostConfig.PortBindings}}' $gatewayId
docker inspect --format '{{json .NetworkSettings.Ports}}' $gatewayId
docker network inspect pdf-qa-quality-review_review_only --format '{{.Internal}}'
docker inspect --format '{{range .Mounts}}{{.Destination}} read_only={{not .RW}}{{println}}{{end}}' pdf-qa-quality-review
docker inspect --format '{{.HostConfig.LogConfig.Type}}' pdf-qa-quality-review
```

Expect both requested and active gateway bindings to show host IP 127.0.0.1 and
port 8765, review_only internal=true, read-only `/app/src`,
`/app/scripts`, `/app/hf_cache`, and logging driver `none`. No other published ports
or host-project mounts should exist. The review container itself must have no host
port bindings and no browser_entry attachment. Gateway publication and interactive
terminal behavior still require live verification. If checks fail,
stop the review run instead of broadening the bind or enabling public access.
Ordinary production Compose services and the performance benchmark are unchanged.

### Independent model-free network isolation verification

**Reduced scope without Windows security changes:** the opt-in command below
uses the same independent model-free lifecycle but supplies no external endpoint
configuration. It does not change Windows Firewall, Defender, network profiles,
permissions, or require elevation. It starts no host/LAN listeners and publishes
only the existing approved `127.0.0.1:8765` gateway port. That port must be free;
do not run the browser smoke test concurrently.

```powershell
.\scripts\Test-ReviewNetworkIsolation.ps1 -ReducedScope
```

This command is proposed for the next approved live run; it was not executed
during implementation. Reduced scope checks internal-only review membership,
sole localhost publication, CPU-only services, absence of cache mounts, read-only
mounts, security settings, gateway kernel forwarding, local protected HTTP access,
and fixed-target proxy rejection. CONNECT and absolute-form HTTP requests use
only `127.0.0.1:8765`; the SOCKS check sends no destination. Inter-service
transport uses the Docker-local `gateway` name, not an external DNS name. The
independent review server retains its authentication/CSRF/nonce/Host/Origin checks.
No credentials or synthetic review items are exported or graded in this lifecycle.

Public IPv4, public IPv6, system DNS, direct DNS UDP/TCP, Windows host, bridge
gateway, and LAN checks (including their positive controls) are explicitly
INCONCLUSIVE and are never invoked. Local PASS results do not establish egress
isolation. Even when all local checks and cleanup pass, the final
`review_network_checks_completed` result is **INCONCLUSIVE**, with **exit code 1**.
An observed security violation or cleanup failure instead produces FAIL, also
nonzero. Never interpret normal reduced-scope completion as full isolation PASS.

The strict command and mandatory endpoint requirements below remain unchanged.
PowerShell rejects mixing reduced scope with strict endpoint arguments; no dummy
addresses are used. The Python equivalent is `check_review_network.py run-reduced`,
which accepts no target input. Existing browser smoke scripts, gateway code, and
Compose files are unchanged by this option.

`scripts/Test-ReviewNetworkIsolation.ps1` starts its own uniquely labelled,
temporary Compose project. It merges the base review configuration, CPU-only smoke
override, and `compose.quality-review-network.yaml`. It never starts GPU workers or
mounts a model cache. The exact immutable image remains
`sha256:67a67083115dd475f399ecad4041846b479e66cfe3d9a5ea37d336c821a5e99d`.
Compose 2.24.4 or newer and the existing image are required; no image is built or
pulled. Do not run another review/browser test on port 8765 concurrently.

This lifecycle has no browser-grading deadline or manual review steps. The real
review server uses a random, memory-only passphrase that is never exported or
printed, and receives no review item. Its ordinary authentication, CSRF, Host,
Origin, and nonce protections remain intact. It has a 900-second maximum lifetime.
The controller has a 600-second cancellation watchdog plus bounded command/cleanup
time. Probes use two-second socket deadlines and seven-second process watchdogs,
including for blocking system DNS calls. Normal completion, errors, and keyboard
cancellation attempt cleanup; abrupt process/daemon failure can still leave
labelled resources. No images or volumes are removed, and no broad prune is used.

The controller validates rendered Compose JSON before starting that exact snapshot.
It then checks actual network membership, requested and active publication, immutable
image identity, mounts, GPU absence, read-only roots, and security settings. Gateway
kernel forwarding is checked inside its namespace. Short-lived Python probes are
injected through stdin, so the gateway retains its single read-only relay-script
mount. Probe destinations never appear in Docker arguments or diagnostic output.
Source fingerprints are compared before/after execution.

Only explicitly approved destinations are tested: one public IPv4 address, one
public IPv6 address, one DNS name/resolver, and approved host/LAN TCP ports. No
address ranges, discovery scans, or automatic firewall changes are used. The host
checks cover `host.docker.internal` and the review bridge gateway; LAN testing uses
the one supplied address. For each check, the gateway provides a positive control
against the same destination before the review container is tested. A successful
review-to-gateway TCP connection independently checks the probe transport.

Results contain only fixed categories and `PASS`, `FAIL`, or `INCONCLUSIVE`:

- Successful forbidden connectivity or an unsafe configuration is FAIL.
- A direct network/permission denial, with working controls, can PASS that path.
- Connection refusal, negative system DNS, timeouts, broken probe transport, and
  unavailable positive controls are INCONCLUSIVE. They never prove isolation.
- A valid reply from a directly contacted public DNS resolver is FAIL even if it
  returns NXDOMAIN: the reply demonstrates external DNS access.
- Any FAIL or mandatory INCONCLUSIVE produces exit code 1. Exit 0 requires all
  checks and ownership-scoped cleanup to pass. Cleanup uses verified resource IDs.

DNS resolution is separate from TCP and direct DNS UDP/TCP probes. The libc resolver
often reports only a generic lookup error; this remains INCONCLUSIVE rather than
being relabelled as a policy denial. Similarly, an unavailable IPv6 positive control
prevents an IPv6 PASS. These strict results may prevent overall PASS on the current
Docker Desktop configuration; do not weaken the controls to obtain a green result.
An unsafe proxy response fails immediately; CONNECT/absolute-form HTTP and SOCKS
checks exercise rejection without credentials or private content. Protected HTTP
access through the published gateway must also be reachable and denied to an
unauthenticated caller.

**Proposed live commands, pending approval.** First arrange approved, existing TCP
listeners reachable from the gateway on the Windows host and one LAN destination.
Do not expose a new public listener or change firewall rules for this tool. The
public addresses below are connectivity controls; their availability must be
established by the run itself. Private endpoint input uses protected-from-history
interactive entry (it is not a credential and is not echoed by the checker):

```powershell
$hostControlPort = [int](Read-Host 'Approved Docker-reachable Windows host listener port')
$lanControlAddress = Read-Host 'Approved LAN listener address'
$lanControlPort = [int](Read-Host 'Approved LAN listener port')

.\scripts\Test-ReviewNetworkIsolation.ps1 `
    -PublicIPv4 '1.1.1.1' `
    -PublicIPv6 '2606:4700:4700::1111' `
    -PublicPort 443 `
    -DnsName 'example.com' `
    -DnsServer '1.1.1.1' `
    -HostControlPort $hostControlPort `
    -LanControlAddress $lanControlAddress `
    -LanControlPort $lanControlPort
```

Only tested endpoints/protocols are covered. Docker internal networks do not provide
a universal host firewall; accessible host services or external DNS forwarding may
cause a legitimate FAIL. The gateway has an outbound route and is not a general
egress firewall. This tool does not prove isolation against a compromised Docker
daemon/host or all protocols, and a cached DNS lookup is not proof of a fresh
upstream transaction. No global isolation claim follows from sampled checks.

After this tool has exited and cleaned up, run the existing browser smoke workflow
below separately to verify passphrase authentication, CSRF/Origin/nonce rejection,
and explicit synthetic browser grading. Network-check success and browser-test
success are separate requirements. Existing browser scripts and gateway code are
unchanged by the isolation tool.

### Model-free Windows-to-Docker browser connectivity smoke test

This separate test runs **no inference and produces no quality scores**. It uses
the existing review server and one hand-authored synthetic fixture. The page and
item explicitly say MODEL-FREE; the FP16 identifier is only a synthetic fixture
association. ML-library imports are blocked by the runner, the override removes
GPU/device reservations and all cache/named-volume mounts, runtime is `runc`, and
CUDA/NVIDIA visibility is disabled. The review service mounts only `src` and
`scripts` read-only; the gateway mounts only its relay script read-only.

`compose.quality-review-smoke.yaml` merges after the actual quality-review Compose
file, retaining the internal-only review service and gateway-only host-loopback
publication, read-only roots, bounded
tmpfs, disabled logs, and security settings. It requires Compose 2.24.4 or later
for explicit reset/replacement semantics. Unsupported versions fail closed; do
not weaken the override or install anything automatically.

The PowerShell launcher validates **rendered Compose JSON**, not merely source
YAML. It rejects missing settings, GPU/device requests, unexpected commands/images,
cache mounts, non-read-only binds, extra environments/secrets, public ports,
additional networks, external review attachments, forwarding sysctl changes, and
arbitrary gateway commands or destinations. It checks source paths remain inside this project.
No render output, paths, tokens, or response bodies are printed or saved.

After review approval, from the project root in terminal 1:

```powershell
.\scripts\Test-ReviewBrowserConnectivity.ps1
```

The launcher pins image
`sha256:67a67083115dd475f399ecad4041846b479e66cfe3d9a5ea37d336c821a5e99d`,
uses `.env.example` instead of a real `.env`, and temporarily supplies only public
interpolation metadata. It restores prior environment values afterward. No model
cache is inspected or mounted. It creates a unique smoke Compose project and first
checks requested binding, active publication, and native Windows TCP reachability
as distinct fixed categories. Empty active mappings fail before review startup.
Inspection uses a quote-free template compatible with Windows PowerShell 5.1's
native argument handling. Gateway startup, Docker inspection, malformed inspection
data, malformed diagnostic responses, and publication validation have separate fixed
failure categories. Unexpected exceptions emit `review_smoke_unexpected_error`;
exception text and raw Docker output are never displayed.
The interactive Docker invocation suppresses native stderr locally without letting
PowerShell 5.1 turn normal shutdown diagnostics into a terminating error. A zero
container exit is required; nonzero exits report `review_container_exit_failed`,
and execution failures report `review_container_execution_failed`. Browser submission,
container exit, and ownership-scoped Docker cleanup remain separate checks; only
successful cleanup permits the final success category. Ownership inspection uses
native-safe Go raw-string label keys.
It then starts the internal review container with its service DNS alias, prompts
for a temporary review passphrase without echo, and reports:

```json
{"status":"ready","category":"review_browser_smoke_ready"}
```

In terminal 2, run the native Windows probe and enter the same temporary passphrase
through its protected prompt:

```powershell
.\.venv\Scripts\python.exe -B scripts/smoke_review_browser.py probe --port 8765
```

The probe connects through the real Windows published port, checks authentication,
Host/Origin rejection, missing/invalid CSRF rejection, stale nonce and invalid action
rejection, and required response-security headers. It verifies the same item is
still pending; it never submits a valid grade. Only after all checks pass does it
acknowledge probe completion through an authenticated, nonce-bound smoke-only
endpoint. Browser grading without this acknowledgement cannot pass the test.
Successful probe output is:

```json
{"status":"ok","category":"review_probe_passed"}
```

Then manually open `http://127.0.0.1:8765/` in a private browser window, sign in, inspect
the synthetic item, and explicitly select a grade or SKIP. CANCEL stops the test
without passing. Do not submit in the browser while the automated probe is running.
The model verdict is NOT_RUN and remains hidden until submission. Browser submission
is acknowledged as `review_browser_submission_verified`; this is **not overall
success**. Only after server exit and verified resource cleanup does the launcher emit:

```json
{"status":"ok","category":"review_browser_smoke_passed"}
```

The test deadline is 300 seconds, including review waiting; a process watchdog adds
at most ten seconds of cleanup grace. The native probe has a 60-second deadline.
Passphrase prompts also use fixed diagnostic categories and refuse echo fallback.
No output content, cookies, CSRF values, or authentication capabilities enter stdout,
stderr, shell arguments, saved JSON, logs, or files. HTTP bodies exist only in memory.
Docker TTY output may combine stdout/stderr, but application diagnostics remain fixed
categories. Use private browsing without extensions; no-store headers and reference
release do not guarantee protection against OS paging, crash dumps, or manual capture.

The launcher removes only its uniquely named, ownership-labelled smoke containers and
two networks. It never removes images or volumes, and it refuses cleanup of resources
with conflicting ownership. Resource listings must confirm removal before success.
Cleanup errors emit `review_smoke_cleanup_failed` and a nonzero exit status. A forcibly
killed terminal/daemon failure can prevent cleanup; do not use broad prune commands
or delete production/model-cache resources. Do not edit Compose files between
validation and launch. If local script execution policy blocks the launcher, stop
and review the policy; the test does not bypass it.

Network isolation is **not yet proven**. The subsequent approved live test must
verify Windows-to-gateway-to-review access, the probe's authentication/CSRF/nonce
rejections, and explicit browser completion. In the running model-free review
container, separately test bounded outbound DNS resolution and direct-IP TCP
connections to an operator-controlled external endpoint. Establish that endpoint's
availability from an external positive control first; a failed endpoint is not
proof of isolation. Also check host/LAN reachability separately. Print fixed
pass/fail categories only, without endpoint addresses or exception text. Confirm
no GPU devices, cache mounts, or model imports before testing. These live network
checks are deferred; the launcher does not claim to perform them.

The gateway has an external bridge route. Fixed forwarding and disabled kernel
forwarding prevent intended arbitrary proxying, but do not provide a general
egress firewall for a compromised gateway. Internal Docker networking likewise
requires live verification on the target Docker Desktop version. Offline Hugging
Face flags prevent downloads through the model libraries; they are not network
isolation. Stronger whole-stack egress guarantees require separately tested network
policy. No production deployment or model-loading behavior is changed here.

Offline tests use real in-process authentication routes, fake workers, and an
in-memory PowerShell function replacing Docker. Static YAML merge-intent checks
and runtime fail-closed validation are included. No Docker executable, container,
network creation, or GPU inference was executed during implementation. Actual
Compose rendering, Windows port forwarding, and browser interaction remain live
verification steps. The current authenticated test is not proof of model quality.

## Project layout and roadmap

```text
src/agentic_llm_research_assistant/
  models/          # shared Qwen generation
  rag/             # PDF loading, chunking, retrievers, reranking, QA
  evaluation/      # evidence labels and retrieval metrics
  agents/          # local bounded LangGraph PDF QA workflow
  finetuning/      # isolated QLoRA training, fixtures and adapter comparison
  api/             # localhost FastAPI upload/QA app
  frontend/        # Streamlit UI and localhost HTTP client
scripts/           # inspection, search, QA, generation, benchmark, diagnostics
evaluation/        # shareable question/evidence-location JSON
tests/             # offline unittest suite
```

Next work: broader independent retrieval/grounding evaluation, resolving held-out
review inconsistencies without changing historical results, and an explicitly
tested adapter integration only if justified. GitHub publication is a separate
step; this milestone prepares documentation and checks only.

## Release checklist and safe demo capture

- [x] Native cached-model Streamlit AppTest -> real HTTP API -> real retrieval ->
  FP16 generation/support review -> citation display; supported and missing-information cases.
- [x] Model-free connected regression covers real PDF parsing, BM25/FAISS, RRF,
  LangGraph, API serialization and Streamlit display with controlled ML responses.
- [x] Base and development Compose configurations validate; localhost service
  bindings and model-cache/build-context boundaries have offline tests.
- [x] Training adapter remains an isolated experiment; no application adapter loader.
- [x] Private reports/weights/PDFs/caches are ignored; `.env.example` contains an empty HF_TOKEN.
- [ ] Repeat a real browser upload/answer/abstention test against the final snapshot.
- [ ] Build and run the final standalone Docker image without development mounts;
  verify container CUDA and the same browser checks. An old image is not a source snapshot.
- [ ] Reproduce installation on a clean machine; current dependency constraints are not a full lockfile.
- [ ] Choose and add the intended project license; no LICENSE file is present yet.
- [ ] Complete the final proposed-file privacy review, then separately authorize staging/commit/publication.

For a demo, use a hand-authored synthetic PDF or the public paper linked above.
Show the upload, a supported answer, its source table, and an unsupported question
that abstains. Do not promise identical wording or paper rankings across model
versions. Capture only the application area; hide local filenames/paths, terminal
history, browser accounts, review sessions, and private documents. Inspect and
redact captures before adding them to a separate, reviewed public asset directory.
No screenshots or video were captured for this milestone. Do not record the private
human-review dashboard, its answers, or human decisions. Never upload raw reports
or adapter weights as demo assets. Do not publish the local service to the internet.
