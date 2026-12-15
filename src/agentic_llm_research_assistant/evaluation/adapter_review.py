"""Private, synthetic-only Task 19 human review; canonical references, no model judge."""
from __future__ import annotations

from dataclasses import asdict
import copy
import hashlib
import json
from pathlib import Path
import re
import secrets
from time import monotonic
from typing import Literal

import httpx
from pydantic import Field

from agentic_llm_research_assistant.evaluation.human_review import (
    ReviewRejected, ReviewSession, ReviewStopped, Secret, WorkerChannel,
)
from agentic_llm_research_assistant.evaluation.inference_benchmark import StrictRecord
from agentic_llm_research_assistant.evaluation.review_server import create_review_app
from agentic_llm_research_assistant.finetuning import experiment as ex, comparison as comparison

IMAGE = "sha256:4e3a9100906174610703e21a249a21a74e56c8d3807092c16c66359506194647"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
COMMAND = ["scripts/review_adapter.py", "--adapter", "/app/adapters/final", "--comparison", "/app/prior-comparison.json",
           "--output", "/app/outputs/review.json", "--review-container-bind", "--confirm-exclusive-gpu"]


class ReviewItem(StrictRecord):
    fixture_id: str = Field(pattern=r"^t19-heldout-[1-9][0-9]*$")
    arm: Literal["baseline", "adapter"]
    answer: str = Field(max_length=20000, repr=False)


class Submission(StrictRecord):
    nonce: Secret
    action: Literal["SUBMIT", "SKIP", "CANCEL"]
    grades: dict[str, Literal["PASS", "FAIL", "NOT_APPLICABLE"]] | None = None


def checked_grades(submission: Submission, item: dict) -> dict:
    if submission.action != "SUBMIT":
        if submission.grades is not None:
            raise ReviewRejected()
        return {key: "UNGRADED" for key in comparison.DIMENSIONS}
    values = submission.grades
    if values is None or set(values) != set(comparison.DIMENSIONS):
        raise ReviewRejected()
    if (values["factual_correctness"] == "NOT_APPLICABLE" or values["unsupported_claims"] == "NOT_APPLICABLE"
            or (item["category"] == "condition" and values["conditional_reasoning"] == "NOT_APPLICABLE")):
        raise ReviewRejected()
    return dict(values)


class AdapterSession(ReviewSession):
    """Reuse credentials/capabilities/lifecycle; accept only the ten fixed held-out IDs."""
    def __init__(self, passphrase, port=8765, idle_timeout=600):
        super().__init__(passphrase, port, idle_timeout)
        self.lookup = {item["id"]: item for item in ex.load_splits()["heldout"]}
        self.data_sha = ex.dataset_hash()
        self.decisions = []

    def begin_worker(self, precision, pilot=False):
        if precision not in ("baseline", "adapter") or pilot:
            raise ReviewRejected()
        return super().begin_worker(precision, False)

    def review(self, item: ReviewItem, key: str):
        import hmac
        with self._condition:
            if (not self._worker_key or not hmac.compare_digest(key, self._worker_key)
                    or item.arm != self._precision or item.fixture_id not in self.lookup or self._waiting):
                raise ReviewRejected()
            if self.stopped:
                raise ReviewStopped(self.stopped)
            if ex.dataset_hash() != self.data_sha:
                raise ReviewRejected()
            self._pending, self._nonce = item, secrets.token_hex(32)
            self._decision, self._waiting = None, True
            deadline = monotonic() + self.idle_timeout
            try:
                while self._decision is None:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        self.stopped = "review_timeout"
                        raise ReviewStopped("review_timeout")
                    self._condition.wait(remaining)
                return self._decision
            finally:
                self._pending = self._nonce = self._decision = None
                self._waiting = False
                self._condition.notify_all()

    def current(self):
        with self._condition:
            if self._pending is None:
                return {"state": "stopped" if self.stopped else "waiting"}
            pending = self._pending
            item = self.lookup[pending.fixture_id]
            state, selected = ex.citation(pending.answer, item)
            claimed = re.match(r"Source: (S[1-9][0-9]*)\r?\n", pending.answer.strip())
            return dict(state="review", nonce=self._nonce, arm=pending.arm, fixture_id=item["id"],
                        category=item["category"], question=item["question"], answer=pending.answer,
                        reference=item["answer"], required=item["required"], prohibited=item["forbidden"],
                        expected_abstention=item["category"] == "missing",
                        evidence=[dict(source_id=f"S{i}", text=text) for i, text in enumerate(item["passages"], 1)],
                        selected_source=f"S{selected}" if selected else None,
                        claimed_source=claimed[1] if claimed else None,
                        automated_format=state == "abstained" or bool(re.fullmatch(r"Source: S[1-9][0-9]*\r?\nAnswer: [^\r\n]+", pending.answer.strip())),
                        automated_citation=state)

    def submit(self, submission: Submission):
        import hmac
        with self._condition:
            if self._pending is None or not self._nonce or not hmac.compare_digest(submission.nonce, self._nonce):
                raise ReviewRejected()
            grades = checked_grades(submission, self.lookup[self._pending.fixture_id])
            self.decisions.append(dict(arm=self._pending.arm, fixture_id=self._pending.fixture_id,
                                       action=submission.action, grades=dict(grades)))
            if submission.action == "CANCEL":
                self.stopped = "review_cancelled"
            self._pending = self._nonce = None
            self._decision = dict(action=submission.action, grades=grades, reason=self.stopped)
            self._condition.notify_all()
            return {"status": "recorded"}


class AdapterReviewer:
    def __init__(self, channel: WorkerChannel, arm: str, client=None):
        self.channel, self.arm = channel, arm
        self.client = client or httpx.Client(trust_env=False)

    def grade(self, item, answer):
        request = ReviewItem(fixture_id=item["id"], arm=self.arm, answer=answer)
        try:
            response = self.client.post(f"http://127.0.0.1:{self.channel.port}/worker/review",
                                        headers={"X-Worker-Key": self.channel.key}, content=request.model_dump_json(),
                                        timeout=self.channel.idle_timeout + 10)
            if response.status_code != 200:
                raise ReviewStopped("review_unavailable")
            decision = response.json()
            if decision.get("reason"):
                raise ReviewStopped(decision["reason"] if decision["reason"] in {"review_cancelled", "review_timeout"} else "review_unavailable")
            submitted = Submission(nonce="0" * 64, action=decision["action"],
                                   grades=decision["grades"] if decision["action"] == "SUBMIT" else None)
            return checked_grades(submitted, item)
        except ReviewStopped:
            raise
        except Exception:
            raise ReviewStopped("review_unavailable") from None

    def close(self):
        self.client.close()


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Private held-out review</title>
<style nonce="__CSP_NONCE__">body{font:16px system-ui;max-width:1000px;margin:2rem auto;padding:1rem}
pre{white-space:pre-wrap;background:#f3f4f6;padding:1rem}fieldset{margin:1rem 0}button,input{padding:.6rem;margin:.3rem}</style></head><body>
<h1>Private synthetic held-out review</h1><p>New deterministic rerun: original answers were discarded. Review each output independently.
Do not copy, export, screenshot, or save content. Use private browsing without extensions.</p>
<form id="login" method="post" action="/login"><label>Temporary passphrase <input id="password" type="password" autocomplete="off" maxlength="256"></label><button id="sign-in" type="submit" disabled>Sign in</button></form>
<noscript>review_login_script_unavailable: JavaScript is required for secure sign-in.</noscript>
<p id="status">review_login_initializing: If this remains visible, reload with JavaScript enabled.</p><section id="item"></section><section id="grades"></section>
<button id="submit" hidden>Submit three grades</button><button id="skip" hidden>Skip: leave ungraded</button>
<button id="cancel" hidden>Cancel remaining review</button><button id="next" hidden>Next output</button>
<script nonce="__CSP_NONCE__">
const csrf='__CSRF_TOKEN__';const logged=__AUTHENTICATED__;let current=null,timer=null;
const el=id=>document.getElementById(id);const dims=['factual_correctness','conditional_reasoning','unsupported_claims'];
function clear(){current=null;el('item').replaceChildren();el('grades').replaceChildren();for(const id of ['submit','skip','cancel'])el(id).hidden=true;}
function text(label,value){const h=document.createElement('h2');h.textContent=label;const p=document.createElement('pre');p.textContent=typeof value==='string'?value:JSON.stringify(value,null,2);el('item').append(h,p);}
async function send(path,data){return fetch(path,{method:'POST',credentials:'same-origin',cache:'no-store',headers:{'Content-Type':'application/json','X-CSRF-Token':csrf},body:JSON.stringify(data)});}
async function load(){try{const r=await fetch('/item',{cache:'no-store'});if(!r.ok)throw Error();const x=await r.json();clear();
if(x.state!=='review'){el('status').textContent=x.state==='stopped'?'Review stopped.':'Waiting for the next output.';if(x.state!=='stopped')timer=setTimeout(load,1500);return;}
current=x;el('status').textContent='Choose each grade. No answer is preselected.';
text('Identity',{arm:x.arm,fixture:x.fixture_id});text('Question',x.question);text('Source mapping and synthetic evidence',x.evidence);
text('Actual model output — do not repair it',x.answer);text('Claimed / valid selected source',{claimed:x.claimed_source,valid:x.selected_source});
text('Independent reference answer — authored before inference',x.reference);text('Required claims and conditions',x.required);text('Prohibited additions',x.prohibited);
text('Automated citation/format status (not a factual judgment)',{response_format_valid:x.automated_format,citation_identity:x.automated_citation});
text('How to grade','Factual correctness: does the response agree with the reference and evidence? Accept equivalent wording. A correct-looking citation is not proof.\nConditions: preserve every limit and qualification, such as both required documents or a deadline.\nUnsupported additions: check every extra assertion against the selected cited passage, not a distracting passage. PASS means no unsupported additions. If no valid source is identifiable, do not assume one; use FAIL or SKIP if uncertain.\nAbstention: appropriate when the evidence lacks the requested fact; inappropriate when the reference can be answered. Missing information never proves a guessed fact. Honest abstention has no factual additions.\nExample: a rule permitting entry with a dated permit does not justify unconditional entry (missing condition), a five-minute admission guarantee (unsupported addition), or refusing to answer the stated permit rule (incorrect abstention).\nGrade content separately from formatting: a factually right answer can still fail automated citation/format checks. No exact-match score or model support verdict determines your grade.');
const descriptions={factual_correctness:'Factual correctness, including correct versus incorrect abstention',conditional_reasoning:'Condition preservation',unsupported_claims:'Absence of unsupported additions'};
for(const name of dims){const f=document.createElement('fieldset'),legend=document.createElement('legend');legend.textContent=descriptions[name];f.append(legend);
const choices=[['PASS',name==='unsupported_claims'?'No unsupported additions':'Correct / preserved'],['FAIL',name==='unsupported_claims'?'Contains unsupported additions':'Incorrect / omitted or changed']];
if(name==='conditional_reasoning'&&x.category!=='condition')choices.push(['NOT_APPLICABLE','No condition to assess']);
for(const [value,label] of choices){const l=document.createElement('label'),input=document.createElement('input');input.type='radio';input.name=name;input.value=value;l.append(input,document.createTextNode(label));f.append(l);}el('grades').append(f);}
for(const id of ['submit','skip','cancel'])el(id).hidden=false;timer=setTimeout(monitor,1500);
}catch{clear();el('status').textContent='Connection unavailable. Reload before the idle deadline.';}}
async function monitor(){if(!current)return;const nonce=current.nonce;try{const r=await fetch('/state',{cache:'no-store'});if(!r.ok)throw Error();const x=await r.json();if(!current||nonce!==current.nonce)return;if(x.nonce!==nonce){clear();el('status').textContent='Item expired or stopped.';return;}timer=setTimeout(monitor,1500);}catch{clear();el('status').textContent='Connection lost. Reload to resume.';}}
async function grade(action){if(!current)return;let grades=null;if(action==='SUBMIT'){grades={};for(const name of dims){const choice=document.querySelector('input[name="'+name+'"]:checked');if(!choice){el('status').textContent='Select all three grades or SKIP.';return;}grades[name]=choice.value;}}
if(timer)clearTimeout(timer);const nonce=current.nonce;for(const id of ['submit','skip','cancel'])el(id).disabled=true;
try{const r=await send('/grade',{nonce,action,grades});clear();el('status').textContent=r.ok?'Decision recorded privately.':'Submission rejected; reload, never reuse an old nonce.';el('next').hidden=!r.ok||action==='CANCEL';}catch{clear();el('status').textContent='Submission uncertain. Reload; never reuse a nonce.';}finally{for(const id of ['submit','skip','cancel'])el(id).disabled=false;}}
el('submit').onclick=()=>grade('SUBMIT');el('skip').onclick=()=>grade('SKIP');el('cancel').onclick=()=>grade('CANCEL');
const loginMessages={review_login_host_rejected:'Use exactly http://127.0.0.1:8765/.',review_login_origin_rejected:'Reload the localhost sign-in page.',review_login_fetch_site_rejected:'Open the localhost page directly.',review_login_session_or_csrf_rejected:'Reload to obtain a fresh sign-in session; allow local session cookies.',review_login_payload_invalid:'Reload the sign-in page.',review_login_verification_failed:'Sign-in verification unavailable.',review_login_rejected:'Passphrase rejected or attempt limit reached.',review_login_request_failed:'Sign-in request failed.'};
el('next').onclick=()=>{el('next').hidden=true;load();};el('login').onsubmit=async event=>{event.preventDefault();const passphrase=el('password').value;el('password').value='';try{const r=await send('/login',{passphrase});const result=await r.json();if(r.ok&&result.status==='ok'&&result.category==='review_login_authenticated')location.reload();else{const code=Object.hasOwn(loginMessages,result.category)?result.category:'review_login_response_invalid';el('status').textContent=code+': '+(loginMessages[code]||'Unexpected sign-in response. Reload.');}}catch{el('status').textContent='review_login_unavailable: Connection unavailable. Reload before the idle deadline.';}};
el('login').hidden=logged;el('sign-in').disabled=false;el('status').textContent=logged?'Loading review dashboard.':'Enter the temporary passphrase for this review launch.';if(logged)load();window.addEventListener('pagehide',()=>{if(timer)clearTimeout(timer);clear();el('password').value='';});
</script></body></html>"""


def app(session):
    return create_review_app(session, page_template=PAGE, submission_model=Submission, request_model=ReviewItem)


def check_compose(configuration):
    """Normalize only verified GPU-review differences, then reuse the strict gateway checker."""
    from agentic_llm_research_assistant.evaluation import browser_smoke as smoke
    config = copy.deepcopy(configuration)
    service = config["services"]["review"]
    if set(config["services"]) != {"review", "gateway"} or service["command"] != COMMAND:
        raise ValueError("Unexpected review command")
    if any(config["services"][name]["image"] != IMAGE for name in ("review", "gateway")):
        raise ValueError("Immutable training image required")
    gpu = {"resources": {"reservations": {"devices": [{"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}]}}}
    # Compose renders an unset placement policy as {}. It adds no constraints;
    # normalize only this exact empty object before enforcing the full policy.
    deploy = service.get("deploy")
    if isinstance(deploy, dict) and deploy.get("placement") == {}:
        deploy.pop("placement")
    if service.get("deploy") != gpu:
        raise ValueError("Unexpected GPU reservation")
    environment = {"PYTHONPATH": "/app/src", "PYTHONDONTWRITEBYTECODE": "1", "HF_HOME": "/app/hf_cache",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                   "PDF_QA_TRACE": "0", "PDF_QA_TIMING": "0"}
    if service.get("environment") != environment or service.get("runtime") not in (None, "runc", "nvidia"):
        raise ValueError("Unexpected runtime environment")
    if config.get("volumes") != {"model_cache": {"external": True, "name": "pdf-research-assistant_model_cache"}}:
        raise ValueError("Unexpected cache volume")
    mounts = service["volumes"]
    expected = {"/app/src", "/app/scripts", "/app/hf_cache", "/app/adapters/final", "/app/prior-comparison.json", "/app/outputs",
                "/app/compose.adapter-review.yaml"}
    if len(mounts) != 7 or {m["target"] for m in mounts} != expected:
        raise ValueError("Unexpected mounts")
    sources = {}
    for mount in mounts:
        target = mount["target"]
        if target == "/app/hf_cache":
            if mount["type"] != "volume" or mount["source"] != "model_cache" or mount.get("read_only") is not True:
                raise ValueError("Cache must remain read-only")
            continue
        if (mount["type"] != "bind" or mount.get("bind", {}).get("create_host_path") is not False
                or bool(mount.get("read_only", False)) != (target != "/app/outputs")):
            raise ValueError("Unexpected mount permissions")
        sources[target] = Path(mount["source"]).resolve()
    if (sources["/app/src"] != (ex.ROOT / "src").resolve() or sources["/app/scripts"] != (ex.ROOT / "scripts").resolve()
            or sources["/app/compose.adapter-review.yaml"] != (ex.ROOT / "compose.adapter-review.yaml").resolve()
            or not sources["/app/adapters/final"].is_relative_to(ex.ROOT / "adapters")
            or sources["/app/adapters/final"].name != "final"
            or not sources["/app/prior-comparison.json"].is_relative_to(ex.ROOT / "outputs")
            or sources["/app/prior-comparison.json"].name != "comparison.json"
            or not sources["/app/outputs"].is_relative_to(ex.ROOT / "outputs")
            or not re.fullmatch(r"adapter-human-review-[0-9a-f]{32}", sources["/app/outputs"].name)
            or sources["/app/prior-comparison.json"].is_relative_to(sources["/app/outputs"])):
        raise ValueError("Project-only fresh paths required")
    if service["environment"].get("HF_HOME") != "/app/hf_cache":
        raise ValueError("Unexpected model cache configuration")
    service.pop("deploy")
    service.update(command=smoke.COMMAND, runtime="runc")
    service["environment"].update(HF_HOME="/tmp/empty-hf-cache", CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void")
    service["volumes"] = [m for m in mounts if m["target"] in {"/app/src", "/app/scripts"}]
    config.pop("volumes")
    for name in ("review", "gateway"):
        config["services"][name]["image"] = smoke.IMAGE
    smoke.check_config(config, ex.ROOT)


def review_fingerprint():
    paths = [Path(__file__), ex.ROOT / "scripts/review_adapter.py", Path(__file__).with_name("review_server.py"),
             Path(__file__).with_name("human_review.py"), ex.ROOT / "compose.adapter-review.yaml"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def worker(payload):
    channel = WorkerChannel.model_validate(payload["channel"])
    settings = ex.Settings(**payload["settings"])
    arm = payload["arm"]
    reviewer = AdapterReviewer(channel, arm)
    completed = []
    original = comparison.score
    def score(item, answer, grades=None):
        row = original(item, answer, reviewer.grade(item, answer))
        completed.append(row)
        return row
    before = review_fingerprint()
    comparison.score = score
    try:
        result = comparison.worker(settings, arm, Path(payload["adapter"]))
        if review_fingerprint() != before:
            raise ValueError("Review source changed")
        return {**result, "review_sha256": before}
    except ReviewStopped as exc:
        return dict(arm=arm, status="cancelled", reason=exc.reason, records=completed, review_sha256=before)
    except Exception:
        return dict(arm=arm, status="error", reason="worker_failed", records=completed, review_sha256=before)
    finally:
        comparison.score = original
        reviewer.close()
