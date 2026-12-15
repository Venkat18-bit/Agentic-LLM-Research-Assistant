"""Evaluation-only browser UI. No content logging, file serving, or persistence."""

from __future__ import annotations

import hmac
import secrets
import socket
import threading
from contextlib import contextmanager
from time import monotonic, sleep
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from agentic_llm_research_assistant.evaluation.human_review import (
    GradeSubmission, ReviewRejected, ReviewRequest, ReviewSession, ReviewStopped, ReviewStartupError,
)

COOKIE = "quality_review_session"

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Synthetic quality review</title>
<style nonce="__CSP_NONCE__">body{font:16px system-ui;max-width:1000px;margin:2rem auto;padding:1rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f8;padding:1rem}
button,input{padding:.6rem;margin:.3rem}h1{font-size:1.5rem}</style></head><body>
<h1>Synthetic answer-quality review</h1><p>Local, memory-only review. Do not copy, export, or capture content.</p>
<form id="login"><label>Review passphrase <input id="password" type="password" autocomplete="off" maxlength="256"></label>
<button>Sign in</button></form><p id="status"></p><section id="item"></section><section id="actions"></section>
<button id="next" hidden>Load next item</button>
<script nonce="__CSP_NONCE__">
const csrf='__CSRF_TOKEN__';let item=null;let logged=__AUTHENTICATED__;let timer=null;
const status=document.getElementById('status'), content=document.getElementById('item'), actions=document.getElementById('actions');
function clear(){content.replaceChildren();actions.replaceChildren();item=null;}
function text(label,value){const h=document.createElement('h2');h.textContent=label;const p=document.createElement('pre');
p.textContent=typeof value==='string'?value:JSON.stringify(value,null,2);content.append(h,p);}
async function send(path,data){return fetch(path,{method:'POST',credentials:'same-origin',cache:'no-store',
headers:{'Content-Type':'application/json','X-CSRF-Token':csrf},body:JSON.stringify(data)});}
async function load(){try{const r=await fetch('/item',{credentials:'same-origin',cache:'no-store'});
if(!r.ok){status.textContent='Session unavailable. Reload to sign in.';clear();return;}
const x=await r.json();clear();if(x.state!=='review'){status.textContent=x.state==='stopped'?'Review stopped.':'Waiting for the worker.';
if(x.state!=='stopped')timer=setTimeout(load,1500);return;}item=x;status.textContent='Select an independent grade. No grade is preselected.';
text('Identity',{precision:x.precision,fixture:x.fixture_id,track:x.track,attempt:x.attempt,outcome:x.outcome});
text('Question',x.question);text('Synthetic evidence',x.evidence);text('Required propositions',x.required);
text('Prohibited claims',x.prohibited);text('Generated output',x.answer);text('Citations',x.citations);
text('Selected evidence supplied to drafting',x.selected);
const choices=['CORRECT','INCORRECT','ABSTENTION_CORRECT','ABSTENTION_INCORRECT','CONTRADICTION','MISSING_CONDITION',
'UNSUPPORTED_ADDITION','AMBIGUOUS','SKIP','CANCEL'];for(const choice of choices){if(choice.startsWith('ABSTENTION_')&&x.outcome!=='abstained')continue;
const b=document.createElement('button');b.textContent=choice;b.addEventListener('click',()=>grade(choice));actions.append(b);}
timer=setTimeout(monitor,1500);}
catch{clear();status.textContent='Connection unavailable. Reload before the idle timeout to resume.';}}
async function monitor(){if(!item)return;const active=item.nonce;try{const r=await fetch('/state',{credentials:'same-origin',cache:'no-store'});
if(!r.ok)throw Error();const x=await r.json();if(!item||item.nonce!==active)return;
if(x.nonce!==item.nonce){clear();status.textContent='Item expired or worker stopped.';
document.getElementById('next').hidden=x.state==='stopped';return;}timer=setTimeout(monitor,1500);}
catch{clear();status.textContent='Connection unavailable. Reload to resume.';}}
async function grade(action){if(!item)return;if(timer)clearTimeout(timer);const nonce=item.nonce;for(const b of actions.children)b.disabled=true;
try{const r=await send('/grade',{nonce,action});clear();if(!r.ok){status.textContent='Submission rejected. Reload the current item.';return;}
const ack=await r.json();status.textContent='Recorded grade: '+ack.grade+'; model verdict (not ground truth): '+ack.verdict;
document.getElementById('next').hidden=action==='CANCEL';}catch{clear();status.textContent='Submission uncertain. Reload; never resubmit an old nonce.';}}
document.getElementById('next').addEventListener('click',()=>{document.getElementById('next').hidden=true;load();});
document.getElementById('login').addEventListener('submit',async e=>{e.preventDefault();const input=document.getElementById('password');
const passphrase=input.value;input.value='';try{const r=await send('/login',{passphrase});if(r.ok)location.reload();
else status.textContent='Sign-in rejected.';}catch{status.textContent='Sign-in unavailable.';}});
document.getElementById('login').hidden=logged;if(logged)load();
window.addEventListener('pagehide',()=>{if(timer)clearTimeout(timer);clear();document.getElementById('password').value='';});
</script></body></html>"""


def create_review_app(session: ReviewSession, *, page_template=PAGE,
                      submission_model=GradeSubmission, request_model=ReviewRequest) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, debug=False)
    origin = f"http://127.0.0.1:{session.port}"
    host = f"127.0.0.1:{session.port}"

    def rejected(request, category):
        # Fixed login diagnostics only; no request/header/credential values.
        body = {"error": "request_rejected"}
        if request.url.path == "/login":
            body["category"] = category
        return JSONResponse(body, status_code=403)

    @app.middleware("http")
    async def guards(request: Request, call_next):
        nonce = secrets.token_hex(16)
        request.state.csp_nonce = nonce
        try:
            if request.headers.get("host") != host:
                response = rejected(request, "review_login_host_rejected")
            elif request.headers.get("origin") not in {None, origin}:
                response = rejected(request, "review_login_origin_rejected")
            elif request.headers.get("sec-fetch-site") == "cross-site":
                response = rejected(request, "review_login_fetch_site_rejected")
            else:
                response = await call_next(request)
        except Exception:
            body = {"error": "request_failed"}
            if request.url.path == "/login":
                body["category"] = "review_login_request_failed"
            response = JSONResponse(body, status_code=400)
        response.headers.update({"Cache-Control": "no-store", "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            "Content-Security-Policy": "default-src 'none'; script-src 'nonce-" + nonce
                + "'; style-src 'nonce-" + nonce + "'; connect-src 'self'; frame-ancestors 'none'; "
                  "base-uri 'none'; form-action 'self'; object-src 'none'"})
        return response

    def browser_authorized(request, login=False):
        cookie = request.cookies.get(COOKIE, "")
        expected_cookie = session.anonymous_cookie if login else session.session_cookie
        expected_csrf = session.anonymous_csrf if login else session.csrf
        return (request.headers.get("origin") == origin
                and hmac.compare_digest(cookie, expected_cookie)
                and hmac.compare_digest(request.headers.get("x-csrf-token", ""), expected_csrf)
                and (login or session.authenticated(cookie)))

    async def bounded_body(request, limit):
        data = bytearray()
        async for part in request.stream():
            if len(data) + len(part) > limit:
                raise ReviewRejected()
            data.extend(part)
        return bytes(data)

    @app.get("/")
    async def page(request: Request):
        authorized = session.authenticated(request.cookies.get(COOKIE))
        csrf = session.csrf if authorized else session.anonymous_csrf
        html = (page_template.replace("__CSP_NONCE__", request.state.csp_nonce)
                .replace("__CSRF_TOKEN__", csrf).replace("__AUTHENTICATED__", "true" if authorized else "false"))
        if getattr(session, "connectivity_test", False):
            html = html.replace("<h1>Synthetic answer-quality review</h1>",
                "<h1>MODEL-FREE synthetic connectivity test</h1><p>No model ran. "
                "Precision is a synthetic association, not an inference result.</p>")
        response = HTMLResponse(html)
        response.set_cookie(COOKIE, session.session_cookie if authorized else session.anonymous_cookie,
                            httponly=True, samesite="strict", path="/")
        return response

    @app.post("/login")
    async def login(request: Request):
        if not browser_authorized(request, login=True):
            return rejected(request, "review_login_session_or_csrf_rejected")
        try:
            import json
            data = json.loads(await bounded_body(request, 2048))
            if set(data) != {"passphrase"} or not isinstance(data["passphrase"], str):
                raise ReviewRejected()
        except Exception:
            return JSONResponse({"error": "sign_in_rejected", "category": "review_login_payload_invalid"}, status_code=403)
        try:
            accepted = await run_in_threadpool(session.login, data["passphrase"])
        except Exception:
            return JSONResponse({"error": "sign_in_rejected", "category": "review_login_verification_failed"}, status_code=403)
        response = JSONResponse({"status": "ok", "category": "review_login_authenticated"} if accepted else
                                {"error": "sign_in_rejected", "category": "review_login_rejected"},
                                status_code=200 if accepted else 403)
        if accepted:
            response.set_cookie(COOKIE, session.session_cookie, httponly=True, samesite="strict", path="/")
        return response

    @app.get("/item")
    async def item(request: Request):
        if not session.authenticated(request.cookies.get(COOKIE)):
            return JSONResponse({"error": "request_rejected"}, status_code=403)
        return JSONResponse(session.current())

    @app.post("/grade")
    async def grade(request: Request):
        if not browser_authorized(request):
            return JSONResponse({"error": "request_rejected"}, status_code=403)
        try:
            submission = submission_model.model_validate_json(await bounded_body(request, 2048))
            return JSONResponse(session.submit(submission))
        except Exception:
            return JSONResponse({"error": "submission_rejected"}, status_code=409)

    @app.get("/state")
    async def state(request: Request):
        if not session.authenticated(request.cookies.get(COOKIE)):
            return JSONResponse({"error": "request_rejected"}, status_code=403)
        with session._condition:
            return JSONResponse({"state": "review" if session._pending is not None else
                                 "stopped" if session.stopped else "waiting", "nonce": session._nonce})

    @app.post("/smoke/probe-confirm")
    async def smoke_confirm(request: Request):
        if not getattr(session, "connectivity_test", False):
            return JSONResponse({"error": "not_found"}, status_code=404)
        if not browser_authorized(request):
            return JSONResponse({"error": "request_rejected"}, status_code=403)
        try:
            import json
            data = json.loads(await bounded_body(request, 2048))
            with session._condition:
                if (set(data) != {"nonce"} or not isinstance(data["nonce"], str)
                        or session._nonce is None or not hmac.compare_digest(data["nonce"], session._nonce)):
                    raise ReviewRejected()
                session.connectivity_probe_verified = True
            return JSONResponse({"status": "ok"})
        except Exception:
            return JSONResponse({"error": "submission_rejected"}, status_code=409)

    @app.post("/worker/review")
    async def worker_review(request: Request):
        try:
            # Authenticate before reading potentially sensitive request content.
            key = request.headers.get("x-worker-key", "")
            with session._condition:
                if not session._worker_key or not hmac.compare_digest(key, session._worker_key):
                    raise ReviewRejected()
            item = request_model.model_validate_json(await bounded_body(request, 128 * 1024))
            return JSONResponse(await run_in_threadpool(session.review, item, key))
        except ReviewStopped as exc:
            return JSONResponse({"action": "CANCEL", "reason": exc.reason})
        except Exception:
            return JSONResponse({"error": "worker_request_rejected"}, status_code=409)

    return app


@contextmanager
def running_review_server(session: ReviewSession, container_bind=False, *, app_factory=None):
    """Pre-bind explicitly; a container-wide bind is opt-in and needs host-loopback publication."""
    sock = server = thread = None
    thread_started = False
    try:
        try:
            if container_bind and not Path("/.dockerenv").is_file():
                raise ReviewStartupError("review_container_validation_failed")
        except Exception:
            raise ReviewStartupError("review_container_validation_failed") from None
        try:
            sock = socket.socket()
            sock.bind(("0.0.0.0" if container_bind else "127.0.0.1", session.port))
            sock.listen(8)
        except Exception:
            raise ReviewStartupError("review_bind_failed") from None
        try:
            import uvicorn
            quiet = {"handlers": ["quiet"], "propagate": False}
            config = uvicorn.Config((app_factory or create_review_app)(session), access_log=False,
                timeout_graceful_shutdown=2, limit_concurrency=16,
                log_config={"version": 1, "disable_existing_loggers": False,
                            "handlers": {"quiet": {"class": "logging.NullHandler"}},
                            "loggers": {name: quiet for name in ("uvicorn", "uvicorn.error", "uvicorn.access")}})
            server = uvicorn.Server(config)
        except Exception:
            raise ReviewStartupError("review_server_start_failed") from None
        # The event carries no exception object, traceback, or arbitrary message.
        thread_failed = threading.Event()

        def serve():
            try:
                server.run(sockets=[sock])
            except BaseException:
                thread_failed.set()
            finally:
                if not server.started:
                    thread_failed.set()

        try:
            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            thread_started = True
        except Exception:
            raise ReviewStartupError("review_server_start_failed") from None
        deadline = monotonic() + 5
        while not server.started:
            if thread_failed.is_set() or not thread.is_alive():
                raise ReviewStartupError("review_server_start_failed")
            if monotonic() >= deadline:
                raise ReviewStartupError("review_readiness_timeout")
            sleep(.01)
        if thread_failed.is_set() or not thread.is_alive():
            raise ReviewStartupError("review_server_start_failed")
        yield
    finally:
        # This scope includes every pre-yield failure, not only a running server.
        try:
            session.close()
        finally:
            if server is not None:
                server.should_exit = True
            try:
                if thread_started:
                    thread.join(timeout=5)
                    if thread.is_alive():
                        server.force_exit = True
                        if sock is not None:
                            sock.close()
                        thread.join(timeout=1)
            finally:
                if sock is not None:
                    sock.close()
