"""Model-free HTTP and rendered JavaScript login regressions; no live review access."""
import io
import json
import re
import shutil
import subprocess
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from fastapi.testclient import TestClient

from agentic_llm_research_assistant.evaluation import adapter_review as review
from agentic_llm_research_assistant.evaluation.browser_smoke import security_headers


# Execute the actual rendered handler, using a minimal DOM and private fake transport.
# Input and output are captured pipes, never files or forwarded browser diagnostics.
HARNESS = r"""
const vm=require('node:vm'), fs=require('node:fs');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
const elements=new Map();
function element(){return {value:'',hidden:false,disabled:true,textContent:'',
 replaceChildren(){},append(){}};}
const document={getElementById(id){if(!elements.has(id))elements.set(id,element());return elements.get(id);},
 createElement:element,createTextNode(value){return {textContent:value};}};
let reloaded=false,prevented=false;const requests=[];
const context={document,window:{addEventListener(){}},location:{reload(){reloaded=true;}},
 setTimeout(){return 1;},clearTimeout(){},
 async fetch(path,options){requests.push({path,options});
  if(path==='/item')return {ok:true,async json(){return {state:'waiting'};}};
  if(path!=='/login')throw Error();
  if(input.networkFailure)throw Error();
  return {ok:input.ok,async json(){return input.response;}};
 }};
(async()=>{vm.runInNewContext(input.script,context,{timeout:2000});
 if(input.authenticated){await new Promise(resolve=>setImmediate(resolve));
  if(!document.getElementById('login').hidden||!requests.some(r=>r.path==='/item'))throw Error();
 }else{
  if(document.getElementById('sign-in').disabled)throw Error();
  document.getElementById('password').value='synthetic-login-value';
  await document.getElementById('login').onsubmit({preventDefault(){prevented=true;}});
  const request=requests.find(r=>r.path==='/login');
  if(!prevented||!request||request.options.method!=='POST'||request.options.credentials!=='same-origin'
    ||request.options.cache!=='no-store'||!request.options.headers['X-CSRF-Token']
    ||JSON.parse(request.options.body).passphrase!=='synthetic-login-value'
    ||document.getElementById('password').value!=='')throw Error();
  if(reloaded!==input.expectReload)throw Error();
  if(input.expectedCategory&&!document.getElementById('status').textContent.startsWith(input.expectedCategory+':'))throw Error();
  if(document.getElementById('status').textContent.includes('SYNTHETIC_PRIVATE'))throw Error();
 }
 process.stdout.write(JSON.stringify({category:'adapter_login_javascript_verified',status:'ok'}));
})().catch(()=>{process.stdout.write(JSON.stringify({category:'adapter_login_javascript_failed',status:'error'}));process.exitCode=1;});
"""


class AdapterLoginTests(unittest.TestCase):
    def setUp(self):
        self.session = review.AdapterSession("synthetic-login-passphrase")
        self.client = TestClient(review.app(self.session), base_url="http://127.0.0.1:8765")
        self.addCleanup(self.session.close)
        self.addCleanup(self.client.close)

    def page(self):
        response = self.client.get("/")
        security_headers(response, 200)
        script = re.search(r"<script[^>]*>(.*?)</script>", response.text, re.S)[1]
        csrf = re.search(r"const csrf='([a-f0-9]+)'", response.text)[1]
        return response, script, {"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": csrf}

    def javascript(self, script, **values):
        node = shutil.which("node")
        if not node:
            self.skipTest("Optional existing Node.js executable is unavailable")
        payload = {"script": script, "authenticated": False, "ok": False, "response": {}, "expectReload": False, **values}
        result = subprocess.run([node, "-e", HARNESS], input=json.dumps(payload),
                                capture_output=True, text=True, timeout=10)
        # Deliberately do not echo raw child stderr or input in a failed assertion.
        self.assertEqual(result.returncode, 0, "Rendered login JavaScript failed")
        self.assertEqual(json.loads(result.stdout), {"category": "adapter_login_javascript_verified", "status": "ok"})

    def test_instruction_newlines_remain_escaped_and_form_cannot_silently_get_submit(self):
        page, script, _ = self.page()
        self.assertIn(r"proof.\nConditions:", script)
        self.assertNotIn("proof.\nConditions:", script)
        self.assertIn('method="post" action="/login"', page.text)
        self.assertIn('id="sign-in" type="submit" disabled', page.text)
        self.assertIn("review_login_script_unavailable", page.text)
        self.assertIn("review_login_initializing", page.text)
        password_input = re.search(r'<input id="password"[^>]*>', page.text)[0]
        self.assertNotIn("name=", password_input)  # Never a native URL/form credential field.

    def test_actual_rendered_script_parses_and_original_newline_bug_is_rejected(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Optional existing Node.js executable is unavailable")
        _, script, _ = self.page()
        valid = subprocess.run([node, "--check"], input=script, capture_output=True, text=True, timeout=10)
        self.assertEqual(valid.returncode, 0, "Rendered page JavaScript must parse")
        broken = script.replace(r"proof.\nConditions:", "proof.\nConditions:")
        invalid = subprocess.run([node, "--check"], input=broken, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(invalid.returncode, 0)

    def test_successful_login_sets_session_cookie_and_opens_dashboard(self):
        _, script, headers = self.page()
        response = self.client.post("/login", json={"passphrase": "synthetic-login-passphrase"}, headers=headers)
        security_headers(response, 200)
        self.assertEqual(response.json()["category"], "review_login_authenticated")
        self.assertIn("HttpOnly", response.headers["set-cookie"])
        self.assertIn("SameSite=strict", response.headers["set-cookie"])
        self.javascript(script, ok=True, response=response.json(), expectReload=True)
        page, authenticated_script, _ = self.page()
        self.assertIn("const logged=true", page.text)
        self.javascript(authenticated_script, authenticated=True)
        self.assertEqual(self.client.get("/item").json(), {"state": "waiting"})

    def test_incorrect_password_is_rejected_with_visible_fixed_category(self):
        _, script, headers = self.page()
        response = self.client.post("/login", json={"passphrase": "synthetic-incorrect"}, headers=headers)
        security_headers(response, 403)
        self.assertEqual(response.json()["category"], "review_login_rejected")
        self.assertEqual(self.client.get("/item").status_code, 403)
        self.javascript(script, response=response.json(), expectedCategory="review_login_rejected")

    def test_guards_have_fixed_private_categories_and_do_not_attempt_password_check(self):
        _, _, headers = self.page()
        cases = (
            ({**headers, "Host": "unexpected.invalid"}, "review_login_host_rejected"),
            ({**headers, "Origin": "http://unexpected.invalid"}, "review_login_origin_rejected"),
            ({**headers, "Sec-Fetch-Site": "cross-site"}, "review_login_fetch_site_rejected"),
            ({**headers, "X-CSRF-Token": "invalid"}, "review_login_session_or_csrf_rejected"),
        )
        with patch.object(self.session, "login") as login, redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            for request_headers, expected in cases:
                response = self.client.post("/login", json={"passphrase": "SYNTHETIC_PRIVATE"}, headers=request_headers)
                security_headers(response, 403)
                self.assertEqual(response.json(), {"error": "request_rejected", "category": expected})
            self.client.cookies.clear()
            response = self.client.post("/login", json={"passphrase": "SYNTHETIC_PRIVATE"}, headers=headers)
            self.assertEqual(response.json()["category"], "review_login_session_or_csrf_rejected")
            login.assert_not_called()
        self.assertEqual(out.getvalue() + err.getvalue(), "")

    def test_bad_payload_and_verification_failure_do_not_expose_secrets(self):
        _, _, headers = self.page()
        response = self.client.post("/login", content="malformed", headers=headers)
        self.assertEqual(response.json()["category"], "review_login_payload_invalid")
        with patch.object(self.session, "login", side_effect=RuntimeError("SYNTHETIC_PRIVATE")):
            response = self.client.post("/login", json={"passphrase": "SYNTHETIC_PRIVATE"}, headers=headers)
        security_headers(response, 403)
        self.assertEqual(response.json(), {"error": "sign_in_rejected", "category": "review_login_verification_failed"})
        self.assertEqual(self.client.get("/item").status_code, 403)

    def test_network_failure_and_unexpected_response_have_safe_visible_diagnostics(self):
        _, script, _ = self.page()
        self.javascript(script, networkFailure=True, expectedCategory="review_login_unavailable")
        self.javascript(script, response={"category": "SYNTHETIC_PRIVATE"}, expectedCategory="review_login_response_invalid")


if __name__ == "__main__":
    unittest.main()
