"""
Local, deterministic mock of the OpenAI chat-completions API.

It lets the whole SWIFTGuard pipeline (and the test-suite) run offline without an
API key.  Two front-ends share one rule-based "model":

* :class:`MockOpenAI` - an in-process drop-in for `openai.OpenAI` (only
  `client.chat.completions.create(...)` is implemented).
* :class:`MockOpenAIServer` - a tiny HTTP server that speaks the
  `/v1/chat/completions` protocol, so the real `openai` SDK can be pointed at it with
  `OPENAI_API_BASE=http://127.0.0.1:<port>/v1` (run it manually with
  `python -m services.mock_openai`).

The mock inspects the system prompt to decide which agent is talking (message
corrector, junior screener, technical analyst, risk assessor, compliance officer,
final reviewer, orchestrator or worker) and answers in the JSON shape that agent's
prompt requests.  Later chain stages read the earlier stages' output out of the
prompt, so prompt-chaining hand-offs really are exercised.
"""

import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

BIC_RE = re.compile(r"^[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}([A-Z0-9]{3})?$")
VALID_CURRENCIES = ("USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "SGD", "HKD")
HIGH_RISK_COUNTRIES = {"IR", "KP", "SY", "MM", "AF", "YE", "CU", "VE", "RU", "BY"}
TEST_PATTERNS = ("TEST", "FAKE", "DEMO")
KEYWORDS = ("urgent", "immediately", "secret", "confidential")
FALLBACK_SENDER_BIC = "CHASUS33XXX"
FALLBACK_RECEIVER_BIC = "DEUTDEFFXXX"


# ----------------------------------------------------------------------------
# prompt parsing helpers
# ----------------------------------------------------------------------------
def _decode_after(text: str, marker: str, opener: str) -> Any:
    """Return the first JSON value that starts with `opener` after `marker` (or None)."""
    idx = text.find(marker) if marker else 0
    if idx < 0:
        return None
    start = text.find(opener, idx + len(marker))
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
        return value
    except ValueError:
        return None


def _messages_from(user: str, marker: str = "") -> List[Dict]:
    """Extract the SWIFT message list embedded in a prompt."""
    value = _decode_after(user, marker, "[")
    return [m for m in value if isinstance(m, dict)] if isinstance(value, list) else []


def _by_id(items: Any, key: str = "message_id") -> Dict[str, Dict]:
    """Index a list of dicts by their message id."""
    if not isinstance(items, list):
        return {}
    return {str(i.get(key)): i for i in items if isinstance(i, dict) and i.get(key) is not None}


def _amount_parts(msg: Dict) -> Tuple[Optional[float], Optional[str]]:
    """Return (numeric amount, currency) from an `amount` string like '100.00 USD'."""
    raw = str(msg.get("amount", "")).strip()
    parts = raw.split()
    value: Optional[float] = None
    try:
        value = float("".join(c for c in parts[0] if c.isdigit() or c == ".")) if parts else None
    except ValueError:
        value = None
    currency = parts[-1] if len(parts) > 1 else msg.get("currency")
    return value, currency


def _country(bic: Any) -> str:
    return str(bic or "")[4:6].upper()


def _signals(msg: Dict) -> List[str]:
    """Rule-based fraud/AML red flags for one message."""
    flags: List[str] = []
    value, _ = _amount_parts(msg)
    bics = f"{msg.get('sender_bic', '')} {msg.get('receiver_bic', '')}".upper()
    if value is not None and value >= 1_000_000:
        flags.append("very high amount")
    elif value is not None and value >= 100_000:
        flags.append("high amount")
    if value and value >= 10_000 and value % 1000 == 0:
        flags.append("round amount")
    if any(p in bics for p in TEST_PATTERNS):
        flags.append("test/fake pattern in BIC")
    if _country(msg.get("sender_bic")) in HIGH_RISK_COUNTRIES or _country(msg.get("receiver_bic")) in HIGH_RISK_COUNTRIES:
        flags.append("high-risk country")
    remittance = str(msg.get("remittance_info") or "").lower()
    if any(k in remittance for k in KEYWORDS):
        flags.append("suspicious remittance keyword")
    if msg.get("fraud_status") == "FRAUDULENT":
        flags.append("flagged fraudulent by parallel agents")
    return flags


def _is_red(flags: List[str]) -> bool:
    return any(f in flags for f in (
        "test/fake pattern in BIC", "high-risk country",
        "suspicious remittance keyword", "flagged fraudulent by parallel agents"))


def _technical_issues(msg: Dict) -> List[str]:
    issues: List[str] = []
    for side in ("sender_bic", "receiver_bic"):
        if not BIC_RE.match(str(msg.get(side, ""))):
            issues.append(f"invalid {side}")
    if len(str(msg.get("reference", ""))) > 16:
        issues.append("reference longer than 16 characters")
    _, currency = _amount_parts(msg)
    if currency not in VALID_CURRENCIES:
        issues.append("unsupported currency")
    if msg.get("validation_status") == "INVALID":
        issues.append("failed evaluator-optimizer validation")
    return issues


# ----------------------------------------------------------------------------
# individual "agents"
# ----------------------------------------------------------------------------
def _repair_bic(bic: Any, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(bic or "")).upper()
    if BIC_RE.match(cleaned):
        return cleaned
    letters = re.sub(r"[^A-Z]", "", cleaned)
    if len(letters) >= 6:
        return letters[:6] + "XXXXX"
    return fallback


def mock_correct_message(msg: Dict, errors: List[str]) -> Dict:
    """Deterministically repair the issues the evaluator can report."""
    fixed = dict(msg)
    if fixed.get("message_type") not in ("MT103", "MT202"):
        fixed["message_type"] = "MT103"
    reference = str(fixed.get("reference") or "").strip()
    if not reference:
        reference = "REF" + re.sub(r"[^A-Za-z0-9]", "", str(fixed.get("message_id", "0")))[:8].upper()
    if len(reference) > 16:
        reference = re.sub(r"[^A-Za-z0-9]", "", reference)[:16]
    fixed["reference"] = reference

    value, currency = _amount_parts(fixed)
    currency = currency if currency in VALID_CURRENCIES else (
        fixed.get("currency") if fixed.get("currency") in VALID_CURRENCIES else "USD")
    if value is None or value < 0.01:
        value = 0.01
    value = min(value, 999999999.99)
    fixed["amount"] = f"{value:.2f} {currency}"
    if "currency" in fixed:
        fixed["currency"] = currency

    fixed["sender_bic"] = _repair_bic(fixed.get("sender_bic"), FALLBACK_SENDER_BIC)
    fixed["receiver_bic"] = _repair_bic(fixed.get("receiver_bic"), FALLBACK_RECEIVER_BIC)
    if fixed["sender_bic"] == fixed["receiver_bic"]:
        fixed["receiver_bic"] = (
            FALLBACK_RECEIVER_BIC if fixed["sender_bic"] != FALLBACK_RECEIVER_BIC else FALLBACK_SENDER_BIC)
    return fixed


def _handle_correction(system: str, user: str) -> Dict:
    message = _decode_after(user, "Original SWIFT Message", "{") or {}
    errors = _decode_after(user, "Validation Errors", "[") or []
    return mock_correct_message(message if isinstance(message, dict) else {}, errors)


def _handle_screening(system: str, user: str) -> Dict:
    results = []
    for msg in _messages_from(user):
        flags = _signals(msg)
        if _is_red(flags):
            level, action = "RED", "Escalate for immediate investigation"
        elif flags:
            level, action = "YELLOW", "Route to analyst review"
        else:
            level, action = "GREEN", "Standard processing"
        results.append({"message_id": msg.get("message_id"), "risk_level": level,
                        "initial_flags": flags, "recommended_action": action})
    counts = {lvl: sum(1 for r in results if r["risk_level"] == lvl) for lvl in ("GREEN", "YELLOW", "RED")}
    return {"screening_results": results,
            "summary": f"Junior analyst screened {len(results)} messages: {counts['GREEN']} green, "
                       f"{counts['YELLOW']} yellow, {counts['RED']} red."}


def _handle_technical(system: str, user: str) -> Dict:
    screening = _by_id((_decode_after(user, "Initial Screening", "{") or {}).get("screening_results"))
    analysis = []
    for msg in _messages_from(user, "Messages"):
        issues = _technical_issues(msg)
        prior = screening.get(str(msg.get("message_id")), {}).get("risk_level", "GREEN")
        adjustment = "increase" if issues or prior == "RED" else ("decrease" if prior == "GREEN" else "maintain")
        analysis.append({
            "message_id": msg.get("message_id"),
            "format_compliance": not issues,
            "bic_validation": {
                "sender": "valid" if BIC_RE.match(str(msg.get("sender_bic", ""))) else "invalid",
                "receiver": "valid" if BIC_RE.match(str(msg.get("receiver_bic", ""))) else "invalid"},
            "technical_issues": issues,
            "prior_screening_level": prior,
            "risk_adjustment": adjustment,
            "technical_score": max(0, 100 - 20 * len(issues)),
        })
    return {"technical_analysis": analysis,
            "technical_summary": f"Reviewed {len(analysis)} messages building on the junior screening; "
                                 f"{sum(1 for a in analysis if a['technical_issues'])} have technical issues."}


def _handle_risk(system: str, user: str) -> Dict:
    scores = []
    for msg in _messages_from(user, "Messages"):
        flags = _signals(msg)
        scores.append({"message_id": msg.get("message_id"),
                       "risk_score": min(100, 15 + 20 * len(flags) + (25 if _is_red(flags) else 0)),
                       "patterns": flags})
    return {"risk_scores": scores,
            "pattern_analysis": f"{sum(1 for s in scores if s['patterns'])} of {len(scores)} messages show risk patterns."}


def _handle_compliance(system: str, user: str) -> Dict:
    chain = _decode_after(user, "Analysis Chain Results", "{") or {}
    screening = _by_id((chain.get("initial_screening") or {}).get("screening_results"))
    technical = _by_id((chain.get("technical_analysis") or {}).get("technical_analysis"))
    risk = _by_id((chain.get("risk_assessment") or {}).get("risk_scores"))
    review = []
    for msg in _messages_from(user, "Messages"):
        mid = str(msg.get("message_id"))
        level = screening.get(mid, {}).get("risk_level", "GREEN")
        adjust = technical.get(mid, {}).get("risk_adjustment", "maintain")
        score = risk.get(mid, {}).get("risk_score", 0)
        sanctions = "potential" if "high-risk country" in _signals(msg) else "clear"
        if level == "RED" or score >= 70 or sanctions == "potential":
            aml = "high"
        elif level == "YELLOW" or adjust == "increase":
            aml = "medium"
        else:
            aml = "low"
        review.append({
            "message_id": msg.get("message_id"), "aml_risk": aml, "sanctions_risk": sanctions,
            "inputs": {"screening_level": level, "technical_adjustment": adjust, "risk_score": score},
            "compliance_issues": _signals(msg),
            "required_actions": {"high": ["File SAR review", "Hold funds"], "medium": ["Enhanced due diligence"],
                                 "low": ["None"]}[aml],
            "compliance_score": {"high": 30, "medium": 65, "low": 95}[aml]})
    return {"compliance_review": review,
            "compliance_summary": f"{sum(1 for r in review if r['aml_risk'] == 'high')} high-risk "
                                  f"of {len(review)} messages after reviewing the full chain.",
            "escalation_required": any(r["aml_risk"] == "high" for r in review)}


def _handle_final(system: str, user: str) -> Dict:
    chain = _decode_after(user, "Complete Analysis Chain", "{") or {}
    compliance = _by_id((chain.get("compliance_review") or {}).get("compliance_review"))
    decisions = []
    for msg in _messages_from(user, "Messages"):
        item = compliance.get(str(msg.get("message_id")), {})
        aml, sanctions = item.get("aml_risk", "low"), item.get("sanctions_risk", "clear")
        if aml == "high" and (sanctions == "potential" or msg.get("fraud_status") == "FRAUDULENT"):
            decision = "REJECT"
        elif aml in ("high", "medium"):
            decision = "HOLD"
        else:
            decision = "APPROVE"
        decisions.append({
            "message_id": msg.get("message_id"), "decision": decision,
            "confidence": {"REJECT": 92, "HOLD": 78, "APPROVE": 90}[decision],
            "key_factors": item.get("compliance_issues", []),
            "justification": f"AML risk {aml}, sanctions {sanctions} per compliance review.",
            "follow_up_required": item.get("required_actions", [])})
    counts = {d: sum(1 for x in decisions if x["decision"] == d) for d in ("APPROVE", "HOLD", "REJECT")}
    overall = "high" if counts["REJECT"] else ("medium" if counts["HOLD"] else "low")
    return {"final_decisions": decisions,
            "batch_summary": {"approved": counts["APPROVE"], "held": counts["HOLD"],
                              "rejected": counts["REJECT"], "overall_risk": overall}}


def _compact(msg: Dict) -> Dict:
    return {k: msg.get(k) for k in ("message_id", "message_type", "amount", "sender_bic", "receiver_bic")}


def _handle_orchestrator(system: str, user: str) -> Dict:
    messages = _messages_from(user, "MESSAGES_JSON")
    ids = [m.get("message_id") for m in messages]
    flagged_ids = [m.get("message_id") for m in messages if _signals(m)]
    flagged = flagged_ids or ids
    large = [m.get("message_id") for m in messages if (_amount_parts(m)[0] or 0) >= 50_000] or ids
    plan = [
        ("fraud_analysis", "Investigate messages carrying red flags", "high", flagged),
        ("compliance_check", "Screen all counterparties for AML / sanctions exposure", "high", ids),
        ("amount_verification", "Verify amounts and currencies of large transfers", "medium", large),
        ("pattern_detection", "Look for batch-level patterns (corridors, currencies)", "medium", ids),
        ("summary_report", "Write the executive summary of the batch", "low", ids),
    ]
    tasks = [{"task_id": f"task_{i:03d}", "type": t, "description": d, "priority": p, "message_ids": mids}
             for i, (t, d, p, mids) in enumerate(plan, 1)]
    return {"analysis": f"Batch of {len(messages)} messages; {len(flagged_ids)} with red flags, "
                        f"{len(large)} large transfers.",
            "task_count": len(tasks), "tasks": tasks}


def _handle_worker(system: str, user: str) -> Dict:
    task_type = (re.search(r"Type:\s*(\w+)", user) or [None, "generic"])[1]
    task_id = (re.search(r"Task ID:\s*([\w\-]+)", user) or [None, None])[1]
    data = _decode_after(user, "DATA_JSON", "{") or {}
    messages = [m for m in data.get("messages", []) if isinstance(m, dict)]
    amounts = [(_amount_parts(m)[0] or 0.0) for m in messages]
    findings: List[Dict] = []
    if task_type == "fraud_analysis":
        for m in messages:
            flags = _signals(m)
            findings.append({"message_id": m.get("message_id"), "red_flags": flags,
                             "verdict": "investigate" if _is_red(flags) else "monitor"})
        summary = f"{sum(1 for f in findings if f['verdict'] == 'investigate')} messages need investigation."
    elif task_type == "compliance_check":
        for m in messages:
            hr = [c for c in (_country(m.get("sender_bic")), _country(m.get("receiver_bic"))) if c in HIGH_RISK_COUNTRIES]
            findings.append({"message_id": m.get("message_id"), "high_risk_countries": hr,
                             "status": "refer to sanctions team" if hr else "clear"})
        summary = f"{sum(1 for f in findings if f['status'] != 'clear')} messages need sanctions referral."
    elif task_type == "amount_verification":
        for m, a in zip(messages, amounts):
            findings.append({"message_id": m.get("message_id"), "amount": m.get("amount"),
                             "within_limits": 0.01 <= a <= 999999999.99})
        summary = f"Total verified value {sum(amounts):,.2f} across {len(messages)} messages."
    elif task_type == "pattern_detection":
        corridors: Dict[str, int] = {}
        for m in messages:
            key = f"{_country(m.get('sender_bic'))}->{_country(m.get('receiver_bic'))}"
            corridors[key] = corridors.get(key, 0) + 1
        findings = [{"corridor": k, "count": v} for k, v in sorted(corridors.items(), key=lambda kv: -kv[1])]
        summary = f"{len(corridors)} distinct payment corridors observed."
    else:
        types: Dict[str, int] = {}
        for m in messages:
            types[str(m.get("message_type"))] = types.get(str(m.get("message_type")), 0) + 1
        findings = [{"message_type": k, "count": v} for k, v in types.items()]
        summary = (f"{len(messages)} messages, total {sum(amounts):,.2f}, "
                   f"largest {max(amounts) if amounts else 0:,.2f}.")
    return {"task_id": task_id, "task_type": task_type, "summary": summary, "findings": findings,
            "risk_level": "high" if any(_is_red(_signals(m)) for m in messages) else "low"}


def _handle_llm_service(kind: str) -> Dict:
    if kind == "review":
        return {"decision": "HOLD", "confidence": 0.8, "reasoning": "Mock review of suspicious transaction",
                "risk_factors": [], "recommended_actions": ["Manual review"]}
    if kind == "benford":
        return {"analysis": "Mock Benford analysis", "significance": "MEDIUM", "recommendations": ["Review outliers"]}
    return {"analysis": "Mock batch analysis", "patterns": [], "recommendations": ["No action"]}


def generate_mock_content(messages: List[Dict]) -> str:
    """Return the JSON string the mock model answers with for a chat request."""
    system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "") or ""
    user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "") or ""
    low = system.lower()

    if user.lstrip().startswith("Execute this task"):
        result = _handle_worker(system, user)
    elif "expert fraud analyst specializing" in low:
        result = _handle_llm_service("review")
    elif "benford" in low:
        result = _handle_llm_service("benford")
    elif "financial crimes investigator" in low:
        result = _handle_llm_service("batch")
    elif "message correction expert" in low or "message validation expert" in low:
        result = _handle_correction(system, user)
    elif "junior" in low or "initial fraud screener" in low:
        result = _handle_screening(system, user)
    elif "technical analyst" in low:
        result = _handle_technical(system, user)
    elif "risk assessment specialist" in low:
        result = _handle_risk(system, user)
    elif "compliance officer" in low:
        result = _handle_compliance(system, user)
    elif "final reviewer" in low:
        result = _handle_final(system, user)
    elif "orchestrator" in low:
        result = _handle_orchestrator(system, user)
    else:
        result = {"result": "ok", "note": "mock response"}
    return json.dumps(result)


# ----------------------------------------------------------------------------
# in-process client
# ----------------------------------------------------------------------------
def _completion(model: Optional[str], content: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="chatcmpl-mock-" + uuid.uuid4().hex[:12], object="chat.completion", created=int(time.time()),
        model=model or "mock-model",
        choices=[SimpleNamespace(index=0, finish_reason="stop",
                                 message=SimpleNamespace(role="assistant", content=content))],
        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0))


class _MockCompletions:
    """Implements `client.chat.completions.create`."""

    def __init__(self, owner: "MockOpenAI"):
        self._owner = owner

    def create(self, model: Optional[str] = None, messages: Optional[List[Dict]] = None, **kwargs: Any):
        owner = self._owner
        with owner._lock:
            owner.calls.append({"model": model, "messages": messages or [], "kwargs": kwargs})
            if owner._failures_left > 0:
                owner._failures_left -= 1
                raise RuntimeError("mock transient API failure")
        return _completion(model, generate_mock_content(messages or []))


class MockOpenAI:
    """Drop-in replacement for `openai.OpenAI` that never touches the network."""

    def __init__(self, fail_first: int = 0, **_ignored: Any):
        self.calls: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._failures_left = fail_first
        self.chat = SimpleNamespace(completions=_MockCompletions(self))


# ----------------------------------------------------------------------------
# HTTP server (works with the real openai SDK)
# ----------------------------------------------------------------------------
class MockOpenAIServer:
    """Minimal `/v1/chat/completions` server on localhost (port 0 = pick a free one)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.requests: List[Dict[str, Any]] = []
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # keep test output quiet
                return

            def _send(self, status: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                if self.path.rstrip("/").endswith("/models"):
                    self._send(200, {"object": "list", "data": [{"id": "mock-model", "object": "model"}]})
                else:
                    self._send(404, {"error": {"message": "not found"}})

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    return self._send(400, {"error": {"message": "invalid JSON"}})
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    return self._send(404, {"error": {"message": "unknown endpoint"}})
                server_ref.requests.append({
                    "path": self.path, "model": body.get("model"),
                    "has_auth": bool(self.headers.get("Authorization")),
                    "response_format": body.get("response_format")})
                content = generate_mock_content(body.get("messages", []))
                self._send(200, {
                    "id": "chatcmpl-mock-" + uuid.uuid4().hex[:12], "object": "chat.completion",
                    "created": int(time.time()), "model": body.get("model", "mock-model"),
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> "MockOpenAIServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=5)

    def __enter__(self) -> "MockOpenAIServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


if __name__ == "__main__":
    srv = MockOpenAIServer(port=8000).start()
    print(f"Mock OpenAI server listening. export OPENAI_API_BASE={srv.base_url} OPENAI_API_KEY=mock")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.stop()
