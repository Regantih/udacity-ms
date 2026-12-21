"""
Local OpenAI-compatible mock server used ONLY for offline testing.

It implements the two endpoints the project needs:
    POST /v1/chat/completions   (LLM: SQL generation, tool routing, synthesis, RAG answers)
    POST /v1/embeddings         (deterministic hashed bag-of-words vectors)

It lets the whole pipeline (LlamaIndex -> OpenAI client -> HTTP) run without a real
OPENAI_API_KEY.  Nothing here is used when you run against Vocareum/OpenAI: simply do not
set OPENAI_API_BASE to the mock URL.

Usage (tests do this through conftest.py):
    server, url = start_mock_server()          # url looks like http://127.0.0.1:PORT/v1
    os.environ["OPENAI_API_BASE"] = url
    os.environ["OPENAI_API_KEY"] = "mock-key-not-real"
"""

import base64
import hashlib
import json
import math
import re
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EMBED_DIM = 256


def embed_text(text: str):
    """Deterministic hashed bag-of-words embedding (L2 normalised)."""
    vec = [0.0] * EMBED_DIM
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        vec[h % EMBED_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class MockState:
    """Mutable behaviour switches + request log shared with the tests."""

    def __init__(self):
        self.requests = []            # (path, summary)
        self.bad_sql_once = False     # first SQL generation returns invalid SQL (tests retry logic)
        self.fail_routing = False     # routing answer is garbage (tests keyword fallback)
        self.fail_chat = False        # every chat call returns HTTP 500
        self.models_seen = set()
        self.api_keys_seen = set()
        self.lock = threading.Lock()


def _sql_for(question: str, retry: bool, state: MockState) -> str:
    q = question.lower()
    if state.bad_sql_once and not retry:
        state.bad_sql_once = False
        return "SELECT nonexistent_column FROM customers_typo"
    if "how many customers" in q and "investment profile" in q:
        return "SELECT investment_profile, COUNT(*) AS customer_count FROM customers GROUP BY investment_profile"
    if "how many customers" in q:
        return "SELECT COUNT(*) AS customer_count FROM customers"
    if "average portfolio value" in q:
        return ("SELECT investment_profile, COUNT(*) AS customer_count, AVG(total_portfolio_value) AS avg_portfolio_value "
                "FROM customers GROUP BY investment_profile")
    if "top 5 customers" in q:
        return ("SELECT c.first_name, c.last_name, c.total_portfolio_value, ph.symbol, ph.shares, ph.current_value "
                "FROM customers c JOIN portfolio_holdings ph ON c.id = ph.customer_id "
                "ORDER BY c.total_portfolio_value DESC LIMIT 5")
    if "names and emails" in q or "emails" in q:
        return ("SELECT c.first_name, c.last_name, c.email, c.phone, ph.shares FROM customers c "
                "JOIN portfolio_holdings ph ON c.id = ph.customer_id WHERE ph.symbol = 'AAPL'")
    if "tesla" in q and ("customer" in q or "hold" in q):
        return ("SELECT c.id, ph.symbol, ph.shares, ph.purchase_price, ph.current_value "
                "FROM customers c JOIN portfolio_holdings ph ON c.id = ph.customer_id WHERE ph.symbol = 'TSLA'")
    if "apple" in q and ("customer" in q or "own" in q):
        return ("SELECT c.id, c.investment_profile, ph.shares, ph.current_value FROM customers c "
                "JOIN portfolio_holdings ph ON c.id = ph.customer_id WHERE ph.symbol = 'AAPL'")
    if "without customer details" in q or "portfolio values" in q:
        return "SELECT investment_profile, total_portfolio_value FROM customers"
    if "all customers" in q:
        return "SELECT * FROM customers"
    return "SELECT * FROM customers LIMIT 5"


def _route(prompt: str, state: MockState) -> str:
    if state.fail_routing:
        return "I think you should look at everything, honestly."
    tools = {name: int(idx) for idx, name in re.findall(r"^(\d+)\. (\w+):", prompt, re.M)}
    query = prompt.split("USER QUERY:", 1)[1].split("Respond with ONLY", 1)[0].lower()
    chosen = []
    def add(name):
        if name in tools and tools[name] not in chosen:
            chosen.append(tools[name])
    docs = any(k in query for k in ("10-k", "segment", "risk factor", "revenue source", "business", "supply chain"))
    for sym, words in (("AAPL", ("apple",)), ("GOOGL", ("google", "alphabet")), ("TSLA", ("tesla",))):
        if docs and any(w in query for w in words):
            add(f"{sym}_10k_filing_tool")
    if any(k in query for k in ("customer", "portfolio", "holding", "our ", "database", "who own")):
        add("database_query_tool")
    if any(k in query for k in ("stock price", "current stock", "trading volume", "price", "performance")):
        add("finance_market_search_tool")
    return json.dumps(sorted(chosen))


def chat_answer(messages, state: MockState) -> str:
    text = "\n\n".join(str(m.get("content", "")) for m in messages)
    if "routing component" in text:
        return _route(text, state)
    if "expert SQLite analyst" in text:
        question = text.split("QUESTION:", 1)[1].split("SQL:", 1)[0].strip()
        retry = "YOUR PREVIOUS ATTEMPT FAILED" in text
        sql = _sql_for(question, retry, state)
        return "~~~sql\n" + sql + ";\n~~~".replace("~", chr(96))   # markdown fenced, like real LLMs
    if "senior financial analyst" in text:
        sources = re.findall(r"=== SOURCE: (\w+) ===", text)
        return "MOCK SYNTHESIS combining sources: " + ", ".join(sources)
    if "Context information is below" in text or "Context information" in text:
        ctx = text.split("Context information is below.", 1)[-1][:300].replace("\n", " ")
        return "MOCK 10-K ANSWER based on retrieved context: " + ctx
    return "MOCK RESPONSE"


class Handler(BaseHTTPRequestHandler):
    state: MockState = None

    def log_message(self, *args):  # silence
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        state = self.state
        with state.lock:
            auth = self.headers.get("Authorization", "")
            state.api_keys_seen.add(auth)
            state.models_seen.add(data.get("model"))
            state.requests.append((self.path, data.get("model")))
        if self.path.endswith("/chat/completions"):
            if state.fail_chat:
                return self._send(500, {"error": {"message": "mock failure", "type": "server_error"}})
            content = chat_answer(data.get("messages", []), state)
            return self._send(200, {
                "id": "chatcmpl-mock", "object": "chat.completion", "created": int(time.time()),
                "model": data.get("model", "mock"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        if self.path.endswith("/embeddings"):
            inputs = data.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            out = []
            for i, text in enumerate(inputs):
                vec = embed_text(text if isinstance(text, str) else str(text))
                if data.get("encoding_format") == "base64":
                    vec = base64.b64encode(struct.pack("<%df" % len(vec), *vec)).decode()
                out.append({"object": "embedding", "index": i, "embedding": vec})
            return self._send(200, {"object": "list", "data": out, "model": data.get("model", "mock"),
                                    "usage": {"prompt_tokens": 1, "total_tokens": 1}})
        return self._send(404, {"error": {"message": "unknown endpoint " + self.path}})


def start_mock_server(port: int = 0):
    """Start the mock server on a background thread. Returns (server, base_url, state)."""
    state = MockState()
    handler = type("BoundHandler", (Handler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1", state


if __name__ == "__main__":  # python tests/mock_openai_server.py [port]
    import sys
    srv, url, _ = start_mock_server(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
    print("Mock OpenAI server listening on", url)
    threading.Event().wait()
