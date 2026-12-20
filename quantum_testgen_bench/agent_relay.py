"""Job-scoped, loopback-only Chat Completions relay and opt-in CLI adapters."""
import ast
import hashlib
import json
import secrets
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from token_guard import AccountingError


class SuiteSnapshots:
    """Observe the workspace between agent turns. Never run or rank candidate tests."""
    def __init__(self, archive=None):
        self.archive = archive
        self.workspace = None
        self.read_current = None
        self.latest = ""
        self.records = []

    def capture(self):
        if self.read_current is not None:
            self.observe(self.read_current())
            return
        if self.workspace is None:
            return
        root = self.workspace
        target = root / "test_generated.py"
        if not target.exists():
            target = next(iter(sorted(root.glob("test_*.py"))), target)
        try:
            if not target.is_file() or target.is_symlink() or target.resolve().parent != root.resolve():
                return
            if target.stat().st_size > 2_000_000:
                return
            src = target.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError, ValueError):
            return
        self.observe(src, target.name)

    def observe(self, src, name="test_generated.py"):
        if not src or len(src.encode()) > 2_000_000:
            return
        try:
            tree = ast.parse(src)
            if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and n.name.startswith("test") for n in ast.walk(tree)):
                return
            compile(tree, "<snapshot>", "exec")
        except (OSError, SyntaxError, UnicodeError, ValueError, RecursionError):
            return
        if self.latest != src:
            if self.archive is not None:
                self.archive.save(src)
            self.latest = src
            self.records.append(dict(name=name, sha256=hashlib.sha256(src.encode()).hexdigest()))


def provider(url, key):
    import requests
    if url.rstrip("/") != "https://api.chat.csu.edu.cn/v1" or not key:
        raise ValueError("CSU endpoint and credential required")

    def send(body):
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(url.rstrip("/") + "/chat/completions", json=body,
                                    headers={"Authorization": "Bearer " + key},
                                    allow_redirects=False, timeout=(10, 180))
            if response.status_code != 200:
                raise AccountingError(f"upstream HTTP {response.status_code}")
            return response.content
    return send


def usage_for(raw, stream):
    if not stream:
        return json.loads(raw).get("usage")
    chunks = [line[5:].strip() for line in raw.splitlines() if line.startswith(b"data:")]
    if not chunks or chunks[-1] != b"[DONE]":
        raise AccountingError("incomplete stream")
    reports = [obj["usage"] for obj in map(json.loads, chunks[:-1]) if obj.get("usage")]
    if len(reports) != 1:
        raise AccountingError("expected one final usage report")
    return reports[0]


@contextmanager
def relay(guard, model, send, snapshots=None, journal=None, *, protocol="chat"):
    routes = {"chat": "/v1/chat/completions", "messages": "/v1/messages", "responses": "/v1/responses"}
    if protocol not in routes:
        raise ValueError("unknown agent protocol")
    adapted = protocol != "chat"
    if adapted:
        from cli_protocols import translate, events
    token = secrets.token_hex(32)
    lock = threading.Lock()
    failures = []
    translations = []

    def record(stage, usage=None):
        if journal is None:
            return
        from exp2_run_store import atomic_json, atomic_text
        if snapshots and snapshots.latest:
            atomic_text(journal.with_suffix(".snapshot.py"), snapshots.latest)
        measured = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                    if isinstance(usage, dict) and type(usage.get(k)) is int}
        atomic_json(journal, dict(stage=stage, limit=guard.limit, charged=guard.used,
                    protocol=protocol, adapted=adapted, translations=translations,
                    observed_total=guard.observed_total, violations=guard.violations,
                    estimator=guard.estimator, events=guard.events, pending=guard.pending,
                    observed=measured, failures=failures, snapshots=snapshots.records if snapshots else []))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body=b'{"error":{"message":"request rejected"}}', stream=False):
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                self.connection.settimeout(15)
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4000000:
                    return self.reply(413)
                # Drain the bounded body before replying. Closing with unread data
                # can reset loopback connections on Windows even on a 401/404.
                payload = self.rfile.read(size)
                if self.path != routes[protocol] and not (
                    protocol == "messages" and self.path == "/v1/messages?beta=true"
                ):
                    return self.reply(404)
                authorized = secrets.compare_digest(self.headers.get("Authorization", "").encode(),
                                                     ("Bearer " + token).encode())
                if protocol == "messages":
                    authorized |= secrets.compare_digest(self.headers.get("x-api-key", "").encode(), token.encode())
                if not authorized:
                    return self.reply(401)
                body = json.loads(payload)
                if body.get("n", 1) != 1:
                    return self.reply(400)
                if adapted:
                    client_model = body.get("model")
                    if not isinstance(client_model, str) or not client_model:
                        return self.reply(400)
                    original = body
                    body = translate(protocol, original, model)
                    advertised = [t.get("name") or t.get("type") for t in original.get("tools", [])]
                    forwarded = [t["function"]["name"] for t in body.get("tools", [])]
                    metadata = dict(client_model=client_model, upstream_model=model,
                                    forwarded_tools=forwarded, omitted_tools=[t for t in advertised if t not in forwarded])
                if body.get("model") != model or not isinstance(body.get("messages"), list):
                    return self.reply(400)
                cap = body.pop("max_completion_tokens", body.get("max_tokens", 16384))
                if type(cap) is not int or cap < 1:
                    return self.reply(400)
                body["max_tokens"] = cap
                stream = bool(body.get("stream"))
                if stream:
                    body["stream_options"] = {"include_usage": True}
            except (ValueError, AttributeError, OSError, KeyError, TypeError, RecursionError):
                return self.reply(400)
            with lock:
                if failures:
                    return self.reply(503)
                stage, usage = "admission", None
                try:
                    if adapted:
                        translations.append(metadata)
                    if snapshots is not None:
                        snapshots.capture()
                    if not guard.admit(body):
                        record("blocked")
                        return self.reply(402)
                    stage = "upstream"
                    record("reserved")
                    raw = send(body)
                    stage = "usage"
                    usage = usage_for(raw, stream)
                    guard.settle(usage)
                    if stream:
                        for line in raw.splitlines():
                            if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                                guard.note_finish(json.loads(line[5:]))
                    else:
                        guard.note_finish(json.loads(raw))
                    record("charged", usage)
                    if adapted:
                        stage = "translation"
                        raw = events(protocol, raw, client_model, tools=body.get("tools", []))
                except Exception as exc:
                    failures.append(str(exc) if isinstance(exc, AccountingError) else type(exc).__name__)
                    record(stage + "_error", usage)
                    return self.reply(502)
            self.reply(200, raw, stream or adapted)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, token
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        if not failures:
            record("blocked" if guard.stopped else "closed")
    if failures:
        raise AccountingError(failures[0])
    if not guard.events:
        raise AccountingError("agent never reached the relay")
