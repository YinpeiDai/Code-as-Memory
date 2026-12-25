"""A host-side Anthropic-compatible endpoint backed by AWS Bedrock.

RAX reaches its coding agent through a host relay that holds the provider
credential and speaks the Anthropic Messages API to a published endpoint
(``harness/claude_cli/messages_relay.py``). Bedrock is not that endpoint: it
takes SigV4-signed requests on a per-model path and answers streams in the AWS
event-stream framing. This process is the missing endpoint. It listens on the
loopback interface, checks one bearer token, and forwards each call to Bedrock
with the host's own AWS credentials, so the relay keeps its invariant that no
provider credential ever enters the agent's container.

It is operator plumbing, not method design: both baselines run the same pinned
model, and this is only how one of them is able to reach it. ASPIRE drives
Claude Code on the host, where the CLI talks to Bedrock itself and needs none of
this.

The model allowlist is the point of control. Only the models named on the
command line are served, so a session cannot quietly fall back to a cheaper
model for a subagent: an unlisted model is refused with Anthropic's own error
shape rather than silently rewritten.

Run it from the shim environment, which pins the Anthropic SDK whose Bedrock
client performs the request mapping::

    PYTHONPATH=src /scratch/CaM_baselines/tools/shim/.venv/bin/python \
        -m cam_baselines.bedrock_shim --token-file <file> --port 17900
"""
import argparse
import json
import os
import stat
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

#: The pinned coding model. Both baselines run this one model at high effort,
#: including every review-style or background subagent the agent spawns.
DEFAULT_MODELS = ("us.anthropic.claude-opus-5-5",)
MAX_BODY = 256 * 1024 * 1024
REQUEST_TIMEOUT_SECONDS = 1800


def private_text(path):
    """Read a private, owner-only regular file, the way RAX reads a credential."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "r") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError(f"{path} must be a private, owner-readable regular file")
        return stream.read(1 << 20)


def error_body(kind, message):
    return json.dumps({"type": "error", "error": {"type": kind, "message": message}}).encode()


class Usage:
    """Token usage per model, appended for the operator and summarised on exit."""

    def __init__(self, path):
        self.path, self.lock, self.calls = Path(path) if path else None, threading.Lock(), 0
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, model, usage):
        with self.lock:
            self.calls += 1
            if self.path:
                row = {"time": time.time(), "model": model, "usage": usage}
                with open(self.path, "a") as stream:
                    stream.write(json.dumps(row) + "\n")


def handler(client, token, models, usage):
    class Shim(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            """The usage log is the record; the access log would only hold prompts."""

        def reject(self, status, kind, message):
            body = error_body(kind, message)
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            offered = (self.headers.get("authorization") or "").removeprefix("Bearer ").strip()
            return offered == token or (self.headers.get("x-api-key") or "").strip() == token

        def _raw(self):
            """The request body, always read whole: a refusal that leaves bytes in
            the socket would be read as the start of the next keep-alive request."""
            length = int(self.headers.get("content-length") or 0)
            if length <= 0 or length > MAX_BODY:
                return None
            return self.rfile.read(length)

        def _forwarded(self):
            """Everything the caller sent that Bedrock still understands."""
            keep = ("anthropic-beta", "anthropic-version")
            return {name: self.headers[name] for name in keep if self.headers.get(name)}

        def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler's name
            path = self.path.split("?")[0]
            raw = self._raw()
            if not self._authorized():
                return self.reject(401, "authentication_error", "invalid bearer token")
            if path in ("/v1/messages/count_tokens", "/v1/messages/count_tokens?beta=true"):
                # Bedrock has no token-counting route. Claude Code treats the
                # failure as missing information and uses reported usage instead,
                # which is what it does when it talks to Bedrock directly.
                return self.reject(404, "not_found_error", "token counting is not available on Bedrock")
            if path != "/v1/messages":
                return self.reject(404, "not_found_error", f"unknown route {path}")
            if raw is None:
                return self.reject(400, "invalid_request_error", "missing request body")
            try:
                body = json.loads(raw)
            except (ValueError, json.JSONDecodeError):
                return self.reject(400, "invalid_request_error", "malformed request body")
            model = body.get("model")
            if model not in models:
                return self.reject(
                    403, "permission_error",
                    f"model {model!r} is not served here; this study runs {sorted(models)}")
            try:
                if body.get("stream"):
                    return self._stream(body)
                return self._single(body)
            except Exception as error:  # Any provider failure, reported as the provider would.
                status = getattr(error, "status_code", 502)
                detail = getattr(error, "message", None) or str(error)
                return self.reject(status if isinstance(status, int) else 502, "api_error", detail)

        def _single(self, body):
            parsed = client.post(
                "/v1/messages", body=body, cast_to=object,
                options={"headers": self._forwarded(), "timeout": REQUEST_TIMEOUT_SECONDS},
            )
            payload = json.dumps(parsed).encode()
            usage.record(parsed.get("model") or body["model"], parsed.get("usage"))
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _stream(self, body):
            from anthropic import Stream

            stream = client.post(
                "/v1/messages", body=body, cast_to=object, stream=True, stream_cls=Stream[object],
                options={"headers": self._forwarded(), "timeout": REQUEST_TIMEOUT_SECONDS},
            )
            self.send_response(200)
            self.send_header("content-type", "text/event-stream; charset=utf-8")
            self.send_header("cache-control", "no-cache")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            reported = None
            try:
                # The SDK decodes the AWS event-stream framing; the payload inside
                # each frame is the model's own server-sent event, passed on whole.
                for event in stream._iter_events():  # noqa: SLF001 - the SDK's only raw path
                    chunk = f"event: {event.event}\ndata: {event.data}\n\n".encode()
                    self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                    if event.event in ("message_start", "message_delta"):
                        parsed = json.loads(event.data)
                        carrier = parsed.get("message", parsed)
                        reported = carrier.get("usage") or reported
            finally:
                self.wfile.write(b"0\r\n\r\n")
                stream.close()
            usage.record(body["model"], reported)

    return Shim


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=17900, help="Loopback port to listen on")
    parser.add_argument("--token-file", type=Path, required=True,
                        help="Private file holding the bearer token this endpoint accepts")
    parser.add_argument("--region", default=os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION"))
    parser.add_argument("--profile", default=os.environ.get("AWS_PROFILE"))
    parser.add_argument("--model", action="append", default=None,
                        help=f"A model to serve; repeatable. Default: {DEFAULT_MODELS[0]}")
    parser.add_argument("--usage-log", type=Path, help="JSONL of per-call token usage")
    args = parser.parse_args(argv)

    from anthropic import AnthropicBedrock

    token = private_text(args.token_file).strip()
    if not token or any(character.isspace() for character in token):
        raise ValueError("The bearer token must be a single non-empty word")
    models = frozenset(args.model or DEFAULT_MODELS)
    client = AnthropicBedrock(aws_region=args.region, aws_profile=args.profile,
                              timeout=REQUEST_TIMEOUT_SECONDS, max_retries=4)
    usage = Usage(args.usage_log)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(client, token, models, usage))
    server.daemon_threads = True
    print(json.dumps({"listening": f"http://127.0.0.1:{args.port}", "region": args.region,
                      "models": sorted(models)}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(json.dumps({"calls": usage.calls}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
