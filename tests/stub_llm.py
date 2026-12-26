"""A local HTTP server that speaks the providers' wire formats.

It lets the real client libraries run without a key or a network. The "model"
behind it is a few lines of string matching, not a language model: it copies
the sentence from the supplied context that shares most words with the
question. That is enough to test the plumbing (did the right text reach the
prompt, was usage recorded), and says nothing about answer quality.

Run it on its own to click through the app without a key:

    python -m tests.stub_llm --port 8099
"""

import argparse
import hashlib
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NOT_FOUND = "I couldn't find this in the course materials."
STOPWORDS = set(
    "a an and are about as at be by can do does for from how i in is it its many me "
    "much my of on or that the their there this to was what when where which who why "
    "will with you your".split()
)


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def embed(text: str, dimensions: int) -> list[float]:
    """Bag of words hashed into a unit vector: shared words mean similarity."""
    vector = [0.0] * dimensions
    for word in words(text):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % dimensions] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def reply_to(prompt: str) -> str:
    """Answer the prompts this app sends."""
    if "Standalone question:" in prompt:
        # Follow-up: put the previous question's words in front of the new one.
        history, _, rest = prompt.partition("Follow Up Input:")
        previous = re.findall(r"Human: (.*)", history)[-1]
        return f"{previous} {rest.partition('Standalone question:')[0].strip()}"
    if "alternative phrasings" in prompt:
        question = prompt.partition("Original question:")[2].split("\n")[0].strip()
        return f"1. {question} explained\n- {question} definition\n{question} rule"
    if "Provide your score as a JSON object" in prompt:
        return '{"score": 0.8, "reasoning": "stub"}'

    context = prompt.partition("Context from course materials:")[2]
    context, _, question = context.partition("Student's Question:")
    asked = set(words(question.partition("Helpful Answer:")[0]))
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n", context) if s.strip()]
    best = max(sentences, key=lambda s: len(asked & set(words(s))), default="")
    return best if asked & set(words(best)) else NOT_FOUND


def usage_for(prompt: str, reply: str) -> tuple[int, int]:
    """Deterministic counts so tests can check them exactly."""
    return len(prompt.split()), len(reply.split())


class Handler(BaseHTTPRequestHandler):
    server: "StubServer"

    def log_message(self, *args):
        pass

    def _send(self, body: dict, status: int = 200, content_type="application/json"):
        data = json.dumps(body).encode() + b"\n"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": m} for m in self.server.ollama_models]})
        else:
            self._send({"error": f"no route {self.path}"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append((self.path, request))
        if self.server.fail_with:
            self._send({"error": {"message": "stub failure"}}, self.server.fail_with)
            return
        for suffix, route in ROUTES.items():
            if self.path.split("?")[0].endswith(suffix):
                self._send(route(self.server, request))
                return
        self._send({"error": f"no route {self.path}"}, 404)


def _chat_text(messages: list[dict]) -> str:
    parts = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = "".join(block.get("text", "") for block in content)
        parts.append(content)
    return "\n".join(parts)


def openai_chat(server, request):
    prompt = _chat_text(request["messages"])
    reply = server.reply(prompt)
    read, wrote = usage_for(prompt, reply)
    body = {
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "created": 0,
        "model": request["model"],
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": reply},
            }
        ],
    }
    if server.report_usage:
        body["usage"] = {
            "prompt_tokens": read,
            "completion_tokens": wrote,
            "total_tokens": read + wrote,
        }
    return body


def openai_embeddings(server, request):
    # The client library sends token ids, not text; ids work as words too.
    inputs = request["input"]
    size = request.get("dimensions", 1536)
    vectors = [
        embed(i if isinstance(i, str) else " ".join(map(str, i)), size) for i in inputs
    ]
    return {
        "object": "list",
        "model": request["model"],
        "data": [
            {"object": "embedding", "index": n, "embedding": v}
            for n, v in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }


def anthropic_messages(server, request):
    prompt = _chat_text(request["messages"])
    reply = server.reply(prompt)
    read, wrote = usage_for(prompt, reply)
    return {
        "id": "msg_stub",
        "type": "message",
        "role": "assistant",
        "model": request["model"],
        "content": [{"type": "text", "text": reply}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": read, "output_tokens": wrote},
    }


def gemini_generate(server, request):
    prompt = "\n".join(
        part.get("text", "") for c in request["contents"] for part in c["parts"]
    )
    reply = server.reply(prompt)
    read, wrote = usage_for(prompt, reply)
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": reply}]},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": read,
            "candidatesTokenCount": wrote,
            "totalTokenCount": read + wrote,
        },
    }


def cohere_chat(server, request):
    prompt = _chat_text(request["messages"])
    reply = server.reply(prompt)
    read, wrote = usage_for(prompt, reply)
    return {
        "id": "stub",
        "finish_reason": "COMPLETE",
        "message": {"role": "assistant", "content": [{"type": "text", "text": reply}]},
        "usage": {
            "billed_units": {"input_tokens": read, "output_tokens": wrote},
            "tokens": {"input_tokens": read, "output_tokens": wrote},
        },
    }


def cohere_embed(server, request):
    vectors = [embed(t, 1024) for t in request["texts"]]
    return {
        "id": "stub",
        "response_type": "embeddings_by_type",
        "embeddings": {"float": vectors},
        "texts": request["texts"],
    }


def ollama_chat(server, request):
    prompt = _chat_text(request["messages"])
    reply = server.reply(prompt)
    read, wrote = usage_for(prompt, reply)
    return {
        "model": request["model"],
        "created_at": "2026-01-01T00:00:00Z",
        "message": {"role": "assistant", "content": reply},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": read,
        "eval_count": wrote,
    }


def ollama_embed(server, request):
    inputs = request["input"]
    inputs = [inputs] if isinstance(inputs, str) else inputs
    return {"model": request["model"], "embeddings": [embed(t, 768) for t in inputs]}


ROUTES = {
    "/chat/completions": openai_chat,
    "/embeddings": openai_embeddings,
    "/v1/messages": anthropic_messages,
    ":generateContent": gemini_generate,
    "/v2/chat": cohere_chat,
    "/v1/embed": cohere_embed,
    "/api/chat": ollama_chat,
    "/api/embed": ollama_embed,
}


class StubServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 0):
        super().__init__(("127.0.0.1", port), Handler)
        self.requests: list[tuple[str, dict]] = []
        self.reply = reply_to
        self.report_usage = True
        self.fail_with: int | None = None
        self.ollama_models = ["llama3.1:8b", "nomic-embed-text", "my-course-model"]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def env(self) -> dict[str, str]:
        """Settings that point every client library at this server."""
        return {
            "OPENAI_API_KEY": "stub",
            "OPENAI_API_BASE": f"{self.url}/v1",
            "ANTHROPIC_API_KEY": "stub",
            "ANTHROPIC_API_URL": self.url,
            "GOOGLE_API_KEY": "stub",
            "GOOGLE_GEMINI_BASE_URL": self.url,
            "COHERE_API_KEY": "stub",
            "CO_API_URL": self.url,
            "OLLAMA_BASE_URL": self.url,
        }

    def prompts(self) -> list[str]:
        """The text of every chat request so far."""
        return [
            json.dumps(r) for p, r in self.requests if "embed" not in p.split("/")[-1]
        ]

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.shutdown()
        self.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8099)
    stub = StubServer(parser.parse_args().port)
    for name, value in stub.env().items():
        print(f"export {name}={value}")
    stub.serve_forever()
