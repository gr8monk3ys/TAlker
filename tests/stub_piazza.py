"""A local stand-in for Piazza's HTTP API.

The real ``piazza_api`` client logs in, reads and posts against it, so the
tests cover the requests we actually send. The shape of the posts follows what
``piazza_api`` documents and this app reads; it was not recorded from Piazza.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

INSTRUCTOR = "instructor_1"


def question(nr: int, subject: str, content: str, **extra) -> dict:
    return {
        "id": f"cid{nr}",
        "nr": nr,
        "type": "question",
        "status": "active",
        "created": "2026-01-01T00:00:00Z",
        "config": {},
        "children": [],
        "history": [{"subject": subject, "content": content, "uid": "student_1"}],
        **extra,
    }


class Handler(BaseHTTPRequestHandler):
    server: "StubPiazza"

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        result = self.server.handle(request["method"], request["params"])
        if result is None:  # Take the request, then drop the connection.
            self.close_connection = True
            return
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Set-Cookie", "session_id=stub")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class StubPiazza(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, posts: list[dict]):
        super().__init__(("127.0.0.1", 0), Handler)
        self.posts = {post["nr"]: post for post in posts}
        self.written: list[dict] = []
        self.drop_replies = False

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def _find(self, cid) -> dict:
        return next(p for p in self.posts.values() if cid in (p["id"], p["nr"]))

    def handle(self, method: str, params: dict) -> dict | None:
        if method == "user.login":
            return {"result": "OK", "error": None}
        if method == "user_profile.get_profile":
            return {"result": {"user_id": INSTRUCTOR}, "error": None}
        if method == "network.get_my_feed":
            newest_first = sorted(self.posts.values(), key=lambda p: -p["nr"])
            feed = [{"id": p["id"], "nr": p["nr"]} for p in newest_first]
            return {"result": {"feed": feed}, "error": None}
        if method == "network.get_users":
            return {"result": [{"id": i, "name": "Sam"} for i in params["ids"]]}
        if method == "content.get":
            return {"result": self._find(params["cid"]), "error": None}
        if method in ("content.answer", "content.create"):
            self.written.append(params)
            self._find(params["cid"])["children"].append(
                {"type": params["type"], "history": [{"uid": INSTRUCTOR}]}
            )
            return None if self.drop_replies else {"result": {"id": "new"}}
        return {"result": None, "error": f"unknown method {method}"}

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.shutdown()
        self.server_close()
