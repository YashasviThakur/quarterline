"""The question app: python -m quarterline.app  ->  http://127.0.0.1:8790"""
import asyncio
import json
import os
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

from . import answer, graph, llm
from .data import ROOT

PAGE = (ROOT / "quarterline" / "page.html")


async def ask(question, arm, split):
    async with graph.connect() as store:
        got = await answer.answer(arm, question, split, 2000, store, model_optional=True)
    got["sources"] = [{k: s.get(k) for k in ("label", "figures", "sentence", "url", "text")}
                      for s in got["sources"]]
    return got


class Handler(BaseHTTPRequestHandler):
    def send(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/":
            return self.send(200, "text/html", PAGE.read_bytes())
        if url.path != "/ask":
            return self.send(404, "text/plain", b"not found")
        args = dict(urllib.parse.parse_qsl(url.query))
        question, arm = args.get("q", "").strip(), args.get("arm", "hybrid")
        if not question or len(question) > 500 or arm not in answer.ARMS:
            return self.send(400, "application/json", b'{"error": "ask a question of up to 500 characters"}')
        try:
            body = asyncio.run(ask(question, arm, os.getenv("QL_SPLIT", "new")))
            self.send(200, "application/json", json.dumps(body).encode())
        except Exception as error:  # the page shows the reason; the server keeps running
            self.log_error("%r", error)
            self.send(500, "application/json", json.dumps({"error": type(error).__name__}).encode())


def main():
    port = int(os.getenv("PORT", "8790"))
    print(f"http://127.0.0.1:{port}  model {llm.MODEL}", flush=True)
    HTTPServer((os.getenv("HOST", "127.0.0.1"), port), Handler).serve_forever()


if __name__ == "__main__":
    main()
