"""
Mock embedding service for the hybfusion-eval track.

Serves precomputed query embeddings of one or more models so that Elasticsearch's `custom` inference service can embed query
text without calling a model. The embeddings file maps model to query text to vector; the track writes it before starting the
server. Only exact query texts from the file are known; any other input is rejected so that a query never silently receives a
wrong vector. Uses only the standard library, since it runs outside the Rally process.

Request:  POST /embed/<model>  {"input": ["query text", ...]}
Response: {"embeddings": [{"embedding": [float, ...]}, ...]}
"""

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logger = logging.getLogger("mock_embedding_server")

EMBED_PATH_PREFIX = "/embed/"


def make_handler(embeddings):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "queries": {model: len(by_text) for model, by_text in embeddings.items()}})
            else:
                self._send(404, {"error": f"unknown path [{self.path}]"})

        def do_POST(self):
            model = self.path[len(EMBED_PATH_PREFIX) :] if self.path.startswith(EMBED_PATH_PREFIX) else None
            if model not in embeddings:
                self._send(404, {"error": f"unknown path [{self.path}]; models are {sorted(embeddings)}"})
                return
            try:
                inputs = json.loads(self._read_body())["input"]
            except (ValueError, KeyError) as e:
                self._send(400, {"error": f"malformed request: {e}"})
                return
            if isinstance(inputs, str):
                inputs = [inputs]
            by_text = embeddings[model]
            unknown = [text for text in inputs if text not in by_text]
            if unknown:
                logger.warning("No [%s] embedding for input(s): %s", model, unknown)
                self._send(400, {"error": f"no [{model}] embedding for input(s): {unknown}"})
                return
            logger.info("Embedding input(s) with [%s]: %s", model, inputs)
            self._send(200, {"embeddings": [{"embedding": by_text[text]} for text in inputs]})

        def _read_body(self):
            # Elasticsearch's HTTP client sends long bodies (such as long query texts) chunked, without a Content-Length
            if self.headers.get("Transfer-Encoding", "").lower() != "chunked":
                return self.rfile.read(int(self.headers.get("Content-Length", 0)))
            chunks = []
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip(), 16)
                if size == 0:
                    # skip any trailer headers up to the blank line that ends the body
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    return b"".join(chunks)
                chunks.append(self.rfile.read(size))
                self.rfile.readline()

        def _send(self, status, body):
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            # Request outcomes are logged by the handler itself
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings-file", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--log-file")
    args = parser.parse_args()

    logging.basicConfig(filename=args.log_file, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open(args.embeddings_file) as f:
        embeddings = json.load(f)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(embeddings))
    logger.info("Serving query embeddings of models %s on %s:%d", sorted(embeddings), args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
