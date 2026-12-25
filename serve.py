"""Static server without caching, with the headers in _headers: python3 serve.py [port]"""

import functools
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).parent
# Only for a single rule, /*.
HEADERS = [line.strip().split(": ", 1) for line in (ROOT / "_headers").read_text().splitlines() if line.startswith("  ")]


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        # selftest.html is not published, and has its script inline.
        for name, value in [] if self.path.startswith("/selftest.html") else HEADERS:
            self.send_header(name, value)
        super().end_headers()


class Server(ThreadingHTTPServer):
    # The default of 5 turns some of the page's requests away.
    request_queue_size = 128


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
handler = functools.partial(Handler, directory=ROOT)
Server(("127.0.0.1", port), handler).serve_forever()
