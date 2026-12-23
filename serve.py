"""Static server without caching: python3 serve.py [port]"""

import functools
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


class Server(ThreadingHTTPServer):
    # The default of 5 turns some of the page's requests away.
    request_queue_size = 128


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
handler = functools.partial(Handler, directory=Path(__file__).parent)
Server(("127.0.0.1", port), handler).serve_forever()
