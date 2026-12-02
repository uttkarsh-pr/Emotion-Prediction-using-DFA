"""
app.py - Web server for the Emotion Predictor.

Uses ONLY Python's standard library (http.server), so there is nothing to
install. Run with:  python app.py   ->   http://127.0.0.1:5000
"""

import html
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from emotions import MAX_INPUT_CHARS, analyze_text, get_emotion_list

HOST = "127.0.0.1"
PORT = 5001
MAX_BODY_BYTES = 64 * 1024   # reject absurdly large requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(BASE_DIR, "templates", "index.html")
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Only these file types can be served from the static folder.
STATIC_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}


# ---------------------------------------------------------------------- #
# Page rendering
# ---------------------------------------------------------------------- #
def render_index():
    """Fill the placeholders in templates/index.html and return the HTML bytes."""
    emotions = get_emotion_list()

    # Emotion colours come from emotions.py so there is one source of truth.
    css_vars = "\n".join(
        "--c-%s: %s;" % (e["key"], html.escape(e["color"])) for e in emotions
    )
    legend = "\n".join(
        '<li><span class="swatch" style="background: var(--c-%s)"></span>%s</li>'
        % (e["key"], html.escape(e["label"]))
        for e in emotions
    )

    with open(TEMPLATE_PATH, encoding="utf-8") as template_file:
        page = template_file.read()
    page = page.replace("{{ css_vars }}", css_vars)
    page = page.replace("{{ legend }}", legend)
    page = page.replace("{{ max_chars }}", str(MAX_INPUT_CHARS))
    return page.encode("utf-8")


# ---------------------------------------------------------------------- #
# API logic (kept separate from HTTP so it is easy to test)
# ---------------------------------------------------------------------- #
def handle_analyze(raw_body):
    """Validate a request body and return (status_code, response_dict)."""
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        payload = None

    if not isinstance(payload, dict):
        return 400, {"error": 'Request body must be JSON like {"text": "..."}.'}

    text = payload.get("text")
    if not isinstance(text, str):
        return 400, {"error": "The 'text' field must be a string."}
    if not text.strip():
        return 400, {"error": "Please enter a sentence or short paragraph to analyze."}
    if len(text) > MAX_INPUT_CHARS:
        return 400, {"error": "Text is too long. Please keep it under %d characters." % MAX_INPUT_CHARS}

    return 200, analyze_text(text)


# ---------------------------------------------------------------------- #
# HTTP handler
# ---------------------------------------------------------------------- #
class RequestHandler(BaseHTTPRequestHandler):
    server_version = "EmotionPredictor"

    # -- helpers ---------------------------------------------------------
    def _send(self, status, body, content_type, extra_headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8", extra_headers)

    def _path(self):
        return self.path.split("?", 1)[0].split("#", 1)[0]

    # -- GET -------------------------------------------------------------
    def do_GET(self):
        path = self._path()
        if path == "/":
            self._send(200, render_index(), "text/html; charset=utf-8")
        elif path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
        elif path == "/api/analyze":
            self._send_json(405, {"error": "Method not allowed."}, {"Allow": "POST"})
        else:
            self._send_json(404, {"error": "Not found."})

    def _serve_static(self, name):
        extension = os.path.splitext(name)[1].lower()
        # Plain file names only: no folders, no "..", no odd characters.
        if (
            not name
            or "/" in name or "\\" in name or ".." in name
            or extension not in STATIC_TYPES
        ):
            self._send_json(404, {"error": "Not found."})
            return
        file_path = os.path.join(STATIC_DIR, name)
        if not os.path.isfile(file_path):
            self._send_json(404, {"error": "Not found."})
            return
        with open(file_path, "rb") as static_file:
            self._send(200, static_file.read(), STATIC_TYPES[extension])

    # -- POST ------------------------------------------------------------
    def do_POST(self):
        if self._path() != "/api/analyze":
            self._send_json(404, {"error": "Not found."})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length < 0:
            self._send_json(400, {"error": "Invalid Content-Length."})
            return
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            self._send_json(413, {"error": "Request is too large."})
            return

        status, payload = handle_analyze(self.rfile.read(length))
        self._send_json(status, payload)


def create_server(host=HOST, port=PORT):
    """Create (but do not start) the HTTP server. port=0 picks any free port."""
    return ThreadingHTTPServer((host, port), RequestHandler)


def main():
    try:
        server = create_server()
    except OSError:
        print("Could not start: port %d is already in use." % PORT)
        print("Close the other program using it (or an earlier copy of this one) and try again.")
        return

    url = "http://%s:%d" % (HOST, PORT)
    print("Emotion Predictor is running at %s" % url)
    print("Press Ctrl+C to stop.")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()  # open the browser for you
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
