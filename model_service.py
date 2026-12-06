"""Lab 5, Task 1: your trained model as a small local web service.

Run:  python model_service.py        (it serves on http://127.0.0.1:8600)
Stop: Ctrl+C

Leave it running in its own terminal. n8n calls it once per ticket.

It needs model.joblib in this folder. That is the model you trained in Lab 4:
copy it here from your Week 3 folder. If you do not have one, download
train_model.py and history.csv from Week 3 into this folder and run
train_model.py. It takes under a second.

Two addresses:
  GET  /health    answers {"status": "ok"}, to check the service is up
  POST /classify  send    {"subject": "...", "body": "..."}
                  answers {"predicted_team": "IT", "confidence": 0.93}

The reply says predicted_team, not team, on purpose. The ticket file already
has a column called team, the answer key. If the model's guess used the same
name, it would overwrite the answer key the moment n8n joined the two.

You do not need to read the rest of this file to do the lab. It uses Python's
built-in web server, so nothing extra has to be installed.
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib

PORT = 8600
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "model.joblib")

if not os.path.exists(MODEL_FILE):
    sys.exit("\nmodel.joblib is not in this folder.\n"
             "  Copy it from your Lab 4 folder, or put train_model.py and\n"
             "  history.csv from Week 3 here and run:  python train_model.py\n")

model = joblib.load(MODEL_FILE)


class Handler(BaseHTTPRequestHandler):

    def reply(self, code, payload):
        """Send one JSON answer back to whoever asked."""
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"status": "ok"})
        else:
            self.reply(404, {"error": "unknown address, try /health"})

    def do_POST(self):
        if self.path != "/classify":
            self.reply(404, {"error": "unknown address, try /classify"})
            return

        # Read the request and turn it back into a Python dictionary.
        try:
            length = int(self.headers.get("Content-Length", 0))
            ticket = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            self.reply(400, {"error": "send JSON with a subject and a body"})
            return

        text = str(ticket.get("subject", "")) + " " + str(ticket.get("body", ""))
        # An empty ticket still gets an answer: the model's best guess, at
        # whatever low confidence that deserves. Refusing it here would make
        # the ticket vanish from the workflow, and a ticket may never vanish.

        # Same two calls as in Lab 4: the team, and how sure the model is.
        predicted_team = model.predict([text])[0]
        confidence = model.predict_proba([text]).max()
        self.reply(200, {"predicted_team": str(predicted_team),
                         "confidence": round(float(confidence), 3)})

    def log_message(self, fmt, *args):
        # One short line per request, instead of the default long one.
        print(f"{self.command} {self.path} -> {args[1]}")


class Server(ThreadingHTTPServer):
    # n8n sends every ticket at once, not one after another. A plain server
    # answers one request at a time and turns most of a 139-ticket burst away,
    # which n8n reports as ECONNRESET. This one answers them side by side, and
    # lets up to 512 wait at the door instead of the default 5.
    request_queue_size = 512
    daemon_threads = True


print(f"Aurora model service on http://127.0.0.1:{PORT}   (Ctrl+C stops it)")
Server(("127.0.0.1", PORT), Handler).serve_forever()
