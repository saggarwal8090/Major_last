"""Serve the UI and model on one free loopback port."""
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from inference.main import app as api, health_check

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/api", api)
app.mount("/", StaticFiles(directory=Path(__file__).parent / "frontend/dist-local", html=True))


def open_when_ready(server, url):
    while not server.started:
        time.sleep(0.2)
    print("Open " + url, flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)


if __name__ == "__main__":
    print("Loading the trained model...", flush=True)
    if not health_check()["ready"]:
        raise SystemExit("Model checkpoint unavailable")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port))
        url = f"http://127.0.0.1:{port}/"
        threading.Thread(target=open_when_ready, args=(server, url), daemon=True).start()
        server.run(sockets=[sock])
