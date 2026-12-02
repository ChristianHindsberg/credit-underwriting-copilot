"""Start Trident Financial: uv run python run_app.py

Runs the FastAPI app (api/main.py) on http://127.0.0.1:8000 and opens it in the browser.
"""

import threading
import webbrowser

import uvicorn

URL = "http://127.0.0.1:8000"

if __name__ == "__main__":
    # Open the browser a moment after the server starts.
    threading.Timer(1.5, webbrowser.open, args=[URL]).start()
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000)
