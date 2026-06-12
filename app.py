import os, subprocess, sys

os.environ["STREAMLIT_SERVER_PORT"] = os.getenv("STREAMLIT_SERVER_PORT", "7860")

subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

import time, urllib.request, urllib.error
for _ in range(60):
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2)
        break
    except Exception:
        time.sleep(1)

import ui.streamlit_app
