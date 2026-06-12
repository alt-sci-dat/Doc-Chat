import os, threading, time, urllib.request, urllib.error

os.environ["STREAMLIT_SERVER_PORT"] = os.getenv("STREAMLIT_SERVER_PORT", "7860")

def run_backend():
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, log_level="info")

threading.Thread(target=run_backend, daemon=True).start()

for i in range(60):
    try:
        r = urllib.request.urlopen("http://localhost:8000/health", timeout=2)
        if r.status == 200:
            break
    except Exception:
        pass
    time.sleep(1)

import ui.streamlit_app
