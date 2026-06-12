import os

os.environ["STREAMLIT_SERVER_PORT"] = os.getenv("STREAMLIT_SERVER_PORT", "7860")

from app.main import app, _start_services
from fastapi.testclient import TestClient

_start_services()

client = TestClient(app)

import ui.streamlit_app
