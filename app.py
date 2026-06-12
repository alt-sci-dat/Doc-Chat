import os

os.environ["STREAMLIT_SERVER_PORT"] = os.getenv("STREAMLIT_SERVER_PORT", "7860")

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

import ui.streamlit_app
