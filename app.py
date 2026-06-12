import os

os.environ["STREAMLIT_SERVER_PORT"] = os.getenv("STREAMLIT_SERVER_PORT", "7860")

from app.engine import init, model_ready, collection, embedder, rag_engine
from app.ingest import ingest_pdf

init()

import ui.streamlit_app
