import os

os.environ["STREAMLIT_SERVER_PORT"] = os.getenv("STREAMLIT_SERVER_PORT", "7860")

from app.engine import init

init()

from ui.streamlit_app import main
main()
