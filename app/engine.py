import threading
from chromadb import PersistentClient
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from app.config import settings
from app.rag import RAGEngine

collection = None
embedder = None
rag_engine = None
chroma_client = None
model_ready = threading.Event()

_inited = False

def init():
    global collection, chroma_client, _inited
    if _inited:
        return
    _inited = True
    chroma_client = PersistentClient(path=settings.chroma_path)
    collection = chroma_client.get_or_create_collection(
        name="docchat",
        metadata={"hnsw:space": "cosine"},
    )
    def _load():
        global embedder, rag_engine
        try:
            embedder = ONNXMiniLM_L6_V2()
            rag_engine = RAGEngine(collection, embedder)
            model_ready.set()
        except Exception:
            import traceback, sys
            print("MODEL LOAD ERROR:", traceback.format_exc(), flush=True)
    threading.Thread(target=_load, daemon=True).start()


def cleanup():
    if chroma_client:
        chroma_client._system.stop()
