import threading
from chromadb import PersistentClient
from app.config import settings
from app.rag import RAGEngine

collection = None
embedder = None
rag_engine = None
chroma_client = None
model_ready = threading.Event()


def _load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embed_model)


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
            embedder = _load_embedder()
            rag_engine = RAGEngine(collection, embedder)
            model_ready.set()
        except Exception:
            import traceback, sys
            print("MODEL LOAD ERROR:", traceback.format_exc(), flush=True)
    threading.Thread(target=_load, daemon=True).start()


def cleanup():
    if chroma_client:
        chroma_client._system.stop()
