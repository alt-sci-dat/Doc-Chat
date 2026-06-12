import threading
import numpy as np
import hashlib
from chromadb import PersistentClient
from app.config import settings
from app.rag import RAGEngine

collection = None
embedder = None
rag_engine = None
chroma_client = None
model_ready = threading.Event()

_inited = False


class SimpleEmbedder:
    def __init__(self, dim=384):
        self.dim = dim

    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        embeddings = []
        for text in texts:
            vec = np.zeros(self.dim)
            for i in range(len(text) - 2):
                ngram = text[i:i+3]
                h = hashlib.md5(ngram.encode()).digest()
                for j in range(min(4, self.dim)):
                    idx = (h[j] * 4 + j) % self.dim
                    vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec.tolist())
        return np.array(embeddings) if len(embeddings) > 1 else np.array(embeddings[0])


def init():
    global collection, chroma_client, embedder, rag_engine, _inited
    if _inited:
        return
    _inited = True
    chroma_client = PersistentClient(path=settings.chroma_path)
    collection = chroma_client.get_or_create_collection(
        name="docchat",
        metadata={"hnsw:space": "cosine"},
    )
    embedder = SimpleEmbedder()
    rag_engine = RAGEngine(collection, embedder)
    model_ready.set()


def cleanup():
    if chroma_client:
        chroma_client._system.stop()
