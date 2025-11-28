import os
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

DOCS_DIR = Path(__file__).parent.parent / "docs"


class Chunk:
    def __init__(self, chunk_id: str, content: str, source: str):
        self.chunk_id = chunk_id
        self.content = content
        self.source = source


class TFIDFRetriever:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = None
        self._load_docs()
    
    def _load_docs(self):
        for filepath in DOCS_DIR.glob("*.md"):
            content = filepath.read_text()
            source = filepath.stem
            paragraphs = content.split("\n\n")
            for i, para in enumerate(paragraphs):
                para = para.strip()
                if para:
                    chunk_id = f"{source}::chunk{i}"
                    self.chunks.append(Chunk(chunk_id, para, source))
        
        if self.chunks:
            texts = [c.content for c in self.chunks]
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
    
    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not self.chunks:
            return []
        
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "chunk_id": self.chunks[idx].chunk_id,
                    "content": self.chunks[idx].content,
                    "source": self.chunks[idx].source,
                    "score": float(scores[idx])
                })
        return results


retriever = TFIDFRetriever()


def retrieve_docs(query: str, top_k: int = 3) -> list[dict]:
    return retriever.retrieve(query, top_k)
