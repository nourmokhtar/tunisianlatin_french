# rag_retriever.py
"""
RAG retriever supporting both directions:
- Tunisian (latin/chat) -> English (retrieve english completions)
- English -> Tunisian (retrieve tunisian completions)

Usage:
    from rag_retriever import RAGRetriever
    r = RAGRetriever(
        tun_index_path="tunisian_index.faiss",
        tun_meta_path="tunisian_meta.json",
        eng_index_path="english_index.faiss",
        eng_meta_path="english_meta.json",
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    ctx = r.make_context_tun_to_eng("wja3 fi ma3dti kbira", k=4, min_score=0.35)
    print(ctx)
"""

from typing import List, Dict, Optional
import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class RAGRetriever:
    def __init__(
        self,
        tun_index_path: Optional[str] = "tunisian_index.faiss",
        tun_meta_path: Optional[str] = "tunisian_meta.json",
        eng_index_path: Optional[str] = "english_index.faiss",
        eng_meta_path: Optional[str] = "english_meta.json",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ):
        """
        Initialize retriever. Any of the index/meta pairs can be None if you only need one direction.

        - tun_index_path / tun_meta_path: index over Tunisian phrases (for TUN->ENG retrieval)
        - eng_index_path / eng_meta_path: index over English completions (for ENG->TUN retrieval)
        """
        self.model_name = model_name
        self.device = device

        # load model (kept on CPU by default)
        self.model = SentenceTransformer(model_name, device=device)

        # Tunisian index + meta (tunisian -> english)
        self.tun_index = None
        self.tun_meta = None
        if tun_index_path and os.path.exists(tun_index_path) and tun_meta_path and os.path.exists(tun_meta_path):
            self.tun_index = faiss.read_index(tun_index_path)
            with open(tun_meta_path, "r", encoding="utf-8") as f:
                self.tun_meta = json.load(f)

        # English index + meta (english -> tunisian)
        self.eng_index = None
        self.eng_meta = None
        if eng_index_path and os.path.exists(eng_index_path) and eng_meta_path and os.path.exists(eng_meta_path):
            self.eng_index = faiss.read_index(eng_index_path)
            with open(eng_meta_path, "r", encoding="utf-8") as f:
                self.eng_meta = json.load(f)

    # ---------- low-level embedding helper ----------
    def _embed(self, texts: List[str]) -> np.ndarray:
        """
        Encode and normalize vectors (row-wise). Returns numpy array dtype float32.
        """
        emb = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)
        # normalize rows to unit length for cosine similarity via inner product
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        emb = emb / norms
        return emb.astype("float32")

    # ---------- Tunisian -> English retrieval ----------
    def retrieve_tun_to_eng(self, query: str, k: int = 5, min_score: float = 0.35) -> List[Dict]:
        """
        Given a Tunisian query (latin/chat), return list of best english completions:
        returns list of dicts: {"tunisian":..., "english":..., "score":float}
        """
        if self.tun_index is None or self.tun_meta is None:
            raise RuntimeError("Tunisian index/meta not loaded. Provide tun_index_path and tun_meta_path when constructing RAGRetriever.")

        q_emb = self._embed([query])
        D, I = self.tun_index.search(q_emb, k)
        D = D[0].tolist()
        I = I[0].tolist()

        results = []
        for score, idx in zip(D, I):
            if score < min_score:
                continue
            meta = self.tun_meta[idx]
            # expect meta to have "tunisian" and "english" fields (from corpus.json)
            results.append({
                "tunisian": meta.get("tunisian", ""),
                "english": meta.get("english", ""),
                "score": float(score)
            })
        return results

    def make_context_tun_to_eng(self, query: str, k: int = 2, min_score: float = 0.35) -> str:
        """
        Format retrieved Tunisian->English hits into an examples context string for prompt injection.
        """
        hits = self.retrieve_tun_to_eng(query, k=k, min_score=min_score)
        if not hits:
            return ""
        lines = []
        for h in hits:
            lines.append(f"Tunisian: {h['tunisian']}\nEnglish: {h['english']}")
        return "\n\n".join(lines)

    # ---------- English -> Tunisian retrieval ----------
    def retrieve_eng_to_tun(self, query: str, k: int = 5, min_score: float = 0.35) -> List[Dict]:
        """
        Given an English query, return list of best tunisian phrases:
        returns list of dicts: {"english":..., "tunisian":..., "score":float}
        """
        if self.eng_index is None or self.eng_meta is None:
            raise RuntimeError("English index/meta not loaded. Provide eng_index_path and eng_meta_path when constructing RAGRetriever.")

        q_emb = self._embed([query])
        D, I = self.eng_index.search(q_emb, k)
        D = D[0].tolist()
        I = I[0].tolist()

        results = []
        for score, idx in zip(D, I):
            if score < min_score:
                continue
            meta = self.eng_meta[idx]
            results.append({
                "english": meta.get("english", ""),
                "tunisian": meta.get("tunisian", ""),
                "score": float(score)
            })
        return results

    def make_context_eng_to_tun(self, query: str, k: int = 2, min_score: float = 0.35) -> str:
        """
        Format retrieved English->Tunisian hits into an examples context string for prompt injection.
        """
        hits = self.retrieve_eng_to_tun(query, k=k, min_score=min_score)
        if not hits:
            return ""
        lines = []
        for h in hits:
            lines.append(f"English: {h['english']}\nTunisian: {h['tunisian']}")
        return "\n\n".join(lines)


if __name__ == "__main__":
    # quick demo (will only work if index/meta files are present in cwd)
    print("RAG Retriever demo")
    retriever = RAGRetriever()  # adjust paths if needed

    # demo Tunisian -> English
    try:
        q_tun = "wja3 fi ma3dti kbira"
        print("\nTunisian -> English context:")
        print(retriever.make_context_tun_to_eng(q_tun, k=2, min_score=0.30) or "[no hits]")
    except Exception as e:
        print("Tun->Eng demo error (index not present):", str(e))

    # demo English -> Tunisian
    try:
        q_eng = "severe stomach discomfort"
        print("\nEnglish -> Tunisian context:")
        print(retriever.make_context_eng_to_tun(q_eng, k=2, min_score=0.30) or "[no hits]")
    except Exception as e:
        print("Eng->Tun demo error (index not present):", str(e))
