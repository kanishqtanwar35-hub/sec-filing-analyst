"""Embedding back ends behind LangChain's Embeddings interface.

Default: WordLlama (a small static embedding model distributed on Hugging Face). It loads
in under a second, needs no GPU and embeds thousands of chunks per second, so a 300-page
filing is indexed almost instantly. It is weaker than a transformer encoder; the results
in the README say which model produced them.

Optional: any sentence-transformers model, with `pip install -e ".[st]"`.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-9)).astype("float32")


class WordLlamaEmbeddings(Embeddings):
    name = "wordllama-l2-supercat-256"

    def __init__(self):
        import wordllama
        from wordllama import WordLlama

        try:
            self.model = WordLlama.load()
        except Exception:
            # The package ships its tokenizer config but looks for it in the cache folder.
            # Copy it there so the model loads with no network access.
            src = Path(wordllama.__file__).parent / "tokenizers" / "l2_supercat_tokenizer_config.json"
            dst = Path.home() / ".cache" / "wordllama" / "tokenizers"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
            self.model = WordLlama.load(disable_download=True)

    def embed_array(self, texts: list[str]) -> np.ndarray:
        return _unit(np.asarray(self.model.embed(texts), dtype="float32"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_array(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_array([text])[0].tolist()


class SentenceTransformerEmbeddings(Embeddings):
    """Any sentence-transformers model, e.g. 'sentence-transformers/all-MiniLM-L6-v2'."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_array(self, texts: list[str]) -> np.ndarray:
        return _unit(np.asarray(self.model.encode(texts, batch_size=64, show_progress_bar=False), dtype="float32"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_array(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_array([text])[0].tolist()


def get_embedder(spec: str = "wordllama") -> Embeddings:
    return WordLlamaEmbeddings() if spec == "wordllama" else SentenceTransformerEmbeddings(spec.removeprefix("st:"))
