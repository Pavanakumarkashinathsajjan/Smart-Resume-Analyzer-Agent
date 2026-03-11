"""
Tool 2: Embedding Generator
Converts resume text chunks and job description into vector embeddings
using sentence-transformers for semantic similarity computation.
"""

import logging
import numpy as np
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates dense vector embeddings using sentence-transformers.
    Uses the all-MiniLM-L6-v2 model — lightweight, fast, and highly accurate
    for semantic similarity tasks.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        logger.info(f"EmbeddingGenerator initialized with model: {model_name}")

    @property
    def model(self):
        """Lazy-load the model on first use."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                logger.info("Embedding model loaded successfully.")
            except ImportError:
                raise ImportError(
                    "sentence-transformers is not installed. Run: pip install sentence-transformers"
                )
            except Exception as e:
                raise RuntimeError(f"Failed to load embedding model: {e}")
        return self._model

    def encode(self, text: str) -> np.ndarray:
        """
        Encode a single text string into an embedding vector.

        Args:
            text: Text to encode

        Returns:
            numpy array of shape (embedding_dim,)
        """
        if not text or not text.strip():
            logger.warning("Encoding empty text — returning zero vector")
            return np.zeros(384)  # all-MiniLM-L6-v2 dimension

        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        except Exception as e:
            logger.error(f"Encoding failed: {e}")
            return np.zeros(384)

    def encode_chunks(self, chunks: Dict[str, str]) -> Dict[str, np.ndarray]:
        """
        Encode a dictionary of named text chunks into embeddings.
        Used for resume sections (skills, experience, education, etc.)

        Args:
            chunks: Dict mapping section_name -> section_text

        Returns:
            Dict mapping section_name -> embedding_vector
        """
        embeddings = {}
        texts = list(chunks.values())
        names = list(chunks.keys())

        if not texts:
            return embeddings

        try:
            # Batch encode for efficiency
            logger.info(f"Batch encoding {len(texts)} chunks")
            vectors = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            for name, vector in zip(names, vectors):
                embeddings[name] = vector
            logger.info(f"Successfully encoded {len(embeddings)} chunks")
        except Exception as e:
            logger.error(f"Batch encoding failed: {e}. Falling back to individual encoding.")
            for name, text in chunks.items():
                embeddings[name] = self.encode(text)

        return embeddings

    def encode_job_description(self, jd_text: str) -> np.ndarray:
        """
        Encode the full job description into an embedding vector.

        Args:
            jd_text: Job description text

        Returns:
            numpy embedding array
        """
        # Truncate very long JDs
        if len(jd_text) > 3000:
            jd_text = jd_text[:3000]
            logger.info("Job description truncated to 3000 chars for embedding")

        return self.encode(jd_text)
