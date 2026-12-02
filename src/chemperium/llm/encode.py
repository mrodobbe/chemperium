"""Encode text descriptions into fixed-size embeddings using sentence transformers.

This module converts LLM-generated molecular descriptions into dense vectors
suitable as input features for neural networks. The encoding is done offline,
so no LLM is needed at inference time.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class TextEncoder:
    """Encode text descriptions into fixed-size embedding vectors.

    Uses a sentence transformer model to convert text into dense vectors.
    These vectors can be used as additional input features for property
    prediction models (e.g., concatenated with MPNN embeddings or fingerprints).

    Args:
        model_name: Sentence transformer model identifier.
            Common choices:
            - "all-MiniLM-L6-v2" (384-dim, fast)
            - "all-mpnet-base-v2" (768-dim, higher quality)
        device: PyTorch device ("cpu", "cuda", "cuda:0", etc.).
            If None, auto-detects.

    Example:
        >>> encoder = TextEncoder("all-MiniLM-L6-v2")
        >>> embeddings = encoder.encode(["This molecule has an ester group..."])
        >>> embeddings.shape
        (1, 384)
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
    ) -> None:
        """Initialize the sentence-transformer text encoder.

        Args:
            model_name: HuggingFace sentence-transformer model identifier.
                Defaults to ``"all-MiniLM-L6-v2"`` (384-dim, fast).
            device: PyTorch device (e.g. ``"cpu"``, ``"cuda"``,
                ``"cuda:0"``). ``None`` auto-detects.
        """
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(
            "Loaded sentence transformer '%s' (dim=%d)",
            model_name, self.embedding_dim,
        )

    def encode(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode a list of text descriptions into embedding vectors.

        Args:
            texts: List of text descriptions.
            batch_size: Batch size for encoding.
            show_progress: Show progress bar.
            normalize: L2-normalize embeddings (recommended for similarity).

        Returns:
            numpy array of shape (n_texts, embedding_dim).
            Empty descriptions produce zero vectors.
        """
        # Handle empty descriptions gracefully
        non_empty_indices = [i for i, t in enumerate(texts) if t and t.strip()]
        non_empty_texts = [texts[i] for i in non_empty_indices]

        embeddings = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)

        if non_empty_texts:
            encoded = self.model.encode(
                non_empty_texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=normalize,
            )
            for idx, emb in zip(non_empty_indices, encoded):
                embeddings[idx] = emb

        n_empty = len(texts) - len(non_empty_texts)
        if n_empty > 0:
            logger.warning(
                "%d/%d texts were empty and assigned zero vectors",
                n_empty, len(texts),
            )

        return embeddings

    def save_embeddings(
        self,
        embeddings: np.ndarray,
        output_path: str,
    ) -> None:
        """Save embeddings to a .npy file.

        Args:
            embeddings: Embedding array of shape (n, embedding_dim).
            output_path: Path to save the .npy file.
        """
        np.save(output_path, embeddings)
        logger.info("Saved embeddings (%s) to %s", embeddings.shape, output_path)

    @staticmethod
    def load_embeddings(path: str) -> np.ndarray:
        """Load embeddings from a .npy file.

        Args:
            path: Path to the .npy file.

        Returns:
            numpy array of embeddings.
        """
        return np.load(path)
