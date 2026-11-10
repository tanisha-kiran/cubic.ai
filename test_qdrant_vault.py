"""
Test harness for qdrant_vault.py's core logic, using a FAKE embedder instead
of downloading the real sentence-transformers model (this sandbox has no
network access to Hugging Face). This proves the indexing/search MECHANICS
work correctly -- the real embedding model just needs to be swapped in on
your machine, where network access works normally.

The fake embedder is deterministic (same text -> same vector, similar text ->
similar vector via character n-gram hashing) so search results are still
meaningful for testing purposes, not random noise.
"""

import hashlib
import numpy as np


class FakeEmbedder:
    """
    Deterministic substitute for SentenceTransformer, using character n-gram
    hashing instead of a real neural embedding. Same interface (.encode()),
    so it's a drop-in replacement for testing purposes only.
    """
    def __init__(self, dim=384):
        self.dim = dim

    def _text_to_vector(self, text):
        vec = np.zeros(self.dim)
        text = text.lower()
        for i in range(len(text) - 2):
            trigram = text[i:i+3]
            h = int(hashlib.md5(trigram.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def encode(self, texts, show_progress_bar=False):
        if isinstance(texts, str):
            return self._text_to_vector(texts)
        return np.array([self._text_to_vector(t) for t in texts])


def run_test():
    import qdrant_vault

    # Monkey-patch the real embedder with our fake one for this test only
    original_init = qdrant_vault.SovereignVault.__init__

    def patched_init(self):
        print("[TEST MODE] Using FakeEmbedder instead of real sentence-transformers")
        print("[TEST MODE] (no network access in this sandbox -- swap back to the")
        print("[TEST MODE]  real SentenceTransformer on your machine)")
        self.embedder = FakeEmbedder(dim=384)
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams
        self.client = QdrantClient(":memory:")  # in-memory for this test, not persisted to disk
        if not self.client.collection_exists(qdrant_vault.COLLECTION_NAME):
            self.client.create_collection(
                collection_name=qdrant_vault.COLLECTION_NAME,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )

    qdrant_vault.SovereignVault.__init__ = patched_init

    vault = qdrant_vault.SovereignVault()
    count = vault.index_structured_content("ocr_cache")
    print(f"\n[+] Indexed {count} chunks\n")

    assert count > 0, "FAILED: no chunks were indexed -- check ocr_cache/ has content"

    print("=" * 60)
    print("TEST SEARCHES")
    print("=" * 60)

    test_queries = [
        "total balance due",
        "verification token",
    ]
    for q in test_queries:
        print(f"\nQuery: '{q}'")
        results = vault.search(q, top_k=3)
        assert len(results) > 0, f"FAILED: no results for query '{q}'"
        for r in results:
            print(f"  [{r['score']}] ({r['modality']}) {r['text'][:70]}")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
    print("[i] Indexing pipeline works: reads StructuredContent JSON, chunks")
    print("    spatial_blocks, embeds, stores in Qdrant, and retrieves via")
    print("    semantic search. Swap FakeEmbedder for the real")
    print("    SentenceTransformer('all-MiniLM-L6-v2') on your machine --")
    print("    everything else in qdrant_vault.py stays the same.")

    # restore original for cleanliness
    qdrant_vault.SovereignVault.__init__ = original_init


if __name__ == "__main__":
    run_test()
