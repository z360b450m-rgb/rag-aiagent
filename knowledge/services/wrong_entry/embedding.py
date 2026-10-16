"""Explicit BGE-M3 inference limits; shared model lock also protects the existing callers."""
import math
import os

from knowledge.schema.wrong_entry_semantic import EmbeddedView, stable_key


class HybridEmbedder:
    def __init__(self, limit=512, model=None):
        self.limit, self._model = limit, model
        self.version = stable_key('bge-m3', os.getenv('BGE_M3_PATH', 'BAAI/bge-m3'),
                                  os.getenv('WRONG_ENTRY_EMBEDDING_REVISION', 'local-v1'), limit)

    @property
    def model(self):
        if self._model is None:
            from knowledge.utils.bge_m3_embedding_util import get_bge_m3_embedding_model
            self._model = get_bge_m3_embedding_model()
        return self._model

    @property
    def tokenizer(self):
        return self.model.model.tokenizer

    def encode_texts(self, texts):
        from knowledge.utils.bge_m3_embedding_util import _model_encode_lock
        if any(len(self.tokenizer.encode(t, add_special_tokens=True, truncation=False)) > self.limit for t in texts):
            raise ValueError('Input exceeds explicit embedding token limit')
        if not texts:
            return []
        encoded = []
        for start in range(0, len(texts), 8):
            with _model_encode_lock:
                result = self.model.model.encode(sentences=texts[start:start + 8], batch_size=8,
                    max_length=self.limit, return_dense=True, return_sparse=True, return_colbert_vecs=False)
            dense, sparse = result['dense_vecs'], result['lexical_weights']
            if len(dense) != len(texts[start:start + 8]) or len(sparse) != len(dense):
                raise ValueError('Incomplete embedding batch')
            for d, s in zip(dense, sparse):
                row = [float(x) for x in d]
                lexical = {int(k): float(v) for k, v in s.items() if float(v) > 0}
                if not row or not lexical or not all(math.isfinite(x) for x in row + list(lexical.values())):
                    raise ValueError('Invalid dense/sparse embedding')
                encoded.append((row, lexical))
        if len({len(d) for d, _ in encoded}) != 1:
            raise ValueError('Embedding dimensions changed within a batch')
        return encoded

    def encode_views(self, views):
        return [EmbeddedView(view=v, dense_vector=d, sparse_vector=s)
                for v, (d, s) in zip(views, self.encode_texts([v.content for v in views]))]
