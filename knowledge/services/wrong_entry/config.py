"""Lazy configuration: importing modules never opens databases or loads models."""
from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class SemanticConfig:
    collection: str
    manifest_path: Path
    token_limit: int = 512
    candidates_per_channel: int = 50
    max_candidates: int = 200
    result_limit: int = 10
    use_llm: bool = False

    @classmethod
    def from_env(cls):
        root = Path(__file__).resolve().parents[2] / 'temp_data' / 'wrong_entry'
        limit = int(os.getenv('WRONG_ENTRY_TOKEN_LIMIT', '512'))
        if not 64 <= limit <= 8192:
            raise ValueError('WRONG_ENTRY_TOKEN_LIMIT must be between 64 and 8192')
        collection = os.getenv('WRONG_ENTRY_VIEWS_COLLECTION', 'wrong_entry_views_v2')
        if collection in {os.getenv('WRONG_ENTRIES_COLLECTION', 'wrong_entry_chunks'),
                          os.getenv('CHUNKS_COLLECTION', 'chunks_collection')}:
            raise ValueError('Semantic views must use a separate collection')
        return cls(collection=collection,
                   manifest_path=Path(os.getenv('WRONG_ENTRY_MANIFEST_PATH') or str(root / 'manifest.sqlite3')),
                   token_limit=limit,
                   use_llm=os.getenv('WRONG_ENTRY_SEMANTIC_LLM', 'false').lower() == 'true')
