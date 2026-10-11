"""验证与上游对照时发现的商品对齐和向量检索问题。"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from knowledge.processor.query_process.exceptions import SearchError
from knowledge.processor.query_process.node import item_name_confirm_node, vector_search_node
from knowledge.utils import bge_m3_embedding_util


class ItemNameAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.aligner = item_name_confirm_node.ItemNameAligner()
        self.addCleanup(patch.stopall)
        patch.object(item_name_confirm_node, "get_milvus_client", return_value=MagicMock()).start()
        patch.object(item_name_confirm_node, "get_bge_m3_embedding_model", return_value=MagicMock()).start()
        patch.object(item_name_confirm_node, "generate_hybrid_embeddings", return_value={
            "dense": [[0.1, 0.2]], "sparse": [{7: 0.5}],
        }).start()
        patch.object(item_name_confirm_node, "get_config", return_value=SimpleNamespace(
            item_name_collection="configured_item_names",
        )).start()
        patch.object(item_name_confirm_node, "create_hybrid_search_requests", return_value=[]).start()
        self.search = patch.object(item_name_confirm_node, "execute_hybrid_search_query").start()

    def test_query_uses_same_collection_as_import_configuration(self):
        self.search.return_value = [[{"entity": {"item_name": "RS-12"}, "distance": 0.95}]]
        results = self.aligner._match_vector(["RS-12"])
        self.assertEqual(self.search.call_args.kwargs["collection_name"], "configured_item_names")
        self.assertEqual(results[0]["matches"], [{"item_name": "RS-12", "score": 0.95}])

    def test_failed_search_reports_error_instead_of_indexing_none(self):
        self.search.return_value = None
        with self.assertRaisesRegex(SearchError, "configured_item_names"):
            self.aligner._match_vector(["RS-12"])

    def test_empty_search_result_is_a_valid_no_match(self):
        for empty in ([], [[]]):
            with self.subTest(result=empty):
                self.search.return_value = empty
                results = self.aligner._match_vector(["RS-12"])
                self.assertEqual(results[0]["matches"], [])

    def test_multi_product_alignment_removes_low_confidence_outlier(self):
        results = [
            {"extracted_name": name, "matches": [{"item_name": name, "score": score}]}
            for name, score in [("商品A", 0.95), ("商品B", 0.90), ("误识别商品", 0.71)]
        ]
        with patch.object(self.aligner, "_match_vector", return_value=results):
            confirmed, options = self.aligner.match_align_filter(["商品A", "商品B", "误识别商品"])
        self.assertEqual(confirmed, ["商品A", "商品B"])
        self.assertEqual(options, [])


class VectorSearchTests(unittest.TestCase):
    def test_single_query_passes_one_sparse_vector(self):
        node = vector_search_node.VectorSearchNode()
        state = {"rewritten_query": "如何测量电阻", "item_names": ["RS-12"]}
        sparse = {7: 0.5}
        with patch.object(vector_search_node, "get_bge_m3_embedding_model", return_value=MagicMock()), \
                patch.object(vector_search_node, "get_milvus_client", return_value=MagicMock()), \
                patch.object(vector_search_node, "generate_hybrid_embeddings", return_value={"dense": [[0.1]], "sparse": [sparse]}), \
                patch.object(vector_search_node, "create_hybrid_search_requests", return_value=[]) as requests, \
                patch.object(vector_search_node, "execute_hybrid_search_query", return_value=[[]]):
            node.process(state)
        self.assertEqual(requests.call_args.kwargs["sparse_vector"], sparse)

    def test_fp16_true_configuration_reaches_embedding_model(self):
        with patch.object(bge_m3_embedding_util, "bge_m3_ef", None), \
                patch.dict("os.environ", {"BGE_FP16": "true"}), \
                patch.object(bge_m3_embedding_util, "BGEM3EmbeddingFunction") as factory:
            bge_m3_embedding_util.get_bge_m3_embedding_model()
        self.assertTrue(factory.call_args.kwargs["use_fp16"])


if __name__ == "__main__":
    unittest.main()
