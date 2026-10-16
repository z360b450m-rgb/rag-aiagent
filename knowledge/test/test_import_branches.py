"""两条导入分支的离线验证，不访问实际模型和数据库。"""

import copy
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from knowledge.processor.import_process import main_graph
from knowledge.processor.import_process.config import ImportConfig
from knowledge.processor.import_process.exceptions import ValidationError, EmbeddingError, MilvusError
from knowledge.processor.import_process.state import create_default_state
from knowledge.processor.import_process.nodes.wrong_entry_node import WrongEntryNode
from knowledge.processor.import_process.nodes.wrong_entry_clean_node import WrongEntryCleanNode
from knowledge.processor.import_process.nodes.wrong_entry_split_node import WrongEntrySplitNode
from knowledge.processor.import_process.nodes import import_milvus_node


class WrongEntryTests(unittest.TestCase):
    def setUp(self):
        self.entry = {
            'id': 'entry-1', 'user_id': 'user-1', 'notebook_id': 'book-1',
            'title': '方程', 'subject': '数学',
            'question': '<p>解方程 $2x+1=5$</p><img src="figure.png" alt="示意图">',
            'wrong_answer': '<p>3</p>', 'correct_answer': '<p>2</p>',
        }

    def state(self, **overrides):
        values = dict(source_type='wrong_entry', user_id='user-1', entries=[copy.deepcopy(self.entry)])
        values.update(overrides)
        return create_default_state(**values)

    def test_cleaning_preserves_original_images_formula_and_labels(self):
        state = self.state()
        original = copy.deepcopy(state['entries'])
        WrongEntryNode().process(state)
        WrongEntryCleanNode().process(state)
        WrongEntrySplitNode().process(state)
        self.assertEqual(state['entries'], original)
        content = state['chunks'][0]['content']
        for text in ('$2x+1=5$', 'figure.png', '学生错误答案：', '正确答案：'):
            self.assertIn(text, content)
        self.assertNotIn('<p>', content)
        self.assertEqual(state['chunks'][0]['user_id'], 'user-1')

    def test_rejects_missing_or_different_owner(self):
        for owner in (None, 'other-user'):
            state = self.state()
            state['entries'][0]['user_id'] = owner
            with self.assertRaises(ValidationError):
                WrongEntryNode().process(state)

    def test_rejects_duplicate_entries(self):
        state = self.state(entries=[self.entry, self.entry])
        with self.assertRaises(ValidationError):
            WrongEntryNode().process(state)

    def test_group_material_and_notebook_validation(self):
        state = self.state(question_groups=[{
            'id': 'group-1', 'notebook_id': 'book-1', 'material': '<p>阅读公共材料</p>',
        }])
        state['entries'][0]['group_id'] = 'group-1'
        WrongEntryNode().process(state)
        WrongEntryCleanNode().process(state)
        WrongEntrySplitNode().process(state)
        self.assertIn('阅读公共材料', state['chunks'][0]['content'])
        state['question_groups'][0]['notebook_id'] = 'other-book'
        with self.assertRaises(ValidationError):
            WrongEntryNode().process(state)
        state['question_groups'] = []
        with self.assertRaises(ValidationError):
            WrongEntryNode().process(state)

    def test_html_cleanup_removes_scripts_but_keeps_links_and_order(self):
        cleaner = WrongEntryCleanNode()
        text = cleaner._clean_html('<script>hidden()</script><style>hidden</style>'
                                   '<ol><li>A</li><li>B</li></ol>'
                                   '<a data-entry-link="entry-2">相关题</a>')
        self.assertNotIn('hidden', text)
        self.assertLess(text.index('A'), text.index('B'))
        self.assertIn('entry-2', text)

    def test_long_question_is_split_with_same_entry_metadata(self):
        state = self.state()
        state['entries'][0]['question'] = '很长的题目。' * 150
        WrongEntryCleanNode().process(state)
        WrongEntrySplitNode(ImportConfig(max_content_length=120)).process(state)
        self.assertGreater(len(state['chunks']), 1)
        for index, chunk in enumerate(state['chunks']):
            self.assertEqual(chunk['entry_id'], 'entry-1')
            self.assertEqual(chunk['part'], index + 1)
            self.assertLessEqual(len(chunk['content']), 120)


class ImportGraphTests(unittest.TestCase):
    setUp = WrongEntryTests.setUp

    def test_wrong_entry_path_uses_dedicated_semantic_nodes(self):
        steps = []

        def embed(state):
            steps.append('embedding')
            for chunk in state['chunks']:
                chunk['dense_vector'] = [0.1, 0.2]
                chunk['sparse_vector'] = {1: 0.5}
            return state

        def store(state):
            steps.append('storage')
            return state

        with ExitStack() as stack:
            forbidden = [stack.enter_context(patch.object(node, 'process', side_effect=AssertionError('错误分支')))
                         for node in (main_graph.PdfToMDNode, main_graph.MarkDownImageNode,
                                      main_graph.DocumentSplitNode, main_graph.ItemNameRecognitionNode,
                                      main_graph.KnowLedgeGraphNode)]
            stack.enter_context(patch.object(main_graph.WrongEntrySemanticNode, 'process', side_effect=lambda s: s))
            stack.enter_context(patch.object(main_graph.WrongEntryViewsNode, 'process', side_effect=lambda s: s))
            def semantic_embed(state):
                steps.append('embedding')
                return state
            stack.enter_context(patch.object(main_graph.WrongEntryEmbedNode, 'process', side_effect=semantic_embed))
            stack.enter_context(patch.object(main_graph.WrongEntryPublishNode, 'process', side_effect=store))
            result = main_graph.run_wrong_entry_graph('user-1', [self.entry])
        self.assertEqual(steps, ['embedding', 'storage'])
        self.assertEqual(result['source_type'], 'wrong_entry')
        for node in forbidden:
            node.assert_not_called()

    def test_pdf_and_markdown_keep_original_path(self):
        for suffix in ('pdf', 'md'):
            steps = []
            with ExitStack() as stack:
                for node, label in (
                    (main_graph.PdfToMDNode, 'pdf'), (main_graph.MarkDownImageNode, 'image'),
                    (main_graph.DocumentSplitNode, 'split'), (main_graph.ItemNameRecognitionNode, 'item'),
                    (main_graph.BgeEmbeddingChunksNode, 'embedding'),
                    (main_graph.ImportMilvusNode, 'storage'), (main_graph.KnowLedgeGraphNode, 'graph'),
                ):
                    def process(state, name=label):
                        steps.append(name)
                        return state
                    stack.enter_context(patch.object(node, 'process', side_effect=process))
                main_graph.kb_import__graph_app.invoke(create_default_state(import_file_path=f'lesson.{suffix}'))
            expected = ['image', 'split', 'item', 'embedding', 'storage', 'graph']
            self.assertEqual(steps, ['pdf'] + expected if suffix == 'pdf' else expected)


class WrongEntryStorageTests(unittest.TestCase):
    def setUp(self):
        self.config = ImportConfig(chunks_collection='documents', wrong_entries_collection='entries')
        self.state = create_default_state(source_type='wrong_entry', user_id='user-1', chunks=[{
            'user_id': 'user-1', 'entry_id': 'entry-1', 'source_type': 'wrong_entry',
            'content': '题干', 'item_name': '数学',
            'dense_vector': [0.1, 0.2], 'sparse_vector': {1: 0.5},
        }])

    def test_uses_separate_collection_and_cleans_only_previous_entry_chunks(self):
        client = MagicMock()
        client.insert.return_value = {'insert_count': 1, 'ids': [101]}
        with patch.object(import_milvus_node, 'get_config', return_value=self.config), \
                patch.object(import_milvus_node, 'get_milvus_client', return_value=client):
            result = import_milvus_node.ImportMilvusNode().process(self.state)
        self.assertEqual(client.insert.call_args.kwargs['collection_name'], 'entries')
        expression = client.delete.call_args.kwargs['filter']
        for text in ('user_id == "user-1"', 'entry_id == "entry-1"', 'chunk_id not in [101]'):
            self.assertIn(text, expression)
        self.assertEqual(result['chunks'][0]['chunk_id'], 101)
        client.drop_collection.assert_not_called()

    def test_partial_embedding_failure_prevents_writes(self):
        self.state['chunks'].append({'user_id': 'user-1', 'entry_id': 'entry-2'})
        with patch.object(import_milvus_node, 'get_config', return_value=self.config), \
                patch.object(import_milvus_node, 'get_milvus_client') as client:
            with self.assertRaises(EmbeddingError):
                import_milvus_node.ImportMilvusNode().process(self.state)
        client.assert_not_called()

    def test_unavailable_storage_reports_failure(self):
        with patch.object(import_milvus_node, 'get_config', return_value=self.config), \
                patch.object(import_milvus_node, 'get_milvus_client', return_value=None):
            with self.assertRaises(MilvusError):
                import_milvus_node.ImportMilvusNode().process(self.state)


if __name__ == '__main__':
    unittest.main()
