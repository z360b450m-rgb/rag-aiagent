"""验证学习提示词与节点模板、图谱清洗协议的兼容性。"""

import json
import unittest

from knowledge.prompts.upload import import_prompt
from knowledge.prompts.query import query_prompt
from knowledge.processor.import_process.nodes.kg_graph_node import KnowLedgeGraphNode


class LearningPromptTests(unittest.TestCase):
    def test_templates_accept_existing_node_arguments(self):
        templates = [
            (import_prompt.ITEM_NAME_USER_PROMPT_TEMPLATE, {'file_title': '方程', 'context': '2x+1=5'}),
            (import_prompt.IMAGE_SUMMARY_PROMPT_TEMPLATE, {'document_title': '几何', 'context': '三角形'}),
            (query_prompt.ITEM_NAME_EXTRACT_TEMPLATE, {'history_text': '方程', 'query': '为什么移项变号？'}),
            (query_prompt.USER_HYDE_PROMPT_TEMPLATE, {'item_hint': ['方程'], 'rewritten_query': '移项变号'}),
            (query_prompt.ENTITY_EXTRACT_SYSTEM_PROMPT, {'MAX_ENTITY_NAME_LENGTH': 15}),
            (query_prompt.ANSWER_PROMPT, {
                'context': '学生写成2x=6', 'history': '', 'item_names': ['方程'],
                'graph_relation_description': '', 'question': '错在哪里？',
            }),
            (query_prompt.CHAT_PROMPT, {'history': '', 'question': '你好'}),
            (query_prompt.INTENT_ROUTER_USER_TEMPLATE, {'context_json': '{}'}),
        ]
        for template, values in templates:
            with self.subTest(values=values):
                self.assertTrue(template.format(**values).strip())

    def test_learning_graph_example_survives_node_cleaning(self):
        example = json.loads(import_prompt.KNOWLEDGE_GRAPH_SYSTEM_PROMPT.split('输出：\n', 1)[1])
        node = KnowLedgeGraphNode()
        entities = node._clean_entities(example['entities'])
        labels = {}
        for entity in entities:
            labels.setdefault(entity['name'], set()).add(entity['label'])
        relations = node._clean_relations(labels, example['relations'])
        self.assertEqual(len(entities), len(example['entities']))
        self.assertEqual(relations, example['relations'])

    def test_learning_relationship_rejects_wrong_direction(self):
        labels = {'例题1': {'Question'}, '移项符号错误': {'ErrorType'}}
        relations = KnowLedgeGraphNode()._clean_relations(labels, [
            {'head': '移项符号错误', 'tail': '例题1', 'type': 'HAS_ERROR'},
        ])
        self.assertEqual(relations, [])


if __name__ == '__main__':
    unittest.main()
