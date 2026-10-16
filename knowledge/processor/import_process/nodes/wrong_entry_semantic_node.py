"""Reserve source revisions before expensive extraction or embedding."""
from knowledge.processor.import_process.base import BaseNode
from knowledge.services.wrong_entry.publication import publication_service


class WrongEntrySemanticNode(BaseNode):
    name = 'wrong_entry_semantic_node'

    def process(self, state):
        jobs = publication_service().reserve(state['user_id'], state.get('kb_id', ''),
                                             state['entries'], state.get('question_groups', []))
        state['publication_jobs'] = [job.model_dump() for job in jobs]
        return state
