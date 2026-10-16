from knowledge.processor.import_process.base import BaseNode
from knowledge.schema.wrong_entry_semantic import PublicationJob, SemanticView
from knowledge.services.wrong_entry.publication import publication_service


class WrongEntryEmbedNode(BaseNode):
    name = 'wrong_entry_embed_node'

    def process(self, state):
        service = publication_service()
        views = [SemanticView.model_validate(v) for v in state['semantic_views']]
        try:
            state['embedded_views'] = [row.model_dump() for row in service.embedder.encode_views(views)]
        except Exception as exc:
            for data in state['publication_jobs']:
                service.manifest.fail(PublicationJob.model_validate(data), exc)
            raise
        return state
