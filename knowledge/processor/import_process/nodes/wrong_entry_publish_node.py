from knowledge.processor.import_process.base import BaseNode
from knowledge.schema.wrong_entry_semantic import EmbeddedView, PublicationJob
from knowledge.services.wrong_entry.publication import publication_service


class WrongEntryPublishNode(BaseNode):
    name = 'wrong_entry_publish_node'

    def process(self, state):
        service = publication_service()
        jobs = [PublicationJob.model_validate(data) for data in state['publication_jobs']]
        if any(not service.manifest.is_ready(job) for job in jobs):
            service = publication_service(storage=True)
        rows = [EmbeddedView.model_validate(x) for x in state['embedded_views']]
        results = []
        for job in jobs:
            generations = {x.generation for x in job.items}
            results.append(service.publish(job, [x for x in rows if x.view.generation in generations]))
        state['publication_result'] = {'status': 'ready', 'batches': results,
            'question_count': sum(x['question_count'] for x in results),
            'view_count': sum(x.get('view_count', 0) for x in results)}
        # Retain the count/provenance surface expected by import callers, without writing legacy chunks.
        state['chunks'] = state['semantic_views']
        return state
