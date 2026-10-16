from knowledge.processor.import_process.base import BaseNode
from knowledge.schema.wrong_entry_semantic import PublicationJob
from knowledge.services.wrong_entry.publication import publication_service


class WrongEntryViewsNode(BaseNode):
    name = 'wrong_entry_views_node'

    def process(self, state):
        service = publication_service()
        jobs = [PublicationJob.model_validate(data) for data in state['publication_jobs']]
        try:
            state['semantic_views'] = [view.model_dump() for job in jobs for view in service.prepare(job)]
            state['publication_jobs'] = [job.model_dump() for job in jobs]
        except Exception as exc:
            for job in jobs:
                service.manifest.fail(job, exc)
            raise
        return state
