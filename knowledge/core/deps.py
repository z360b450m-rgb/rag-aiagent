from functools import lru_cache
from typing import TYPE_CHECKING

from knowledge.services.task_service import TaskService
from knowledge.services.query_service import QueryService

if TYPE_CHECKING:
    from knowledge.services.import_file_services import ImportFileService


@lru_cache
def get_task_service() -> TaskService:
    return TaskService()

@lru_cache
def get_import_file_service() -> "ImportFileService":
    from knowledge.services.import_file_services import ImportFileService

    return ImportFileService(get_task_service())


@lru_cache
def get_query_service() -> QueryService:
    return QueryService()

