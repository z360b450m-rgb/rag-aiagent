"""Collect existing Python logs within an import task, including node worker threads."""
from collections import OrderedDict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import logging
from threading import RLock

_context = ContextVar('import_log_context', default=('', ''))
_lock = RLock()
_tasks = OrderedDict()
MAX_TASKS = 100
MAX_LOGS = 2000


def append_import_log(task_id, node, message, level='INFO', logger='import'):
    if not task_id:
        return
    with _lock:
        if task_id not in _tasks:
            _tasks[task_id] = {'sequence': 0, 'logs': deque(maxlen=MAX_LOGS)}
        task = _tasks[task_id]
        _tasks.move_to_end(task_id)
        while len(_tasks) > MAX_TASKS:
            _tasks.popitem(last=False)
        task['sequence'] += 1
        task['logs'].append({
            'id': task['sequence'], 'timestamp': datetime.now(timezone.utc).isoformat(),
            'node': node, 'level': level, 'logger': logger, 'message': str(message)[:8000],
        })


def get_import_logs(task_id, after=0, limit=200):
    with _lock:
        task = _tasks.get(task_id)
        if not task:
            return {'logs': [], 'log_cursor': after, 'has_more_logs': False, 'logs_truncated': False}
        rows = [dict(row) for row in task['logs'] if row['id'] > after]
        return {
            'logs': rows[:limit],
            'log_cursor': rows[min(len(rows), limit) - 1]['id'] if rows else after,
            'has_more_logs': len(rows) > limit,
            'logs_truncated': bool(task['logs'] and task['logs'][0]['id'] > after + 1),
        }


class ImportLogHandler(logging.Handler):
    def emit(self, record):
        task_id, node = _context.get()
        if task_id:
            append_import_log(task_id, node, record.getMessage(), record.levelname, record.name)


def install_import_log_handler():
    with _lock:
        root = logging.getLogger()
        if not any(isinstance(handler, ImportLogHandler) for handler in root.handlers):
            root.addHandler(ImportLogHandler(level=logging.INFO))


@contextmanager
def import_log_context(task_id, node=''):
    install_import_log_handler()
    token = _context.set((task_id, node))
    try:
        yield
    finally:
        _context.reset(token)
