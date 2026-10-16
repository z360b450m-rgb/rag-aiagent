"""由检索元数据生成应用内原题链接，不让模型编造路径。"""

from urllib.parse import quote


def entry_link(notebook_id: str, entry_id: str) -> str:
    return (f'#/notebooks/{quote(notebook_id, safe="")}'
            f'/entries/{quote(entry_id, safe="")}')
