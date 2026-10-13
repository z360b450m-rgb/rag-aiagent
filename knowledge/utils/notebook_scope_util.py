import os
from uuid import UUID

import httpx


def load_notebook_catalog(authorization: str) -> dict:
    """
    获取当前用户的错题本和入库清单

    Args:
        authorization: 错题系统的登录凭证

    Returns:
        items: 当前用户的错题本目录
        indexes: 当前用户手动执行入库的索引记录
    """
    #1.获取业务后端地址
    url = os.getenv('NOTES_API_URL', 'http://127.0.0.1:8000').rstrip('/')
    #2.携带登录凭证查询错题本和入库清单
    with httpx.Client(timeout=15, trust_env=False) as client:
        response = client.get(f'{url}/api/knowledge/notebooks', headers={'Authorization': authorization})
    #3.获取&校验返回结果
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get('items'), list) or not isinstance(data.get('indexes'), list):
        raise ValueError('错题范围响应无效')
    #3.1校验错题本ID和名称
    for row in data['items']:
        if not isinstance(row.get('id'), str) or not isinstance(row.get('name'), str):
            raise ValueError('错题本字段无效')
    #3.2校验知识库ID、错题本ID和成功入库数量
    for row in data['indexes']:
        UUID(row['kb_id'])
        if not isinstance(row.get('notebook_id'), str) or not isinstance(row.get('indexed_count'), int):
            raise ValueError('入库范围字段无效')
    #4.返回业务目录
    return data
