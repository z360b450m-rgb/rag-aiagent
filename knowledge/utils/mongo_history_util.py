
import os
import hashlib
from uuid import UUID
import logging
from typing import List, Dict, Any
from datetime import datetime
from pymongo import MongoClient, DESCENDING
from bson import ObjectId
from knowledge.core.env import load_project_env

load_project_env()

class HistoryMongoTool:
    """
    MongoDB 历史对话记录读写工具 (原生 PyMongo 实现)
    """
    
    def __init__(self):
        """
        初始化 MongoDB 连接
        """
        try:
            self.mongo_url = os.getenv("MONGO_URL")
            self.db_name = os.getenv("MONGO_DB_NAME")
            if not self.mongo_url or not self.db_name:
                raise ValueError("请配置 MONGO_URL 和 MONGO_DB_NAME 以启用对话历史")
            
            self.client = MongoClient(self.mongo_url, serverSelectionTimeoutMS=5000)
            self.db = self.client[self.db_name]
            self.chat_message = self.db["chat_message"]
            
            # 创建索引以加速查询
            self.chat_message.create_index([("session_id", 1), ("ts", -1)])

            logging.info(f"Successfully connected to MongoDB: {self.db_name}")
        except Exception as e:
            logging.error(f"Failed to connect to MongoDB: {e}")
            raise




def claim_legacy_notes_history(mongo_tool, session_id: str, user_id: str = None):
    #1.只迁移业务后端生成的当前账号会话，不能认领任意匿名会话。
    if not user_id:
        return
    owner = hashlib.sha256(user_id.encode('utf-8')).hexdigest()
    prefix = f'notes-{owner}-'
    if not session_id.startswith(prefix):
        return
    session_uuid = session_id[len(prefix):]
    try:
        if str(UUID(session_uuid)) != session_uuid:
            return
    except ValueError:
        return
    #2.保留原消息和时间，只补充已验证的用户身份；已有归属的消息不变。
    mongo_tool.chat_message.update_many(
        {'session_id': session_id, 'user_id': {'$exists': False}},
        {'$set': {'user_id': user_id}},
    )


def clear_history( session_id: str, user_id: str = None) -> int:
    """
    6. 清空指定会话的历史记录
    """
    mongo_tool = get_history_mongo_tool()
    try:
        claim_legacy_notes_history(mongo_tool, session_id, user_id)
        query = {"session_id": session_id}
        query['user_id'] = user_id if user_id else {'$exists': False}
        result = mongo_tool.chat_message.delete_many(query)
        # 检查点与原始历史一起清空，下一轮不能恢复已删除的任务范围。
        from knowledge.utils.query_checkpoint_util import (
            CHECKPOINT_COLLECTION, WRITES_COLLECTION, query_thread_id,
        )
        checkpoint_query = {'thread_id': query_thread_id(session_id, user_id)}
        mongo_tool.db[CHECKPOINT_COLLECTION].delete_many(checkpoint_query)
        mongo_tool.db[WRITES_COLLECTION].delete_many(checkpoint_query)
        logging.info(f"Deleted {result.deleted_count} messages for session {session_id}")
        return result.deleted_count
    except Exception as e:
        logging.error(f"Error clearing history for session {session_id}: {e}")
        raise

def save_chat_message( session_id: str, role: str, text: str, rewritten_query: str = "",
                       item_names: List[str] = None , message_id:str=None, user_id: str = None,
                       task_context: dict = None, pending_request: dict = None) -> str:
    """
    写入一条会话记录
    :param message_id: 主键
    :param rewritten_query:
    :param session_id: 会话 ID
    :param role: 角色 (user/assistant)
    :param text: 对话内容
    :param item_names: 关联的商品名称 (可选、可多个)
    :param ts: 时间戳 (可选，默认当前时间)
    :return: 插入记录的 ObjectId 字符串
    """

    ts = datetime.now().timestamp()

    document = {
        "session_id": session_id,
        "role": role,
        "text": text,
        "rewritten_query": rewritten_query,
        "item_names": item_names,
        "ts": ts
    }
    if user_id:
        document['user_id'] = user_id
    if task_context is not None:
        document['task_context'] = task_context
    if pending_request is not None:
        document['pending_request'] = pending_request

    mongo_tool = get_history_mongo_tool()
    if message_id:
        result = mongo_tool.chat_message.update_one(
            {"_id": ObjectId(message_id), "session_id": session_id,
             "user_id": user_id if user_id else {'$exists': False}},
            {"$set": document}
        )
        return message_id
    else:
        result = mongo_tool.chat_message.insert_one(document)
        return str(result.inserted_id)


def update_message_item_names( ids: List[str], item_names: List[str]) -> int:
    """
    批量更新历史会话列表的 item_name
    """
    mongo_tool = get_history_mongo_tool()
    try:
        object_ids = [ObjectId(i) for i in ids]
        result = mongo_tool.chat_message.update_many(
            {"_id": {"$in": object_ids},
             "$or": [
                 {"item_names": {"$exists": False}},
                 {"item_names": []},
                 {"item_names": None}
             ]
             },
            {"$set": {"item_names": item_names}}
        )
        logging.info(f"Updated {result.modified_count} records to item_names: {item_names}")
        return result.modified_count
    except Exception as e:
        logging.error(f"Error updating history item_names: {e}")
        return 0

def get_recent_messages(session_id: str, limit: int | None = 10, user_id: str = None,
                        *, after_message_id: str = None) -> List[Dict[str, Any]]:
    """
     查询最近 N 条对话记录 (返回原始字典格式)
    逻辑：
    - 必须匹配 session_id

    :param session_id: 会话 ID
    :param limit: 条数限制
    :return: 记录列表 (按时间正序排列，方便直接喂给 LLM)
    """
    mongo_tool = get_history_mongo_tool()
    if limit is not None and limit < 1:
        raise ValueError("limit 必须大于零")
    claim_legacy_notes_history(mongo_tool, session_id, user_id)
    query = {"session_id": session_id}
    query['user_id'] = user_id if user_id else {'$exists': False}
    if limit is None:
        # 压缩入口按摘要边界读取全部未摘要消息，稳定处理同一时间戳的记录。
        if after_message_id and ObjectId.is_valid(after_message_id):
            anchor = mongo_tool.chat_message.find_one({**query, '_id': ObjectId(after_message_id)})
            if anchor:
                query['$or'] = [{'ts': {'$gt': anchor['ts']}},
                                {'ts': anchor['ts'], '_id': {'$gt': anchor['_id']}}]
        return list(mongo_tool.chat_message.find(query).sort([('ts', 1), ('_id', 1)]))
    # 先取最新 N 条，再反转为对话顺序。
    # 按时间倒序查最近 limit 条
    cursor = mongo_tool.chat_message.find(query).sort("ts", DESCENDING).limit(limit)
    return list(reversed(list(cursor)))


_history_mongo_tool = None

def get_history_mongo_tool() -> HistoryMongoTool:
    global _history_mongo_tool
    if _history_mongo_tool is None:
        _history_mongo_tool = HistoryMongoTool()
    return _history_mongo_tool


