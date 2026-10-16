import logging , os

import torch.cuda

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

from langchain_openai import ChatOpenAI
from knowledge.core.env import load_project_env

load_project_env()

cache_llm_client = {}

def get_llm_client(mode_name: str = None , temperature: float = 0.0, response_format: bool = False,
                   *, timeout_seconds: float | None = None, max_retries: int = 2):



    #1.获取模型名字
    # 1. 获取模型的名字
    model_name = mode_name or os.getenv('ITEM_MODEL') or os.getenv('MODEL')
    if not model_name or not model_name.strip():
        raise ValueError("请在 knowledge/.env 中配置 ITEM_MODEL 或 MODEL（模型名称）")
    model_name = model_name.strip()
    api_key = os.getenv('OPEN_API_KEY') or os.getenv('OPENAI_API_KEY')
    api_base = os.getenv('OPEN_API_BASE') or os.getenv('OPENAI_API_BASE')

    # 复合缓存key(a,b)
    cache_key = (model_name, temperature, response_format, timeout_seconds, max_retries)

    #2.缓存命中直接返回
    if cache_key in cache_llm_client:
        return cache_llm_client[cache_key]

    #3.返回内容格式
    # 3. 返回的内容格式
    model_kwargs = {}
    if response_format:
        model_kwargs['response_format'] = {'type':'json_object'}
    try:
        # 定义一个模型实例
        # 4. 定义模型实例
        client = ChatOpenAI(
            model_name = model_name,
            openai_api_key = api_key,
            openai_api_base = api_base,
            temperature=temperature,
            extra_body= {'enable_thinking': False},
            model_kwargs=model_kwargs,
            timeout=timeout_seconds, max_retries=max_retries,
        )

        #5.同步数据
        cache_llm_client[cache_key] = client

        #6.返回
        return client
    except Exception as e:
        logger.error(f"LLM客户端创建失败,原因:{str(e)}")
        return None

if __name__ == '__main__':
    llm_client = get_llm_client(mode_name="qwen-flash", response_format=False)

    import json

    # ai_message = llm_client.invoke("你好，请问您是谁?")
    # 使用本质发送请求（底层将model_kwargs的所有参数都在发送请求之前拼接到请求体身上）
    ai_message = llm_client.invoke("您好，请给我讲一个笑话，返回json格式：{\"key\":\"value\"}")
    # json对象 json字符串
    print(ai_message.content)
