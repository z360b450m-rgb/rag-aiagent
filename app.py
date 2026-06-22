"""命令行入口：跑两个示例对话验证整条链路。

正式使用建议:
    uvicorn src.api:app --reload --port 8000
"""
from src.graph import build_graph


def run_demo():
    agent = build_graph()
    config = {"configurable": {"thread_id": "vibe_session_001"}}

    print("=== 测试 1：触发 RAG 流程 ===")
    inputs_1 = {"question": "我们的框架怎么解决长上下文和前端解析出错的问题？"}
    for _ in agent.stream(inputs_1, config=config):
        pass
    final_1 = agent.get_state(config).values.get("final_output")
    print("\n[最终结构化输出]:")
    if final_1:
        print(final_1.model_dump_json(indent=2))

    print("\n" + "=" * 40 + "\n")

    print("=== 测试 2：触发闲聊流程 ===")
    inputs_2 = {"question": "太棒了，顺便问下今天星期几？"}
    for _ in agent.stream(inputs_2, config=config):
        pass
    final_2 = agent.get_state(config).values.get("final_output")
    print("\n[最终结构化输出]:")
    if final_2:
        print(final_2.model_dump_json(indent=2))


if __name__ == "__main__":
    run_demo()
