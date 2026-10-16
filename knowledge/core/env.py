"""从固定路径加载项目配置，保留系统环境变量的优先级。"""

from pathlib import Path
from dotenv import load_dotenv


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_project_env() -> bool:
    # 自动查找 .env 在调试器或不同启动目录下可能找不到 knowledge/.env。
    loaded = load_dotenv(dotenv_path=ENV_FILE, override=False, encoding="utf-8-sig")
    from knowledge.core.tracing import configure_tracing

    configure_tracing()
    return loaded
