"""验证调试启动时的配置加载，以及模型配置错误的提示。"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from knowledge.core import env
from knowledge.utils import llm_client_util


class ProjectEnvTests(unittest.TestCase):
    def test_loads_fixed_file_from_other_directory_under_debugger(self):
        with TemporaryDirectory() as directory:
            env_file = Path(directory) / "knowledge.env"
            env_file.write_text("ITEM_MODEL=test-model\nMONGO_DB_NAME=test-db\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True), \
                    patch.object(env, "ENV_FILE", env_file), \
                    patch("os.getcwd", return_value=directory), \
                    patch("sys.gettrace", return_value=object()):
                env.load_project_env()
                self.assertEqual(os.environ["ITEM_MODEL"], "test-model")
                self.assertEqual(os.environ["MONGO_DB_NAME"], "test-db")

    def test_system_environment_overrides_file(self):
        with TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("ITEM_MODEL=file-model\n", encoding="utf-8")
            with patch.dict(os.environ, {"ITEM_MODEL": "system-model"}, clear=True), \
                    patch.object(env, "ENV_FILE", env_file):
                env.load_project_env()
                self.assertEqual(os.environ["ITEM_MODEL"], "system-model")


class ModelConfigTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(llm_client_util, "cache_llm_client", {}).start()
        self.factory = patch.object(llm_client_util, "ChatOpenAI").start()

    def test_uses_default_model_when_item_model_is_missing(self):
        with patch.dict(os.environ, {"MODEL": "fallback-model"}, clear=True):
            llm_client_util.get_llm_client()
        self.assertEqual(self.factory.call_args.kwargs["model_name"], "fallback-model")

    def test_missing_model_reports_actionable_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "knowledge/.env.*ITEM_MODEL"):
                llm_client_util.get_llm_client()
        self.factory.assert_not_called()

    def test_model_change_does_not_reuse_cached_client(self):
        with patch.dict(os.environ, {"ITEM_MODEL": "first-model"}, clear=True):
            llm_client_util.get_llm_client()
            os.environ["ITEM_MODEL"] = "second-model"
            llm_client_util.get_llm_client()
        self.assertEqual(self.factory.call_count, 2)
        self.assertEqual(self.factory.call_args.kwargs["model_name"], "second-model")


if __name__ == "__main__":
    unittest.main()
