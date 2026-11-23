"""llm_factory 单元测试：默认端点解析顺序 + 构建参数透传"""

from unittest.mock import patch

from src.llm_factory import (
    LLMEndpointConfig,
    build_chat_openai,
    build_openai_client,
    get_default_llm_config,
    strip_code_fence,
)
from src.settings import Settings


def _settings(**overrides) -> Settings:
    # 显式清空 deepseek，防宿主 .env 的真实 DEEPSEEK_API_KEY 串进测试
    base = dict(
        neo4j_password="test-password",
        zhipuai_api_key="test-zhipuai-key",
        deepseek_api_key="",
    )
    base.update(overrides)
    return Settings(**base)


class TestGetDefaultLLMConfig:

    def test_deepseek_when_key_configured(self):
        cfg = get_default_llm_config(_settings(deepseek_api_key="sk-ds"))
        assert cfg.label == "deepseek"
        assert cfg.model == "deepseek-chat"
        assert cfg.base_url == "https://api.deepseek.com/v1"
        assert cfg.api_key == "sk-ds"

    def test_fallback_to_zhipu_without_key(self):
        cfg = get_default_llm_config(_settings())
        assert cfg.label == "zhipu"
        assert cfg.model == "glm-4-flash-250414"
        assert cfg.base_url == "https://open.bigmodel.cn/api/paas/v4"
        assert cfg.api_key == "test-zhipuai-key"

    def test_uses_global_settings_when_omitted(self):
        cfg = get_default_llm_config()
        assert cfg.label in {"deepseek", "zhipu"}


class TestBuildChatOpenAI:

    def test_explicit_params_passthrough(self):
        cfg = LLMEndpointConfig(
            base_url="https://api.deepseek.com/v1",
            api_key="sk-ds",
            model="deepseek-chat",
        )
        llm = build_chat_openai(
            cfg, temperature=0, max_tokens=100, streaming=True, max_retries=2,
            settings=_settings(temperature=0.9, max_tokens=2048),
        )
        assert llm.model_name == "deepseek-chat"
        assert llm.openai_api_base == "https://api.deepseek.com/v1"
        assert llm.temperature == 0
        assert llm.max_tokens == 100
        assert llm.streaming is True
        assert llm.max_retries == 2

    def test_none_falls_back_to_settings_defaults(self):
        cfg = LLMEndpointConfig(base_url="https://x", api_key="k", model="m")
        llm = build_chat_openai(cfg, settings=_settings(temperature=0.7, max_tokens=1234))
        assert llm.temperature == 0.7
        assert llm.max_tokens == 1234


class TestBuildOpenAIClient:

    def test_client_uses_endpoint_config(self):
        cfg = LLMEndpointConfig(base_url="https://api.deepseek.com/v1", api_key="sk-ds", model="deepseek-chat")
        client = build_openai_client(cfg, timeout=5.0)
        assert str(client.base_url) == "https://api.deepseek.com/v1/"
        assert client.api_key == "sk-ds"
        assert client.timeout == 5.0


class TestStripCodeFence:

    def test_json_fence_with_closer(self):
        assert strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_markdown_fence(self):
        assert strip_code_fence("```markdown\n# 标题\n正文\n```") == "# 标题\n正文"

    def test_bare_fence(self):
        assert strip_code_fence("```\n[1, 2]\n```") == "[1, 2]"

    def test_no_fence_unchanged(self):
        assert strip_code_fence('{"a": 1}') == '{"a": 1}'

    def test_no_trailing_fence(self):
        assert strip_code_fence('```json\n{"a": 1}') == '{"a": 1}'

    def test_strips_surrounding_whitespace(self):
        assert strip_code_fence('  \n{"a": 1}\n ') == '{"a": 1}'

    def test_empty(self):
        assert strip_code_fence("") == ""

    def test_fence_only(self):
        assert strip_code_fence("```json") == ""
