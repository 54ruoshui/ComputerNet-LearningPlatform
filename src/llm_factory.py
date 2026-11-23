"""LLM 端点工厂：统一解析默认主 LLM 端点（DeepSeek 优先，回退 ZhipuAI）并构建客户端。

全系统 7 处 LLM 调用点（agent / 关键词提取 / 习题生成 / 考试分析 / 学情报告 / 试用评估 / 评测脚本）
均通过本模块获取端点配置，避免各处散落 base_url/key 读取逻辑。
"""

from dataclasses import dataclass
import re

import openai
import structlog
from langchain_openai import ChatOpenAI

from src.settings import Settings, get_settings

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class LLMEndpointConfig:
    """一个 OpenAI 兼容 LLM 端点的完整描述"""

    base_url: str
    api_key: str
    model: str
    label: str = ""


def get_default_llm_config(settings: Settings | None = None) -> LLMEndpointConfig:
    """解析默认主 LLM 端点：配置了 DEEPSEEK_API_KEY 用 DeepSeek，否则回退 ZhipuAI。"""
    settings = settings or get_settings()
    if settings.deepseek_api_key:
        cfg = LLMEndpointConfig(
            base_url=settings.deepseek_base_url,
            api_key=settings.deepseek_api_key,
            model=settings.deepseek_model,
            label="deepseek",
        )
    else:
        cfg = LLMEndpointConfig(
            base_url=settings.zhipu_base_url,
            api_key=settings.zhipuai_api_key,
            model=settings.zhipu_model,
            label="zhipu",
        )
    logger.info("LLM 后端", backend=cfg.label, model=cfg.model)
    return cfg


def build_chat_openai(
    cfg: LLMEndpointConfig,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    streaming: bool = False,
    max_retries: int = 6,
    settings: Settings | None = None,
) -> ChatOpenAI:
    """按端点配置构建 ChatOpenAI；temperature/max_tokens 未显式指定时取全局默认。"""
    settings = settings or get_settings()
    return ChatOpenAI(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        model=cfg.model,
        temperature=settings.temperature if temperature is None else temperature,
        max_tokens=settings.max_tokens if max_tokens is None else max_tokens,
        streaming=streaming,
        max_retries=max_retries,
    )


def build_openai_client(cfg: LLMEndpointConfig, timeout: float = 30.0) -> openai.OpenAI:
    """按端点配置构建原生 openai 客户端（习题生成以外的分析类调用使用）。"""
    return openai.OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=timeout)


def strip_code_fence(text: str) -> str:
    """剥离 LLM 输出最外层的 markdown 代码围栏（``` 或 ```lang 开头 / ``` 结尾）。"""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:\w+)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped
