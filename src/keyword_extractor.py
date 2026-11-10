"""
LLM 关键词提取器
with_structured_output 从用户问题中提取核心关键词；默认跟随主 LLM 端点（DeepSeek/ZhipuAI），
也可注入自定义 LLM（用户自配模型时与主 Agent 同端点）。
"""

import structlog
from pydantic import BaseModel, Field

from src.llm_factory import build_chat_openai, get_default_llm_config

logger = structlog.get_logger(__name__)


class KeywordsOutput(BaseModel):
    keywords: list[str] = Field(description="计算机网络核心关键词名词")


class KeywordExtractor:

    _SYSTEM_PROMPT = "从用户问题中提取最核心的计算机网络关键词名词。"

    def __init__(self, llm=None):
        if llm is not None:
            self._llm = llm
        else:
            self._llm = build_chat_openai(
                get_default_llm_config(), temperature=0, max_tokens=100,
            )
        # method 必须显式指定：langchain-openai ≥1.x 默认 json_schema（response_format），
        # DeepSeek 不支持该类型返回 400（智谱兼容）；function_calling 走 tools 两端通用
        self._extractor = self._llm.with_structured_output(
            KeywordsOutput, method="function_calling",
        )

    def extract(self, question: str) -> str:
        try:
            result = self._extractor.invoke([
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ])
            if result.keywords:
                kw_str = " ".join(result.keywords)
                logger.info("提取关键词", question=question, keywords=kw_str)
                return kw_str
        except Exception as e:
            logger.warning("关键词提取失败，fallback 原始问题", error=str(e))
        return question
