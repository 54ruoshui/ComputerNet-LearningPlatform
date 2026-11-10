"""KeywordExtractor 单元测试 — 结构化输出方式防回归"""

from unittest.mock import MagicMock, patch

from src.keyword_extractor import KeywordsOutput, KeywordExtractor


class TestStructuredOutputMethod:

    def test_default_llm_uses_function_calling(self):
        """langchain-openai ≥1.x 默认 json_schema（DeepSeek 不支持），必须显式 function_calling"""
        with patch("src.keyword_extractor.build_chat_openai") as mock_build, \
             patch("src.keyword_extractor.get_default_llm_config"):
            mock_llm = MagicMock()
            mock_build.return_value = mock_llm
            KeywordExtractor()
        kwargs = mock_llm.with_structured_output.call_args
        assert mock_llm.with_structured_output.call_args.args[0] is KeywordsOutput
        assert kwargs.kwargs["method"] == "function_calling"

    def test_injected_llm_also_uses_function_calling(self):
        """Agent 注入自定义端点 LLM 时同样走 function_calling"""
        mock_llm = MagicMock()
        KeywordExtractor(llm=mock_llm)
        kwargs = mock_llm.with_structured_output.call_args.kwargs
        assert kwargs["method"] == "function_calling"

    def test_extract_returns_joined_keywords(self):
        mock_llm = MagicMock()
        extractor_obj = MagicMock()
        extractor_obj.invoke.return_value = KeywordsOutput(keywords=["TCP", "UDP"])
        mock_llm.with_structured_output.return_value = extractor_obj
        ke = KeywordExtractor(llm=mock_llm)
        assert ke.extract("TCP 和 UDP 的区别") == "TCP UDP"

    def test_extract_falls_back_to_question_on_error(self):
        mock_llm = MagicMock()
        extractor_obj = MagicMock()
        extractor_obj.invoke.side_effect = RuntimeError("boom")
        mock_llm.with_structured_output.return_value = extractor_obj
        ke = KeywordExtractor(llm=mock_llm)
        q = "TCP 和 UDP 的区别"
        assert ke.extract(q) == q
