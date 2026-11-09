"""deps.resolve_engine 按配置缓存引擎的单元测试（同配置同实例 / FIFO 驱逐 / 无配置回默认）"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from src.llm_factory import LLMEndpointConfig
from web import deps


def _row(provider="deepseek", model="deepseek-chat",
         base_url="https://api.deepseek.com/v1", api_key="sk-x"):
    return {"provider": provider, "model": model, "base_url": base_url,
            "api_key": api_key, "updated_at": "2026-11-09"}


@pytest.fixture
def cache_env():
    """默认引擎 mock + 空 tracker mock，结束后恢复 deps 全局"""
    orig_engine, orig_cache = deps.langgraph_engine, dict(deps._engines_by_config)
    default_engine = MagicMock()
    default_engine.driver = MagicMock()
    default_engine._embedding_mgr = MagicMock()
    tracker = MagicMock()
    tracker.get_llm_config.return_value = None
    deps.langgraph_engine = default_engine
    deps._engines_by_config.clear()
    with patch.object(deps, "_get_tracker", return_value=tracker), \
         patch.object(deps, "resolve_user", return_value=None):
        yield default_engine, tracker
    deps._engines_by_config.clear()
    deps._engines_by_config.update(orig_cache)
    deps.langgraph_engine = orig_engine


def _request(visitor="v-1"):
    req = MagicMock()
    req.scope = {"aigc_visitor": visitor}
    req.cookies = {}
    return req


class TestResolveEngine:

    def test_no_config_returns_default_engine(self, cache_env):
        default_engine, _ = cache_env
        assert deps.resolve_engine(_request()) is default_engine

    def test_no_tracker_returns_default_engine(self, cache_env):
        default_engine, _ = cache_env
        with patch.object(deps, "_get_tracker", return_value=None):
            assert deps.resolve_engine(_request()) is default_engine

    def test_same_config_same_instance(self, cache_env, monkeypatch):
        _, tracker = cache_env
        tracker.get_llm_config.return_value = _row()
        with patch("src.graphrag_agent.GraphRAGAgent") as agent_cls:
            agent_cls.side_effect = lambda *a, **k: MagicMock()
            e1 = deps.resolve_engine(_request())
            e2 = deps.resolve_engine(_request())
        assert e1 is e2
        assert agent_cls.call_count == 1
        # 注入共享 driver 与 embedding_mgr + 自定义 llm_config
        kwargs = agent_cls.call_args.kwargs
        assert kwargs["llm_config"].model == "deepseek-chat"
        assert kwargs["driver"] is cache_env[0].driver

    def test_different_config_new_instance(self, cache_env):
        _, tracker = cache_env
        responses = [_row(api_key="sk-1"), _row(api_key="sk-2")]
        tracker.get_llm_config.side_effect = lambda *a: responses.pop(0) if responses else _row(api_key="sk-1")
        with patch("src.graphrag_agent.GraphRAGAgent") as agent_cls:
            agent_cls.side_effect = lambda *a, **k: MagicMock()
            e1 = deps.resolve_engine(_request("v-1"))
            e2 = deps.resolve_engine(_request("v-2"))
        assert e1 is not e2
        assert len(deps._engines_by_config) == 2

    def test_fifo_eviction_closes_oldest(self, cache_env, monkeypatch):
        _, tracker = cache_env
        tracker.get_llm_config.side_effect = lambda owner_type, owner_id: _row(api_key=f"sk-{owner_id}")
        monkeypatch.setattr(deps, "ENGINES_CACHE_CAP", 2)
        closed = []
        with patch("src.graphrag_agent.GraphRAGAgent") as agent_cls:
            agent_cls.side_effect = lambda *a, **k: MagicMock()
            e1 = deps.resolve_engine(_request("v-1"))
            e1.close.side_effect = lambda: closed.append("v-1")
            e2 = deps.resolve_engine(_request("v-2"))
            e3 = deps.resolve_engine(_request("v-3"))
        assert len(deps._engines_by_config) == 2
        assert closed == ["v-1"]
        assert e2 in deps._engines_by_config.values()
        assert e3 in deps._engines_by_config.values()

    def test_default_engine_unavailable_raises_503(self, cache_env):
        _, tracker = cache_env
        tracker.get_llm_config.return_value = _row()
        deps.langgraph_engine = None
        try:
            with pytest.raises(HTTPException) as exc:
                deps.resolve_engine(_request())
            assert exc.value.status_code == 503
        finally:
            deps.langgraph_engine = cache_env[0]

    def test_logged_in_user_ignores_visitor_config(self, cache_env):
        _, tracker = cache_env
        tracker.get_llm_config.return_value = None  # user 无配置
        user_req = _request()
        with patch.object(deps, "resolve_user", return_value={"id": 7, "role": "student"}):
            engine = deps.resolve_engine(user_req)
        assert engine is cache_env[0]
        # user 维度的读取发生过（visitor 记录未被使用）
        assert tracker.get_llm_config.call_args.args == ("user", "7")
