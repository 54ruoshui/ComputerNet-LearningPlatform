"""模型设置 API 集成测试 — GET 打码 / PUT ping 验证 / DELETE / user vs visitor 归属"""

from unittest.mock import MagicMock, patch

import pytest
from starlette.testclient import TestClient

from tests.integration.test_api import mock_engine  # noqa: F401

VISITOR = "v-test-1"


@pytest.fixture
def client(mock_engine, tmp_path):
    """真实 MasteryTracker + mock engine/auth_service；默认以访客 VISITOR 身份请求"""
    import web.graph_rag_web as web_mod
    from src.mastery_tracker import MasteryTracker
    from src.services.mastery_service import MasteryService

    tracker = MasteryTracker(db_path=str(tmp_path / "mastery.db"))
    orig = {
        "engine": web_mod.deps.langgraph_engine,
        "mastery_service": web_mod.deps.mastery_service,
        "auth_service": web_mod.deps.auth_service,
    }
    auth_service = MagicMock()
    auth_service.resolve_user.return_value = None
    web_mod.deps.langgraph_engine = mock_engine
    web_mod.deps.mastery_service = MasteryService(tracker)
    web_mod.deps.auth_service = auth_service

    with patch("web.middleware.get_settings") as mock_mw:
        mock_mw.return_value = MagicMock(api_key="")
        c = TestClient(web_mod.app)
        c.cookies.set("aigc_visitor", VISITOR)
        yield c, tracker, auth_service

    web_mod.deps.langgraph_engine = orig["engine"]
    web_mod.deps.mastery_service = orig["mastery_service"]
    web_mod.deps.auth_service = orig["auth_service"]
    tracker.close()


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    from web.rate_limiter import _rate_limiter
    _rate_limiter._buckets.clear()
    yield
    _rate_limiter._buckets.clear()


def _login(c, auth_service, user_id=7):
    c.cookies.set("aigc_user", "tok")
    auth_service.resolve_user.return_value = {"id": user_id, "nickname": "u", "role": "student"}


def _logout(c, auth_service):
    c.cookies.delete("aigc_user")
    auth_service.resolve_user.return_value = None


def _put_payload(**overrides):
    payload = {"provider": "deepseek", "api_key": "sk-1234567890abcd"}
    payload.update(overrides)
    return payload


class TestGetSettings:

    def test_default_when_no_config(self, client):
        c, tracker, _ = client
        resp = c.get("/api/settings/llm")
        assert resp.status_code == 200
        body = resp.json()
        assert body["current"]["source"] == "default"
        assert set(body["providers"]) == {"deepseek", "zhipu", "qwen", "moonshot", "custom"}
        assert body["default"]["provider"] in {"deepseek", "zhipu"}

    def test_masked_key_after_save(self, client):
        c, tracker, _ = client
        with patch("web.routers.settings.build_openai_client"):
            assert c.put("/api/settings/llm", json=_put_payload()).status_code == 200
        body = c.get("/api/settings/llm").json()
        assert body["current"]["source"] == "visitor"
        assert body["current"]["masked_api_key"] == "sk-***abcd"
        assert "api_key" not in body["current"]  # 明文绝不回传


class TestPutSettings:

    def test_success_persists(self, client):
        c, tracker, _ = client
        with patch("web.routers.settings.build_openai_client") as mock_build:
            resp = c.put("/api/settings/llm", json=_put_payload())
        assert resp.status_code == 200
        assert resp.json()["current"]["provider"] == "deepseek"
        row = tracker.get_llm_config("visitor", VISITOR)
        assert row["api_key"] == "sk-1234567890abcd"
        # ping 用 1 token 真实调用
        kwargs = mock_build.return_value.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "deepseek-chat"
        assert kwargs["max_tokens"] == 1

    def test_ping_failure_400_and_not_persisted(self, client):
        c, tracker, _ = client
        with patch("web.routers.settings.build_openai_client") as mock_build:
            mock_build.return_value.chat.completions.create.side_effect = RuntimeError("401 unauthorized")
            resp = c.put("/api/settings/llm", json=_put_payload())
        assert resp.status_code == 400
        assert "API Key 校验失败" in resp.json()["detail"]
        assert tracker.get_llm_config("visitor", VISITOR) is None

    def test_custom_requires_base_url_and_model(self, client):
        c, _, _ = client
        resp = c.put("/api/settings/llm", json=_put_payload(provider="custom", base_url="", model=""))
        assert resp.status_code == 400

    def test_custom_with_explicit_fields(self, client):
        c, tracker, _ = client
        with patch("web.routers.settings.build_openai_client"):
            resp = c.put("/api/settings/llm", json=_put_payload(
                provider="custom",
                base_url="http://localhost:11434/v1",
                model="qwen3:8b",
            ))
        assert resp.status_code == 200
        row = tracker.get_llm_config("visitor", VISITOR)
        assert row["base_url"] == "http://localhost:11434/v1"
        assert row["model"] == "qwen3:8b"

    def test_model_override_preset(self, client):
        c, tracker, _ = client
        with patch("web.routers.settings.build_openai_client"):
            resp = c.put("/api/settings/llm", json=_put_payload(model="deepseek-reasoner"))
        assert resp.status_code == 200
        assert tracker.get_llm_config("visitor", VISITOR)["model"] == "deepseek-reasoner"


class TestTestEndpoint:

    def test_ok_returns_latency_without_persisting(self, client):
        c, tracker, _ = client
        with patch("web.routers.settings.build_openai_client") as mock_build:
            resp = c.post("/api/settings/llm/test", json=_put_payload())
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["provider"] == "deepseek"
        assert body["model"] == "deepseek-chat"
        assert isinstance(body["latency_ms"], int)
        assert tracker.get_llm_config("visitor", VISITOR) is None  # 测试不落库

    def test_ping_failure_400_with_reason(self, client):
        c, _, _ = client
        with patch("web.routers.settings.build_openai_client") as mock_build:
            mock_build.return_value.chat.completions.create.side_effect = RuntimeError("401 bad key")
            resp = c.post("/api/settings/llm/test", json=_put_payload())
        assert resp.status_code == 400
        assert "连接失败" in resp.json()["detail"]

    def test_custom_requires_fields(self, client):
        c, _, _ = client
        resp = c.post("/api/settings/llm/test", json=_put_payload(provider="custom", base_url="", model=""))
        assert resp.status_code == 400

    def test_works_without_visitor_cookie(self, client):
        """测试端点不写库，无需身份识别"""
        c, _, _ = client
        c.cookies.delete("aigc_visitor")
        with patch("web.routers.settings.build_openai_client"):
            resp = c.post("/api/settings/llm/test", json=_put_payload())
        assert resp.status_code == 200


class TestDeleteSettings:

    def test_delete_restores_default(self, client):
        c, tracker, _ = client
        with patch("web.routers.settings.build_openai_client"):
            c.put("/api/settings/llm", json=_put_payload())
        resp = c.delete("/api/settings/llm")
        assert resp.status_code == 200
        assert resp.json()["cleared"] is True
        assert tracker.get_llm_config("visitor", VISITOR) is None
        assert c.get("/api/settings/llm").json()["current"]["source"] == "default"

    def test_delete_idempotent(self, client):
        c, _, _ = client
        resp = c.delete("/api/settings/llm")
        assert resp.status_code == 200
        assert resp.json()["cleared"] is False


class TestOwnerResolution:

    def test_logged_in_user_ignores_visitor_record(self, client):
        """登录后该浏览器的 visitor 配置不生效（user 无配置 → default）"""
        c, tracker, auth_service = client
        with patch("web.routers.settings.build_openai_client"):
            c.put("/api/settings/llm", json=_put_payload())
        _login(c, auth_service)
        body = c.get("/api/settings/llm").json()
        assert body["current"]["source"] == "default"

    def test_user_config_survives_logout(self, client):
        """user 维度保存后，退出登录（回访客）不再生效；重新登录生效"""
        c, tracker, auth_service = client
        _login(c, auth_service)
        with patch("web.routers.settings.build_openai_client"):
            assert c.put("/api/settings/llm", json=_put_payload()).status_code == 200
        _logout(c, auth_service)
        assert c.get("/api/settings/llm").json()["current"]["source"] == "default"
        _login(c, auth_service)
        assert c.get("/api/settings/llm").json()["current"]["source"] == "user"
