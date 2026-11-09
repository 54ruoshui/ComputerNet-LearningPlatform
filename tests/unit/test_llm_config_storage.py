"""MasteryTracker llm_configs 表 CRUD 单元测试"""

import pytest

from src.mastery_tracker import MasteryTracker


@pytest.fixture
def tracker(tmp_path):
    t = MasteryTracker(db_path=str(tmp_path / "mastery.db"))
    yield t
    t.close()


class TestLLMConfigStorage:

    def test_get_missing_returns_none(self, tracker):
        assert tracker.get_llm_config("visitor", "v-1") is None

    def test_set_and_get_roundtrip(self, tracker):
        tracker.set_llm_config(
            "visitor", "v-1",
            provider="deepseek", model="deepseek-chat",
            base_url="https://api.deepseek.com/v1", api_key="sk-test-key",
        )
        row = tracker.get_llm_config("visitor", "v-1")
        assert row["provider"] == "deepseek"
        assert row["model"] == "deepseek-chat"
        assert row["api_key"] == "sk-test-key"
        assert row["updated_at"]

    def test_upsert_overwrites(self, tracker):
        tracker.set_llm_config(
            "visitor", "v-1", provider="deepseek", model="deepseek-chat",
            base_url="https://api.deepseek.com/v1", api_key="sk-1",
        )
        tracker.set_llm_config(
            "visitor", "v-1", provider="moonshot", model="moonshot-v1-8k",
            base_url="https://api.moonshot.cn/v1", api_key="sk-2",
        )
        row = tracker.get_llm_config("visitor", "v-1")
        assert row["provider"] == "moonshot"
        assert row["api_key"] == "sk-2"

    def test_owner_types_isolated(self, tracker):
        tracker.set_llm_config(
            "visitor", "shared-id", provider="deepseek", model="m",
            base_url="https://a", api_key="k1",
        )
        tracker.set_llm_config(
            "user", "shared-id", provider="zhipu", model="m2",
            base_url="https://b", api_key="k2",
        )
        assert tracker.get_llm_config("visitor", "shared-id")["provider"] == "deepseek"
        assert tracker.get_llm_config("user", "shared-id")["provider"] == "zhipu"

    def test_clear_returns_true_then_false(self, tracker):
        tracker.set_llm_config(
            "user", "7", provider="zhipu", model="m",
            base_url="https://b", api_key="k",
        )
        assert tracker.clear_llm_config("user", "7") is True
        assert tracker.get_llm_config("user", "7") is None
        assert tracker.clear_llm_config("user", "7") is False

    def test_clear_does_not_touch_other_owners(self, tracker):
        tracker.set_llm_config("user", "1", provider="zhipu", model="m", base_url="https://b", api_key="k")
        tracker.set_llm_config("user", "2", provider="zhipu", model="m", base_url="https://b", api_key="k")
        tracker.clear_llm_config("user", "1")
        assert tracker.get_llm_config("user", "2") is not None
