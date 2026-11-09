"""EmbeddingManager OpenAI 兼容后端（本地 bge-m3）单元测试 — mock openai client"""

from unittest.mock import MagicMock, patch

import pytest

from src.settings import Settings


def _openai_settings(**overrides) -> Settings:
    """EMBEDDING_BASE_URL 指向本地 Infinity 的 Settings"""
    base = dict(
        neo4j_password="test-password",
        zhipuai_api_key="test-zhipuai-key",
        embedding_base_url="http://localhost:9998/v1",
        embedding_model="BAAI/bge-m3",
        embedding_api_key="EMPTY",
    )
    base.update(overrides)
    return Settings(**base)


def _emb_item(index: int, dim: int = 1024):
    item = MagicMock()
    item.index = index
    item.embedding = [0.1] * dim
    return item


@pytest.fixture
def openai_mgr():
    """OpenAI 后端 EmbeddingManager（mock openai.OpenAI 构造）"""
    with patch("src.embedding_manager.get_settings", return_value=_openai_settings()), \
         patch("openai.OpenAI") as mock_openai:
        mock_openai.return_value = MagicMock()
        from src.embedding_manager import EmbeddingManager
        mgr = EmbeddingManager()
        yield mgr


class TestInit:

    def test_openai_backend_selected(self, openai_mgr):
        assert openai_mgr.backend == "openai"
        assert openai_mgr.ready is True
        assert openai_mgr.model_name == "BAAI/bge-m3"

    def test_empty_base_url_falls_back_to_dashscope(self):
        settings = _openai_settings(embedding_base_url="")
        with patch("src.embedding_manager.get_settings", return_value=settings), \
             patch("dashscope.TextEmbedding") as mock_text_embedding:
            from src.embedding_manager import EmbeddingManager
            mgr = EmbeddingManager()
        assert mgr.backend == "dashscope"
        assert mgr.model_name == "text-embedding-v3"
        assert mgr._text_embedding is mock_text_embedding


class TestEmbedBatchOpenai:

    def test_batch_split_into_chunks_of_32(self, openai_mgr):
        openai_mgr._openai_client.embeddings.create.side_effect = [
            MagicMock(data=[_emb_item(i) for i in range(32)]),
            MagicMock(data=[_emb_item(i) for i in range(8)]),
        ]

        results = openai_mgr.embed_texts([f"text-{i}" for i in range(40)])

        assert len(results) == 40
        assert all(r is not None and len(r) == 1024 for r in results)
        assert openai_mgr._openai_client.embeddings.create.call_count == 2
        second_chunk = openai_mgr._openai_client.embeddings.create.call_args_list[1].kwargs["input"]
        assert len(second_chunk) == 8

    def test_dimension_mismatch_drops_whole_chunk(self, openai_mgr):
        openai_mgr._openai_client.embeddings.create.return_value = MagicMock(
            data=[_emb_item(0, dim=768), _emb_item(1, dim=768)],
        )

        results = openai_mgr.embed_texts(["TCP", "UDP"])

        assert results == [None, None]

    def test_chunk_exception_degrades_to_none(self, openai_mgr):
        openai_mgr._openai_client.embeddings.create.side_effect = [
            MagicMock(data=[_emb_item(i) for i in range(32)]),
            RuntimeError("connection refused"),
        ]

        results = openai_mgr.embed_texts([f"text-{i}" for i in range(33)])

        assert all(r is not None for r in results[:32])
        assert results[32] is None

    def test_out_of_order_indices_mapped_correctly(self, openai_mgr):
        openai_mgr._openai_client.embeddings.create.return_value = MagicMock(
            data=[_emb_item(1), _emb_item(0)],
        )

        results = openai_mgr.embed_texts(["TCP", "UDP"])

        assert results[0] is not None and results[1] is not None

    def test_embed_query_single_text(self, openai_mgr):
        openai_mgr._openai_client.embeddings.create.return_value = MagicMock(
            data=[_emb_item(0)],
        )

        result = openai_mgr.embed_query("  TCP 三次握手  ")

        assert result is not None and len(result) == 1024
        sent = openai_mgr._openai_client.embeddings.create.call_args.kwargs["input"]
        assert sent == ["TCP 三次握手"]

    def test_not_ready_returns_all_none(self, openai_mgr):
        openai_mgr._ready = False
        assert openai_mgr.embed_texts(["a", "b"]) == [None, None]
        assert openai_mgr.embed_query("a") is None
