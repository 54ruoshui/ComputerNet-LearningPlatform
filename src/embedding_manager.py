"""
Embedding 管理器（双后端）

EMBEDDING_BASE_URL 非空 → OpenAI 兼容端点（如 Infinity 本地部署 BAAI/bge-m3）；
留空 → DashScope text-embedding-v3。两侧维度恒为 1024，Neo4j 向量索引无需重建。

注意：查询侧与入库侧必须使用同一后端，跨模型的余弦相似度无意义——切换后端后
需用 scripts/generate_embeddings.py --force 全量重算存量向量。
"""

import logging

import structlog
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, before_sleep_log

from src.exceptions import EmbeddingError
from src.settings import get_settings

logger = structlog.get_logger(__name__)

DIMENSION = 1024
OPENAI_BATCH_SIZE = 32


class EmbeddingManager:
    """向量嵌入管理器：OpenAI 兼容端点（本地 bge-m3）或 DashScope text-embedding-v3"""

    def __init__(self):
        settings = get_settings()
        self.dimension = DIMENSION

        if settings.embedding_base_url:
            import openai

            self._backend = "openai"
            self.model_name = settings.embedding_model
            self._openai_client = openai.OpenAI(
                base_url=settings.embedding_base_url,
                api_key=settings.embedding_api_key or "EMPTY",
                timeout=60.0,
            )
            self._ready = True
            logger.info(
                "EmbeddingManager 初始化完成",
                backend="openai",
                model=self.model_name,
                base_url=settings.embedding_base_url,
            )
            return

        self._backend = "dashscope"
        self.model_name = settings.qwen_embedding_model

        try:
            import dashscope
            from dashscope import TextEmbedding

            api_key = settings.qwen_api_key or settings.dashscope_api_key
            if not api_key:
                raise EmbeddingError(
                    "QWEN_API_KEY 或 DASHSCOPE_API_KEY 未配置",
                    detail="请在 .env 中设置至少一个 embedding API key",
                )

            dashscope.api_key = api_key
            self._text_embedding = TextEmbedding
            self._ready = True
            logger.info("EmbeddingManager 初始化完成", backend="dashscope", model=self.model_name)
        except ImportError:
            self._ready = False
            logger.warning("dashscope 未安装，语义检索不可用")
        except EmbeddingError:
            raise
        except Exception as e:
            self._ready = False
            raise EmbeddingError(
                "EmbeddingManager 初始化失败",
                detail=str(e),
                cause=e,
            ) from e

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def ready(self) -> bool:
        return self._ready

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(EmbeddingError),
        before_sleep=before_sleep_log(logging.getLogger(__name__), logging.WARNING),
        reraise=True,
    )
    def _call_embedding_api(self, text: str):
        """调用 DashScope Embedding API（带重试）"""
        response = self._text_embedding.call(
            model=self.model_name,
            input=text,
        )
        if response.status_code == 200:
            return response.output["embeddings"][0]["embedding"]
        raise EmbeddingError(
            f"Embedding API 返回 {response.status_code}",
            detail=f"model={self.model_name}, status={response.status_code}",
        )

    def _embed_batch_openai(self, texts: list[str]) -> list[list[float] | None]:
        """OpenAI 兼容端点批量嵌入：32 条/请求分片。

        维度不符的片整片置 None（绝不写错维度向量入库）；请求异常该片置 None。
        """
        results: list[list[float] | None] = [None] * len(texts)
        for start in range(0, len(texts), OPENAI_BATCH_SIZE):
            chunk = texts[start:start + OPENAI_BATCH_SIZE]
            try:
                resp = self._openai_client.embeddings.create(
                    model=self.model_name, input=chunk,
                )
            except Exception as e:
                logger.warning(
                    "embedding 片请求失败，该片置 None",
                    size=len(chunk), error=str(e),
                )
                continue

            vectors: list[list[float] | None] = [None] * len(chunk)
            for item in resp.data:
                if 0 <= item.index < len(chunk):
                    vectors[item.index] = item.embedding
            if any(v is None or len(v) != DIMENSION for v in vectors):
                bad = next(len(v) for v in vectors if v is not None and len(v) != DIMENSION)
                logger.error(
                    "embedding 维度不符，整片丢弃（绝不写错维度向量入库）",
                    expect=DIMENSION, got=bad, model=self.model_name,
                )
                continue
            for offset, v in enumerate(vectors):
                results[start + offset] = v
        return results

    def embed_query(self, text: str) -> list[float] | None:
        """将用户问题转为向量"""
        if not self._ready or not text.strip():
            return None

        try:
            if self._backend == "openai":
                return self._embed_batch_openai([text.strip()])[0]
            return self._call_embedding_api(text.strip())
        except EmbeddingError as e:
            logger.warning("Embedding 生成失败", error=str(e))
            return None
        except Exception as e:
            logger.warning("Embedding 生成异常", error=str(e))
            return None

    def embed_texts(self, texts: list[str]) -> list[list[float] | None]:
        """批量生成向量：openai 后端走批量分片，dashscope 后端维持逐条"""
        if self._backend == "openai":
            if not self._ready:
                return [None] * len(texts)
            return self._embed_batch_openai([t.strip() for t in texts])
        return [self.embed_query(text) for text in texts]
