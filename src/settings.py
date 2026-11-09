"""
统一配置中心
使用 pydantic-settings 管理所有配置，必填字段缺省即报错。
"""

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """GraphRAG 系统全局配置"""

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str
    neo4j_database: str = "neo4j"

    # ZhipuAI LLM（DeepSeek 未配置 key 时的回退端点）
    zhipuai_api_key: str
    zhipu_model: str = "glm-4-flash-250414"
    zhipu_base_url: str = "https://open.bigmodel.cn/api/paas/v4"

    # DeepSeek（默认主 LLM；api_key 留空则回退 ZhipuAI）
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    # 本地嵌入（OpenAI 兼容端点，如 Infinity bge-m3；base_url 留空则回退 DashScope）
    embedding_base_url: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_api_key: str = "EMPTY"

    # Qwen / DashScope Embeddings
    qwen_api_key: str = ""
    qwen_embedding_model: str = "text-embedding-v3"
    qwen_chat_model: str = "qwen-turbo"
    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # Retrieval
    max_entities: int = Field(default=20, ge=1, le=100)
    max_context_tokens: int = Field(default=8000, ge=500)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

    # LLM generation
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=100)

    # Memory / conversation
    max_messages_before_summary: int = 20
    memory_backend: str = "sqlite"
    sqlite_db_path: str = "data/memory/graphrag_checkpoints.db"

    # Web
    web_host: str = "0.0.0.0"
    web_port: int = Field(default=5001, ge=1, le=65535)
    debug: bool = False

    # Auth
    api_key: str = ""
    admin_token: str = ""
    # 账号登录（可选登录，叠加在访客 cookie 之上）
    auth_token_days: int = Field(default=30, ge=1, le=90)
    auth_max_login_failures: int = Field(default=5, ge=1, le=20)
    auth_lockout_minutes: int = Field(default=10, ge=1, le=1440)
    # 教师/管理员注册邀请码（空 = 该角色不开放注册；建议 ≥16 随机字符）
    teacher_code: str = ""
    admin_code: str = ""

    # Logging
    log_level: str = "INFO"
    log_format: str = "console"  # "console" | "json"

    # Fast start
    fast_start: bool = False

    # LLM 并发闸门（单进程下限制同时进行的 LLM 长任务数）
    agent_max_concurrency: int = Field(default=6, ge=1)
    agent_queue_timeout: float = Field(default=120.0, ge=0)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level 必须是 {valid} 之一，得到: {v}")
        return upper

    @field_validator("log_format")
    @classmethod
    def validate_log_format(cls, v: str) -> str:
        valid = {"console", "json"}
        if v not in valid:
            raise ValueError(f"log_format 必须是 {valid} 之一，得到: {v}")
        return v

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


@lru_cache
def get_settings() -> Settings:
    """获取全局配置单例"""
    return Settings()
