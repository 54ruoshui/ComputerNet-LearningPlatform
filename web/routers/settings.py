"""模型设置 API：用户/游客自配 LLM 端点（provider preset + API Key + 连通性验证）

配置归属：登录用户（users.id）优先于访客（aigc_visitor cookie），登录后忽略
该浏览器之前的 visitor 记录。API key 明文存 SQLite，GET 只回掩码。
"""

import asyncio
import time

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request

from src.llm_factory import LLMEndpointConfig, build_openai_client, get_default_llm_config
from web import deps
from web.schemas import LLMSettingsRequest
from web.session_access import visitor_id

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/settings", tags=["settings"])

# 前端下拉的模型商 preset：base_url/model 为默认值，可被请求体覆盖
PROVIDER_PRESETS = {
    "deepseek": {"label": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
    "zhipu": {"label": "智谱 AI", "base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4-flash-250414"},
    "qwen": {"label": "阿里通义", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-plus"},
    "moonshot": {"label": "Kimi", "base_url": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k"},
    "custom": {"label": "自定义", "base_url": "", "model": ""},
}


def _mask_key(key: str) -> str:
    if len(key) <= 8:
        return "***"
    return f"{key[:3]}***{key[-4:]}"


def _resolve_owner(request: Request) -> tuple[str, str] | None:
    """配置归属：登录用户优先，其次访客 cookie；两者皆无返回 None"""
    user = deps.resolve_user(request)
    if user:
        return ("user", str(user["id"]))
    visitor = visitor_id(request)
    if visitor:
        return ("visitor", visitor)
    return None


def _load_owner_config(request: Request) -> tuple[dict | None, str | None]:
    """读当前生效配置，返回 (config_row, source)；source ∈ {user, visitor, default}。

    登录用户只看 user 配置（无则 default，不回退该浏览器的 visitor 记录）。
    """
    tracker = deps._get_tracker()
    if tracker:
        user = deps.resolve_user(request)
        if user:
            row = tracker.get_llm_config("user", str(user["id"]))
            if row:
                return row, "user"
            return None, "default"
        visitor = visitor_id(request)
        if visitor:
            row = tracker.get_llm_config("visitor", visitor)
            if row:
                return row, "visitor"
    return None, "default"


def _ping_endpoint(cfg: LLMEndpointConfig) -> None:
    """真实 ping 验证：1 token 补全；失败抛异常（路由转 400）"""
    client = build_openai_client(cfg, timeout=10.0)
    client.chat.completions.create(
        model=cfg.model,
        messages=[{"role": "user", "content": "ping"}],
        max_tokens=1,
    )


def _resolve_endpoint(req: LLMSettingsRequest) -> LLMEndpointConfig:
    """按 preset 解析请求为端点配置；custom 必填与 base_url 前缀校验"""
    preset = PROVIDER_PRESETS[req.provider]
    base_url = (req.base_url or "").strip() or preset["base_url"]
    model = (req.model or "").strip() or preset["model"]
    if req.provider == "custom" and not (base_url and model):
        raise HTTPException(status_code=400, detail="自定义端点需填写 base_url 和 model")
    if not base_url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="base_url 必须以 http(s):// 开头")
    return LLMEndpointConfig(base_url=base_url, api_key=req.api_key, model=model, label=req.provider)


@router.get("/llm")
def get_llm_settings(request: Request):
    default_cfg = get_default_llm_config()
    row, source = _load_owner_config(request)
    current = {
        "provider": row["provider"] if row else default_cfg.label,
        "model": row["model"] if row else default_cfg.model,
        "base_url": row["base_url"] if row else default_cfg.base_url,
        "masked_api_key": _mask_key(row["api_key"]) if row else "",
        "updated_at": row.get("updated_at") if row else None,
        "source": source,
    }
    return {
        "providers": {
            pid: {"label": p["label"], "base_url": p["base_url"], "default_model": p["model"]}
            for pid, p in PROVIDER_PRESETS.items()
        },
        "current": current,
        "default": {"provider": default_cfg.label, "model": default_cfg.model},
    }


@router.post("/llm/test")
async def test_llm_settings(req: LLMSettingsRequest):
    """只验证连通性不落库；成功返回 ok + 时延，失败 400 带原因"""
    cfg = _resolve_endpoint(req)
    start = time.monotonic()
    try:
        await asyncio.to_thread(_ping_endpoint, cfg)
    except HTTPException:
        raise
    except Exception as e:
        logger.warning("模型设置连通性测试失败", provider=req.provider, model=cfg.model, error=str(e))
        raise HTTPException(status_code=400, detail=f"连接失败：{e}")
    return {
        "ok": True,
        "provider": cfg.label,
        "model": cfg.model,
        "latency_ms": round((time.monotonic() - start) * 1000),
    }


@router.put("/llm")
async def put_llm_settings(req: LLMSettingsRequest, request: Request):
    cfg = _resolve_endpoint(req)

    owner = _resolve_owner(request)
    if owner is None:
        raise HTTPException(status_code=401, detail="无法识别身份（访客 cookie 缺失），请刷新页面重试")
    tracker = deps._get_tracker()
    if tracker is None:
        raise HTTPException(status_code=503, detail="配置存储不可用")

    try:
        await asyncio.to_thread(_ping_endpoint, cfg)
    except HTTPException:
        raise
    except Exception as e:
        logger.warning("模型设置 ping 验证失败", provider=cfg.label, model=cfg.model, error=str(e))
        raise HTTPException(status_code=400, detail=f"API Key 校验失败：{e}")

    tracker.set_llm_config(
        owner[0], owner[1],
        provider=cfg.label, model=cfg.model, base_url=cfg.base_url, api_key=req.api_key,
    )
    logger.info("模型设置已保存", owner_type=owner[0], provider=cfg.label, model=cfg.model)
    return {
        "current": {
            "provider": cfg.label,
            "model": cfg.model,
            "base_url": cfg.base_url,
            "masked_api_key": _mask_key(req.api_key),
            "source": owner[0],
        }
    }


@router.delete("/llm")
def delete_llm_settings(request: Request):
    owner = _resolve_owner(request)
    if owner is None:
        raise HTTPException(status_code=401, detail="无法识别身份（访客 cookie 缺失），请刷新页面重试")
    tracker = deps._get_tracker()
    if tracker is None:
        raise HTTPException(status_code=503, detail="配置存储不可用")
    cleared = tracker.clear_llm_config(owner[0], owner[1])
    default_cfg = get_default_llm_config()
    return {
        "cleared": cleared,
        "default": {"provider": default_cfg.label, "model": default_cfg.model},
    }
