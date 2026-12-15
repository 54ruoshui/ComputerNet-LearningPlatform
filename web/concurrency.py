"""LLM 并发闸门 — 限制同时进行的 LLM 长任务数（查询/分析/报告）。

单进程部署下 LLM 上游吞吐有限，放任并发只会堆高延迟与超时；
超出闸门容量的请求排队等待，等不到则快速失败（503/降级）。
"""

import asyncio
import threading

import structlog
from fastapi import HTTPException

from src.settings import get_settings

logger = structlog.get_logger(__name__)

# LLM 闸门占满时的统一 503 文案（query/dashboard/teacher/exam 分析共用）
GATE_BUSY_MESSAGE = "当前查询人数较多，请稍后重试"


class LLMConcurrencyGate:
    def __init__(self, max_concurrency: int, queue_timeout: float):
        self._semaphore = threading.BoundedSemaphore(max_concurrency)
        self._queue_timeout = queue_timeout
        self._waiters_lock = threading.Lock()
        self._waiters = set()

    def acquire(self, timeout: float | None = None) -> bool:
        """同步获取（def 路由在线程池里阻塞等待），超时返回 False。"""
        effective = self._queue_timeout if timeout is None else timeout
        if effective <= 0:
            return self._semaphore.acquire(blocking=False)
        return self._semaphore.acquire(timeout=effective)

    async def acquire_async(self, timeout: float | None = None) -> bool:
        """异步获取：由释放操作唤醒，不占用线程池线程。"""
        effective = self._queue_timeout if timeout is None else timeout
        loop = asyncio.get_running_loop()
        deadline = loop.time() + effective
        ready = asyncio.Event()
        waiter = (loop, ready)
        with self._waiters_lock:
            if self._semaphore.acquire(blocking=False):
                return True
            if effective <= 0:
                return False
            self._waiters.add(waiter)
        try:
            while (remaining := deadline - loop.time()) > 0:
                try:
                    await asyncio.wait_for(ready.wait(), remaining)
                except asyncio.TimeoutError:
                    return False
                ready.clear()
                if loop.time() < deadline and self._semaphore.acquire(blocking=False):
                    return True
            return False
        finally:
            with self._waiters_lock:
                self._waiters.discard(waiter)

    def release(self):
        """释放；超量释放说明获取/释放不配对，记日志不抛出（避免拖垮请求）。"""
        try:
            with self._waiters_lock:
                self._semaphore.release()
                for loop, ready in self._waiters:
                    loop.call_soon_threadsafe(ready.set)
        except ValueError:
            logger.error("并发闸门超量释放（acquire/release 不配对）")


_gate: LLMConcurrencyGate | None = None
_gate_lock = threading.Lock()


def get_gate() -> LLMConcurrencyGate:
    global _gate
    if _gate is None:
        with _gate_lock:
            if _gate is None:
                s = get_settings()
                _gate = LLMConcurrencyGate(s.agent_max_concurrency, s.agent_queue_timeout)
    return _gate


def reset_gate():
    """测试钩子：强制下次 get_gate() 读取最新配置重建闸门。"""
    global _gate
    with _gate_lock:
        _gate = None


def llm_gate():
    """LLM 长任务的 FastAPI 依赖：acquire 失败 503（统一文案），请求结束自动 release。

    同步生成器依赖：def 路由在 FastAPI 线程池里阻塞等待，async 路由由框架调度。
    /api/query/stream 需 acquire_async，仍自行管理；交卷的分析降级（占满即跳过）亦不适用。
    """
    gate = get_gate()
    if not gate.acquire():
        raise HTTPException(status_code=503, detail=GATE_BUSY_MESSAGE)
    try:
        yield gate
    finally:
        gate.release()
