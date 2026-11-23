"""考试试卷 API"""

from typing import Dict

from fastapi import APIRouter, Depends, HTTPException, Request

from web.concurrency import get_gate, llm_gate
from web.deps import get_exam_service, require_admin
from web.schemas import ExamSubmitRequest
from web.session_access import require_session_owner

import structlog

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/exam", tags=["exam"])


@router.get("/papers")
def get_exam_papers(service=Depends(get_exam_service)):
    return service.get_exam_papers()


@router.get("/papers/{paper_id}")
def get_exam_paper(paper_id: str, service=Depends(get_exam_service)):
    paper = service.get_exam_paper(paper_id)
    if not paper:
        raise HTTPException(status_code=404, detail="试卷不存在")
    return paper


@router.post("/papers/import")
def import_exam_paper(data: Dict, _admin: None = Depends(require_admin), service=Depends(get_exam_service)):
    paper_id = service.create_exam_paper(data)
    return {"success": True, "paper_id": paper_id}


@router.post("/submit")
def submit_exam(req: ExamSubmitRequest, request: Request, service=Depends(get_exam_service)):
    require_session_owner(req.session_id, request)
    result = service.submit_exam(
        req.session_id, req.paper_id, req.answers
    )
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])

    # 附加 LLM 分析（判分不设闸：闸满时跳过分析，学生答题数据不丢）
    wrong_details = [d for d in result.get("details", []) if not d.get("correct")]
    gate = get_gate()
    if gate.acquire():
        try:
            result["analysis"] = service.analyze_weaknesses(
                session_id=req.session_id, wrong_details=wrong_details
            )
        finally:
            gate.release()
    else:
        logger.warning("LLM 并发闸门已满，跳过试卷薄弱点分析", session_id=req.session_id)
        result["analysis"] = None

    # 附加错误统计
    if req.session_id:
        result["error_stats"] = service.get_exam_error_stats(req.session_id)

    return result


@router.get("/analysis/{session_id}")
def get_exam_analysis(
    session_id: str, request: Request, service=Depends(get_exam_service), _gate=Depends(llm_gate)
):
    """薄弱点分析（LLM 调用）：走并发闸门 + 60s TTL 缓存，防无谓刷配额"""
    require_session_owner(session_id, request)
    return service.get_analysis_cached(session_id)


@router.get("/recommendations/{session_id}")
def get_exam_recommendations(session_id: str, request: Request, limit: int = 20, service=Depends(get_exam_service)):
    require_session_owner(session_id, request)
    return service.get_recommendations(session_id, limit=limit)


@router.get("/history/{session_id}")
def get_exam_history(session_id: str, request: Request, service=Depends(get_exam_service)):
    require_session_owner(session_id, request)
    return service.get_exam_history(session_id)


@router.get("/result/{result_id}")
def get_exam_result(result_id: int, request: Request, service=Depends(get_exam_service)):
    result = service.get_exam_result(result_id)
    if not result:
        raise HTTPException(status_code=404, detail="考试记录不存在")
    # result_id 可枚举，按其所属会话做归属校验
    require_session_owner(result.get("session_id"), request)
    return result
