"""教师端班级学情 API（teacher/admin 角色可用，全部只读）"""

from fastapi import APIRouter, Depends, HTTPException

from web.concurrency import llm_gate
from web.deps import _get_tracker, get_dashboard_service, require_teacher

router = APIRouter(prefix="/api/teacher", tags=["teacher"], dependencies=[Depends(require_teacher)])


@router.get("/students")
def list_students():
    tracker = _get_tracker()
    if tracker is None:
        raise HTTPException(status_code=503, detail="学习数据服务不可用")
    return {"students": tracker.list_student_summaries()}


@router.get("/students/{session_id}/overview")
def student_overview(session_id: str, service=Depends(get_dashboard_service)):
    return service.get_overview(session_id)


@router.post("/students/{session_id}/report")
def student_report(session_id: str, service=Depends(get_dashboard_service), _gate=Depends(llm_gate)):
    return {"report": service.generate_report(session_id)}
