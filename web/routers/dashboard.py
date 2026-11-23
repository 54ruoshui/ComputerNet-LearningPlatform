"""学习仪表盘 API"""

from fastapi import APIRouter, Depends, Request

from web.concurrency import llm_gate
from web.deps import get_dashboard_service
from web.session_access import require_session_owner

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/overview/{session_id}")
def get_dashboard_overview(session_id: str, request: Request, service=Depends(get_dashboard_service)):
    require_session_owner(session_id, request)
    return service.get_overview(session_id)


@router.post("/report/{session_id}")
def generate_dashboard_report(
    session_id: str, request: Request, service=Depends(get_dashboard_service), _gate=Depends(llm_gate)
):
    require_session_owner(session_id, request)
    return {"report": service.generate_report(session_id)}
