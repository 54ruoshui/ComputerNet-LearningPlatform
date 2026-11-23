"""图谱辅助 API：实体/统计/邻居/搜索/导出/图片生成"""

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException

from web.deps import get_entity_service, get_image_generator, get_langgraph_engine
from web.schemas import ExportRequest, GenerateImageRequest

router = APIRouter(prefix="/api", tags=["graph"])


@router.get("/entities")
def get_all_entities(service=Depends(get_entity_service)):
    return service.get_entities_by_layer()


@router.get("/graph_stats")
def graph_stats(engine=Depends(get_langgraph_engine)):
    return engine.stats_service.get_stats()


@router.get("/node_neighbors/{node_name}")
def node_neighbors(node_name: str, engine=Depends(get_langgraph_engine)):
    return {"neighbors": engine.entity_retriever.get_neighbors(node_name)}


@router.get("/search_nodes")
def search_nodes(q: str = "", engine=Depends(get_langgraph_engine)):
    nodes = engine.entity_retriever.keyword_search(q, limit=20) if q else []
    return {"nodes": nodes}


@router.post("/export_graph")
def export_graph(req: ExportRequest, engine=Depends(get_langgraph_engine)):
    graph_data = engine.entity_retriever.get_subgraph_by_query(req.query, limit=50)
    return {"graph_data": graph_data, "export_time": datetime.now().isoformat()}


@router.post("/generate_image")
def generate_image(req: GenerateImageRequest, generator=Depends(get_image_generator)):
    result = generator.generate(req.graph_data, req.question)
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])
    return result
