"""
图谱可视化服务
"""

from typing import Callable

import structlog

logger = structlog.get_logger(__name__)


class GraphVisualizationService:
    """构建图谱可视化数据（节点 + 关系）"""

    def __init__(self, driver, entity_retriever_fn: Callable[[str], list[dict]]):
        self._driver = driver
        self._retrieve_entities = entity_retriever_fn

    def get_graph_data_for_visualization(self, question: str) -> dict:
        """根据问题获取图谱可视化数据"""
        entities = self._retrieve_entities(question)
        if not entities:
            return {"nodes": [], "relationships": []}
        return self.build_graph_data(entities)

    def build_graph_data(self, entities: list[dict]) -> dict:
        """基于已检索实体构建可视化数据（合并了原 _build_graph_data 和 get_graph_data_for_visualization 的重复逻辑）"""
        graph_data: dict = {"nodes": [], "relationships": []}
        try:
            core_entities = [e for e in entities if e.get("score", 0) >= 1.0]
            if not core_entities:
                core_entities = entities[:5]
            core_names = [e["name"] for e in core_entities[:10]]

            with self._driver.session() as session:
                # 邻居查询批量 UNWIND（原先每个核心节点一条查询，N+1）；
                # 每源邻居 cap 3 与原 LIMIT 3 一致
                neighbor_names = set()
                try:
                    result = session.run("""
                        UNWIND $sources AS src
                        MATCH (n {name: src})-[r]-(neighbor)
                        WHERE neighbor.name IS NOT NULL
                          AND NOT neighbor.name IN $exclude
                        WITH src, collect(DISTINCT neighbor.name)[..3] AS names
                        UNWIND names AS nm
                        RETURN DISTINCT nm AS name
                    """, {"sources": core_names, "exclude": core_names})
                    for record in result:
                        nn = record["name"]
                        if nn:
                            neighbor_names.add(nn)
                except Exception as ex:
                    logger.debug("获取邻居失败", error=str(ex))

                all_names = core_names + list(neighbor_names)

                relationships = []
                if all_names:
                    result = session.run("""
                        MATCH (n1)-[r]->(n2)
                        WHERE n1.name IN $names AND n2.name IN $names
                        RETURN n1.name as start,
                               type(r) as rel_type,
                               n2.name as end
                        LIMIT 25
                    """, {"names": all_names})
                    for record in result:
                        relationships.append({
                            "start": {"name": record["start"]},
                            "end": {"name": record["end"]},
                            "type": record["rel_type"]
                        })

                connected_names = set()
                for rel in relationships:
                    connected_names.add(rel["start"]["name"])
                    connected_names.add(rel["end"]["name"])

                name_to_entity = {e["name"]: e for e in entities}
                # 非核心节点的详情查询批量 UNWIND（原先每个名字一条查询，N+1）
                missing = [
                    n for n in all_names
                    if n in connected_names and n not in name_to_entity
                ]
                details: dict = {}
                if missing:
                    try:
                        for record in session.run("""
                            UNWIND $names AS nm
                            MATCH (n {name: nm})
                            RETURN nm AS query_name,
                                   COALESCE(n.entity_type, labels(n)[0]) as type,
                                   COALESCE(n.description, '') as description,
                                   COALESCE(n.name_en, '') as name_en
                        """, {"names": missing}):
                            details.setdefault(record["query_name"], record)
                    except Exception:
                        details = {}

                nodes = []
                for name in all_names:
                    if name not in connected_names:
                        continue
                    if name in name_to_entity:
                        e = name_to_entity[name]
                        nodes.append({
                            "name": name,
                            "name_en": e.get("name_en") or "",
                            "type": e.get("entity_type") or "Entity",
                            "description": e.get("description") or "",
                        })
                    else:
                        rec = details.get(name)
                        nodes.append({
                            "name": name,
                            "name_en": rec["name_en"] if rec else "",
                            "type": rec["type"] if rec else "Node",
                            "description": (rec["description"] or "") if rec else "",
                        })

                # 节点截断后必须同步过滤关系：悬空引用会让 d3 forceLink 抛
                # "node not found"，渲染中断导致所有节点堆在原点
                kept_nodes = nodes[:20]
                kept_names = {n["name"] for n in kept_nodes}
                graph_data["nodes"] = kept_nodes
                graph_data["relationships"] = [
                    rel for rel in relationships
                    if rel["start"]["name"] in kept_names and rel["end"]["name"] in kept_names
                ]

        except Exception as e:
            logger.warning("构建可视化数据失败", error=str(e))

        return graph_data
