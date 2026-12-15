"""运行 python -m scripts.compare_embedding_models，需本地 Ollama bge-m3 和已有的 Qwen 检索结果。"""
import heapq
import json
import math
from operator import mul
from pathlib import Path

import requests
from neo4j import GraphDatabase

from src.settings import get_settings


def read_json(path):
    return json.loads(Path(path).read_text())


def encode(texts, encoder):
    vectors = []
    for start in range(0, len(texts), 10):
        chunk = texts[start:start + 10]
        batch = encoder(chunk)
        if len(batch) != len(chunk):
            raise ValueError("返回向量数有误")
        for vector in batch:
            norm = math.hypot(*vector)
            if len(vector) != 1024 or not math.isfinite(norm) or norm == 0:
                raise ValueError("向量维度或数值异常")
            vectors.append([v / norm for v in vector])
    return vectors


def bge(texts):
    response = requests.post("http://127.0.0.1:11434/api/embed",
                             json={"model": "bge-m3", "input": texts}, timeout=180)
    response.raise_for_status()
    return response.json()["embeddings"]


def main():
    settings = get_settings()
    labels = read_json("eval/query_embedding_targets.json")
    baseline = read_json("eval/query_embedding_comparison.json")
    rows = baseline["results"]
    with GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)) as driver:
        with driver.session(database=settings.neo4j_database) as session:
            entities = session.run("""MATCH (e:Entity) WHERE e.embedding IS NOT NULL
                RETURN e.name AS name, e.name_en AS en, e.description AS description
                ORDER BY e.name""").data()
    names = [e["name"] for e in entities]
    assert all(set(label["targets"]) <= set(names) for label in labels.values())
    docs = [f"{e['name']} {e['en'] or ''} {e['description'] or ''}".strip() for e in entities]
    queries = [row[field] for row in rows for field in ("keywords", "question")]

    results = []
    query_vectors = encode(queries, bge)
    doc_vectors = encode(docs, bge)
    for i, row in enumerate(rows):
        targets = labels[row["id"]]["targets"]
        comparison = {baseline["model"]: {}, "bge-m3": {}}
        for offset, field in enumerate(("keywords", "full")):
            query = query_vectors[2 * i + offset]
            scores = [sum(map(mul, query, doc)) for doc in doc_vectors]
            order = heapq.nlargest(5, range(len(names)), key=scores.__getitem__)
            for model, hits in [(baseline["model"], row[field + "_top5"]), ("bge-m3", [names[j] for j in order])]:
                rank = next((n for n, name in enumerate(hits, 1) if name in targets), None)
                comparison[model][field] = {"top5": hits, "rank": rank}
        results.append({"id": row["id"], "question": row["question"], "wrong": row["wrong"],
                        "keywords": row["keywords"], "original_targets": row["targets"],
                        **labels[row["id"]], "comparison": comparison})
    Path("eval/embedding_model_comparison.json").write_text(json.dumps({
        "entity_count": len(entities), "ranking": {baseline["model"]: "recorded Neo4j top 5", "bge-m3": "exact cosine"}, "results": results,
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
