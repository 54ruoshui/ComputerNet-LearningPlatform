"""从项目根目录运行 python -m scripts.eval_query_embeddings。只读检索，不调用回答模型。"""
import json
import random
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neo4j import GraphDatabase

from src.embedding_manager import EmbeddingManager
from src.keyword_extractor import KeywordExtractor
from src.services.entity_retriever import EntityRetriever
from src.settings import get_settings


def samples(session):
    with sqlite3.connect("file:data/memory/mastery.db?mode=ro", uri=True) as db:
        wrong_texts = set(db.execute("SELECT DISTINCT question_id, text FROM quiz_wrong"))
    wrong_texts.update((q["id"], q["text"]) for q in json.loads(Path("data/quiz/wrong_answers.json.migrated").read_text()))
    history = json.loads(Path("eval/comparison_results.json").read_text())
    eval_errors = {q["id"] for q in history["detail_mcq"] if q["system"] != q["answer"]}
    wrong = {qid for qid, _ in wrong_texts} | eval_errors
    rows = session.run("""
        MATCH (q)-[:ABOUT]->(e:Entity)
        WHERE e.embedding IS NOT NULL AND
            (q:Question OR (q:MCQuestion AND q.id IN $ids))
        RETURN q.id AS id, q.text AS question, q:MCQuestion AS wrong,
               collect(DISTINCT e.name) AS targets ORDER BY id
    """, ids=sorted(wrong)).data()
    errors = [q for q in rows if q["wrong"] and (q["id"] in eval_errors or (q["id"], q["question"]) in wrong_texts)]
    others = [q for q in rows if not q["wrong"]]
    print(f"错题 {len(wrong)} 道，有实体标注 {len(errors)} 道", flush=True)
    return errors + random.Random(42).sample(others, min(30, len(others)))


def compare(retriever, extractor, item):
    question = item["question"]
    keywords = extractor.extract(question)
    item["keywords"] = keywords
    for arm, query in [("keywords", keywords), ("full", question)]:
        names = [e["name"] for e in retriever.semantic_search(question, query, top_k=5)]
        if not names:
            raise RuntimeError(f"{item['id']} {arm} 未返回候选")
        item[arm + "_top5"] = names
        item[arm + "_rank"] = next((i for i, n in enumerate(names, 1) if n in item["targets"]), None)
    return item


def main():
    settings = get_settings()
    manager = EmbeddingManager()
    if manager.backend != "dashscope":
        raise RuntimeError("本评测需要与现有实体向量一致的 DashScope 模型")
    extractor = KeywordExtractor()
    with GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)) as driver:
        with driver.session(database=settings.neo4j_database) as session:
            items = samples(session)
        retriever = EntityRetriever(driver, manager, extractor)
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda q: compare(retriever, extractor, q), items))
    report = {"model": manager.model_name, "results": results}
    Path("eval/query_embedding_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for wrong in [True, False]:
        group = [r for r in results if r["wrong"] == wrong]
        print("错题" if wrong else "开放题", len(group))
        for arm in ["keywords", "full"]:
            ranks = [r[arm + "_rank"] for r in group]
            print(arm, "Top1", ranks.count(1), "Top5", sum(bool(v) for v in ranks))


if __name__ == "__main__":
    main()
