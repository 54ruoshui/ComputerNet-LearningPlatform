"""
批量导入选择题到 Neo4j

使用方法：
    python scripts/import_mcq.py                        # 导入 data/mcq_questions.json
    python scripts/import_mcq.py --file custom.json      # 指定文件
    python scripts/import_mcq.py --stats                 # 仅查看统计
"""

import hashlib
import json
import sys
import logging
import argparse
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from neo4j import GraphDatabase
from dotenv import load_dotenv
import os

from src.constants import LAYER_ALIASES, VALID_DIFFICULTIES, VALID_LAYERS

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class MCQImporter:
    def __init__(self):
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USER", "neo4j")
        password = os.getenv("NEO4J_PASSWORD", "")
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        logger.info("Neo4j 连接已建立")

    def close(self):
        self.driver.close()

    def create_indexes(self):
        with self.driver.session() as session:
            for idx in [
                "CREATE INDEX mcq_id_idx IF NOT EXISTS FOR (n:MCQuestion) ON (n.id)",
                "CREATE INDEX mcq_layer_idx IF NOT EXISTS FOR (n:MCQuestion) ON (n.layer)",
                "CREATE INDEX mcq_difficulty_idx IF NOT EXISTS FOR (n:MCQuestion) ON (n.difficulty)",
                "CREATE INDEX mcq_chapter_idx IF NOT EXISTS FOR (n:MCQuestion) ON (n.chapter)",
            ]:
                try:
                    session.run(idx)
                except Exception as e:
                    logger.warning(f"创建索引失败: {e}")

    def validate(self, q: dict) -> list[str]:
        errors = []
        for field in ["text", "option_a", "option_b", "option_c", "option_d", "correct_answer", "explanation"]:
            if not q.get(field, "").strip():
                errors.append(f"缺少必填字段: {field}")
        if q.get("correct_answer") not in ("A", "B", "C", "D"):
            errors.append("correct_answer 必须为 A/B/C/D")
        if q.get("difficulty") not in VALID_DIFFICULTIES:
            errors.append(f"difficulty 必须为 {VALID_DIFFICULTIES}")
        if q.get("layer") not in VALID_LAYERS:
            errors.append(f"layer 必须为 {VALID_LAYERS}")
        return errors

    def import_file(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            questions = json.load(f)
        if not isinstance(questions, list):
            logger.error("JSON 文件格式错误：根元素必须是数组")
            return

        imported = 0
        skipped = 0
        with self.driver.session() as session:
            for i, q in enumerate(questions):
                errors = self.validate(q)
                if errors:
                    logger.warning(f"题目 #{i+1} 验证失败: {', '.join(errors)}")
                    skipped += 1
                    continue

                session.execute_write(self._import_one, q, i + 1)
                imported += 1

        logger.info(f"导入完成: {imported} 成功, {skipped} 跳过")

    @staticmethod
    def _import_one(tx, q, position):
        stem = q["text"]
        q_id = q.get("id")
        if not q_id:
            legacy_id = f"mcq_import_{position}"
            matches = tx.run(
                "MATCH (q:MCQuestion) WHERE q.id = $id OR q.text = $stem "
                "RETURN q.id AS id, q.text AS text ORDER BY q.id",
                id=legacy_id, stem=stem,
            ).data()
            same = [r["id"] for r in matches if r["text"] == stem]
            if legacy_id in same:
                q_id = legacy_id
            elif len(same) == 1:
                q_id = same[0]
            elif len(same) > 1:
                raise ValueError(f"同题干对应多个题号，请显式指定 id：{stem}")
            elif matches:
                digest = hashlib.sha256(stem.encode("utf-8")).hexdigest()
                q_id = f"mcq_{digest}"
            else:
                q_id = legacy_id
        fields = {k: q[k] for k in ("text", "option_a", "option_b", "option_c", "option_d",
                                      "correct_answer", "explanation", "difficulty", "layer")}
        fields.update(chapter=q.get("chapter", ""), section=q.get("section", ""))
        tx.run("MERGE (q:MCQuestion {id:$id}) SET q += $fields", id=q_id, fields=fields).consume()
        layer = LAYER_ALIASES.get(q["layer"], q["layer"])
        refs = [name.strip() for name in q.get("references", [])]
        tx.run("""
            MATCH (q:MCQuestion {id:$id})-[r:ABOUT]->(n)
            WHERE (n:Layer AND n.name <> $layer)
               OR ($sync AND n:Entity AND NOT n.name IN $refs)
            DELETE r
        """, id=q_id, layer=layer, refs=refs, sync="references" in q).consume()
        tx.run("""
            MATCH (q:MCQuestion {id:$id})
            MATCH (l:Layer {name:$layer})
            MERGE (q)-[:ABOUT]->(l)
        """, id=q_id, layer=layer).consume()
        tx.run("""
            MATCH (q:MCQuestion {id:$id})
            UNWIND $refs AS ref MATCH (e:Entity {name:ref})
            MERGE (q)-[:ABOUT]->(e)
        """, id=q_id, refs=refs).consume()
        return q_id

    def show_stats(self):
        with self.driver.session() as session:
            total = session.run("MATCH (q:MCQuestion) RETURN count(q) AS c").single()["c"]
            by_layer = {r["layer"]: r["c"] for r in session.run("MATCH (q:MCQuestion) RETURN q.layer AS layer, count(q) AS c")}
            by_diff = {r["d"]: r["c"] for r in session.run("MATCH (q:MCQuestion) RETURN q.difficulty AS d, count(q) AS c")}

        print("\n=== 选择题统计 ===")
        print(f"  总数: {total}")
        print(f"  按层次: {by_layer}")
        print(f"  按难度: {by_diff}")


def main():
    parser = argparse.ArgumentParser(description="批量导入选择题")
    parser.add_argument("--file", default=str(project_root / "data" / "mcq_questions.json"), help="JSON 文件路径")
    parser.add_argument("--exam", default=None, help="导入试卷的 JSON 文件路径")
    parser.add_argument("--stats", action="store_true", help="仅显示统计")
    args = parser.parse_args()

    importer = MCQImporter()
    try:
        if args.exam:
            from src.services.exam_service import ExamService
            # 复用 importer 已建的 driver（原先重复读 env 再建一个连接）
            exam_svc = ExamService(importer.driver)
            result = exam_svc.import_exam_paper(args.exam)
            logger.info(f"试卷导入完成: {result}")
        elif args.stats:
            importer.show_stats()
        else:
            importer.create_indexes()
            importer.import_file(args.file)
            importer.show_stats()
    finally:
        importer.close()


if __name__ == "__main__":
    main()
