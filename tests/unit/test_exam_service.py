"""ExamService 推荐打分确定性测试（_score_jitter 用 md5 替代 hash()）"""

import hashlib

from src.services.exam_service import ExamService, _score_jitter


class _StubDriver:
    def __init__(self, rows):
        self._rows = rows
        self.session_calls = 0

    def session(self):
        driver = self
        driver.session_calls += 1

        class _Session:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def run(self, query, **kwargs):
                class _Result:
                    def data(self):
                        return driver._rows

                return _Result()

        return _Session()


class _StubTracker:
    def get_weak_point_profile(self, session_id):
        return {
            "layer": [{"value": "网络层", "error_count": 5}],
            "difficulty": [],
            "chapter": [],
        }

    def get_quiz_done_ids(self, session_id):
        return set()


def _make_questions(n: int = 40) -> list:
    return [
        {
            "id": f"q-{i:03d}",
            "text": f"题目 {i}",
            "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D",
            "difficulty": ["basic", "medium", "hard"][i % 3],
            "layer": ["物理层", "数据链路层", "网络层", "传输层", "应用层"][i % 5],
            "chapter": str(i % 7 + 1),
        }
        for i in range(n)
    ]


class TestScoreJitter:

    def test_matches_md5_reference(self):
        qid = "mcq-0001"
        expected = (int(hashlib.md5(qid.encode()).hexdigest()[:8], 16) % 100) / 100 * 0.3
        assert _score_jitter(qid) == expected

    def test_range(self):
        for i in range(100):
            jitter = _score_jitter(f"q-{i}")
            assert 0.0 <= jitter < 0.3


class TestGetRecommendations:

    def test_selection_stable_across_instances(self):
        """同一输入下推荐选中集合稳定（跨 worker/实例确定性）"""
        driver = _StubDriver(_make_questions())
        tracker = _StubTracker()
        ids1 = {q["id"] for q in ExamService(driver, tracker).get_recommendations("s1", limit=10)["questions"]}
        ids2 = {q["id"] for q in ExamService(driver, tracker).get_recommendations("s1", limit=10)["questions"]}
        assert ids1 == ids2
        assert len(ids1) == 10

    def test_respects_limit_and_profile_shape(self):
        driver = _StubDriver(_make_questions())
        result = ExamService(driver, tracker := _StubTracker()).get_recommendations("s1", limit=7)
        assert len(result["questions"]) == 7
        assert result["analysis"]["total"] == 7
        assert set(result["analysis"]["by_layer"]) <= {"物理层", "数据链路层", "网络层", "传输层", "应用层"}


class TestAnalysisCache:

    def test_question_bank_cached(self):
        """TTL 内重复推荐只拉一次全量题库"""
        driver = _StubDriver(_make_questions())
        svc = ExamService(driver, _StubTracker())
        svc.get_recommendations("s1", limit=5)
        svc.get_recommendations("s1", limit=5)
        assert driver.session_calls == 1

    def test_question_bank_cache_expires(self):
        driver = _StubDriver(_make_questions())
        svc = ExamService(driver, _StubTracker())
        svc._load_question_bank(ttl=0)
        svc._load_question_bank(ttl=0)
        assert driver.session_calls == 2

    def test_ttl_cache_hits(self):
        """TTL 内重复 GET 只触发一次 LLM 分析"""
        svc = ExamService(_StubDriver([]), _StubTracker())
        calls = {"n": 0}

        def fake_analyze(*args, **kwargs):
            calls["n"] += 1
            return {"summary": "x"}

        svc.analyze_weaknesses = fake_analyze
        assert svc.get_analysis_cached("s1") == {"summary": "x"}
        assert svc.get_analysis_cached("s1") == {"summary": "x"}
        assert calls["n"] == 1

    def test_ttl_expiry_refetches(self):
        svc = ExamService(_StubDriver([]), _StubTracker())
        calls = {"n": 0}

        def fake_analyze(*args, **kwargs):
            calls["n"] += 1
            return {"summary": "x"}

        svc.analyze_weaknesses = fake_analyze
        svc.get_analysis_cached("s1", ttl=0)
        svc.get_analysis_cached("s1", ttl=0)
        assert calls["n"] == 2

    def test_cache_is_per_session(self):
        svc = ExamService(_StubDriver([]), _StubTracker())
        seen = []

        def fake_analyze(session_id="", **kwargs):
            seen.append(session_id)
            return {"summary": session_id}

        svc.analyze_weaknesses = fake_analyze
        svc.get_analysis_cached("s1")
        svc.get_analysis_cached("s2")
        assert seen == ["s1", "s2"]
