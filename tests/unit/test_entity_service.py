"""EntityService.get_all_entity_names 缓存行为测试（异常不得负缓存）"""

from src.services.entity_service import EntityService


class _FlakyDriver:
    """前 fail_times 次 session.run 抛异常，之后返回固定记录"""

    def __init__(self, fail_times: int = 0, names=("TCP", "IP")):
        self._fail_times = fail_times
        self._names = list(names)
        self.run_calls = 0

    def session(self):
        driver = self

        class _Session:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def run(self, query, **kwargs):
                driver.run_calls += 1
                if driver.run_calls <= driver._fail_times:
                    raise RuntimeError("neo4j unavailable")
                records = [{"name": n} for n in driver._names]

                class _Result:
                    def __iter__(self):
                        return iter(records)

                return _Result()

        return _Session()


class TestGetAllEntityNames:

    def test_exception_not_negatively_cached(self):
        """首次查询失败返回空列表，但不得把空列表缓存到进程重启"""
        driver = _FlakyDriver(fail_times=1)
        svc = EntityService(driver)
        assert svc.get_all_entity_names() == []
        # Neo4j 恢复后必须重新发起查询而不是返回缓存的空列表
        assert svc.get_all_entity_names() == ["TCP", "IP"]
        assert driver.run_calls == 2

    def test_success_result_cached(self):
        driver = _FlakyDriver(fail_times=0)
        svc = EntityService(driver)
        assert svc.get_all_entity_names() == ["TCP", "IP"]
        assert svc.get_all_entity_names() == ["TCP", "IP"]
        assert driver.run_calls == 1

    def test_sorted_by_length_desc(self):
        driver = _FlakyDriver(fail_times=0, names=("IP", "CSMA/CD", "TCP"))
        svc = EntityService(driver)
        assert svc.get_all_entity_names() == ["CSMA/CD", "TCP", "IP"]
