import asyncio
import threading

from src.processing import tools as tools_module


def test_web_search_returns_empty_before_slow_worker_finishes(monkeypatch):
    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()

    class SlowSearch:
        def __init__(self, **kwargs):
            assert kwargs["timeout"] == 1

        def text(self, query, max_results, backend):
            worker_started.set()
            release_worker.wait(timeout=5.0)
            worker_finished.set()
            return [{"title": "late", "href": "https://example.com", "body": "late"}]

    monkeypatch.setattr(tools_module, "DDGS", SlowSearch)
    monkeypatch.setenv("HORIZON_WEB_SEARCH_TIMEOUT", "0.1")
    monkeypatch.setenv("HORIZON_WEB_SEARCH_MIN_INTERVAL_SEC", "0")

    async def run():
        try:
            result = await tools_module.WebSearchTool().execute({"query": "slow query"})
            assert result == []
            assert worker_started.is_set()
            assert not worker_finished.is_set()
        finally:
            release_worker.set()

    asyncio.run(run())
    assert worker_finished.is_set()


def test_web_search_invalid_timeout_env_uses_default(monkeypatch):
    seen_timeouts = []

    class FastSearch:
        def __init__(self, **kwargs):
            seen_timeouts.append(kwargs["timeout"])

        def text(self, query, max_results, backend):
            return [{"title": "ok", "href": "https://example.com", "body": "ok"}]

    monkeypatch.setattr(tools_module, "DDGS", FastSearch)
    monkeypatch.setenv("HORIZON_WEB_SEARCH_TIMEOUT", "not-a-number")
    monkeypatch.setenv("HORIZON_WEB_SEARCH_MIN_INTERVAL_SEC", "0")

    result = asyncio.run(tools_module.WebSearchTool().execute({"query": "fast"}))

    assert seen_timeouts == [int(tools_module.WebSearchTool.default_timeout_sec)]
    assert result == [{"title": "ok", "url": "https://example.com", "text": "ok"}]


def test_web_search_retries_202_with_backoff(monkeypatch):
    calls = 0
    sleeps = []

    class RateLimitedOnce:
        def __init__(self, **kwargs):
            pass

        def text(self, query, max_results, backend):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("202 Ratelimit")
            return [{"title": "ok", "href": "https://example.com", "body": "ok"}]

    monkeypatch.setattr(tools_module, "DDGS", RateLimitedOnce)
    monkeypatch.setattr(tools_module.random, "uniform", lambda low, high: 0)
    monkeypatch.setattr(tools_module.time, "sleep", sleeps.append)
    monkeypatch.setenv("HORIZON_WEB_SEARCH_MIN_INTERVAL_SEC", "0")

    tools_module._last_search_started = 0.0
    result = tools_module._search_links("q", 60)

    assert calls == 2
    assert sleeps == [1.0]
    assert result[0]["href"] == "https://example.com"


def test_web_search_paces_separate_calls(monkeypatch):
    clock = [0.0]
    sleeps = []

    class FastSearch:
        def __init__(self, **kwargs):
            pass

        def text(self, query, max_results, backend):
            return [{"title": "ok", "href": "https://example.com", "body": "ok"}]

    def fake_sleep(delay):
        sleeps.append(delay)
        clock[0] += delay

    monkeypatch.setattr(tools_module, "DDGS", FastSearch)
    monkeypatch.setattr(tools_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tools_module.time, "sleep", fake_sleep)
    monkeypatch.setenv("HORIZON_WEB_SEARCH_MIN_INTERVAL_SEC", "5")

    tools_module._last_search_started = -100.0
    tools_module._search_links("first", 60)
    tools_module._search_links("second", 60)

    assert sleeps == [5.0]
