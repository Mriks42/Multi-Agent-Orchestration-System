import pytest

from mas.tools import build_search_tool


def test_none_backend_returns_no_sources():
    assert build_search_tool("none")("anything") == []


def test_unknown_backend_is_rejected_at_build_time():
    with pytest.raises(ValueError, match="unknown search backend"):
        build_search_tool("bing")


def test_search_failure_degrades_to_empty_instead_of_crashing_the_run(monkeypatch):
    import mas.tools.search as search_mod

    class Boom:
        def __enter__(self): raise RuntimeError("network down")
        def __exit__(self, *a): return False

    monkeypatch.setitem(__import__("sys").modules, "ddgs", type("m", (), {"DDGS": Boom}))
    monkeypatch.setattr(search_mod, "_sleep", lambda seconds: None)
    assert search_mod._duckduckgo_search("query") == []


def _flaky_ddgs(failures: int, calls: list):
    """A DDGS that answers "No results found" `failures` times, then works."""
    class Flaky:
        def __enter__(self): return self
        def __exit__(self, *a): return False

        def text(self, query, max_results=5):
            calls.append(query)
            if len(calls) <= failures:
                raise RuntimeError("No results found.")
            return [{"title": "Q1 results", "href": "https://ir.example/q1", "body": "revenue"}]

    return type("m", (), {"DDGS": Flaky})


def test_a_throttled_search_is_retried_and_recovers(monkeypatch):
    import mas.tools.search as search_mod

    calls, waits = [], []
    monkeypatch.setitem(__import__("sys").modules, "ddgs", _flaky_ddgs(2, calls))
    monkeypatch.setattr(search_mod, "_sleep", waits.append)

    sources = search_mod._duckduckgo_search("datadog q1 2025 results")
    assert [s.url for s in sources] == ["https://ir.example/q1"]
    assert len(calls) == 3, "two throttled answers, then success"
    assert waits[1] > waits[0], "the backoff grows"


def test_retries_are_bounded(monkeypatch):
    import mas.tools.search as search_mod

    calls = []
    monkeypatch.setitem(__import__("sys").modules, "ddgs", _flaky_ddgs(99, calls))
    monkeypatch.setattr(search_mod, "_sleep", lambda seconds: None)

    assert search_mod._duckduckgo_search("nothing here") == []
    assert len(calls) == search_mod.RETRIES + 1
