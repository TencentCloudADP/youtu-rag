"""Offline tests for the Keenable search engine (no API key or network needed)."""

from utu.tools.search.keenable_search import KeenableSearch

FAKE_RESPONSE = {
    "query": "shanghai weather",
    "mode": "pro",
    "results": [
        {"title": "HF page", "url": "https://huggingface.co/x", "snippet": "skip me"},
        {"title": "Weather", "url": "https://weather.example.com/shanghai", "snippet": "Sunny, 12C"},
        {"title": "No snippet", "url": "https://example.org/a"},
        {"title": "Third", "url": "https://example.org/b", "snippet": "c"},
    ],
}


def _engine(monkeypatch, config=None) -> KeenableSearch:
    monkeypatch.setenv("KEENABLE_API_KEY", "test-key")
    engine = KeenableSearch(config)

    async def fake_search_keenable(query: str) -> dict:
        return FAKE_RESPONSE

    monkeypatch.setattr(engine, "search_keenable", fake_search_keenable)
    return engine


def test_request_shape(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "test-key")
    engine = KeenableSearch({"keenable_params": {"mode": "realtime"}, "search_params": {"gl": "cn"}})
    assert engine.keenable_url == "https://api.keenable.ai/v1/search"
    assert engine.keenable_header["X-API-Key"] == "test-key"
    # google-only search_params (gl/hl) are not forwarded
    assert engine.build_request_body("q") == {
        "query": "q",
        "max_results": 10,
        "snippet_max_length": 500,
        "mode": "realtime",
    }


async def test_search_formats_results(monkeypatch):
    msg = await _engine(monkeypatch).search("shanghai weather", num_results=3)
    assert msg.splitlines() == [
        "1. HF page (https://huggingface.co/x)",
        "snippet: skip me",
        "2. Weather (https://weather.example.com/shanghai)",
        "snippet: Sunny, 12C",
        "3. No snippet (https://example.org/a)",
    ]


async def test_search_banned_sites(monkeypatch):
    engine = _engine(monkeypatch, {"search_banned_sites": [r"https://huggingface\.co"]})
    msg = await engine.search("shanghai weather", num_results=2)
    assert "huggingface.co" not in msg
    assert msg.startswith("1. Weather (https://weather.example.com/shanghai)")
    assert "2. No snippet (https://example.org/a)" in msg


def test_toolkit_selects_keenable(monkeypatch):
    from utu.config import ConfigLoader
    from utu.tools import SearchToolkit

    monkeypatch.setenv("KEENABLE_API_KEY", "test-key")
    config = ConfigLoader.load_toolkit_config("search")
    assert config.config["search_engine"] == "google"  # default unchanged
    config.config["search_engine"] = "keenable"
    toolkit = SearchToolkit(config=config)
    assert isinstance(toolkit.search_engine, KeenableSearch)
