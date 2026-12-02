import ssl

import aiohttp
import certifi

from ...utils import EnvUtils, async_file_cache, get_logger
from ..utils import ContentFilter

logger = get_logger(__name__)


class KeenableSearch:
    """Search service provided by Keenable.

    - API key: `KEENABLE_API_KEY`
    - Ref: https://docs.keenable.ai/api-reference/search
    """

    def __init__(self, config: dict = None) -> None:
        self.keenable_url = "https://api.keenable.ai/v1/search"
        self.keenable_header = {"X-API-Key": EnvUtils.get_env("KEENABLE_API_KEY"), "Content-Type": "application/json"}
        config = config or {}
        # `search_params` holds Google-only fields such as gl/hl, which Keenable rejects,
        # so Keenable takes its own optional fields, e.g. {"mode": "realtime"}.
        self.keenable_params = config.get("keenable_params", {})
        search_banned_sites = config.get("search_banned_sites", [])
        self.content_filter = ContentFilter(search_banned_sites) if search_banned_sites else None

        # Create SSL context with certifi certificates
        self.ssl_context = ssl.create_default_context(cafile=certifi.where())

    def build_request_body(self, query: str) -> dict:
        # fetch 10 results (like the google engine) and cap snippets so the output stays compact
        return {"query": query, "max_results": 10, "snippet_max_length": 500, **self.keenable_params}

    async def search(self, query: str, num_results: int = 5) -> str:
        """standard search interface."""
        res = await self.search_keenable(query)
        # filter
        if self.content_filter:
            results = self.content_filter.filter_results(res["results"], num_results, "url")
        else:
            results = res["results"][:num_results]
        # format
        formatted_results = []
        for i, r in enumerate(results, 1):
            formatted_results.append(f"{i}. {r['title']} ({r['url']})")
            if r.get("snippet"):
                formatted_results[-1] += f"\nsnippet: {r['snippet']}"
        msg = "\n".join(formatted_results)
        return msg

    @async_file_cache(expire_time=None)
    async def search_keenable(self, query: str) -> dict:
        """Call the Keenable search API and cache the results.

        Returns:
            {
                "query": ...
                "mode": ...
                "results": [{"title": ..., "url": ..., "snippet": ..., "published_at": ...}]
            }
        """
        connector = aiohttp.TCPConnector(ssl=self.ssl_context)
        async with aiohttp.ClientSession(connector=connector) as session:
            async with session.post(
                self.keenable_url, headers=self.keenable_header, json=self.build_request_body(query)
            ) as response:
                response.raise_for_status()  # avoid cache error!
                results = await response.json()
                return results
