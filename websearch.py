"""Fallback knowledge source used when the vector DB context is graded
irrelevant.

By default this is an offline mock over `docs.WEB_SNIPPETS`, so the demo is
reproducible anywhere. Pass --live to query the free DuckDuckGo Instant
Answer API instead (no key needed); production systems would use a scraping
or search API such as Firecrawl here.
"""

from docs import WEB_SNIPPETS
from index import VectorIndex


class MockWebSearch:
    """Offline 'web search' over a handful of canned snippets."""

    def __init__(self):
        self.index = VectorIndex(WEB_SNIPPETS, text_key="content")

    def search(self, query, k=2):
        hits = self.index.search(query, k=k)
        return [
            {"title": r["title"], "content": r["content"], "url": r["url"]}
            for r, score in hits
            if score > 0.0
        ]


class DuckDuckGoSearch:
    """Live fallback using DuckDuckGo's Instant Answer API (best effort)."""

    def search(self, query, k=2):
        import requests

        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        if data.get("AbstractText"):
            results.append(
                {
                    "title": data.get("Heading", query),
                    "content": data["AbstractText"],
                    "url": data.get("AbstractURL", ""),
                }
            )
        for topic in data.get("RelatedTopics", []):
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(
                    {
                        "title": topic.get("Text", "")[:60],
                        "content": topic["Text"],
                        "url": topic.get("FirstURL", ""),
                    }
                )
            if len(results) >= k:
                break
        return results[:k]
