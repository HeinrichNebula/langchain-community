"""Unit tests for CachlySemanticCache — all network calls are mocked."""

from __future__ import annotations

import json
from io import BytesIO
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.load.dump import dumps
from langchain_core.outputs import Generation

from langchain_community.cache import CachlySemanticCache

VECTOR_URL = "https://api.cachly.dev/v1/sem/test_token"
PROMPT = "What is semantic caching?"
LLM_STRING = "gpt-4o:temperature=0"
GENERATION = Generation(text="Semantic caching stores answers by meaning.")


def _make_response(body: Any, status: int = 200) -> MagicMock:
    """Build a mock urllib response context manager."""
    raw = json.dumps(body).encode()
    mock_resp = MagicMock()
    mock_resp.status = status
    mock_resp.read.return_value = raw
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = MagicMock(return_value=False)
    return mock_resp


@pytest.fixture()
def cache() -> CachlySemanticCache:
    return CachlySemanticCache(vector_url=VECTOR_URL, threshold=0.92, ttl=3600)


class TestLookup:
    def test_hit_returns_generation(self, cache: CachlySemanticCache) -> None:
        serialized = dumps(GENERATION)
        resp_body = {"results": [{"value": serialized, "score": 0.97}]}

        with patch.object(cache._urllib, "Request") as mock_req_cls, \
             patch.object(cache._urllib, "urlopen", return_value=_make_response(resp_body)):
            result = cache.lookup(PROMPT, LLM_STRING)

        assert result is not None
        assert len(result) == 1
        assert result[0].text == GENERATION.text

    def test_miss_returns_none(self, cache: CachlySemanticCache) -> None:
        resp_body = {"results": []}

        with patch.object(cache._urllib, "urlopen", return_value=_make_response(resp_body)):
            result = cache.lookup(PROMPT, LLM_STRING)

        assert result is None

    def test_http_error_returns_none(self, cache: CachlySemanticCache) -> None:
        with patch.object(cache._urllib, "urlopen", side_effect=OSError("timeout")):
            result = cache.lookup(PROMPT, LLM_STRING)

        assert result is None

    def test_non_200_returns_none(self, cache: CachlySemanticCache) -> None:
        with patch.object(cache._urllib, "urlopen", return_value=_make_response({}, status=503)):
            result = cache.lookup(PROMPT, LLM_STRING)

        assert result is None


class TestUpdate:
    def test_update_posts_serialized_generation(self, cache: CachlySemanticCache) -> None:
        with patch.object(cache._urllib, "urlopen", return_value=_make_response({"ok": True})) as mock_open, \
             patch.object(cache._urllib, "Request") as mock_req_cls:
            cache.update(PROMPT, LLM_STRING, [GENERATION])
            mock_req_cls.assert_called_once()
            _, kwargs = mock_req_cls.call_args
            body = json.loads(mock_req_cls.call_args[0][1])
            assert body["key"] == PROMPT
            assert body["ttl"] == 3600

    def test_update_empty_list_is_noop(self, cache: CachlySemanticCache) -> None:
        with patch.object(cache._urllib, "urlopen") as mock_open:
            cache.update(PROMPT, LLM_STRING, [])
            mock_open.assert_not_called()

    def test_update_http_error_does_not_raise(self, cache: CachlySemanticCache) -> None:
        with patch.object(cache._urllib, "urlopen", side_effect=OSError("conn refused")):
            cache.update(PROMPT, LLM_STRING, [GENERATION])  # must not raise


class TestNamespace:
    def test_same_llm_string_same_namespace(self, cache: CachlySemanticCache) -> None:
        assert cache._namespace(LLM_STRING) == cache._namespace(LLM_STRING)

    def test_different_llm_string_different_namespace(self, cache: CachlySemanticCache) -> None:
        assert cache._namespace("gpt-4o") != cache._namespace("gpt-3.5-turbo")

    def test_namespace_is_prefixed(self, cache: CachlySemanticCache) -> None:
        assert cache._namespace(LLM_STRING).startswith("lc:")


class TestClear:
    def test_clear_posts_flush(self, cache: CachlySemanticCache) -> None:
        with patch.object(cache._urllib, "urlopen", return_value=_make_response({"ok": True})), \
             patch.object(cache._urllib, "Request") as mock_req_cls:
            cache.clear(llm_string=LLM_STRING)
            url = mock_req_cls.call_args[0][0]
            assert "/flush" in url


@pytest.mark.asyncio
class TestAsync:
    async def test_alookup_delegates_to_lookup(self, cache: CachlySemanticCache) -> None:
        with patch.object(cache, "lookup", return_value=[GENERATION]) as mock_lookup:
            result = await cache.alookup(PROMPT, LLM_STRING)
            mock_lookup.assert_called_once_with(PROMPT, LLM_STRING)
            assert result == [GENERATION]

    async def test_aupdate_delegates_to_update(self, cache: CachlySemanticCache) -> None:
        with patch.object(cache, "update") as mock_update:
            await cache.aupdate(PROMPT, LLM_STRING, [GENERATION])
            mock_update.assert_called_once_with(PROMPT, LLM_STRING, [GENERATION])
