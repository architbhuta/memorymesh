import json

import httpx
import pytest

from memorymesh.llm import LLM, LLMError, LLMUnavailable, get_llm, parse_json, prompt_key


def mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def chat_reply(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


# -- parse_json -----------------------------------------------------------

@pytest.mark.parametrize("text", [
    '{"a": 1}',
    '  {"a": 1}\n',
    '```json\n{"a": 1}\n```',
    '```\n{"a": 1}\n```',
    'Sure! Here you go: {"a": 1} Hope that helps.',
])
def test_parse_json_accepts(text):
    assert parse_json(text) == {"a": 1}


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2]", '{"a": ', "{not json}"])
def test_parse_json_rejects(text):
    with pytest.raises(LLMError):
        parse_json(text)


# -- providers ------------------------------------------------------------

def test_none_provider_is_unavailable():
    llm = LLM("none")
    assert not llm.available and llm.mode == "none"
    with pytest.raises(LLMUnavailable):
        llm.call_json("anything")


def test_unknown_provider_and_missing_config_rejected():
    with pytest.raises(ValueError):
        LLM("gpt-magic")
    with pytest.raises(ValueError):
        LLM("openai_compat", base_url="http://x")   # no model


def test_replay_hit_and_miss(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({prompt_key("known prompt"): {"ok": True}}))
    llm = LLM("replay", cache_path=cache)
    assert llm.available and llm.mode == "replay"
    assert llm.call_json("known prompt") == {"ok": True}
    with pytest.raises(LLMUnavailable):
        llm.call_json("unknown prompt")


def test_replay_missing_cache_file_is_a_miss(tmp_path):
    with pytest.raises(LLMUnavailable):
        LLM("replay", cache_path=tmp_path / "nope.json").call_json("x")


def test_live_call_records_then_serves_from_cache(tmp_path):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return chat_reply('{"action": "REPLACE"}')

    cache = tmp_path / "cache.json"
    llm = LLM("openai_compat", base_url="http://llm.test/v1/", api_key="k", model="m",
              cache_path=cache, client=mock_client(handler))
    assert llm.mode == "live"
    assert llm.call_json("p1") == {"action": "REPLACE"}
    assert llm.call_json("p1") == {"action": "REPLACE"}      # second time: cache, no HTTP
    assert llm.calls == 1 and len(seen) == 1
    assert seen[0]["model"] == "m" and seen[0]["temperature"] == 0
    assert seen[0]["messages"][0]["content"] == "p1"
    assert json.loads(cache.read_text())[prompt_key("p1", "m")] == {"action": "REPLACE"}

    # a fresh replay-only LLM can now serve the recorded answer, offline
    replay = LLM("replay", model="m", cache_path=cache)
    assert replay.call_json("p1") == {"action": "REPLACE"}


def test_live_request_url_and_auth_header(tmp_path):
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        return chat_reply('{"x": 1}')

    LLM("openai_compat", base_url="http://llm.test/v1/", api_key="secret", model="m",
        cache_path=tmp_path / "c.json", client=mock_client(handler)).call_json("p")
    assert captured == {"url": "http://llm.test/v1/chat/completions", "auth": "Bearer secret"}


def test_live_retries_once_on_malformed_json(tmp_path):
    replies = iter(["I think the answer is yes", '{"fixed": true}'])
    llm = LLM("openai_compat", base_url="http://x", model="m", cache_path=tmp_path / "c.json",
              client=mock_client(lambda r: chat_reply(next(replies))))
    assert llm.call_json("p") == {"fixed": True}
    assert llm.calls == 2


def test_live_gives_up_after_two_failures_and_caches_nothing(tmp_path):
    cache = tmp_path / "c.json"
    llm = LLM("openai_compat", base_url="http://x", model="m", cache_path=cache,
              client=mock_client(lambda r: chat_reply("still not json")))
    with pytest.raises(LLMError):
        llm.call_json("p")
    assert llm.calls == 2 and not cache.exists()


def test_live_http_error_is_llm_error(tmp_path):
    llm = LLM("openai_compat", base_url="http://x", model="m", cache_path=tmp_path / "c.json",
              client=mock_client(lambda r: httpx.Response(429, json={"error": "rate limited"})))
    with pytest.raises(LLMError):
        llm.call_json("p")


def test_live_unexpected_response_shape_is_llm_error(tmp_path):
    llm = LLM("openai_compat", base_url="http://x", model="m", cache_path=tmp_path / "c.json",
              client=mock_client(lambda r: httpx.Response(200, json={"nope": 1})))
    with pytest.raises(LLMError):
        llm.call_json("p")


# -- env construction -----------------------------------------------------

def test_get_llm_defaults_to_none():
    assert get_llm({}).provider == "none"
    assert get_llm({"LLM_PROVIDER": ""}).provider == "none"


def test_get_llm_reads_env(tmp_path):
    llm = get_llm({"LLM_PROVIDER": "openai_compat", "LLM_BASE_URL": "http://h/v1/",
                   "LLM_API_KEY": "k", "LLM_MODEL": "m", "LLM_CACHE_PATH": str(tmp_path / "c.json")})
    assert (llm.provider, llm.base_url, llm.api_key, llm.model) == ("openai_compat", "http://h/v1", "k", "m")
    assert llm.cache_path == tmp_path / "c.json"


# -- the shared test double ----------------------------------------------

def test_fake_llm_matches_by_substring_and_falls_back(fake_llm):
    fake_llm.when("NEW:", {"action": "REPLACE"})
    assert fake_llm.call_json("OLD: a NEW: b") == {"action": "REPLACE"}
    with pytest.raises(LLMUnavailable):
        fake_llm.call_json("something else")
    assert len(fake_llm.prompts) == 2
