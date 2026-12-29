"""The LLM connection, with a fake network."""
import json
import subprocess

import pytest

from rag.llm import LLM, LLMError, describe, read_settings

KEY = "gsk_test_not_a_real_key"
SCHEMA = {"type": "object"}


def reply(content='{"ok": true}', finish="stop"):
    return 200, {}, json.dumps({"choices": [{"message": {"content": content}, "finish_reason": finish}],
                                "usage": {"total_tokens": 9}})


class Network:
    """Gives the prepared replies in order and remembers what was sent."""

    def __init__(self, *replies):
        self.replies, self.sent, self.waits = list(replies), [], []

    def __call__(self, url, headers, body, timeout):
        self.sent.append((url, headers, json.loads(body)))
        answer = self.replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def make(tmp_path, network, **settings):
    return LLM({"LLM_PROVIDER": "groq", "LLM_API_KEY": KEY, **settings}, send=network, wait=network.waits.append,
               cache=tmp_path)


def failure(tmp_path, *replies):
    network = Network(*replies)
    with pytest.raises(LLMError) as error:
        make(tmp_path, network).ask("rules", "data", SCHEMA)
    assert KEY not in str(error.value)
    return error.value.kind, network


def test_groq_is_asked_for_a_fixed_format_and_instructions_stay_apart_from_data(tmp_path):
    network = Network(reply())
    assert make(tmp_path, network).ask("rules", "data", SCHEMA) == {"ok": True}
    url, headers, body = network.sent[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert body["model"] == "openai/gpt-oss-120b" and body["temperature"] == 0
    assert body["messages"] == [{"role": "system", "content": "rules"}, {"role": "user", "content": "data"}]
    assert body["response_format"]["json_schema"]["strict"] is True


def test_the_same_question_is_only_sent_once(tmp_path):
    network = Network(reply(), reply('{"ok": false}'), reply('{"ok": 3}'))
    assert make(tmp_path, network).ask("rules", "data", SCHEMA) == {"ok": True}
    assert make(tmp_path, network).ask("rules", "data", SCHEMA) == {"ok": True}
    assert len(network.sent) == 1
    assert make(tmp_path, network).ask("rules", "other data", SCHEMA) == {"ok": False}
    assert make(tmp_path, network, LLM_MODEL="other").ask("rules", "data", SCHEMA) == {"ok": 3}


def test_saved_replies_never_hold_the_key(tmp_path):
    make(tmp_path, Network(reply())).ask("rules", "data", SCHEMA)
    saved = list(tmp_path.iterdir())
    assert len(saved) == 1 and KEY not in saved[0].read_text(encoding="utf-8")


def test_a_short_rate_limit_waits_and_tries_once_more(tmp_path):
    network = Network((429, {"retry-after": "7"}, ""), reply())
    assert make(tmp_path, network).ask("rules", "data", SCHEMA) == {"ok": True}
    assert network.waits == [7]
    assert failure(tmp_path / "b", (429, {"retry-after": "7"}, ""), (429, {"retry-after": "7"}, ""))[0] == "rate_limit"


def test_a_long_rate_limit_is_reported_at_once(tmp_path):
    kind, network = failure(tmp_path, (429, {"retry-after": "4000"}, ""))
    assert kind == "daily_limit" and network.waits == []


def test_a_timeout_is_tried_once_more(tmp_path):
    assert make(tmp_path, Network(TimeoutError(), reply())).ask("rules", "data", SCHEMA) == {"ok": True}
    assert failure(tmp_path / "b", TimeoutError(), TimeoutError())[0] == "timeout"


@pytest.mark.parametrize("answer, kind", [
    ((401, {}, f"bad key {KEY}"), "bad_key"),
    ((404, {}, "no such model"), "no_model"),
    ((400, {}, '{"error": {"code": "json_validate_failed"}}'), "bad_reply"),
    ((500, {}, "oops"), "service"),
    ((200, {}, "<html>"), "bad_reply"),
    ((200, {}, '{"choices": []}'), "bad_reply"),
    (reply("not json"), "bad_reply"),
    (reply('{"ok": tr', finish="length"), "bad_reply"),
    (reply('["a list"]'), "bad_reply"),
    (OSError("no internet"), "offline"),
])
def test_other_problems_are_named(tmp_path, answer, kind):
    assert failure(tmp_path, answer)[0] == kind
    assert list(tmp_path.iterdir()) == []       # bad replies are not saved


def test_a_missing_key_is_reported_without_sending_anything(tmp_path):
    network = Network()
    with pytest.raises(LLMError) as error:
        make(tmp_path, network, LLM_API_KEY="").ask("rules", "data", SCHEMA)
    assert error.value.kind == "no_key" and network.sent == []


def test_swapping_to_a_local_model_needs_only_the_settings(tmp_path):
    network = Network(reply())
    make(tmp_path, network, LLM_PROVIDER="ollama", LLM_API_KEY="").ask("rules", "data", SCHEMA)
    url, headers, body = network.sent[0]
    assert url.startswith("http://localhost:11434/") and "Authorization" not in headers
    assert body["model"] == "qwen3.5:4b"


def test_the_key_is_never_sent_over_plain_http_elsewhere(tmp_path):
    with pytest.raises(LLMError):
        make(tmp_path, Network(), LLM_URL="http://example.com/v1").ask("rules", "data", SCHEMA)


def test_env_file_is_read_and_ignored_by_git(tmp_path):
    path = tmp_path / ".env"
    path.write_text("\ufeff# my settings\nLLM_PROVIDER = groq\nLLM_API_KEY=\"abc=1\"\n\n", encoding="utf-8")
    assert read_settings(path) == {"LLM_PROVIDER": "groq", "LLM_API_KEY": "abc=1"}
    assert read_settings(tmp_path / "missing") == {}
    ignored = subprocess.run(["git", "check-ignore", ".env", "cache/replies/x.json"], capture_output=True, text=True)
    assert ignored.stdout.split() == [".env", "cache/replies/x.json"]
    example = subprocess.run(["git", "check-ignore", ".env.example"], capture_output=True, text=True)
    assert example.stdout == ""


def test_the_key_check_says_yes_or_no_and_never_shows_the_key():
    assert describe({"LLM_API_KEY": KEY}) == "Provider: groq. Model: openai/gpt-oss-120b. Key found: yes (not shown)."
    assert describe({}).endswith("Key found: no.")
