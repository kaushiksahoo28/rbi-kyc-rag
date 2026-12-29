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
        self.replies, self.sent, self.waits, self.start = list(replies), [], [], 1_000_000

    def clock(self):
        return self.start + sum(self.waits)

    def __call__(self, url, headers, body, timeout):
        self.sent.append((url, headers, json.loads(body)))
        answer = self.replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def make(tmp_path, network, **settings):
    return LLM({"LLM_PROVIDER": "groq", "LLM_API_KEY": KEY, **settings}, send=network, wait=network.waits.append,
               cache=tmp_path / "replies", log=tmp_path / "requests.jsonl", clock=network.clock)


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
    saved = list((tmp_path / "replies").iterdir())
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
    (reply('{"ok": tr', finish="length"), "cut_off"),
    (reply('', finish="length"), "cut_off"),
    (reply('["a list"]'), "bad_reply"),
    (OSError("no internet"), "offline"),
])
def test_other_problems_are_named(tmp_path, answer, kind):
    assert failure(tmp_path, answer)[0] == kind
    assert not (tmp_path / "replies").exists()      # bad replies are not saved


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


def used(tokens):
    return 200, {}, json.dumps({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                                "usage": {"total_tokens": tokens}})


def test_a_request_can_ask_for_more_reasoning_and_a_longer_reply(tmp_path):
    network = Network(reply())
    make(tmp_path, network).ask("rules", "data", SCHEMA, effort="medium", reply_limit=3000)
    body = network.sent[0][2]
    assert body["reasoning_effort"] == "medium" and body["max_completion_tokens"] == 3000


def test_no_more_than_10_requests_are_sent_in_a_minute(tmp_path):
    network = Network(*[used(10)] * 11)
    llm = make(tmp_path, network)
    for n in range(10):
        llm.ask("rules", f"data {n}", SCHEMA)
    assert network.waits == []
    llm.ask("rules", "data 10", SCHEMA)
    assert sum(network.waits) >= 60


def test_tokens_stay_within_the_minute_limit_even_if_the_next_reply_is_as_long_as_allowed(tmp_path):
    network = Network(used(3000), used(3000), used(3000))
    llm = make(tmp_path, network)
    llm.ask("rules", "data 1", SCHEMA)
    llm.ask("rules", "data 2", SCHEMA)
    assert network.waits == []                                              # 3,000 used, room for 1,500 and a bit
    llm.ask("rules", "data 3", SCHEMA, reply_limit=3000)                    # 6,000 used, so 3,000 more could pass 8,000
    assert sum(network.waits) >= 60


def test_pacing_and_the_daily_count_carry_over_to_the_next_command(tmp_path):
    first = Network(used(7000))
    make(tmp_path, first).ask("rules", "data 1", SCHEMA)
    second = Network(used(10))
    llm = make(tmp_path, second)
    llm.ask("rules", "data 2", SCHEMA)
    assert sum(second.waits) >= 60 and llm.requests_in_a_day() == 2


def test_nothing_is_sent_past_the_daily_limit(tmp_path):
    network = Network(used(10))
    llm = make(tmp_path, network)
    old, today = network.clock() - 90_000, network.clock() - 3_600
    (tmp_path / "requests.jsonl").write_text("".join(
        json.dumps({"time": t, "tokens": 5}) + "\n" for t in [old] * 5 + [today] * 99), encoding="utf-8")
    llm.ask("rules", "data 1", SCHEMA)
    with pytest.raises(LLMError) as error:
        llm.ask("rules", "data 2", SCHEMA)
    assert error.value.kind == "daily_limit" and len(network.sent) == 1


def test_failed_requests_count_and_saved_replies_do_not(tmp_path):
    network = Network(TimeoutError(), used(50))
    llm = make(tmp_path, network)
    llm.ask("rules", "data", SCHEMA)
    llm.ask("rules", "data", SCHEMA)
    assert llm.sent == 2 and llm.requests_in_a_day() == 2


def test_a_local_model_is_not_paced(tmp_path):
    network = Network(*[used(9000)] * 12)
    llm = make(tmp_path, network, LLM_PROVIDER="ollama")
    for n in range(12):
        llm.ask("rules", f"data {n}", SCHEMA)
    assert network.waits == []


def test_the_tokens_and_time_of_a_reply_are_kept_without_the_waiting(tmp_path):
    network = Network((429, {"retry-after": "7"}, ""), reply())
    llm = make(tmp_path, network)
    llm.ask("rules", "data", SCHEMA)
    assert network.waits and llm.last["usage"] == {"total_tokens": 9}
    assert 0 <= llm.last["seconds"] < 5
    again = make(tmp_path, network)
    again.ask("rules", "data", SCHEMA)          # a saved reply still knows what it cost the first time
    assert again.last["usage"] == {"total_tokens": 9} and len(network.sent) == 2


def test_settings_can_come_from_the_environment_for_docker(tmp_path):
    path = tmp_path / ".env"
    path.write_text("LLM_PROVIDER=ollama\nLLM_MODEL=small\n", encoding="utf-8")
    outside = {"LLM_PROVIDER": "groq", "LLM_API_KEY": KEY, "LLM_MODEL": "", "PATH": "/bin"}
    assert read_settings(path, outside) == {"LLM_PROVIDER": "groq", "LLM_API_KEY": KEY, "LLM_MODEL": "small"}
    assert read_settings(tmp_path / "none", {"PATH": "/bin"}) == {}
