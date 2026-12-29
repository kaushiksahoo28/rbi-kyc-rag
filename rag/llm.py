"""Ask an LLM for a reply in a fixed format. Change provider with the settings in .env."""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache" / "replies"
LOG = ROOT / "cache" / "requests.jsonl"      # when each request was sent and the tokens it used
TIMEOUT = 30            # seconds
LOCAL_TIMEOUT = 600     # a model on a laptop is slow
LONGEST_WAIT = 60       # a longer rate limit is reported, not waited for

REPLY_LIMIT = 1500      # tokens, including the LLM's reasoning
MINUTE, DAY = 61, 24 * 60 * 60 + 60     # seconds, with a little to spare

# limits: requests a minute, tokens a minute, requests a day, tokens a day
PROVIDERS = {
    "groq": {
        "url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "effort": "low",
        "limits": (10, 8_000, 100, 200_000),
    },
    "ollama": {"url": "http://localhost:11434/v1", "model": "qwen3.5:4b", "effort": None, "limits": None},
}


class LLMError(Exception):
    """A problem to show to the user. The message never includes the key or the provider's reply."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def read_settings(path=ROOT / ".env", environment=os.environ):
    """The NAME=value lines of a .env file. Docker passes the same names as environment variables, which win."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines() if Path(path).exists() else []
    pairs = (line.split("=", 1) for line in lines if "=" in line and not line.lstrip().startswith("#"))
    settings = {name.strip(): value.strip().strip("\"'") for name, value in pairs}
    return settings | {name: value for name, value in environment.items() if name.startswith("LLM_") and value}


class NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect could carry the key to another site."""

    def redirect_request(self, *args):
        return None


def send_request(url, headers, body, timeout):
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.build_opener(NoRedirects).open(request, timeout=timeout) as reply:
            return reply.status, {k.lower(): v for k, v in reply.headers.items()}, reply.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, {k.lower(): v for k, v in error.headers.items()}, error.read().decode("utf-8", "replace")
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise TimeoutError from None
        raise


class LLM:
    def __init__(self, settings=None, send=send_request, wait=time.sleep, cache=CACHE, log=LOG,
                 clock=time.time):
        settings = read_settings() if settings is None else settings
        self.provider = settings.get("LLM_PROVIDER") or "groq"
        if self.provider not in PROVIDERS:
            raise LLMError("settings", f"LLM_PROVIDER must be one of: {', '.join(PROVIDERS)}")
        preset = PROVIDERS[self.provider]
        self.url = (settings.get("LLM_URL") or preset["url"]).rstrip("/") + "/chat/completions"
        self.model = settings.get("LLM_MODEL") or preset["model"]
        self.effort, self.limits = preset["effort"], preset["limits"]
        self.local = self.url.startswith(("http://localhost:", "http://127.0.0.1:"))
        self._key = settings.get("LLM_API_KEY", "")
        self.send, self.wait, self.cache, self.log, self.clock = send, wait, Path(cache), Path(log), clock
        self.sent = self.tokens = self.waited = 0
        self.last = None        # the latest reply with its usage and seconds, as saved

    def ask(self, instructions, data, schema, effort=None, reply_limit=REPLY_LIMIT):
        """The reply as a dictionary. The same prompt, model and settings are only ever sent once."""
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": data}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "reply", "strict": True, "schema": schema}},
        }
        if self.effort:
            body |= {"reasoning_effort": effort or self.effort, "max_completion_tokens": reply_limit}
        else:
            body["max_tokens"] = reply_limit
        name = hashlib.sha256(json.dumps([self.url, body], sort_keys=True).encode()).hexdigest()
        saved = self.cache / f"{name}.json"
        if saved.exists():
            self.last = json.loads(saved.read_text(encoding="utf-8"))
            return self.last["reply"]
        start, waited = time.perf_counter(), self.waited
        # Three characters a token is on the high side for these prompts (about four in practice).
        reply, usage = self.read_reply(self.request(body, len(instructions + data) // 3 + reply_limit))
        # Waiting for the free limits is left out of the time.
        seconds = max(time.perf_counter() - start - (self.waited - waited), 0)
        self.last = {"url": self.url, "request": body, "reply": reply, "usage": usage, "seconds": round(seconds, 2)}
        self.cache.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(self.last, ensure_ascii=False, indent=1), encoding="utf-8")
        return reply

    def pause(self, seconds):
        self.waited += seconds
        self.wait(seconds)

    def past_requests(self, seconds):
        """The requests of the last so many seconds, from this command and earlier ones."""
        if not self.log.exists():
            return []
        entries = map(json.loads, self.log.read_text(encoding="utf-8").splitlines())
        return [e for e in entries if e["time"] > self.clock() - seconds]

    def requests_in_a_day(self):
        return len(self.past_requests(DAY))

    def pace(self, tokens):
        """Wait until a request that could use this many tokens fits the limits."""
        if not self.limits:
            return
        minute_requests, minute_tokens, day_requests, day_tokens = self.limits
        day = self.past_requests(DAY)
        if len(day) >= day_requests or sum(e["tokens"] for e in day) + tokens > day_tokens:
            raise LLMError("daily_limit", "The free daily limit is used up. Try again tomorrow.")
        while recent := self.past_requests(MINUTE):
            if len(recent) < minute_requests and sum(e["tokens"] for e in recent) + tokens <= minute_tokens:
                break
            self.pause(max(recent[0]["time"] + MINUTE - self.clock(), 0.1))

    def record(self, tokens):
        self.sent, self.tokens = self.sent + 1, self.tokens + tokens
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": self.clock(), "tokens": tokens}) + "\n")

    def request(self, body, most_tokens):
        if not self.local and not self.url.startswith("https://"):
            raise LLMError("settings", "LLM_URL must start with https://, so the key stays private.")
        if not self.local and not self._key:
            raise LLMError("no_key", "No API key found. Add LLM_API_KEY to the .env file.")
        headers = {"Content-Type": "application/json", "User-Agent": "python-client/1.0"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        for last_try in (False, True):
            self.pace(most_tokens)
            tokens = most_tokens        # assume the most until the reply says what was used
            try:
                status, reply_headers, text = self.send(self.url, headers, json.dumps(body).encode(),
                                                        LOCAL_TIMEOUT if self.local else TIMEOUT)
                tokens = self.used_tokens(status, text, most_tokens)
            except TimeoutError:
                if last_try:
                    raise LLMError("timeout", "The LLM took too long to reply, twice.") from None
                continue
            except OSError:
                raise LLMError("offline", "The LLM could not be reached. Check the internet connection.") from None
            finally:
                self.record(tokens)
            if status == 429:
                seconds = self.seconds_to_wait(reply_headers)
                if seconds > LONGEST_WAIT:
                    raise LLMError("daily_limit", f"The free limit is used up. Try again in about {seconds / 60:.0f} minutes.")
                if last_try:
                    raise LLMError("rate_limit", "Too many requests this minute. Try again shortly.")
                self.pause(seconds)
                continue
            return self.check_status(status, text)

    @staticmethod
    def used_tokens(status, text, most_tokens):
        if status == 429:
            return 0
        try:
            return json.loads(text)["usage"]["total_tokens"]
        except (ValueError, KeyError, TypeError):
            return most_tokens

    @staticmethod
    def seconds_to_wait(headers):
        try:
            return float(headers.get("retry-after", 20))
        except ValueError:
            return 20.0

    @staticmethod
    def check_status(status, text):
        if status == 200:
            return text
        if status in (401, 403):
            raise LLMError("bad_key", "The LLM provider refused the API key. Check LLM_API_KEY in the .env file.")
        if status == 404:
            raise LLMError("no_model", "The LLM provider does not have this model any more. Check LLM_MODEL.")
        if status == 400 and "json_validate_failed" in text:
            raise LLMError("bad_reply", "The LLM's reply was not in the expected format.")
        raise LLMError("service", f"The LLM provider returned an error (code {status}).")

    @staticmethod
    def read_reply(text):
        try:
            whole = json.loads(text)
            choice = whole["choices"][0]
            if choice.get("finish_reason") == "length":
                raise LLMError("cut_off", "The LLM's reply was cut off before it finished.")
            reply = json.loads(choice["message"]["content"])
        except (ValueError, KeyError, IndexError, TypeError):
            reply = None
        if not isinstance(reply, dict) or choice.get("finish_reason") != "stop":
            raise LLMError("bad_reply", "The LLM's reply was not in the expected format.")
        return reply, whole.get("usage")


def describe(settings):
    """What the settings say, without the key itself. Nothing is sent."""
    llm = LLM(settings)
    found = "yes (not shown)" if llm._key else "not needed" if llm.local else "no"
    return f"Provider: {llm.provider}. Model: {llm.model}. Key found: {found}."


if __name__ == "__main__":
    print(describe(read_settings()))
