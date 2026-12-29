"""Ask an LLM for a reply in a fixed format. Change provider with the settings in .env."""
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache" / "replies"
TIMEOUT = 30            # seconds
LOCAL_TIMEOUT = 600     # a model on a laptop is slow
LONGEST_WAIT = 60       # a longer rate limit is reported, not waited for

PROVIDERS = {
    "groq": {
        "url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "extra": {"reasoning_effort": "low", "max_completion_tokens": 1500},
    },
    "ollama": {"url": "http://localhost:11434/v1", "model": "qwen3.5:4b", "extra": {"max_tokens": 1500}},
}


class LLMError(Exception):
    """A problem to show to the user. The message never includes the key or the provider's reply."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def read_settings(path=ROOT / ".env"):
    """The NAME=value lines of a .env file."""
    if not Path(path).exists():
        return {}
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    pairs = (line.split("=", 1) for line in lines if "=" in line and not line.lstrip().startswith("#"))
    return {name.strip(): value.strip().strip("\"'") for name, value in pairs}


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
    def __init__(self, settings=None, send=send_request, wait=time.sleep, cache=CACHE):
        settings = read_settings() if settings is None else settings
        self.provider = settings.get("LLM_PROVIDER") or "groq"
        if self.provider not in PROVIDERS:
            raise LLMError("settings", f"LLM_PROVIDER must be one of: {', '.join(PROVIDERS)}")
        preset = PROVIDERS[self.provider]
        self.url = (settings.get("LLM_URL") or preset["url"]).rstrip("/") + "/chat/completions"
        self.model = settings.get("LLM_MODEL") or preset["model"]
        self.extra = preset["extra"]
        self.local = self.url.startswith(("http://localhost:", "http://127.0.0.1:"))
        self._key = settings.get("LLM_API_KEY", "")
        self.send, self.wait, self.cache = send, wait, Path(cache)

    def ask(self, instructions, data, schema):
        """The reply as a dictionary. The same prompt, model and settings are only ever sent once."""
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": data}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "reply", "strict": True, "schema": schema}},
            **self.extra,
        }
        name = hashlib.sha256(json.dumps([self.url, body], sort_keys=True).encode()).hexdigest()
        saved = self.cache / f"{name}.json"
        if saved.exists():
            return json.loads(saved.read_text(encoding="utf-8"))["reply"]
        start = time.perf_counter()
        reply, usage = self.read_reply(self.request(body))
        self.cache.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps({"url": self.url, "request": body, "reply": reply, "usage": usage,
                                     "seconds": round(time.perf_counter() - start, 2)},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
        return reply

    def request(self, body):
        if not self.local and not self.url.startswith("https://"):
            raise LLMError("settings", "LLM_URL must start with https://, so the key stays private.")
        if not self.local and not self._key:
            raise LLMError("no_key", "No API key found. Add LLM_API_KEY to the .env file.")
        headers = {"Content-Type": "application/json", "User-Agent": "python-client/1.0"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        for last_try in (False, True):
            try:
                status, reply_headers, text = self.send(self.url, headers, json.dumps(body).encode(),
                                                        LOCAL_TIMEOUT if self.local else TIMEOUT)
            except TimeoutError:
                if last_try:
                    raise LLMError("timeout", "The LLM took too long to reply, twice.") from None
                continue
            except OSError:
                raise LLMError("offline", "The LLM could not be reached. Check the internet connection.") from None
            if status == 429:
                seconds = self.seconds_to_wait(reply_headers)
                if seconds > LONGEST_WAIT:
                    raise LLMError("daily_limit", f"The free limit is used up. Try again in about {seconds / 60:.0f} minutes.")
                if last_try:
                    raise LLMError("rate_limit", "Too many requests this minute. Try again shortly.")
                self.wait(seconds)
                continue
            return self.check_status(status, text)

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
