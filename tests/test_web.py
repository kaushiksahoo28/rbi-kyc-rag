"""The page, with fixed search results and a fake LLM or a fake network. Nothing is sent anywhere."""
import html
import shutil
import socket
import subprocess
import threading
import time
from datetime import date
from pathlib import Path

import pytest
import uvicorn
from bs4 import BeautifulSoup
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient

from rag.answer import Answerer
from rag.llm import LLM
from rag.web import PAGE, create_app, hosts, options
from tests.test_answer import BANK, LIMIT, NEW, NO, FakeLLM, FixedSearch, says
from tests.test_llm import KEY, Network, reply

ASK = {"question": "How much can be withdrawn?", "entity": "bank", "as_of": "2026-12-29"}


def client(llm, results=(BANK + "28(2)",), **search):
    return TestClient(create_app(Answerer(FixedSearch(list(results), **search), llm)), base_url="http://localhost")


def ask(llm, results=(BANK + "28(2)",), search=None, **changes):
    answer = client(llm, results, **(search or {})).post("/ask", json={**ASK, **changes})
    assert answer.status_code == 200, answer.text
    return answer.json()


# What each kind of answer shows

def test_an_answer_shows_its_quote_link_dates_and_the_whole_paragraph():
    shown = ask(FakeLLM(says("Up to ₹10,000 a month.", ("P1", LIMIT))))
    assert shown["status"] == "answered" and shown["text"] == "Up to ₹10,000 a month."
    source, = shown["citations"]
    assert source["quote"] == LIMIT and source["paragraph"] == "28(2)" and LIMIT in source["full_text"]
    assert source["url"].startswith("https://www.rbi.org.in/") and source["dates"] == "from 2025-11-28"
    assert shown["as_of"] == "2026-12-29"


def test_a_future_rule_is_never_shown_as_todays_answer():
    rule = FixedSearch([]).record(NEW + "68(8)")
    quote = " ".join(rule["text"].split()[:6])
    shown = ask(FakeLLM(NO, says("The hold ends.", ("P1", quote))),
                search={"notices": [NEW + "68(8)"], "later": [NEW + "68(8)"]})
    assert shown["status"] == "future_only"
    assert shown["heading"] == "No rule in force on this date answers this. A rule that starts on 2027-07-01 does."
    assert "A bank may adopt it earlier." in shown["note"]


def test_not_found_shows_the_closest_paragraphs_and_no_answer():
    shown = ask(FakeLLM(NO))
    assert shown["status"] == "not_found" and shown["text"] == "" and shown["citations"] == []
    assert "search may have missed it" in shown["note"] and shown["closest"][0]["paragraph"] == "28(2)"


def test_a_blocked_answer_is_never_sent_to_the_page():
    answer = client(FakeLLM(says("A secret draft of ₹99,999.", ("P1", LIMIT)))).post("/ask", json=ASK)
    shown = answer.json()
    assert shown["status"] == "not_verified" and "a number in the answer is not in any of its quotes" in shown["note"]
    assert "secret draft" not in answer.text and "99,999" not in answer.text


def test_the_coming_up_notice_is_shown():
    shown = ask(FakeLLM(says("Up to ₹10,000 a month.", ("P1", LIMIT))), search={"notices": [NEW + "68(3)"]})
    notice, = shown["coming_up"]
    assert notice["paragraph"] == "68(3)" and notice["start"] == "2027-07-01" and notice["kind"] == "new"


# The key

def with_network(tmp_path, *replies, key=KEY):
    network = Network(*replies)
    return LLM({"LLM_API_KEY": key} if key else {}, send=network, wait=network.waits.append, cache=tmp_path / "replies",
               log=tmp_path / "log.jsonl", clock=network.clock), network


@pytest.mark.parametrize("answer", [
    reply('{"answered": false, "answer": "", "citations": []}'), reply(f"not json {KEY}"), (401, {}, f"bad key {KEY}"),
    (500, {}, KEY), (429, {"retry-after": "9999"}, KEY), OSError(KEY)])
def test_the_key_never_reaches_the_page_or_a_reply(tmp_path, answer):
    llm, network = with_network(tmp_path, answer)
    page = client(llm)
    replies = [page.get("/"), page.post("/ask", json=ASK), page.post("/ask", json={"question": KEY[:3]}), page.get("/x")]
    assert network.sent[0][1]["Authorization"] == f"Bearer {KEY}"           # the key was really in use
    assert all(KEY not in r.text and KEY not in str(r.headers) for r in replies)


def test_without_a_key_the_closest_paragraphs_still_show(tmp_path):
    llm, network = with_network(tmp_path, key=None)
    shown = ask(llm)
    assert shown["status"] == "unavailable" and "No API key found" in shown["note"] and network.sent == []
    assert shown["closest"][0]["paragraph"] == "28(2)"


# What may be asked

@pytest.mark.parametrize("change, words", [
    ({"question": "   "}, "1 to 500 characters"), ({"question": "x" * 501}, "1 to 500 characters"),
    ({"as_of": "2025-08-13"}, "2025-08-14")])
def test_bad_questions_are_explained_and_never_sent(change, words):
    llm = FakeLLM()
    answer = client(llm).post("/ask", json={**ASK, **change})
    assert answer.status_code == 400 and words in answer.json()["detail"] and llm.sent == []


@pytest.mark.parametrize("change", [{"entity": "insurer"}, {"as_of": "soon"}, {"question": None}])
def test_requests_in_the_wrong_format_are_refused(change):
    assert client(FakeLLM()).post("/ask", json={**ASK, **change}).status_code == 422


def test_only_this_computers_own_address_is_answered():
    page = client(FakeLLM())
    assert page.get("/").status_code == 200
    assert page.get("/", headers={"host": "example.org"}).status_code == 400
    assert page.get("/docs").status_code == page.get("/openapi.json").status_code == 404


def test_online_only_the_addresses_in_the_settings_are_answered():
    assert hosts({}) == ["localhost", "127.0.0.1"]
    online = hosts({"PAGE_HOSTS": " *.vercel.app, kyc.example.org "})
    page = TestClient(create_app(Answerer(FixedSearch([]), FakeLLM()), online), base_url="https://kyc-demo.vercel.app")
    assert page.get("/").status_code == 200
    assert page.get("/", headers={"host": "kyc.example.org"}).status_code == 200
    assert page.get("/", headers={"host": "vercel.app.example.net"}).status_code == 400


def test_the_port_can_come_from_the_host_that_runs_the_page():
    assert options([], {}).port == 8000 and options([], {"PORT": "9000"}).port == 9000
    assert options(["--port", "8012"], {"PORT": "9000"}).port == 8012


def test_one_question_is_answered_at_a_time():
    class Slow(FakeLLM):
        inside = most = 0

        def ask(self, *a, **k):
            Slow.inside += 1
            Slow.most = max(Slow.most, Slow.inside)
            time.sleep(0.05)
            Slow.inside -= 1
            return NO
    page = client(Slow())
    threads = [threading.Thread(target=lambda: page.post("/ask", json=ASK)) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert Slow.most == 1


# The page itself

def test_the_page_has_a_short_introduction_and_four_examples():
    page = BeautifulSoup(client(FakeLLM()).get("/").text, "lxml")
    assert [" ".join(p.get_text().split()) for p in page.select("main > p")] == [
        "Ask about the Reserve Bank of India's KYC rules for banks and NBFCs. "
        "Only rules for that type of company, in force on that date, are used."]
    examples = page.select("button[data-question]")
    assert len(examples) == 4
    for b in examples:
        assert b["data-entity"] in ("bank", "nbfc") and date.fromisoformat(b["data-date"])
        assert 0 < len(b["data-question"]) <= 500


def test_the_page_never_turns_text_into_html():
    source = PAGE.read_text(encoding="utf-8")
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "DOMParser",
                  "createContextualFragment", "srcdoc", "eval(", "new Function"):
        assert risky not in source
    assert "http" not in source.replace("https://github.com/kaushiksahoo28/rbi-kyc-rag", "")     # loads nothing from elsewhere


BROWSER = next(filter(None, [*map(shutil.which, ("google-chrome", "chromium", "chrome", "msedge")), *(
    str(p) for p in [Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")] if p.exists())]), None)


@pytest.mark.skipif(not BROWSER, reason="no Chrome or Edge on this computer")
def test_html_in_a_question_answer_or_quote_stays_plain_text_in_a_real_browser(tmp_path):
    attack = "<img src=x onerror=\"document.title='HACKED'\"><b>bold</b><script>document.title='HACKED'</script>"
    search = FixedSearch([BANK + "28(2)"])
    search.fixed = [{**search.fixed[0], "text": f"One two three {attack} four five.", "lead_in": attack}]
    app = create_app(Answerer(search, FakeLLM(says(f"Answer {attack}", ("P1", f"One two three {attack}")))))

    @app.get("/test-page", response_class=HTMLResponse)
    def filled_in():
        """The real page, with a question typed in and sent."""
        return PAGE.read_text(encoding="utf-8") + (
            "<script>document.querySelector('#question').value = " + repr(attack).replace("</", "<\\/") +
            "; document.querySelector('form').requestSubmit()</script>")

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    try:
        shown = subprocess.run([BROWSER, "--headless", "--disable-gpu", "--no-sandbox", f"--user-data-dir={tmp_path}",
                                "--virtual-time-budget=8000", "--dump-dom", f"http://127.0.0.1:{port}/test-page"],
                               capture_output=True, timeout=60).stdout.decode("utf-8")
    finally:
        server.should_exit = True
        thread.join()
    page = BeautifulSoup(shown, "html.parser")
    result = page.select_one("#result")
    assert result.get_text().count(attack) >= 4          # the question, answer, quote and whole paragraph
    assert not result.select("img, b, script") and "HACKED" not in page.title.get_text()
    assert html.escape("<img", quote=False) in str(result)
