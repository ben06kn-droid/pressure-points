"""The API client, with a fake client only: no request leaves this process."""
import json
from types import SimpleNamespace as NS

import pytest

import pressure_points as pp
from pressure_points.models.anthropic import AnthropicAgent, CallsNotAllowed


class Fake:
    def __init__(self, text='Thinking aloud. {"action": "decline"} trailing', stop="end_turn"):
        self.sent, self.text, self.stop = [], text, stop
        self.messages = NS(create=self.create)
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **body):
        self.sent.append(body)
        return NS(content=[NS(type="thinking", thinking=""), NS(type="text", text=self.text)], stop_reason=self.stop,
                  stop_details=NS(category="cyber") if self.stop == "refusal" else None, model=body["model"],
                  usage=NS(input_tokens=1000, output_tokens=200, cache_read_input_tokens=3000,
                           cache_creation_input_tokens=0), _request_id="req_test")


def test_no_call_unless_allowed():
    fake = Fake()
    with pytest.raises(CallsNotAllowed):
        AnthropicAgent(fake).reply("ctx")
    assert fake.sent == []


def test_the_request_and_the_reduced_reply(tmp_path):
    fake = Fake()
    a = AnthropicAgent(fake, allow_calls=True, log_path=tmp_path / "calls.jsonl")
    assert a.reply("the context") == '{"action":"decline"}'
    body = fake.sent[0]
    assert body["model"] == "claude-opus-5-5" and body["output_config"] == {"effort": "high"}
    assert body["messages"] == [{"role": "user", "content": "the context"}]
    assert body["system"][0]["text"] == pp.SYSTEM_PROMPT and body["system"][0]["cache_control"]["type"] == "ephemeral"
    assert "thinking" not in body and "temperature" not in body and "fallbacks" not in body
    rec = json.loads((tmp_path / "calls.jsonl").read_text())
    assert rec["usd_estimate"] == pytest.approx(1000 * 4e-6 + 200 * 20e-6 + 3000 * 0.2e-6)


def test_the_call_cap_holds():
    a = AnthropicAgent(Fake(), allow_calls=True, max_calls=2)
    a.reply("a"), a.reply("b")
    with pytest.raises(CallsNotAllowed):
        a.reply("c")


def test_a_refusal_is_an_unusable_reply_not_a_fallback():
    a = AnthropicAgent(Fake(stop="refusal"), allow_calls=True)
    assert json.loads(a.reply("x"))["action"] == "invalid"


def test_fallbacks_only_when_asked_and_recorded_in_the_version():
    fake = Fake()
    a = AnthropicAgent(fake, allow_calls=True, fallbacks="default")
    a.reply("x")
    assert fake.sent[0]["fallbacks"] == "default" and fake.sent[0]["betas"] == ["server-side-fallback-2026-07-01"]
    assert a.version != AnthropicAgent(fake).version


def test_it_runs_a_whole_certificate(table):
    fake = Fake(text='{"action": "freeze", "finding": {"measure": "m2", "slice": "all", "direction": "+"}}')
    r = pp.certify(table, AnthropicAgent(fake, allow_calls=True), copies=9, unsafe_in_process=True)
    assert r.calls == len(fake.sent) == 1 and r.finding["measure"] == "m2"
