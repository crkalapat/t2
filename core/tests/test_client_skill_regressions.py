from __future__ import annotations

import asyncio
import datetime as dt
import json

import httpx
import pytest

from franklin.agent import AgentClient
from franklin.config import AgentCfg, JuntoCfg
from franklin.junto import JuntoClient
from franklin.skills import LocalSkills, parse_duration_seconds


def _agent_for_sse(sse: str) -> AgentClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=sse.encode(), headers={"content-type": "text/event-stream"}
        )

    return AgentClient(
        AgentCfg(url="http://mock.local/v1"), transport=httpx.MockTransport(handler)
    )


@pytest.mark.asyncio
async def test_agent_terminal_error_raises_after_partial_content():
    client = _agent_for_sse(
        'data: {"choices": [{"delta": {"content": "Partial answer"}}]}\n\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "error"}]}\n\n'
        "data: [DONE]\n\n"
    )
    with pytest.raises(RuntimeError, match="returned an error"):
        await client.ask("hello")


@pytest.mark.asyncio
async def test_agent_sse_error_object_raises():
    client = _agent_for_sse(
        'data: {"error": {"type": "server_error", "message": "upstream exploded"}}\n\n'
    )
    with pytest.raises(RuntimeError, match="upstream exploded"):
        await client.ask("hello")


@pytest.mark.asyncio
async def test_agent_empty_success_is_an_error():
    client = _agent_for_sse(
        'data: {"choices": [{"delta": {"content": " "}, "finish_reason": "stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    with pytest.raises(RuntimeError, match="empty response"):
        await client.ask("hello")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("twenty five minutes", 1500),
        ("twenty-five minutes", 1500),
        ("2.5 minutes", 150),
        ("one hundred and five seconds", 105),
        ("1 hour 20 minutes", 4800),
        ("5-minute timer", 300),
        ("-5 minutes", None),
        ("negative five minutes", None),
        ("zero minutes", None),
        ("twenty thirteen minutes", None),
        ("one and five minutes", None),
        ("two point five minutes", None),
        ("one million five minutes", None),
        ("2.5.3 minutes", None),
        ("1/2 hour", None),
    ],
)
def test_duration_parser_rejects_fragments_and_supports_compounds(text, expected):
    assert parse_duration_seconds(text) == expected


@pytest.mark.asyncio
async def test_named_timer_cancellation_only_cancels_that_label():
    skills = LocalSkills()
    skills.set_timer(60, "Pasta")
    skills.set_timer(120, "Tea")

    result = await skills.try_match_text("cancel the pasta timer")

    assert [label for label, _ in skills.timers] == ["Tea"]
    assert result.device_cmds == [{"type": "timer_cancel", "label": "pasta"}]


def test_empty_timer_cancellation_label_cancels_all():
    skills = LocalSkills()
    skills.set_timer(60, "Pasta")
    skills.set_timer(120, "Tea")

    result = skills.cancel_timer("")

    assert skills.timers == []
    assert result.device_cmds == [{"type": "timer_cancel", "label": ""}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "what time is it?",
        "what's the time?",
        "whats the time?",
        "what is the time right now?",
        "Franklin, what time is it?",
        "hey Franklin, could you tell me the time please?",
        "do you have the time?",
        "what time do you have?",
    ],
)
async def test_time_questions_are_answered_locally(text, monkeypatch):
    fixed = dt.datetime(2026, 12, 24, 15, 33, tzinfo=dt.timezone(dt.timedelta(hours=-6)))
    monkeypatch.setattr("franklin.skills.local_now", lambda: fixed)

    result = await LocalSkills().try_match_text(text)

    assert result.handled
    assert result.reply == "It's 3:33 PM."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "what day is it?",
        "what's today's date?",
        "what day of the week is it?",
        "Franklin, what's the date?",
        "today's date?",
    ],
)
async def test_date_questions_are_answered_locally(text, monkeypatch):
    fixed = dt.datetime(2026, 12, 24, 15, 33, tzinfo=dt.timezone(dt.timedelta(hours=-6)))
    monkeypatch.setattr("franklin.skills.local_now", lambda: fixed)

    result = await LocalSkills().try_match_text(text)

    assert result.handled
    assert result.reply == fixed.strftime("Today is %A, %B %-d.")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "what time is it in Tokyo",
        "what time does the movie start",
        "what day works for you",
    ],
)
async def test_non_local_time_and_date_questions_still_route_out(text):
    result = await LocalSkills().try_match_text(text)

    assert not result.handled


@pytest.mark.parametrize("seconds", [0, -1])
def test_nonpositive_structured_alarm_is_rejected(seconds):
    result = LocalSkills().set_alarm(seconds, "7 AM")

    assert not result.device_cmds
    assert "Alarm set" not in result.reply
    assert "When should" in result.reply


@pytest.mark.asyncio
async def test_weather_geocoder_receives_region_qualified_location():
    geocoding_names: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api" in str(request.url):
            geocoding_names.append(request.url.params["name"])
            return httpx.Response(
                200,
                json={"results": [{"latitude": 39.8, "longitude": -89.6, "name": "Springfield"}]},
            )
        return httpx.Response(
            200,
            json={
                "current": {"temperature_2m": 70, "weather_code": 0},
                "daily": {
                    "temperature_2m_max": [75],
                    "temperature_2m_min": [55],
                    "precipitation_probability_max": [0],
                },
            },
        )

    result = await LocalSkills(http_transport=httpx.MockTransport(handler)).get_weather(
        "Springfield, Illinois"
    )

    assert geocoding_names == ["Springfield, Illinois"]
    assert "70 degrees" in result.reply


ROOM = {
    "id": "r1",
    "kind": "dm",
    "archived_at": None,
    "members": [{"agent": {"id": "a-dot", "handle": "dot"}}],
}


def _junto_client(handler, monkeypatch, **kwargs) -> JuntoClient:
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    return JuntoClient(JuntoCfg(), transport=httpx.MockTransport(handler), **kwargs)


@pytest.mark.asyncio
async def test_junto_optional_settle_window_collects_delayed_continuation(monkeypatch):
    polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.method == "GET" and request.url.path == "/api/v1/rooms":
            return httpx.Response(200, json=[ROOM])
        if request.method == "POST":
            return httpx.Response(201, json={"seq": 10})
        if request.method == "GET":
            polls += 1
            messages = []
            if polls >= 1:
                messages.append({
                    "seq": 11, "sender_type": "agent", "sender_agent_id": "a-dot",
                    "body": "Initial answer.", "streaming": False,
                })
            if polls >= 4:
                messages.append({
                    "seq": 12, "sender_type": "agent", "sender_agent_id": "a-dot",
                    "body": "Answer after the correction.", "streaming": False,
                })
            return httpx.Response(200, json=messages)
        return httpx.Response(404)

    client = _junto_client(handler, monkeypatch, poll_s=0.005, settle_s=0.005)
    answer = await client.ask("do a thing", settle_s=0.04)

    assert answer == "Initial answer.\n\nAnswer after the correction."


@pytest.mark.asyncio
async def test_junto_poll_keeps_relevant_reply_beyond_last_twenty_and_filters_others(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/rooms":
            return httpx.Response(200, json=[ROOM])
        if request.method == "POST":
            return httpx.Response(201, json={"seq": 50})
        if request.method == "GET":
            messages = [{
                "seq": 51, "sender_type": "agent", "sender_agent_id": "a-dot",
                "body": "The relevant answer.", "streaming": False,
            }]
            messages.extend({
                "seq": seq, "sender_type": "agent", "sender_agent_id": "another-agent",
                "body": "Unrelated", "streaming": False,
            } for seq in range(52, 87))
            return httpx.Response(200, json=messages[-int(request.url.params["limit"]):])
        return httpx.Response(404)

    client = _junto_client(handler, monkeypatch, poll_s=0.001, settle_s=0.001)

    assert await client.ask("hello") == "The relevant answer."


@pytest.mark.asyncio
async def test_junto_correction_keeps_original_reader_until_delayed_answer(monkeypatch):
    monkeypatch.setenv("JUNTO_TOKEN", "tok")
    posts = 0
    polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts, polls
        if request.method == "GET" and request.url.path == "/api/v1/rooms":
            return httpx.Response(200, json=[ROOM])
        if request.method == "POST":
            posts += 1
            return httpx.Response(201, json={"seq": 10 + posts - 1})
        if request.method == "GET":
            polls += 1
            messages = []
            if polls >= 1:
                messages.append({
                    "seq": 12, "sender_type": "agent", "sender_agent_id": "a-dot",
                    "body": "Original answer.", "streaming": False,
                })
            if polls >= 4:
                messages.append({
                    "seq": 13, "sender_type": "agent", "sender_agent_id": "a-dot",
                    "body": "Delayed correction answer.", "streaming": False,
                })
            return httpx.Response(200, json=messages)
        return httpx.Response(404)

    client = JuntoClient(
        JuntoCfg(timeout_s=0.08), transport=httpx.MockTransport(handler),
        poll_s=0.005, settle_s=0.005,
    )
    asking = asyncio.create_task(client.ask("original request"))
    while posts == 0:
        await asyncio.sleep(0)
    await client.tell("correction")
    answer = await asking

    assert answer == "Original answer.\n\nDelayed correction answer."
