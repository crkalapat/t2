"""What T2 says for "status report": what came of the agents' work, not only that it's over."""

import pytest

from franklin.board import AgentBoard
from franklin.notify_mcp import gist, hook_report
from franklin.server import T2DeviceSession
from test_server_regressions import FakeWS, dispose, make_session


def test_gist_is_something_to_say_out_loud():
    text = ("**Both are fixed, on your T2.** See [the log](http://x.y/z).\n\n## Why\n- It ran `once`\n\n```sh\nrm -rf x\n```\n"
            "| a | b |\n|---|---|\n1. my_file_name stays")
    assert gist(text) == "Both are fixed, on your T2. See the log. Why. It ran once. my_file_name stays."
    assert gist("One thing is done. Another is too. And a third.", 40) == "One thing is done. Another is too."
    assert gist("word " * 100, 30).endswith("...")


def test_secrets_stay_out_of_reports():
    text = gist("the password is hunter2 and API key: abc, then ghp_16C7e42F292c6912E7710c838347Ae178B4a and mysql://me:pw1@host/db. "
                "The token budget is fine.")
    assert "hunter2" not in text and "abc" not in text and "ghp_" not in text and "pw1" not in text
    assert "password is (hidden)" in text and "then (hidden) and" in text


def test_hooks_say_what_was_asked_and_what_came_of_it():
    def report(**event):
        return hook_report({"session_id": "s1", "cwd": "/work/t2", **event}, "Claude Code")
    assert report(hook_event_name="UserPromptSubmit", prompt="fix the **alarm**")["detail"] == "fix the alarm."
    assert report(hook_event_name="Stop", last_assistant_message="It rings now.")["detail"] == "It rings now."
    assert "detail" not in report(hook_event_name="Stop")
    assert "detail" not in report(hook_event_name="UserPromptSubmit", prompt="<task-notification>x</task-notification>")


@pytest.fixture
def desk():
    now = [1000.0]
    board = T2DeviceSession.board = AgentBoard(clock=lambda: now[0])
    ws = FakeWS()
    session = make_session(ws)
    yield session, board, now
    T2DeviceSession.board = None


async def finish(session, board, key, label, task, said, where="", status="done"):
    board.note(key, label, task, status, said, where)
    change = board.finish(key, label, task, status, where=where)
    if change:
        await session.show_agent_change(change)


@pytest.mark.asyncio
async def test_a_status_report_has_the_substance(desk):
    session, board, now = desk
    try:
        for task, asked in (("hook:a", "Fix the alarm."), ("hook:b", "Write the readme.")):
            board.note("claude", "Claude Code", task, "started", asked)
            await session.show_agent_change(board.start("claude", "Claude Code", task))
        now[0] += 600
        await finish(session, board, "claude", "Claude Code", "hook:a", "The alarm rings until you stop it.", "t2")
        now[0] += 180
        report = await session._status_report()
        assert ('Claude Code finished 3 minutes ago in t2, after 10 minutes. The user had asked: "Fix the alarm." '
                'It reported: "The alarm rings until you stop it."') in report
        assert 'Claude Code is still working, for 13 minutes so far, on: "Write the readme."' in report
        assert "is done in t2" not in report
        again = await session._status_report()
        assert "Nothing new has finished" in again and "The alarm rings" in again
    finally:
        await dispose(session)


@pytest.mark.asyncio
async def test_a_tap_reads_the_first_sentences_once(desk):
    session, board, now = desk
    try:
        board.note("codex", "Codex", "hook:a", "started", "Add tests.")
        await session.show_agent_change(board.start("codex", "Codex", "hook:a"))
        now[0] += 60
        await finish(session, board, "codex", "Codex", "hook:a", "All 12 tests pass. " + "More detail here. " * 30)
        [line] = await session._spoken_updates()
        assert line.startswith("Codex: All 12 tests pass.") and len(line) < 240
        assert await session._spoken_updates() == []
    finally:
        await dispose(session)


@pytest.mark.asyncio
async def test_an_agent_that_only_says_its_done_still_counts(desk):
    session, board, now = desk
    try:
        assert "Nothing to report" in await session._status_report()
        await session.show_agent_change(board.start("codex", "Codex", "hook:a"))
        now[0] += 60
        await finish(session, board, "codex", "Codex", "hook:a", "", "t2")
        assert await session._spoken_updates() == ["Codex is done in t2."]
    finally:
        await dispose(session)


@pytest.mark.asyncio
async def test_junto_agents_are_asked_what_they_wrote(desk):
    session, board, now = desk

    class Junto:
        enabled = True

        def find_agent(self, name):
            return {"name": name}

        async def last_reply(self, agent):
            return "Booked for **7 PM**."

        def strip_slot_for(self, source):
            return None
    try:
        session.junto = Junto()
        board.note("dot", "Dot", "junto:1", "started")
        board.start("dot", "Dot", "junto:1")
        now[0] += 90
        board.note("dot", "Dot", "junto:1", "done")
        assert 'It reported: "Booked for 7 PM."' in await session._status_report()
    finally:
        await dispose(session)
