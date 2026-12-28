"""Work goes to an agent only if the user meant it to: T2 mishears, and the voice model guesses."""

import pytest

from franklin.junto import JuntoClient
from franklin.server import DESTRUCTIVE, asks_for_status, mentions_agent
from test_server_regressions import FakeProvider, dispose, make_session

CLAUDE = {"id": "a1", "handle": "claude", "name": "Claude Code", "kind": "claude-code"}
DOT = {"id": "a2", "handle": "dot", "name": "Dot", "kind": "dot"}


@pytest.mark.parametrize("said,named", [
    ("Franklin, ask Claude Code to fix the tests", True), ("have cloud code look at it", True), ("tell claude to stop", True),
    ("ask my coding agent to run the tests", True), ("status report", False), ("close the door", False), ("", False),
    ("what's the code for the garage", False), ("clean the counter", False)])
def test_did_they_say_claude_code(said, named):
    assert mentions_agent(said, {"claude", "Claude Code", "claude-code"}) == named


def test_fx_is_often_heard_as_effects():
    assert mentions_agent("have effects summarize the readme", {"fx"}) and not mentions_agent("fix the lights", {"fx"})


@pytest.mark.parametrize("request_,risky", [
    ("Delete the file test.md from the root of the T2 repo.", True), ("force push main", True), ("cancel my dinner reservation", True),
    ("get rid of the old branch", True), ("summarize the readme", False), ("add a dropdown to the form", False)])
def test_what_counts_as_destructive(request_, risky):
    assert bool(DESTRUCTIVE.search(request_)) == risky


@pytest.fixture
def desk(monkeypatch):
    monkeypatch.setattr(JuntoClient, "_t2", {})
    monkeypatch.setattr(JuntoClient, "enabled", property(lambda self: True))
    session, provider, sent = make_session(mode="duplex"), FakeProvider(), []
    session._provider = provider
    session.junto.default_agent = lambda: DOT
    session.junto.find_agent = lambda name: {"claude code": CLAUDE, "dot": DOT}.get(name.lower())

    async def ask(agent, request, on_progress=None, hears=None):
        sent.append((agent["name"], request))
        return "On it."
    session.junto.ask_agent_dm = ask

    async def call(request, agent=""):
        await session._run_delegated_job(provider, "c", "ask_agent", {"request": request, "agent": agent}, "j")
        return provider.tool_results[-1][-1]
    return session, call, sent


@pytest.mark.asyncio
async def test_a_coding_agent_nobody_named_isnt_sent_anything(desk):
    session, call, sent = desk
    try:
        session.memory.add("user", "status report")
        session.memory.add("assistant", "Claude Code finished updating your lights.")
        session.memory.add("user", "nice, summarize the read me")
        assert "NOT SENT" in await call("Summarize the readme", "Claude Code") and sent == []
        session.memory.add("assistant", "Want Claude Code to summarize the readme?")
        session.memory.add("user", "yeah")
        await call("Summarize the readme", "Claude Code")
        assert sent == [("Claude Code", "Summarize the readme")]
    finally:
        await dispose(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,goes", [("yes", True), ("no, I said something else", False), ("wait, don't", False), ("what?", False)])
async def test_a_delete_needs_a_yes_even_when_named(desk, answer, goes):
    session, call, sent = desk
    request = "Delete the file test.md from the T2 repo"
    try:
        session.memory.add("user", "Claude Code, delete test.md")
        assert "NOT SENT" in await call(request, "Claude Code")
        assert "NOT SENT" in await call(request, "Claude Code") and sent == []      # the model asking itself isn't a yes
        session.memory.add("assistant", "Delete test.md from the T2 repo?")
        session.memory.add("user", answer)
        await call(request, "Claude Code")
        assert bool(sent) == goes
    finally:
        await dispose(session)


@pytest.mark.asyncio
async def test_a_yes_to_one_thing_isnt_a_yes_to_another(desk):
    session, call, sent = desk
    try:
        session.memory.add("user", "Claude Code, delete test.md")
        await call("Delete test.md", "Claude Code")
        session.memory.add("assistant", "Delete test.md?")
        session.memory.add("user", "yes")
        assert "NOT SENT" in await call("Remove the whole firmware folder and force push", "Claude Code") and sent == []
    finally:
        await dispose(session)


@pytest.mark.asyncio
async def test_ordinary_requests_go_straight_through(desk):
    session, call, sent = desk
    try:
        session.memory.add("user", "what's on my calendar tomorrow")
        await call("What's on the calendar tomorrow?")
        session.memory.add("user", "have Claude Code run the tests")
        await call("Run the tests", "Claude Code")
        assert [name for name, _ in sent] == ["Dot", "Claude Code"]
    finally:
        await dispose(session)


CODEX = {"id": "a3", "handle": "codex", "name": "Codex", "kind": "codex"}


@pytest.mark.parametrize("said,status", [
    ("status report", True), ("Give me your status.", True), ("Are you done yet?", True), ("progress update please", True),
    ("Write a status report for my boss", False), ("check the status of my order", False), ("update the status page", False)])
def test_which_requests_only_ask_how_its_going(said, status):
    assert asks_for_status(said) == status


@pytest.mark.asyncio
async def test_an_agents_status_report_is_t2s_to_give(desk):
    """"Claude Code status report" went to Claude Code as a task (2026-12-27)."""
    session, call, sent = desk
    try:
        session.memory.add("user", "Claude Code status report")
        told = await call("status report", "Claude Code")
        assert sent == [] and ("asked about Claude Code" in told or "Nothing to report" in told)
    finally:
        await dispose(session)


@pytest.mark.asyncio
async def test_two_agents_work_together_only_if_the_user_named_both(desk):
    session, call, sent = desk
    together = []

    async def ask_together(agent, partner, request):
        together.append((agent["name"], partner["name"]))
        return "On it together."
    session.junto.find_agent = lambda name: {"claude code": CLAUDE, "codex": CODEX}.get(name.lower())
    session.junto.ask_together = ask_together
    run = lambda **args: session._run_delegated_job(session._provider, "c", "ask_agent", args, "j")    # noqa: E731
    try:
        session.memory.add("user", "have Kodak fix the tests")
        await run(request="Fix the tests", agent="Codex", with_agent="Claude Code")
        assert together == [] and sent == [("Codex", "Fix the tests")]
        session.memory.add("user", "have codex and cloud code sort out the tests")
        await run(request="Sort out the tests", agent="Codex", with_agent="Claude Code")
        assert together == [("Codex", "Claude Code")] and len(sent) == 1
        assert "On it together." in session._provider.tool_results[-1][-1]
    finally:
        await dispose(session)
