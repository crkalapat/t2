"""Turn-by-turn mode (duplex/turns.py), and the voices and ears it shares with everything Core reads aloud."""
from __future__ import annotations

import asyncio
import base64
import json
import time

import httpx
import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from franklin import classic, live_io
from franklin.audio_util import StreamingPCM16Resampler
from franklin.classic import ClassicSpeech
from franklin.config import ClassicCfg, CoreConfig, DuplexCfg, GeminiLiveCfg
from franklin.duplex import DuplexEvent, SessionContext
from franklin.duplex import turns
from franklin.duplex.turns import TurnsProvider, first_part
from franklin.live_io import LiveEars, LiveError, LiveVoice, Resting
from test_reading_aloud import eventually
from test_server_regressions import FakeProvider, make_session

PCM = b"\x01\x00" * 1600


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    Resting._until = {}
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(classic.shutil, "which", lambda name: None)     # no real "say" in tests
    yield
    Resting._until = {}


# ── A conversation ───────────────────────────────────────────────────────────

class Ears:
    def __init__(self, broken: bool = False):
        self.broken, self.heard, self.finished = broken, [], 0
        self.out: asyncio.Queue = asyncio.Queue()

    async def open(self):
        if self.broken:
            raise LiveError("1011 You exceeded your current quota")

    async def hear(self, pcm):
        self.heard.append(pcm)

    async def finish(self):
        self.finished += 1

    async def events(self):
        while (event := await self.out.get()) is not None:
            yield event

    async def close(self):
        self.out.put_nowait(None)

    def says(self, text: str):
        for event in (("start", ""), ("words", text[:8]), ("said", text), ("end", "")):
            self.out.put_nowait(event)


class Speech:
    """Says each text in ten pieces, marked with its number."""

    def __init__(self, broken: bool = False, slow: float = 0.0):
        self.said, self.broken, self.slow, self.clips = [], broken, slow, []

    async def get_ready(self):
        pass

    async def rest(self):
        pass

    async def transcribe(self, pcm, wake_name=""):
        self.clips.append(pcm)
        return "What time is it?"

    async def synthesize_stream(self, text):
        if self.broken:
            raise RuntimeError("no voice")
        self.said.append(text)
        for _ in range(10):
            await asyncio.sleep(self.slow)
            yield bytes([len(self.said), 0]) * 160


class Model:
    """Gemini's text model: one list of parts per request, or a status code."""

    def __init__(self, *answers, wait: float = 0.0):
        self.answers, self.asked, self.models, self.wait = list(answers), [], [], wait

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(json.loads(request.content))
        self.models.append(request.url.path.split("/models/")[1].split(":")[0])
        answer = self.answers.pop(0)
        await asyncio.sleep(self.wait)
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": {"message": "You exceeded your current quota"}})
        lines = [json.dumps({"candidates": [{"content": {"parts": [part]}}]}) for part in answer]
        return httpx.Response(200, content="".join(f"data: {line}\r\n\r\n" for line in lines).encode())


class Talk:
    """A connected provider, with everything it said collected."""

    def __init__(self, model, speech=None, ears=None, patient=True, history=()):
        self.model, self.speech, self.ears = model, speech or Speech(), ears or Ears()
        self.provider = TurnsProvider(CoreConfig(duplex=DuplexCfg(gemini_live=GeminiLiveCfg())), self.speech,
                                      ears=self.ears, transport=httpx.MockTransport(model))
        self.provider.patient = patient
        self.ctx = SessionContext(assistant_name="Franklin", agent_name="Hermes", now_str="Friday", history=list(history))
        self.events: list[DuplexEvent] = []

    async def __aenter__(self):
        await self.provider.connect(self.ctx)
        self.task = asyncio.create_task(self._collect())
        return self

    async def _collect(self):
        async for event in self.provider.events():
            self.events.append(event)

    async def __aexit__(self, *_):
        await self.provider.close()
        await asyncio.wait_for(self.task, 1)

    def kinds(self) -> list[str]:
        """What happened, with a run of audio as one."""
        out = []
        for event in self.events:
            if event.kind != "audio" or out[-1:] != ["audio"]:
                out.append(event.kind)
        return out

    async def replied(self, times=1):
        await eventually(lambda: sum(e.kind == "reply_end" for e in self.events) >= times)

    def words(self, role):
        return "".join(e.text for e in self.events if e.kind == "transcript" and e.role == role)


def text(*pieces):
    return [{"text": piece} for piece in pieces]


def call(name, id=None, signature="sig", **args):
    return {"functionCall": {"name": name, "args": args, **({"id": id} if id else {})}, "thoughtSignature": signature}


@pytest.mark.asyncio
async def test_a_question_is_heard_thought_about_and_answered():
    async with Talk(Model(text("Copper. ", "It suits", " that coat.")), history=[("assistant", "Hi."), ("user", "I got a dog."), ("assistant", "Nice!")]) as talk:
        talk.ears.says("Franklin, what should I call him?")
        await talk.replied()
        assert talk.kinds() == ["ready", "user_activity", "transcript", "user_activity", "transcript", "audio", "reply_end"]
        assert talk.words("user") == "Franklin, what should I call him?"
        assert talk.speech.said == ["Copper. It suits that coat."]
        contents = talk.model.asked[0]["contents"]
        assert [c["role"] for c in contents] == ["user", "model", "user"]       # never starts with the model
        assert "set_timer" in json.dumps(talk.model.asked[0]["tools"])
        talk.model.answers.append(text("Three."))
        talk.ears.says("How old should he be?")
        await talk.replied(2)
        assert talk.model.asked[1]["contents"][3] == {"role": "model", "parts": [{"text": "Copper. It suits that coat."}]}
        assert not talk.provider.busy


@pytest.mark.asyncio
async def test_a_timer_answers_for_itself():
    async with Talk(Model([call("set_timer", seconds=540, label="Pasta")])) as talk:
        talk.ears.says("Set a pasta timer for nine minutes")
        await eventually(lambda: "tool_call" in talk.kinds())
        event = talk.events[-1]
        assert (event.tool_name, event.tool_args) == ("set_timer", {"seconds": 540, "label": "Pasta"})
        await talk.provider.send_tool_result(event.call_id, "set_timer", "Pasta timer set for 9 minutes.")
        await talk.replied()
        assert talk.speech.said == ["Pasta timer set for 9 minutes."] and len(talk.model.asked) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("name, args, result", [("set_alarm", {"time": "25:00"}, "NOT SET: that time doesn't exist."),
                                                ("set_lights", {"mode": "off", "gentle": True}, "The lights are fading out."),
                                                ("whats_waiting", {}, "Nothing needs the user right now.")])
async def test_other_results_are_put_into_words(name, args, result):
    async with Talk(Model([call(name, id="c1", **args)], text("Good night."))) as talk:
        talk.ears.says("Good night, Franklin")
        await eventually(lambda: "tool_call" in talk.kinds())
        await talk.provider.send_tool_result("c1", name, result)
        await talk.replied()
        assert talk.speech.said == ["Good night."]
        asked, answered = talk.model.asked[1]["contents"][-2:]
        assert asked["parts"][0]["thoughtSignature"] == "sig"                   # the API refuses it without
        assert answered["parts"] == [{"functionResponse": {"id": "c1", "name": name, "response": {"result": result}}}]


@pytest.mark.asyncio
async def test_it_says_on_it_while_an_agent_works(monkeypatch):
    monkeypatch.setattr(turns, "ACK_AFTER_S", 0.02)
    async with Talk(Model([call("ask_agent", request="calendar")], text("A dentist at ten."))) as talk:
        talk.ears.says("What's on my calendar?")
        await eventually(lambda: talk.speech.said == ["On it."])
        await talk.provider.send_tool_result(talk.events[4].call_id if talk.events[4].kind == "tool_call" else
                                             next(e.call_id for e in talk.events if e.kind == "tool_call"), "ask_agent", "dentist, 10:00")
        await talk.replied()
        assert talk.speech.said == ["On it.", "A dentist at ten."]


@pytest.mark.asyncio
async def test_the_user_can_go_on_while_an_agent_works():
    async with Talk(Model([call("ask_agent", id="slow", request="calendar")], text("It's noon."), text("You have a dentist at ten."))) as talk:
        talk.ears.says("What's on my calendar?")
        await eventually(lambda: "tool_call" in talk.kinds())
        talk.ears.says("And what time is it?")
        await talk.replied()
        roles = [(c["role"], next(iter(c["parts"][0]))) for c in talk.model.asked[1]["contents"]]
        assert roles[-3:] == [("model", "functionCall"), ("user", "functionResponse"), ("user", "text")]
        await talk.provider.send_tool_result("slow", "ask_agent", "dentist, 10:00")
        await talk.replied(2)
        assert talk.speech.said[-1] == "You have a dentist at ten."
        assert "dentist, 10:00" in talk.model.asked[2]["contents"][-1]["parts"][0]["text"]


@pytest.mark.asyncio
async def test_going_on_after_a_pause_changes_the_answer():
    model = Model(text("For how long?"), text("Set."), wait=0.05)
    async with Talk(model) as talk:
        talk.ears.says("Set a timer for")
        await eventually(lambda: model.asked)
        talk.ears.says("nine minutes")
        await eventually(lambda: talk.speech.said)
        assert talk.speech.said == ["Set."]                                     # the first answer was never said
        assert [c["parts"][0]["text"] for c in model.asked[1]["contents"]] == ["Set a timer for", "nine minutes"]
        assert "interrupted" in talk.kinds()


@pytest.mark.asyncio
async def test_talking_over_the_answer_stops_it():
    async with Talk(Model(text("A long story."), text("Four hundred.")), speech=Speech(slow=0.02)) as talk:
        talk.ears.says("Tell me a story")
        await eventually(lambda: "audio" in talk.kinds())
        await talk.provider.interrupt()
        await asyncio.sleep(0)
        pieces = sum(e.kind == "audio" for e in talk.events)
        await asyncio.sleep(0.1)
        assert sum(e.kind == "audio" for e in talk.events) <= pieces + 1
        talk.ears.says("How old is the dragon?")
        await eventually(lambda: "Four hundred." in talk.speech.said)
        said = [c["parts"][0]["text"] for c in talk.model.asked[1]["contents"]]
        assert said == ["Tell me a story", "A long story.", "(I cut you off there.)", "How old is the dragon?"]
        assert talk.provider.busy                       # the new answer, whatever became of the old one
        await talk.replied(2)


@pytest.mark.asyncio
async def test_just_the_name_and_noise_are_not_requests():
    async with Talk(Model()) as talk:
        talk.ears.says("Franklin.")
        talk.ears.out.put_nowait(("start", ""))
        talk.ears.out.put_nowait(("end", ""))
        await asyncio.sleep(0.05)
        assert talk.model.asked == [] and not talk.provider.busy


@pytest.mark.asyncio
async def test_another_model_thinks_when_one_is_used_up():
    async with Talk(Model(429, text("Sure."), text("Again."))) as talk:
        talk.ears.says("Hello?")
        await talk.replied()
        talk.ears.says("Hello again?")
        await talk.replied(2)
        assert talk.model.models == [turns.THINK_MODELS[0], turns.THINK_MODELS[1], turns.THINK_MODELS[1]]


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["models", "voices"])
async def test_it_says_why_when_nothing_works(broken):
    speech = Speech(broken=broken == "voices")
    async with Talk(Model(*([429] * 3 if broken == "models" else [text("Hi.")])), speech=speech) as talk:
        talk.ears.says("Hello?")
        await asyncio.wait_for(talk.task, 1)
        assert talk.events[-1].kind == "closed"
        assert ("quota" if broken == "models" else "no voice") in talk.events[-1].reason


@pytest.mark.asyncio
async def test_it_writes_down_a_recording_when_the_transcriber_is_used_up():
    async with Talk(Model(text("Noon.")), ears=Ears(broken=True)) as talk:
        await talk.provider.send_audio(PCM)
        await talk.provider.send_audio(bytes(3200))                 # T2 was talking: not the mic
        began = time.monotonic()
        await talk.provider.end_turn()
        assert time.monotonic() - began < 0.05
        await talk.replied()
        assert talk.speech.clips == [PCM] and talk.speech.said == ["Noon."]
    with pytest.raises(LiveError):                                  # without Core noticing the end of a turn, that can't work
        async with Talk(Model(), ears=Ears(broken=True), patient=False):
            pass


@pytest.mark.asyncio
async def test_losing_the_transcriber_halfway_is_not_the_end():
    async with Talk(Model(text("Noon."))) as talk:
        talk.ears.out.put_nowait(None)
        await asyncio.sleep(0.02)
        await talk.provider.send_audio(PCM)
        await talk.provider.end_turn()
        await talk.replied()
        assert talk.speech.said == ["Noon."]


def test_a_long_answer_is_read_from_its_first_sentences():
    story = "Once upon a time there was a dragon named Barnaby. " * 9
    first, rest = first_part(story + "He was afr")
    assert first.endswith("Barnaby.") and first + " " + rest == story + "He was afr" and rest.startswith("He was")
    assert first_part("Short. Answer.") == ("", "Short. Answer.")
    assert first_part("no end " * 90)[0] == ""


# ── In Core ──────────────────────────────────────────────────────────────────

def session_with(live, by_turns, **kwargs):
    session = make_session(providers=live, **kwargs)
    session._turns_factory = lambda: by_turns
    return session


class Turns(FakeProvider):
    name = "turns"


@pytest.mark.asyncio
async def test_classic_mode_is_turn_by_turn_whoever_asks_for_it():
    for config, hello in (("classic", "duplex"), ("duplex", "classic")):
        by_turns = Turns()
        session = session_with([], by_turns)
        session.cfg.voice_mode = config
        await session.handle_json({"type": "hello", "mode": hello, "volume": 60})
        assert session.mode == "classic"
        assert await session._start_duplex(follow_up=False) and session._provider is by_turns
        await session._close_duplex("test", enter_standby=False)


@pytest.mark.asyncio
async def test_turn_by_turn_takes_over_when_the_live_model_cannot_be_reached():
    class Down(FakeProvider):
        tries = 0

        async def connect(self, ctx):
            Down.tries += 1
            raise OSError("no route")

    by_turns = [Turns(), Turns()]
    session = make_session(mode="duplex", providers=[Down(), Down()])
    session.mode, session._turns_factory = "duplex", lambda: by_turns.pop(0)
    for _ in range(2):
        assert await session._start_duplex(follow_up=False) and session._provider.name == "turns"
        await session._close_duplex("test", enter_standby=False)
    assert Down.tries == 1                                          # left alone for a while after that


@pytest.mark.asyncio
async def test_a_request_the_live_model_hung_up_on_is_still_answered():
    live, by_turns = FakeProvider(), Turns()
    session = session_with([live], by_turns, mode="duplex")
    session.mode = "duplex"
    assert await session._start_duplex(follow_up=False)
    said = [bytes([n, 1]) * 1024 for n in (1, 2, 3)]
    for chunk in said:
        await session.handle_audio(chunk)
    heard = b"".join(live.audio)
    live._events.put_nowait(DuplexEvent(kind="closed", reason="1011 You exceeded your current quota"))
    live._events.put_nowait(None)
    await eventually(lambda: session._provider is by_turns and not session._opening)
    assert b"".join(by_turns.audio) == heard and heard
    await session.handle_audio(said[0])
    assert len(by_turns.audio) > 3
    assert not Resting.awake("live")
    by_turns._events.put_nowait(DuplexEvent(kind="transcript", role="user", text="hello"))
    await eventually(lambda: session.memory.latest_user() == "hello")
    assert [m["active"] for m in session.ws.json_sent("live")] == [True]    # T2 noticed nothing
    await session._close_duplex("test", enter_standby=False)


# ── Voices and ears ──────────────────────────────────────────────────────────

class Socket:
    """A live model: answers each message with the events a script gives it."""

    def __init__(self, script, open_=True):
        self.script, self.sent, self.closed = script, [], False
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.inbox.put_nowait({"setupComplete": {}} if open_ else ConnectionClosedError(Close(1011, "You exceeded your current quota"), None))

    async def send(self, raw):
        if self.closed:
            raise ConnectionClosedError(Close(1001, "bye"), None)
        message = json.loads(raw)
        self.sent.append(message)
        for event in (self.script(message) if "setup" not in message else []):
            self.inbox.put_nowait(event)

    async def recv(self):
        event = await self.inbox.get()
        if isinstance(event, Exception):
            raise event
        return json.dumps(event)

    async def close(self):
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await self.recv()
        except ConnectionClosedError as e:
            if e.rcvd.code == 1000:
                raise StopAsyncIteration
            raise


def audio(pcm24: bytes = b"\x10\x00" * 2400, last=True):
    part = {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(pcm24).decode()}}
    return [{"serverContent": {"modelTurn": {"parts": [part]}}}, {"serverContent": {"turnComplete": True}}][: 2 if last else 1]


def dialer(*sockets):
    sockets = list(sockets)

    async def connect(url, **_):
        return sockets.pop(0)
    return connect


async def spoken(voice, words):
    return b"".join([piece async for piece in voice.say(words)])


@pytest.mark.asyncio
async def test_the_live_voice_reads_one_text_after_another():
    socket = Socket(lambda m: audio())
    voice = LiveVoice("key", ws_connect=dialer(socket))
    want = StreamingPCM16Resampler(24000, 16000).process(b"\x10\x00" * 2400)
    assert await asyncio.gather(spoken(voice, "One."), spoken(voice, "Two.")) == [want, want]
    assert [m["clientContent"]["turns"][0]["parts"][0]["text"] for m in socket.sent[1:]] == ["One.", "Two."]
    assert "word for word" in json.dumps(socket.sent[0])


@pytest.mark.asyncio
async def test_the_live_voice_dials_again_after_being_cut_off_or_hung_up_on():
    first, second, third = (Socket(lambda m: audio(last=n > 0)) for n in range(3))
    first.script = lambda m: audio(last=False)
    voice = LiveVoice("key", ws_connect=dialer(first, second, third))
    async for _ in voice.say("A long story"):
        break
    await eventually(lambda: first.closed)                          # the rest of the story must not follow
    assert await spoken(voice, "Two.") and not second.closed
    second.closed = True                                            # it hung up in the meantime
    assert await spoken(voice, "Three.")


@pytest.mark.asyncio
async def test_a_voice_that_goes_quiet_has_failed(monkeypatch):
    monkeypatch.setattr(live_io, "STALL_S", 0.05)
    voice = LiveVoice("key", ws_connect=dialer(Socket(lambda m: [])))
    with pytest.raises(LiveError, match="quiet"):
        await spoken(voice, "Hello?")


@pytest.mark.asyncio
async def test_the_ears_give_whole_requests_and_ignore_leftovers():
    def words(value):
        return {"serverContent": {"interimInputTranscription": {"text": value}}}
    socket = Socket(lambda m: [])
    ears = LiveEars("key", models=("a",), ws_connect=dialer(socket))
    await ears.open()
    done = {"serverContent": {"generationComplete": True}}
    for event in ({"voiceActivity": {"type": "ACTIVITY_START"}}, words("Set a"), {"serverContent": {"inputTranscription": {"text": "Set a timer"}}},
                  {"serverContent": {"inputTranscription": {"text": " for 9 minutes."}}}, done, {"voiceActivity": {"type": "ACTIVITY_END"}},
                  words(" minutes"), done, words(" minutes. And"), ConnectionClosedError(Close(1000, ""), None)):
        socket.inbox.put_nowait(event)
    assert [e async for e in ears.events()] == [("start", ""), ("words", "Set a"), ("said", "Set a timer for 9 minutes."), ("end", ""), ("words", "minutes. And")]


@pytest.mark.asyncio
async def test_the_ears_skip_a_model_that_is_used_up():
    dialed = []

    def connect_with(sockets):
        async def connect(url, **_):
            dialed.append(1)
            return sockets.pop(0)
        return connect
    ears = LiveEars("key", models=("a", "b"), ws_connect=connect_with([Socket(None, open_=False), Socket(lambda m: [])]))
    await ears.open()
    await LiveEars("key", models=("a", "b"), ws_connect=connect_with([Socket(lambda m: [])])).open()
    assert len(dialed) == 3


@pytest.mark.asyncio
async def test_a_reminder_is_said_even_when_the_speech_model_is_used_up():
    """Ten requests a day on the free tier: after that T2 could only beep."""
    tts = []

    def google(request):
        tts.append(request.url.path)
        return httpx.Response(429, json={"error": {"message": "quota", "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}})

    speech = ClassicSpeech(ClassicCfg(), transport=httpx.MockTransport(google), ws_connect=dialer(Socket(lambda m: audio())))
    assert b"".join([p async for p in speech.synthesize_stream("Reminder: the oven.")])
    assert tts == [] and speech._live is None                       # and it hung up after


@pytest.mark.asyncio
async def test_the_next_voice_takes_over_but_never_repeats(monkeypatch):
    speech = ClassicSpeech(ClassicCfg())
    tried = []

    def voice(name, *pieces, then=None):
        async def say(text):
            tried.append(name)
            for piece in pieces:
                yield piece
            if then:
                raise then
        return say

    monkeypatch.setattr(speech, "_voices", lambda: {"a": voice("a", then=RuntimeError("HTTP 429 out of requests for today")), "b": voice("b", b"xx")})
    assert [p async for p in speech.synthesize_stream("Hi")] == [b"xx"] == [p async for p in speech.synthesize_stream("Hi")]
    assert tried == ["a", "b", "b"]
    monkeypatch.setattr(speech, "_voices", lambda: {"c": voice("c", b"half", then=RuntimeError("lost")), "b": voice("b", b"xx")})
    with pytest.raises(RuntimeError, match="lost"):
        [p async for p in speech.synthesize_stream("Hi")]
    assert tried[-1] == "c"
    assert [p async for p in speech.synthesize_stream("```code```")] == []


@pytest.mark.asyncio
async def test_googles_speech_model_starts_before_it_is_done():
    pcm = b"\x10\x00" * 9600

    def google(request):
        assert request.url.path.endswith(":streamGenerateContent")
        lines = [json.dumps({"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/l16; rate=24000; channels=1", "data": base64.b64encode(pcm[i:i + 4800]).decode()}}]}}]}) for i in range(0, len(pcm), 4800)]
        return httpx.Response(200, content="".join(f"data: {line}\n\n" for line in lines).encode())

    speech = ClassicSpeech(ClassicCfg(), transport=httpx.MockTransport(google))
    assert b"".join([p async for p in speech._gemini_tts("Hi")]) == StreamingPCM16Resampler(24000, 16000).process(pcm)


@pytest.mark.asyncio
async def test_hearing_a_recording_without_an_openrouter_key():
    asked = []

    def google(request):
        asked.append(request.url.path.split("/models/")[1])
        if len(asked) == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Franklin, what time is it?"}]}}]})

    speech = ClassicSpeech(ClassicCfg(), transport=httpx.MockTransport(google))
    assert await speech.transcribe(PCM) == "What time is it?"
    assert asked == [f"{m}:generateContent" for m in classic.GEMINI_STT_MODELS]
