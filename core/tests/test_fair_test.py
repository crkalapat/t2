"""The wake-word test: recording its parts over USB, and judging them (firmware/tools/wakeword/fair_test.py)."""
import asyncio
import importlib.util
import json
import shutil
import subprocess
import wave
from pathlib import Path

import pytest
from test_server_regressions import dispose, eventually, make_session

from franklin.config import CoreConfig
from franklin.setup_ui import SetupHttpServer
from franklin.usb_bridge import UsbAutoConnector

TOOLS = Path(__file__).resolve().parents[2] / "firmware/tools/wakeword"
spec = importlib.util.spec_from_file_location("fair_test", TOOLS / "fair_test.py")
fair_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fair_test)


def usb_session(tmp_path):
    session = make_session(mode="duplex", transport_kind="usb")
    session.cfg.wake.recordings_dir = str(tmp_path)
    return session


async def feed(session, ms=20):
    while True:
        await session.handle_audio(b"\x10\x00" * (16 * ms))
        await asyncio.sleep(ms / 1000)


@pytest.mark.asyncio
async def test_a_part_is_saved_with_where_its_ticks_were(tmp_path, monkeypatch):
    monkeypatch.setattr("franklin.server.RECORD_RENEW_S", 0.3)
    session = usb_session(tmp_path)
    mic = asyncio.create_task(feed(session))
    try:
        path = await session.record_fair_test(1.0, [0.6, 0.2], {"kind": "names", "where": "couch"})
    finally:
        mic.cancel()
    about = json.loads(path.with_suffix(".json").read_text())
    assert path.parent == tmp_path / "fair-test" and about["where"] == "couch"
    assert about["cues"] == pytest.approx([0.2, 0.6], abs=0.15)
    with wave.open(str(path)) as w:
        assert w.getnframes() / 16000 == pytest.approx(about["seconds"], abs=0.1)
    asked = session.ws.json_sent("record_ctrl")
    assert sum(m["recording"] for m in asked) >= 3 and asked[-1]["recording"] is False     # kept up past T2's limit
    assert not session._recording_guard and not session._recording_buf
    await dispose(session)


@pytest.mark.asyncio
async def test_a_part_can_end_early_and_a_bad_one_is_not_kept(tmp_path):
    session = usb_session(tmp_path)
    mic = asyncio.create_task(feed(session))
    part = asyncio.create_task(session.record_fair_test(60, [], {"kind": "talk"}))
    await eventually(lambda: len(session._recording_buf) > 3000)
    session.stop_recording.set()
    saved = await asyncio.wait_for(part, 3)
    part = asyncio.create_task(session.record_fair_test(60, [], {"kind": "talk"}))
    await eventually(lambda: session._recording_active)
    session.muted = True
    with pytest.raises(RuntimeError, match="muted"):
        await asyncio.wait_for(part, 3)
    mic.cancel()
    session.muted = False
    with pytest.raises(RuntimeError, match="arrived"):              # nothing came from T2
        await session.record_fair_test(1.5, [], {"kind": "talk"})
    assert [p.name for p in (tmp_path / "fair-test").glob("*.wav")] == [saved.name]
    session._provider = object()
    with pytest.raises(RuntimeError, match="busy"):
        await session.record_fair_test(1, [], {})
    session._provider = None
    await dispose(session)


@pytest.mark.asyncio
async def test_the_test_is_started_and_followed_over_the_local_api(tmp_path):
    cfg = CoreConfig()
    usb = UsbAutoConnector(cfg)
    ui = SetupHttpServer(cfg, usb)

    async def call(method, data=None):
        status, _, body = await ui.dispatch(method, "/api/wake-test", json.dumps(data or {}).encode())
        return int(status.split()[0]), json.loads(body)

    good = {"kind": "names", "seconds": 0.5, "cues": [0.1], "where": "desk"}
    assert (await call("POST", good))[0] == 503 and (await call("GET"))[1] == {"state": "none"}
    session = usb.active_session = usb_session(tmp_path)
    for bad in ({**good, "cues": [9]}, {**good, "kind": "other"}, {**good, "seconds": 9999}):
        assert (await call("POST", bad))[0] == 400
    mic = asyncio.create_task(feed(session))
    assert (await call("POST", good)) == (200, {"ok": True})
    assert (await call("POST", good))[0] == 409 and (await call("GET"))[1]["state"] == "recording"
    await asyncio.wait_for(asyncio.wait([ui._test]), 5)
    done = (await call("GET"))[1]
    assert done["state"] == "saved" and Path(done["file"]).is_file()
    mic.cancel()
    await dispose(session)


def test_names_count_after_their_tick_and_one_mistake_counts_once():
    names = {"kind": "names", "cues": [4.0, 11.0, 19.0], "seconds": 25}
    assert fair_test.judge(names, [3.0, 5.1, 5.9, 16.0, 20.0]) == (2, 3)
    assert fair_test.judge({"kind": "talk", "seconds": 1800}, [10.0, 12.0, 90.0]) == (2, 0.5)


def test_the_ranges_are_the_usual_95_percent_ones():
    assert fair_test.wilson(36, 40) == pytest.approx((0.769, 0.960), abs=0.002)
    assert fair_test.wilson(0, 0) == (0.0, 1.0)
    assert fair_test.poisson(0) == pytest.approx((0, 3.689), abs=0.002)
    assert fair_test.poisson(2) == pytest.approx((0.242, 7.225), abs=0.002)


@pytest.mark.skipif(not shutil.which("say") or not shutil.which("cc"), reason="needs macOS voices and a C compiler")
def test_scoring_hears_the_name_and_notices_a_second_setup(tmp_path, capsys, monkeypatch):
    model = Path("~/t2-wakeword-data/spiffs_v4m3/franklin_mww.bin").expanduser()
    models = Path(__file__).resolve().parents[1] / "models"
    if not model.is_file() or not (models / "franklin_noisy_talk.bin").is_file():
        pytest.skip("needs the trained wake models")
    import numpy as np
    from franklin import wake_confirm
    cfg = CoreConfig()                      # not this computer's own settings and keys
    cfg.wake.models_dir = str(models)
    monkeypatch.setattr("franklin.config.load_config", lambda path: cfg)
    monkeypatch.setattr(wake_confirm, "time", wake_confirm.time)    # put back afterwards
    monkeypatch.chdir(tmp_path)
    noise = np.random.default_rng(0)
    for kind, words in (("names", "Franklin."), ("talk", "The weather looks nice this afternoon.")):
        subprocess.run(["say", "-v", "Samantha", "-o", "a.wav", "--file-format=WAVE", "--data-format=LEI16@16000", words], check=True)
        with wave.open("a.wav") as w:
            said = np.frombuffer(w.readframes(w.getnframes()), "<i2") * 0.15
        x = noise.normal(0, 8, 16000 * 12)
        for at in (3, 8):
            x[at * 16000:at * 16000 + len(said)] += said
        with wave.open(f"{kind}.wav", "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
            w.writeframes(x.astype("<i2").tobytes())
        Path(f"{kind}.json").write_text(json.dumps({"kind": kind, "where": "desk", "seconds": 12, "cues": [2.5, 7.5]}))
    fair_test.score(tmp_path, model)
    out = capsys.readouterr().out
    assert "caught 2 of 2" in out and "0 mistakes" in out and "Too little" in out and "already judged" not in out
    monkeypatch.setattr(fair_test, "fingerprint", lambda *a: "another")
    fair_test.score(tmp_path, model)
    assert "already judged 1 other setup " in capsys.readouterr().out
    assert len((tmp_path / "scores.jsonl").read_text().splitlines()) == 2
