import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from franklin.config import CoreConfig, WakeCfg
from franklin.server import T2DeviceSession
from franklin.skills import LocalSkills, parse_duration_seconds
from franklin.usb_bridge import UsbLinkTransport
from franklin.wake_confirm import WakeConfirmer


class _ClosedWS:
    async def send(self, item):
        return

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


def test_saved_wake_clips_do_not_overwrite_same_score_same_second(tmp_path: Path):
    confirmer = WakeConfirmer(WakeCfg(stage2_enabled=False, save_clips_dir=str(tmp_path)))
    confirmer._save_clip(b"first", True, 0.5, folder="pos")
    confirmer._save_clip(b"second", True, 0.5, folder="pos")

    files = list(tmp_path.rglob("*.wav"))
    assert len(files) == 2
    assert any(b"first" in path.read_bytes() for path in files)
    assert any(b"second" in path.read_bytes() for path in files)


@pytest.mark.asyncio
async def test_shared_skills_and_reminders_survive_reconnect():
    cfg = CoreConfig()
    skills = LocalSkills(location=cfg.location, units=cfg.units)
    skills.set_reminder("check the oven", 60)
    scheduler = None
    try:
        await T2DeviceSession(_ClosedWS(), cfg, skills=skills, shared_skills=True).run()
        scheduler = skills._reminder_task
        assert scheduler is not None and not scheduler.done()
        assert len(skills.reminders) == 1

        await T2DeviceSession(_ClosedWS(), cfg, skills=skills, shared_skills=True).run()
        assert skills._reminder_task is scheduler
        assert len(skills.reminders) == 1
    finally:
        skills.stop()
        if scheduler:
            await asyncio.gather(scheduler, return_exceptions=True)


@pytest.mark.asyncio
async def test_failed_reminder_delivery_is_retried():
    delivered = asyncio.Event()
    attempts = 0

    async def deliver(text: str):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("device disconnected")
        delivered.set()

    skills = LocalSkills(on_reminder=deliver)
    skills.set_reminder("check the oven", 0.001)
    skills.start()
    try:
        await asyncio.wait_for(delivered.wait(), timeout=3.0)
        assert attempts == 2
        assert skills.reminders == []
    finally:
        task = skills._reminder_task
        skills.stop()
        if task:
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_usb_full_queue_preserves_control_order_and_drops_audio():
    transport = UsbLinkTransport(SimpleNamespace(port="fake"), asyncio.get_running_loop())
    transport._enqueue("stop")
    for index in range(255):
        transport._enqueue(bytes([index % 256]))
    transport._enqueue("wake")
    transport._enqueue(b"new audio is discarded first")

    items = []
    while not transport._rx_q.empty():
        items.append(transport._rx_q.get_nowait())
    assert len(items) == 256
    assert items[0] == "stop"
    assert items[-1] == "wake"
    assert sum(isinstance(item, bytes) for item in items) == 254


def test_spoken_compound_durations_with_conjunction():
    assert parse_duration_seconds("one hour and thirty minutes") == 5400
    assert parse_duration_seconds("five minutes and ten seconds") == 310
