"""T2 notices someone talking over it (firmware/main/t2_talkover.c), built and run on this computer.

The levels come from T2's own clips: voices at -49 to -30 dBFS, its leaked voice mostly at -70 to -50."""
import ctypes as C
import random
import shutil
import subprocess
from pathlib import Path

import pytest

MAIN = Path(__file__).resolve().parents[2] / "firmware" / "main"
NONE, DIP, RESUME, STOP = range(4)
FRAME_MS = 32
pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    so = tmp_path_factory.mktemp("talkover") / "talkover.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O1", "-Wall", "-Werror", "-o", str(so), str(MAIN / "t2_talkover.c")],
                   check=True)
    lib = C.CDLL(str(so))
    lib.t2_talkover_step.argtypes = [C.c_void_p, C.c_float, C.c_float, C.c_bool, C.c_int, C.c_bool, C.c_int64]
    lib.t2_talkover_room.argtypes = [C.c_void_p, C.c_float, C.c_int]
    lib.t2_talkover_init.argtypes = lib.t2_talkover_reset.argtypes = [C.c_void_p]
    return lib


def add(*dbs):
    return 10 * __import__("math").log10(sum(10 ** (d / 10) for d in dbs))


class T2:
    """T2 playing speech, its echo getting into the mic, and someone talking or not."""

    def __init__(self, lib, seed=0, leak=-38.0, volume_db=0.0, can_stop=True):
        self.lib, self.rng = lib, random.Random(seed)
        self.leak, self.volume_db, self.can_stop = leak, volume_db, can_stop
        self.t = C.create_string_buffer(256)
        lib.t2_talkover_init(self.t)
        self.ms, self.ducked, self.level, self.last_ref = 0, False, -20.0, -96.0
        self.dips = self.resumes = 0

    def play(self, seconds, voice=None):
        """Returns how long after the start it stopped, or None."""
        start = self.ms
        for _ in range(int(seconds * 1000 / FRAME_MS)):
            self.ms += FRAME_MS
            # speech wanders by syllable and pauses now and then
            self.level += (self.rng.choice((-16, -18, -20, -24, -45)) - self.level) * 0.5
            ref = self.level + self.volume_db - (18 if self.ducked else 0)
            echo = self.last_ref + self.leak + self.rng.gauss(0, 2.5)
            self.last_ref = ref
            parts = [echo, -72 + self.rng.gauss(0, 1)]
            if voice is not None:
                parts.append(voice + self.rng.gauss(0, 4))
            a = self.lib.t2_talkover_step(self.t, add(*parts), ref, True, FRAME_MS, self.can_stop, self.ms)
            if a == DIP:
                self.ducked, self.dips = True, self.dips + 1
            elif a == RESUME:
                self.ducked, self.resumes = False, self.resumes + 1
            elif a == STOP:
                self.ducked = False
                return self.ms - start
        return None


def test_it_never_stops_itself(lib):
    for seed in range(20):
        t2 = T2(lib, seed)
        assert t2.play(60) is None
        assert t2.dips <= 2                     # and hardly ever turns itself down for nothing


def test_talking_over_it_stops_it_quickly(lib):
    times = []
    for seed in range(40):
        t2 = T2(lib, seed)
        assert t2.play(3) is None
        times.append(t2.play(1.5, voice=-42))
    assert all(times), times
    assert sorted(times)[len(times) // 2] <= 450


def test_louder_playback_after_quiet_playback_doesnt_stop_it(lib):
    """At high volume the speaker distorts, so much more leaks than the canceller expects."""
    for seed in range(20):
        t2 = T2(lib, seed, leak=-45.0, volume_db=-12.0)
        assert t2.play(10) is None
        t2.leak, t2.volume_db = -30.0, 0.0
        assert t2.play(60) is None
        assert t2.dips <= 8


def test_first_words_after_power_on_dont_stop_it(lib):
    for seed in range(20):
        assert T2(lib, seed, leak=-28.0).play(5) is None


def test_an_announcement_only_dips(lib):
    """People chatting mustn't cut off a reminder, but T2 stays down so it can hear its name."""
    t2 = T2(lib, 1, can_stop=False)
    assert t2.play(3) is None
    assert t2.play(3, voice=-42) is None
    assert t2.dips == 1 and t2.ducked
    assert t2.play(2) is None and not t2.ducked


def test_noise_between_its_words_doesnt_pass_for_echo(lib):
    """A loud room while the speaker is nearly silent was learned as T2's echo, and hid softer voices."""
    stopped = 0
    for seed in range(40):
        t2 = T2(lib, seed)
        for _ in range(3):
            assert t2.play(6) is None
            for i in range(18):                     # T2's last syllable fades out; bells are ringing
                t2.ms += FRAME_MS
                lib.t2_talkover_step(t2.t, -42 + t2.rng.gauss(0, 3), -50 - i * 0.6, t2.rng.random() < 0.3,
                                     FRAME_MS, True, t2.ms)
            lib.t2_talkover_reset(t2.t)
        t2.play(2)
        stopped += t2.play(1.4, voice=-44) is not None
    assert stopped >= 36, stopped


def test_it_notices_when_the_echo_gets_quieter(lib):
    """After a restart the canceller takes about 6 s to learn the room. The loud echo from before that
    must not hide a voice from across the room for the next minute."""
    stopped = 0
    for seed in range(40):
        t2 = T2(lib, seed, leak=-12.0)
        t2.play(3)
        t2.leak = -45.0
        assert t2.play(8) is None
        stopped += t2.play(1.5, voice=-50) is not None
    assert stopped >= 36, stopped


def test_a_noisy_room_doesnt_stop_it_but_a_louder_person_does(lib):
    """Other people talking across the room at -56 dB, before and during the reply."""
    cut_off = heard = 0
    for seed in range(30):
        t2 = T2(lib, seed, leak=-45.0)
        for _ in range(int(60 * 1000 / FRAME_MS)):
            lib.t2_talkover_room(t2.t, -56 + t2.rng.gauss(0, 4), FRAME_MS)
        cut_off += t2.play(20, voice=-56) is not None
        heard += t2.play(1.5, voice=-42) is not None
    assert cut_off <= 1 and heard >= 28, (cut_off, heard)


def test_a_quiet_room_lets_a_voice_from_a_few_feet_in(lib):
    """Softer ones than this are for Core to hear."""
    heard = 0
    for seed in range(40):
        t2 = T2(lib, seed, leak=-45.0)
        for _ in range(int(60 * 1000 / FRAME_MS)):
            lib.t2_talkover_room(t2.t, -73 + t2.rng.gauss(0, 1.5), FRAME_MS)
        assert t2.play(8) is None
        heard += t2.play(1.8, voice=-54) is not None
    assert heard >= 36, heard



def test_a_dip_for_nobody_is_short(lib):
    """T2's own echo, once it has been turned down, is silence: carry on, instead of leaving a hole in what it says."""
    t = C.create_string_buffer(256)
    lib.t2_talkover_init(t)
    ms, down = 0, None
    for i in range(400):
        ms += FRAME_MS
        loud = 60 <= i and down is None                  # the echo jumps, until T2 turns itself down
        a = lib.t2_talkover_step(t, -22 if loud else (-62 if down else -40), -30 if down is None else -48, True, FRAME_MS, True, ms)
        if a == DIP:
            down = ms
        elif a == RESUME:
            break
    assert down is not None and ms - down <= 360
