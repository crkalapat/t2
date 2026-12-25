"""How loud T2's speaker is driven (firmware/main/t2_dsp.c), built and run on this computer."""
import ctypes as C
import math
import random
import shutil
import subprocess
from pathlib import Path

import pytest

MAIN = Path(__file__).resolve().parents[2] / "firmware" / "main"
VOICE, OTHER = 0.21, 0.84
FRAME = 256
pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    so = tmp_path_factory.mktemp("dsp") / "dsp.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O1", "-Wall", "-Werror", "-o", str(so), str(MAIN / "t2_dsp.c"), "-lm"], check=True)
    lib = C.CDLL(str(so))
    lib.t2_dsp_init.argtypes = [C.c_void_p, C.c_int, C.c_float]
    lib.t2_dsp_set_volume_pct.argtypes = [C.c_void_p, C.c_uint8]
    lib.t2_dsp_set_ceiling.argtypes = [C.c_void_p, C.c_float]
    lib.t2_dsp_process_pcm16.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.t2_dsp_process_pcm16.restype = C.c_float
    return lib


def play(lib, volume, ceiling, samples):
    dsp = C.create_string_buffer(1024)
    lib.t2_dsp_init(dsp, 16000, 200.0)
    lib.t2_dsp_set_volume_pct(dsp, volume)
    lib.t2_dsp_set_ceiling(dsp, ceiling)
    out = []
    for i in range(0, len(samples) - FRAME + 1, FRAME):
        buf = (C.c_int16 * FRAME)(*samples[i:i + FRAME])
        lib.t2_dsp_process_pcm16(dsp, buf, FRAME)
        out += [v / 32768 for v in buf]
    return out[1600:]                   # the volume glides to where it was set


def speech(seconds=2.0):
    """Bursts with sudden peaks, like syllables"""
    rng = random.Random(1)
    out = []
    while len(out) < seconds * 16000:
        loud, hz, n = rng.uniform(0.05, 0.95), rng.uniform(250, 1500), rng.randint(800, 3000)
        out += [int(32767 * loud * math.exp(-i / 900) * math.cos(2 * math.pi * hz * i / 16000)) for i in range(n)]
    return out


@pytest.mark.parametrize("ceiling", [VOICE, OTHER])
@pytest.mark.parametrize("volume", [60, 85, 100])
def test_no_peak_gets_past_the_ceiling(lib, volume, ceiling):
    peak = max(map(abs, play(lib, volume, ceiling, speech())))
    assert peak <= ceiling * 1.05
    if volume == 100:
        assert peak > ceiling * 0.8     # and it isn't turned down more than it has to be


def test_speech_at_a_normal_volume_is_left_alone(lib):
    quiet = [v // 2 for v in speech()]
    assert play(lib, 60, VOICE, quiet) == pytest.approx(play(lib, 60, OTHER, quiet), abs=1e-4)
