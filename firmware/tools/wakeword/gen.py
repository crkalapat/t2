"""Make training data for T2's on-device "Franklin" detector (firmware/main/t2_neural_wake.c).

Adapted from Tesseract's tools/wakeword/gen.py, which made the data for Core's franklin.onnx: the same
Piper speech (904 speakers, normal and mumbled "Franklin"s, sound-alikes), the same made-up empty rooms,
LibriSpeech and ESC-50. What changes is what each clip becomes: instead of openWakeWord embeddings, the
40-bin log-mel frames T2 itself computes, one per 10 ms (features.py), and a label for every 20 ms step
saying whether the 640 ms window ending there should wake T2.

  python gen.py OUT.npz --voice VOICE.onnx --pos 8000 --neg 6000 --mac-pos 6000 --mac-neg 4000 \
      --noise-hours 4 --esc ESC50_AUDIO_DIR --speech SPEECH_DIR --speech-eval SPEECH_EVAL_DIR

OUT.npz holds every clip's frames back to back:
  mel  [N, 40] float16   log-mel frames
  lab  [N]     int8      for the window ENDING at this frame: 1 = wake, 0 = don't, -1 = not used
  grp  [N]     int8      which set the frame is from (GROUPS)
  clip [N]     int32     clip number
"""

import multiprocessing as mp
import os
import sys
import unicodedata
import wave

import numpy as np
from scipy.signal import resample_poly

from features import HOP, N_FRAMES, log_mel, t2_sounds

RATE = 16000
EVAL_SPEAKERS = tuple(range(0, 904, 9))
TRAIN_SPEAKERS = tuple(s for s in range(904) if s not in EVAL_SPEAKERS)
GROUPS = ["pos_train", "pos_eval", "neg_tts", "neg_noise", "neg_noise_eval", "neg_esc", "neg_esc_eval",
          "neg_speech", "neg_speech_eval", "pos_mac", "pos_mac_eval", "neg_mac", "neg_mac_eval",
          "pos_real", "pos_real_eval", "neg_real", "neg_real_eval"]     # gen_real.py's

# macOS voices (`say`): a second, quite different speech engine, so the model can't learn just Piper's
# sound. These are held out, for evaluate_mac.py and the *_mac_eval sets.
MAC_EVAL_VOICES = ["Samantha", "Daniel", "Moira", "Rishi", "Karen", "Reed (English (US))", "Flo (English (UK))",
                   "Grandpa (English (US))"]
MAC_NOVELTY = {"Albert", "Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Good News", "Jester", "Organ",
               "Superstar", "Trinoids", "Whisper", "Wobble", "Zarvox", "Deranged", "Hysterical", "Pipe Organ"}
MAC_POS = [("Franklin.", 6), ("Franklin,", 6), ("Franklin!", 3), ("Franklin?", 3), ("Hey Franklin.", 2),
           ("Okay Franklin,", 1), ("Franken,", 2), ("Franklen.", 2), ("Franlin,", 2), ("Fraklin.", 1), ("Fanklin,", 1),
           ("Frankln.", 1)]
MAC_AFTER = ["what time is it?", "stop.", "pause.", "next.", "turn it up.", "turn it down.", "what's the weather?",
             "set a timer for ten minutes.", "play some music.", "good night.", "how much time is left?",
             "cancel the timer.", "what's on my calendar?", "volume up.", "what's the date?", "never mind."]
MAC_NEG = ["Frank.", "Frank, come here.", "Frankly.", "Frankly, I don't care.", "Frankenstein.", "Frankincense.",
           "French linen.", "Franco.", "Francis.", "Lincoln.", "Crank.", "Cranking.", "Rankin.", "Benjamin.",
           "Blanket.", "Pumpkin.", "Frankfurt.", "Franchise.", "Planking.", "Thank you.", "Thanks a lot.",
           "Drinking.", "Fanny.", "Fran.", "Franky.", "Kremlin.", "Gremlin.", "Anklet.", "Rankling.", "Hamlin.",
           "Friend.", "Friendly.", "From.", "Free.", "Friday.", "Flank.", "Flashlight.", "In a frank way.",
           "Frank Sinatra.", "Mister Frank.", "Hello there.", "I think so.", "Well, actually, no.", "Flan.", "Fans.",
           "Fancy.", "Planning.", "Family.", "Frank and Lynn.", "Frank Lloyd Wright.", "Finger.", "Frantic.",
           "Fragment.", "Wrangling.", "Tangling.", "Sanction.", "French link.", "Quite frankly.", "Frankly speaking.",
           "And frankly, it's fine.", "I'll be frank with you.", "To be frank."] + MAC_AFTER

POS = [  # (IPA, weight)
    ("fɹˈæŋklɪn.", 6), ("fɹˈæŋklɪn,", 6), ("fɹˈæŋklɪn!", 3), ("fɹˈæŋklɪn?", 3),
    ("hˈeɪ fɹˈæŋklɪn.", 2), ("oʊkˈeɪ fɹˈæŋklɪn,", 1), ("fɹæŋklˈɪn,", 1),
    # said quickly, the "lin" goes soft
    ("fɹˈæŋkən,", 3), ("fɹˈæŋkɪn,", 2), ("fɹˈæŋklən.", 3), ("fɹˈæŋkəln,", 2), ("fɹˈæŋkln.", 1),
    # mumbled, a sound or syllable dropped (added Nov 24 2026: Charlie's not-quite-said "Franklin"s were
    # missed; on 924 such clips in 21 macOS voices the Nov 10 model with sherpa caught 53%)
    ("fɹˈænlɪn,", 3), ("fɹˈænlɪn.", 2), ("fɹˈæʔlɪn.", 1),          # "Fran-lin": the k gone
    ("fɹˈæklɪn,", 2),                                               # "Fraklin": the n gone
    ("fˈæŋklɪn.", 2), ("fwˈæŋklɪn,", 1),                            # the r gone, or soft
    ("fɹˈɛŋklɪn,", 2), ("fɹˈæŋɡlɪn.", 1), ("fɹəŋklɪn,", 2),          # vowel shifted / unstressed and fast
    ("fɹˈæŋkn̩.", 2),                                                # the end swallowed
    # (not "fɹˈæŋklɪ", the n swallowed: that's "frankly", and with it the model woke on "Frankly, I don't
    # know" in 46 of 84 clips, against 21 before)
    ("hˈeɪ fɹˈænlɪn.", 1), ("hˈeɪ fɹˈæŋkɪn,", 1),
]
# what comes right after the name, in one breath
AFTER = ["wʌt tˈaɪm ɪz ɪt?", "stˈɑːp.", "pˈɔːz.", "nˈɛkst.", "tˈɜːn ɪt ˈʌp.", "tˈɜːn ɪt dˈaʊn.", "wˌʌts ðə wˈɛðɚ?",
         "sˈɛt ɐ tˈaɪmɚ fɔːɹ tˈɛn mˈɪnɪts.", "plˈeɪ sʌm mjˈuːzɪk.", "ɡʊd nˈaɪt.", "hˌaʊ mˈʌtʃ tˈaɪm ɪz lˈɛft?",
         "kˈænsəl ðə tˈaɪmɚ.", "wˌʌts ˈɑːn maɪ kˈælɪndɚ?", "vˈɑːljuːm ˈʌp.", "wˌʌts ðə dˈeɪt?", "nˈɛvɚmaɪnd.",
         "ɐd mˈɪlk tə maɪ lˈɪst.", "aɪm ɪn ʃɪkˈɑːɡoʊ.", "hˌaʊz ðæt ɡˈoʊɪŋ?", "ʃˈʌt dˈaʊn."]
NEG = [  # sound-alikes, near misses and common words
    "fɹˈæŋk.", "fɹˈæŋk, kˈʌm hˈɪɹ.", "fɹˈæŋkli.", "fɹˈæŋkli, aɪ dˈoʊnt kˈɛɹ.", "fɹˈæŋkənstˌaɪn.",
    "fɹˈæŋkɪnsˌɛns.", "fɹˈɛntʃ lˈɪnɪn.", "fɹˈæŋkoʊ.", "fɹˈænsɪs.", "lˈɪŋkən.", "kɹˈæŋk.", "kɹˈæŋkɪŋ.",
    "ɹˈæŋkɪn.", "bˈɛndʒəmɪn.", "blˈæŋkɪt.", "pˈʌmpkɪn.", "fɹˈæŋkfɚt.", "fɹˈæntʃaɪz.", "fɹˈæŋkfɚɾɚ.",
    "plˈæŋkɪŋ.", "θˈæŋk juː.", "θˈæŋks ɐ lˈɑːt.", "dɹˈɪŋkɪŋ.", "fɹˈæni.", "fɹˈæn.", "fɹˈæŋki.",
    "kɹˈɛmlɪn.", "ɡɹˈɛmlɪn.", "ˈæŋklɪt.", "ɹˈæŋklɪŋ.", "hˈæmlɪn.", "fɹˈɛnd.", "fɹˈɛndli.", "fɹˈʌm.",
    "fɹˈiː.", "fɹˈaɪdeɪ.", "flˈæŋk.", "flˈæʃlaɪt.", "ɪn ɐ fɹˈæŋk wˈeɪ.", "ðə fɹˈæŋk ænd ˈoʊpən tˈɔːk.",
    "fɹˈæŋk sˈɪnætɹə.", "mˈɪstɚ fɹˈæŋk.", "hˈɛloʊ ðˈɛɹ.", "aɪ θˈɪŋk sˈoʊ.", "wˈɛl, ˈæktʃuəli, nˈoʊ.",
    # next to the mumbled forms above, so those don't drag these in
    "flˈæn.", "fˈæns.", "fˈænsi.", "plˈænɪŋ.", "fˈæmɪli.", "fɹˈæŋk ænd lˈɪn.", "fɹˈæŋk lˈɔɪd ɹˈaɪt.",
    "fˈɪŋɡɚ.", "fɹˈæntɪk.", "fɹˈæɡmənt.", "ɹˈæŋɡlɪŋ.", "tˈæŋɡlɪŋ.", "sˈæŋkʃən.", "fɹˈɛntʃ lˈɪŋk.",
    # "frankly" is the nearest everyday word to a mumbled "Franklin": more of it, in more places
    "kwˈaɪt fɹˈæŋkli.", "fɹˈæŋkli spˈiːkɪŋ.", "ænd fɹˈæŋkli, ɪts fˈaɪn.", "fɹˈæŋkli, aɪ θˈɪŋk sˈoʊ.",
    "aɪl biː fɹˈæŋk wɪð juː.", "fɹˈæŋkli, nˈoʊ.", "wˌɪtʃ fɹˈæŋkli ɪz wˈɪɹd.", "tə biː fɹˈæŋk.",
] + AFTER




AUGMENT = True


def worker_init(voice_path, augment=True):
    global VOICE, SC, DEVICE, AUGMENT
    AUGMENT = augment
    VOICE = SC = None
    if voice_path:
        from piper import PiperVoice, SynthesisConfig
        VOICE, SC = PiperVoice.load(voice_path), SynthesisConfig
    DEVICE = t2_sounds()            # T2's own chimes: it must not wake itself


def say(ipa, rng, speaker, speed=None):
    ids = VOICE.phonemes_to_ids(list(unicodedata.normalize("NFD", ipa)))
    cfg = SC(speaker_id=speaker, length_scale=float(speed or rng.uniform(0.75, 1.35)),
             noise_scale=float(rng.uniform(0.4, 0.9)), noise_w_scale=float(rng.uniform(0.5, 1.0)))
    a = np.asarray(VOICE.phoneme_ids_to_audio(ids, cfg), dtype=np.float32)
    return resample_poly(a, 320, 441).astype(np.float32)


def trim(a):
    """(audio, start, end) of the part above -35 dB of its peak."""
    e = np.sqrt(np.convolve(a ** 2, np.ones(160) / 160, "same"))
    on = np.flatnonzero(e > e.max() * 10 ** (-35 / 20))
    return a, int(on[0]), int(on[-1])


def _unit(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def _shaped(rng, n, shape):
    """White noise through a filter given as a function of frequency (Hz)."""
    f = np.fft.rfft(rng.normal(0, 1, n)) * shape(np.fft.rfftfreq(n, 1 / RATE))
    return _unit(np.fft.irfft(f, n))


# ── sound that isn't speech ─────────────────────────────────────────────────

def steady(rng, n):
    """A room with nobody in it: hiss, a fan, air conditioning, mains hum, a fridge."""
    t = np.arange(n) / RATE
    kind = rng.choice(["tilt", "band", "hum", "fan", "hiss"], p=[.35, .15, .15, .25, .1])
    if kind == "hiss":
        return _unit(rng.normal(0, 1, n))
    tilt = rng.uniform(0, 1.3)                       # 0 = white, 0.5 = pink, 1 = brown
    x = _shaped(rng, n, lambda f: 1 / np.maximum(f, 20.0) ** tilt)
    if kind == "band":                               # a vent, a far-off road, rain on a window
        lo, hi = rng.uniform(40, 800), rng.uniform(1200, 7500)
        x = _shaped(rng, n, lambda f: 1 / (1 + (lo / np.maximum(f, 1)) ** 4) / (1 + (f / hi) ** 4))
    elif kind == "hum":
        f0 = rng.choice([50, 60, 100, 120])
        h = sum(rng.uniform(0.1, 1) / k * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.3)) for k in range(1, 9))
        x = _unit(h) + x * 10 ** (rng.uniform(-30, -3) / 20)
    elif kind == "fan":                              # its level wanders, with a blade tone or two
        env = 1 + rng.uniform(0.1, 0.7) * np.sin(2 * np.pi * rng.uniform(0.03, 0.4) * t + rng.uniform(0, 6.3)) \
            * np.sin(2 * np.pi * rng.uniform(0.01, 0.1) * t)
        x = x * env
        for _ in range(int(rng.integers(0, 3))):
            x = x + rng.uniform(0.05, 0.5) * np.sin(2 * np.pi * rng.uniform(80, 600) * t)
    return _unit(x)


def event(rng):
    """One short sound a room makes by itself. Peak about 1."""
    kind = rng.choice(["click", "thump", "knock", "beep", "chirp", "bell", "buzz", "burst", "device"],
                      p=[.12, .1, .12, .14, .12, .1, .12, .1, .08])
    if kind == "click":
        k = np.arange(int(rng.uniform(20, 200)))
        return rng.normal(0, 1, len(k)) * np.exp(-k / rng.uniform(4, 40))
    if kind == "thump":
        k = np.arange(int(rng.uniform(0.1, 0.4) * RATE))
        return np.sin(2 * np.pi * rng.uniform(50, 220) * k / RATE) * np.exp(-k / rng.uniform(200, 900))
    if kind == "knock":                              # a few band-limited bursts: a door, a cupboard, keys
        out = np.zeros(int(rng.uniform(0.2, 1.2) * RATE))
        for _ in range(int(rng.integers(1, 6))):
            k = np.arange(int(rng.uniform(0.02, 0.15) * RATE))
            b = _shaped(rng, len(k), lambda f: np.exp(-((f - rng.uniform(300, 3000)) / rng.uniform(200, 1500)) ** 2))
            i = int(rng.integers(0, max(1, len(out) - len(k))))
            out[i:i + len(k)] += (b * np.exp(-k / rng.uniform(100, 800)))[: len(out) - i] * rng.uniform(0.3, 1)
        return out / (np.abs(out).max() + 1e-9)
    if kind in ("beep", "chirp", "bell"):            # appliances, phones, a microwave, a smoke alarm's chirp
        d = int(rng.uniform(0.04, 0.9) * RATE)
        k = np.arange(d)
        f0 = rng.uniform(200, 3500)
        f1 = f0 if kind != "chirp" else rng.uniform(200, 3500)
        ph = 2 * np.pi * np.cumsum(np.linspace(f0, f1, d)) / RATE
        x = np.sin(ph) + rng.uniform(0, 0.4) * np.sin(2 * ph) + rng.uniform(0, 0.2) * np.sin(3 * ph)
        env = np.exp(-k / (rng.uniform(0.05, 0.4) * RATE)) * np.clip(k / 64, 0, 1) if kind == "bell" else np.hanning(d)
        x = x * env
        if rng.random() < 0.4:                       # beep-beep-beep
            gap = np.zeros(int(rng.uniform(0.03, 0.3) * RATE))
            x = np.concatenate([np.concatenate((x, gap))] * int(rng.integers(2, 5)))
        return x / (np.abs(x).max() + 1e-9)
    if kind == "buzz":                               # a pitched, vowel-like buzz: a motor, a chair, a squeak
        d = int(rng.uniform(0.15, 1.2) * RATE)
        t = np.arange(d) / RATE
        f0 = rng.uniform(70, 320) * (1 + rng.uniform(-0.2, 0.2) * t / t[-1] + 0.03 * np.sin(2 * np.pi * rng.uniform(3, 7) * t))
        saw = 2 * ((np.cumsum(f0) / RATE) % 1) - 1
        peaks = [(rng.uniform(250, 900), rng.uniform(80, 250)), (rng.uniform(900, 2500), rng.uniform(100, 400))]
        f = np.fft.rfft(saw) * sum(np.exp(-((np.fft.rfftfreq(d, 1 / RATE) - c) / w) ** 2) for c, w in peaks)
        x = np.fft.irfft(f, d) * np.hanning(d) ** rng.uniform(0.2, 1)
        return x / (np.abs(x).max() + 1e-9)
    if kind == "burst":                              # noise with a speech-like rhythm and spectrum
        d = int(rng.uniform(0.3, 2.0) * RATE)
        t = np.arange(d) / RATE
        x = _shaped(rng, d, lambda f: np.exp(-((f - rng.uniform(300, 800)) / 300) ** 2)
                    + 0.6 * np.exp(-((f - rng.uniform(1000, 2200)) / 400) ** 2))
        x = x * np.clip(np.sin(2 * np.pi * rng.uniform(2.5, 6) * t + rng.uniform(0, 6.3)), 0, 1) ** 2
        return x / (np.abs(x).max() + 1e-9)
    x = DEVICE[rng.integers(len(DEVICE))]            # its own chime, tick or alarm, maybe clipping the mic
    x = np.concatenate([x] * int(rng.integers(1, 4)))
    return np.clip(x * rng.uniform(1, 6), -1, 1)


def room_sounds(rng, n, per_second=None):
    """Events scattered over n samples, each at its own level (the loudest near 1)."""
    out = np.zeros(n)
    for _ in range(rng.poisson(n / RATE * (per_second if per_second is not None else rng.uniform(0.15, 1.5)))):
        e = event(rng) * 10 ** (rng.uniform(-30, 0) / 20)
        i = int(rng.integers(0, max(1, n - 1000)))
        out[i:i + len(e)] += e[: n - i]
    return out


def scene(rng, n):
    """An empty room for n samples: a steady background, the things that go click and beep in it, or both.
    RMS anywhere from the mic's own hiss (a few counts of 32768) to a loud fan."""
    level = 10 ** (rng.uniform(-78, -22) / 20)
    r = rng.random()
    x = steady(rng, n) * level if r < 0.8 else rng.normal(0, 1, n) * 10 ** (rng.uniform(-90, -70) / 20)
    if r > 0.45:
        x = x + room_sounds(rng, n) * 10 ** (rng.uniform(-40, -3) / 20)
    return x


def babble(rng, n, speakers):
    out = np.zeros(n)
    for _ in range(3):
        b = say(NEG[rng.integers(len(NEG))], rng, int(rng.choice(speakers)))
        s = int(rng.integers(0, max(1, n - len(b))))
        out[s:s + len(b)] += b[: n - s]
    return out + rng.normal(0, 0.02, n)


def background(rng, n, speakers):
    """What's going on behind a spoken clip. Unit RMS."""
    r = rng.random()
    if r < 0.2 and VOICE is not None:               # (no voice loaded: negatives only, and those are speech already)
        return _unit(babble(rng, n, speakers))
    if r < 0.3:
        return _unit(rng.normal(0, 1, n))
    x = steady(rng, n)
    if r > 0.65:
        x = x + room_sounds(rng, n) * rng.uniform(1, 8)
    return _unit(x)


def channel(rng, a):
    """A different mic, speaker or voice colour: a smooth random EQ (about +-6 dB) and a tilt."""
    n = len(a)
    f = np.fft.rfftfreq(n, 1 / RATE)
    pts = np.geomspace(60, 8000, 10)
    db = rng.normal(0, 3.5, len(pts)) + rng.uniform(-6, 6) * np.log10(pts / 1000)
    curve = 10 ** (np.interp(np.log10(np.maximum(f, 60)), np.log10(pts), db) / 20)
    return np.fft.irfft(np.fft.rfft(a) * curve, n)


def warp(rng, a):
    """Played a little fast or slow, which moves the pitch too: another speaker, roughly."""
    r = rng.uniform(0.88, 1.12)
    up, down = int(round(1000 * r)), 1000
    g = np.gcd(up, down)
    return resample_poly(a, up // g, down // g)


def say_mac(text, voice, rate):
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "a.wav")
        try:      # a voice that isn't downloaded can hang instead of failing
            r = subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", path, "--file-format=WAVE",
                                "--data-format=LEI16@16000", text], capture_output=True, timeout=10)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode or not os.path.exists(path):
            return None
        with wave.open(path) as w:
            return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def mac_voices():
    """The Mac's English speaking voices that actually speak (not the singing and sound-effect ones)."""
    import re
    import subprocess
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    vs = []
    for line in out.splitlines():
        m = re.match(r"^(.*?)\s+(en_[A-Z]{2})\s+#", line)
        if m and m.group(1).split(" (")[0] not in MAC_NOVELTY and m.group(1) not in vs:
            if say_mac("Hello.", m.group(1), 180) is not None:
                vs.append(m.group(1))
    return vs


def room(rng, a):
    if rng.random() < 0.5:                          # echo: decaying noise as the room's response
        n = int(rng.uniform(0.1, 0.5) * RATE)
        ir = rng.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
        ir[0] = 1 / rng.uniform(0.2, 1.0)
        m = len(a) + n
        a = np.fft.irfft(np.fft.rfft(a, m) * np.fft.rfft(ir / np.abs(ir).sum() * 4, m), m)[: len(a) + n // 2]
    if rng.random() < 0.5:                          # a cheap mic: one-pole low-pass or high-pass
        k = rng.uniform(0.2, 0.8)
        w = 2 * np.pi * np.fft.rfftfreq(len(a))
        low = np.fft.irfft(np.fft.rfft(a) * (1 - k) / (1 - k * np.exp(-1j * w)), len(a))
        a = low if rng.random() < 0.5 else a - low
    return a



def frames(clip, rng, set_level=True):
    """T2's log-mel frames for a clip, over the mic's own hiss. Speech is set to a level T2's mics could
    give it; the made-up rooms and ESC-50 come with their own levels."""
    x = clip / (np.abs(clip).max() + 1e-9) * 10 ** (rng.uniform(-42, -4) / 20) if set_level else clip
    x = x + rng.normal(0, 1, len(x)) * 10 ** (rng.uniform(-80, -66) / 20)
    pcm = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
    return log_mel(pcm)


def _neg_labels(n):
    lab = np.zeros(n, np.int8)
    lab[: N_FRAMES - 1] = -1           # T2 hasn't filled a window yet
    return lab


def make(job):
    kind, seed, arg = job
    rng = np.random.default_rng(seed)
    speakers = EVAL_SPEAKERS if kind.endswith("_eval") else TRAIN_SPEAKERS
    if kind.startswith("neg_noise"):
        m = frames(scene(rng, int(rng.uniform(15, 30) * RATE)), rng, set_level=False)
        return kind, m, _neg_labels(len(m))
    if kind.startswith("neg_esc"):
        n = sum(len(c) for c in arg)
        x = np.concatenate([c / (np.abs(c).max() + 1e-9) * 10 ** (rng.uniform(-36, -3) / 20) for c in arg])
        x = x + steady(rng, n) * 10 ** (rng.uniform(-80, -45) / 20)
        m = frames(x, rng, set_level=False)
        return kind, m, _neg_labels(len(m))
    if kind.startswith("neg_speech"):
        import soundfile
        parts = []
        for path in arg:
            a, sr = soundfile.read(path, dtype="float32", always_2d=True)
            mono = a[:, 0]
            if sr != RATE:
                divisor = np.gcd(sr, RATE)
                mono = resample_poly(mono, RATE // divisor, sr // divisor)
            parts.append(mono * rng.uniform(0.3, 1.0))
            parts.append(np.zeros(int(rng.uniform(0.1, 0.8) * RATE), np.float32))
        x = np.concatenate(parts).astype(np.float64)
        if AUGMENT and rng.random() < 0.8:
            x = channel(rng, x)
        sig = np.sqrt(np.mean(x ** 2)) + 1e-9
        x = room(rng, x)[: len(x)]
        x = x + background(rng, len(x), speakers) * sig * 10 ** (-rng.uniform(8, 40) / 20)
        m = frames(x, rng)
        return kind, m, _neg_labels(len(m))

    pos = kind.startswith("pos")
    if kind.endswith(("_mac", "_mac_eval")):
        voice = arg
        rate = int(rng.uniform(140, 240))
        forms = MAC_POS if pos else [(t, 1) for t in MAC_NEG]
        text = forms[rng.choice(len(forms), p=np.array([w for _, w in forms]) / sum(w for _, w in forms))][0]
        spoken = say_mac(text, voice, rate)
        if spoken is None or np.abs(spoken).max() < 1e-4:
            return kind, np.zeros((0, 40), np.float32), np.zeros(0, np.int8)
        word, s, e = trim(spoken)

        def more_words():
            m = say_mac(MAC_AFTER[rng.integers(len(MAC_AFTER))], voice, rate)
            return trim(m) if m is not None and np.abs(m).max() > 1e-4 else (np.zeros(1), 0, 0)
    else:
        speaker = arg
        ipa = POS[rng.choice(len(POS), p=np.array([w for _, w in POS]) / sum(w for _, w in POS))][0] if pos \
            else NEG[rng.integers(len(NEG))]
        speed = float(rng.uniform(0.6, 1.35))
        word, s, e = trim(say(ipa, rng, speaker, speed))

        def more_words():
            return trim(say(AFTER[rng.integers(len(AFTER))], rng, speaker, speed))
    word = word[s:e + 1]
    if AUGMENT and rng.random() < 0.6:
        word = warp(rng, word)
    if pos and rng.random() < 0.25:                  # trailing off: the second half 6-16 dB down
        k = int(len(word) * rng.uniform(0.35, 0.6))
        word = word.copy()
        word[k:] *= np.linspace(1.0, 10 ** (-rng.uniform(6, 16) / 20), len(word) - k)
    pre = int(rng.uniform(0.9, 1.6) * RATE)
    tail = np.zeros(int(rng.uniform(0.8, 1.2) * RATE))
    if pos and rng.random() < 0.35:                  # "Franklin, what time is it": no pause to speak of
        more, s2, e2 = more_words()
        tail = np.concatenate((np.zeros(int(rng.uniform(0.0, 0.22) * RATE)), more[s2:e2 + 1] * rng.uniform(0.7, 1.2),
                               np.zeros(int(0.5 * RATE))))
    clip = np.concatenate((np.zeros(pre), word, tail))
    w_start, w_end = pre, pre + len(word)
    if AUGMENT and rng.random() < 0.8:
        clip = channel(rng, clip)
    clip = room(rng, clip)[: len(clip)]
    sig = np.sqrt(np.mean(word ** 2)) + 1e-9
    clip = clip + background(rng, len(clip), speakers) * sig * 10 ** (-rng.uniform(3, 30) / 20)
    m = frames(clip, rng)
    if not pos:
        return kind, m, _neg_labels(len(m))
    # Wake as the word ends: windows ending from 40 ms before it to 240 ms after it. Windows ending
    # before a third of the word is out are "no"; once the word has left the window, "no" again.
    end = (np.arange(len(m)) + 1) * HOP
    lab = np.full(len(m), -1, np.int8)
    lab[end <= w_start + int(0.35 * (w_end - w_start))] = 0
    lab[(end >= w_end - int(0.04 * RATE)) & (end <= w_end + int(0.24 * RATE))] = 1
    lab[end >= w_end + int(0.70 * RATE)] = 0
    lab[: N_FRAMES - 1] = -1
    return kind, m, lab


def speech_files(folder):
    """Recordings of people talking under `folder`, minus any whose transcript (LibriSpeech's
    *.trans.txt) has "Frank" in it: those aren't safe to call "not the wake word"."""
    skip = set()
    files = []
    for root, _, names in os.walk(folder):
        for name in names:
            if name.endswith(".trans.txt"):
                with open(os.path.join(root, name)) as f:
                    skip |= {ln.split(" ", 1)[0] for ln in f if "FRANK" in ln.upper()}
            elif name.endswith((".flac", ".wav")):
                files.append(os.path.join(root, name))
    return sorted(f for f in files if os.path.splitext(os.path.basename(f))[0] not in skip)




def load_esc(folder):
    """ESC-50's clips at 16 kHz by fold (1-5). Fold 5 is held out."""
    folds = {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".wav"):
            continue
        with wave.open(os.path.join(folder, name)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())[:, 0]
            rate = w.getframerate()
        x = x.astype(np.float32) / 32768
        if rate != RATE:
            g = np.gcd(rate, RATE)
            x = resample_poly(x, RATE // g, rate // g).astype(np.float32)
        if np.abs(x).max() > 1e-4:
            folds.setdefault(int(name[0]), []).append(x)
    return folds


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Make T2 wake-word training data")
    ap.add_argument("out")
    ap.add_argument("--voice", default="", help="Piper voice .onnx (needed for --pos/--neg)")
    ap.add_argument("--pos", type=int, default=0, help="Piper 'Franklin' clips (and 1/8 as many held out)")
    ap.add_argument("--neg", type=int, default=0, help="Piper sound-alike clips")
    ap.add_argument("--mac-pos", type=int, default=0, help="macOS-voice 'Franklin' clips (and 1/6 held out)")
    ap.add_argument("--mac-neg", type=int, default=0, help="macOS-voice sound-alike clips (and 1/6 held out)")
    ap.add_argument("--noise-hours", type=float, default=0.0)
    ap.add_argument("--esc", default="", help="ESC-50 audio folder")
    ap.add_argument("--speech", default="", help="LibriSpeech folder to train on")
    ap.add_argument("--speech-eval", default="", help="LibriSpeech folder to measure on")
    ap.add_argument("--no-augment", action="store_true", help="no pitch/speed warp or random EQ (the first data set)")
    args = ap.parse_args()
    AUGMENT = not args.no_augment

    rng = np.random.default_rng(1 if AUGMENT else 0)
    jobs = [("pos_train", i, int(rng.choice(TRAIN_SPEAKERS))) for i in range(args.pos)]
    jobs += [("pos_eval", 10**6 + i, int(rng.choice(EVAL_SPEAKERS))) for i in range(args.pos // 8)]
    jobs += [("neg_tts", 2 * 10**6 + i, int(rng.choice(TRAIN_SPEAKERS))) for i in range(args.neg)]
    n_noise = int(args.noise_hours * 3600 / 22.5)
    jobs += [("neg_noise", 3 * 10**6 + i, 0) for i in range(n_noise)]
    jobs += [("neg_noise_eval", 4 * 10**6 + i, 0) for i in range(n_noise // 4)]
    if args.esc:
        for fold, clips in load_esc(args.esc).items():
            order = rng.permutation(len(clips))
            for rep in range(2 if fold < 5 else 1):
                for j in range(0, len(order) - 3, 4):
                    jobs.append(("neg_esc" if fold < 5 else "neg_esc_eval", 5 * 10**6 + fold * 10**4 + rep * 5000 + j,
                                 [clips[k] for k in rng.permutation(order[j:j + 4])]))
    for g, (kind, folder) in enumerate({"neg_speech": args.speech, "neg_speech_eval": args.speech_eval}.items()):
        if folder:
            files = speech_files(folder)
            order = rng.permutation(len(files))
            jobs += [(kind, (7 + g) * 10**6 + j, [files[k] for k in order[j:j + 3]]) for j in range(0, len(order), 3)]
    if args.mac_pos or args.mac_neg:
        mv = mac_voices()
        mv_eval = [v for v in mv if v in MAC_EVAL_VOICES]
        mv_train = [v for v in mv if v not in MAC_EVAL_VOICES]
        print(f"macOS voices: {len(mv_train)} to train on, {len(mv_eval)} held out: {mv_eval}", flush=True)
        jobs += [("pos_mac", 11 * 10**6 + i, mv_train[rng.integers(len(mv_train))]) for i in range(args.mac_pos)]
        jobs += [("pos_mac_eval", 12 * 10**6 + i, mv_eval[rng.integers(len(mv_eval))]) for i in range(args.mac_pos // 6)]
        jobs += [("neg_mac", 13 * 10**6 + i, mv_train[rng.integers(len(mv_train))]) for i in range(args.mac_neg)]
        jobs += [("neg_mac_eval", 14 * 10**6 + i, mv_eval[rng.integers(len(mv_eval))]) for i in range(args.mac_neg // 6)]

    mel, lab, grp, clip = [], [], [], []
    with mp.Pool(os.cpu_count(), initializer=worker_init, initargs=(args.voice, AUGMENT)) as pool:
        for n, (kind, m, la) in enumerate(pool.imap_unordered(make, jobs, chunksize=4)):
            if len(m) == 0:
                continue
            mel.append(m.astype(np.float16))
            lab.append(la)
            grp.append(np.full(len(m), GROUPS.index(kind), np.int8))
            clip.append(np.full(len(m), n, np.int32))
            if n % 1000 == 0:
                print(n, "/", len(jobs), flush=True)
    mel, lab, grp, clip = (np.concatenate(v) for v in (mel, lab, grp, clip))
    np.savez(args.out, mel=mel, lab=lab, grp=grp, clip=clip)
    for g, name in enumerate(GROUPS):
        k = grp == g
        if k.any():
            print(f"{name:15s} {k.sum() * 0.01 / 3600:6.2f} h  {int((lab[k] == 1).sum()):8d} wake windows, "
                  f"{int((lab[k] == 0).sum()):9d} other")
