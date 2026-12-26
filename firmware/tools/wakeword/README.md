# T2's on-device "Franklin" detector

How `franklin_mww.bin` is made: the small network `firmware/main/t2_neural_wake.c` runs on every 20 ms of
T2's microphone audio, so T2 hears "Franklin" as the word ends instead of after you stop talking. When it
or the slower MultiNet catches the word, T2 sends the last 1.4 s to Franklin Core, whose much bigger model
(`core/models/franklin.onnx`) confirms it before anything answers.

## Files

| File | What it does |
| --- | --- |
| `features.py` | T2's 40-band log-mel frames, exactly as the C computes them while it streams |
| `gen.py` | Makes the training data: Piper speech (904 speakers) saying "Franklin" and sound-alikes, made-up empty rooms, ESC-50, LibriSpeech. Adapted from Tesseract's `tools/wakeword/gen.py`, which made the data for `franklin.onnx` |
| `gen_real.py` | Turns the real "Franklin"s Core saved into training data, and holds some days out to measure on |
| `train.py` | Trains the network, exports it as int8, and measures it on held-out sets the way T2 runs it |
| `parity.py` | Runs the same audio through the C (built for the Mac) and the Python and compares every score |
| `host/` | `harness.c` and stub ESP-IDF headers, to build `t2_neural_wake.c` on a Mac |

## Making it

```bash
D=~/t2-wakeword-data
python3.12 -m venv $D/.venv && $D/.venv/bin/pip install torch numpy scipy soundfile piper-tts onnxruntime
# LibriSpeech dev-clean and test-clean (openslr.org/12) and ESC-50 (github.com/karolpiczak/ESC-50) under $D,
# and Piper's en_US-libritts_r-medium voice (huggingface.co/rhasspy/piper-voices)

$D/.venv/bin/python gen.py $D/t2_data.npz --pos 8000 --neg 6000 --voice VOICE.onnx --noise-hours 4 \
    --esc $D/dl-esc50/ESC-50-master/audio --speech $D/dl-librispeech/LibriSpeech/dev-clean \
    --speech-eval $D/dl-librispeech/LibriSpeech/test-clean
$D/.venv/bin/python train.py $D/t2_data.npz franklin_mww.bin

clang -O2 -I host/stubs -I ../../main -o host/harness host/harness.c ../../main/t2_neural_wake.c -lm
$D/.venv/bin/python parity.py franklin_mww.bin
```

T2 improves most from being used. With `[wake] save_clips_dir` set, Core keeps the 1.4 s around every wake;
those go in next to the made-up speech, and training carries on from the last model (about 30 minutes):

```bash
$D/.venv/bin/python gen_real.py $D/real.npz --clips CLIPS_DIR --models ../../../core/models \
    --speech $D/dl-librispeech/LibriSpeech/dev-clean --hold-out YYYYMMDD,YYYYMMDD
$D/.venv/bin/python train.py $D/t2_data.npz,$D/real.npz new.bin --init old.bin.pt --lr 1e-3 --rounds 4 \
    --steps 3000 --qat-rounds 1
```

The clips only hold "Franklin"s that T2 noticed, so what it catches of them flatters it. The recordings are
private: keep them out of git.

A model trained this way with louder noise wasn't better on T2, but it is as a second voter in Core. Core has
room for a bigger one, which hears far more "Franklin"s over other people talking (about 70 minutes to train):

```bash
$D/.venv/bin/python train.py $D/t2_data.npz,$D/real.npz core.bin --hidden 128 --rounds 7 --steps 3000 \
    --qat-rounds 1 --real-share 0.5
```

Copy it to `core/models/franklin_noisy.bin` on every machine that runs Core (keep it out of git, it's trained on
the user's voice), then set `NOISY_THRESHOLD_ALONE` in `core/franklin/wake_confirm.py` to what let through the false wakes
you can live with.

When it wakes to ordinary talking, train a second one from it on the talking Core has turned down since (about 45
minutes), as `core/models/franklin_noisy_talk.bin`. Both have to agree, which costs fewer real "Franklin"s than
replacing the first. Before that, leave out rejected clips that may be a real "Franklin" said in noise: the first
model scores them high and there are few words in them. The few it nearly fell for go in a folder of their own with
more copies.

```bash
$D/.venv/bin/python gen_real.py $D/real_talk.npz --clips TALKING_DIR --models ../../../core/models \
    --speech $D/dl-librispeech/LibriSpeech/dev-clean --hold-out YYYYMMDD --copies 30
$D/.venv/bin/python train.py $D/t2_data.npz,$D/real.npz,$D/real_talk.npz talk.bin --init core.bin.pt --hidden 128 \
    --lr 1e-3 --rounds 4 --steps 3000 --qat-rounds 1 --real-share 0.5
```

The file carries two thresholds. Over the higher one T2 lights up at once; over the lower one ("maybe") it
stays dark and asks Core first. `train.py` sets the lower one to about 120 checks an hour of nonstop talking.

dev-clean is trained on and test-clean only measured; every 9th Piper speaker and ESC-50 fold 5 are held
out too. `train.py` picks the threshold and the number of runs in a row that catch the most held-out
"Franklin"s at under 3 false wakes an hour, and writes them into the file.

## Putting it on T2

It lives in the `storage` partition (SPIFFS, 0xA20000, 1 MB), not in the firmware:

```bash
mkdir -p /tmp/t2storage && cp franklin_mww.bin /tmp/t2storage/
python $IDF_PATH/components/spiffs/spiffsgen.py 0x100000 /tmp/t2storage storage.bin
esptool.py --chip esp32s3 -p /dev/cu.usbmodem101 write_flash 0xA20000 storage.bin
```

On boot T2 logs `Loaded on-device neural 'Franklin' model (32 ch, thr=... , N us per run)`.
