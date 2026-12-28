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
| `fair_test.py` | Records a test over USB that nothing is trained or tuned on, and says how often T2 and Core catch the name and wake by mistake |
| `check_training.py` | Checks the trainer and the C detector offline with synthetic data and a temporary model |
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
$D/.venv/bin/python check_training.py -v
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
stays dark and asks Core first. `train.py` sets the lower one to about 120 checks an hour of nonstop talking. (The
model on T2 since 2026-12-23 has it set lower by hand, to 0.30: about 320 checks an hour.)

dev-clean is trained on and test-clean only measured; every 9th Piper speaker and ESC-50 fold 5 are held
out too. `train.py` uses these sets to select the threshold and hold count. The target is at most
3 false wakes per hour summed across the available background streams. If no setting meets the
target, the trainer warns and exports the strictest setting. Use separate recordings for an
independent test of a selected model.

The table counts triggered Mac sound-alikes and real rejected clips separately. These are selected
clips without a known listening duration, so neither count contributes to wakes per hour.
The sweep tests one threshold at a time. `parity.py` checks the exported pair together, including
the 160 ms wait for a stronger hit, the hit type and the cooldown. A request to Core is not a
confirmed wake. To measure a saved checkpoint without writing a new model, pass `-` for the
output and use `--eval-only --init MODEL.bin.pt` with the original hidden size.

## How good is it really?

Every number `train.py` prints is on recordings that also pick something, so it looks better than it is. Leaving out
clips because of how a model scored them does the same: on 2026-12-26 that turned 2 mistakes in 99 clips into none in 74.
For a number to believe, with T2 plugged into the Mac that runs Core:

```bash
P=../../../core/.venv/bin/python
$P fair_test.py names --where "couch, quiet"            # say "Franklin" after each of T2's ten ticks
$P fair_test.py names --where "across the room, quiet"
$P fair_test.py names --where "couch, people talking"
$P fair_test.py names --where "across the room, people talking"
$P fair_test.py talk --minutes 60                       # talk near it without the name; Ctrl-C ends it early
$P fair_test.py score --t2-model $D/spiffs_v4m3/franklin_mww.bin
```

T2 is lit while it records, and the recordings stay on the Mac. Tell whoever is in the room. Keep every part, also the
bad ones, and never train on them. Once a setting has been picked with them, record new ones for the final number.

## Putting it on T2

It lives in the `storage` partition (SPIFFS, 0xA20000, 1 MB), not in the firmware:

```bash
mkdir -p /tmp/t2storage && cp franklin_mww.bin /tmp/t2storage/
python $IDF_PATH/components/spiffs/spiffsgen.py 0x100000 /tmp/t2storage storage.bin
esptool.py --chip esp32s3 -p /dev/cu.usbmodem101 write_flash 0xA20000 storage.bin
```

On boot T2 logs `Loaded on-device neural 'Franklin' model (32 ch, thr=... , N us per run)`.
