"""Offline regression checks. Run with the training environment's Python."""

import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import parity
import train


def constant_net():
    net = train.Net(8, np.zeros(40, np.float32), np.ones(40, np.float32))
    with torch.no_grad():
        net.head.weight.zero_()
        net.head.bias.fill_(0.6)  # sigmoid = 0.646, between the two thresholds
    return net


class TrainingChecks(unittest.TestCase):
    def test_firmware_reports_soft_hits_and_respects_cooldown(self):
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            harness, model = Path(directory) / "harness", Path(directory) / "model.bin"
            subprocess.run(["cc", "-O2", "-Ihost/stubs", "-I../../main", "-o", harness,
                            "host/harness.c", "../../main/t2_neural_wake.c", "-lm"], cwd=here, check=True)
            train.export_t2mw(train.quantized_layers(constant_net()), model, 8, 0.9, 4, 0.5)
            ql, thr, hold, maybe = parity.load_t2mw(model)
            stream = subprocess.run([harness], env={**os.environ, "T2_MODEL": str(model)},
                                    input=bytes(160 * 2 * 240), capture_output=True, check=True)
            rows = np.loadtxt(io.BytesIO(stream.stdout))
            pts = np.arange(63, 240, 2)
            scores = train.q_scores(ql, np.zeros((len(pts), 64, 40), np.float32))
            expected = list(train.trigger_events(scores, pts, np.zeros(240), thr, hold, maybe))
            self.assertEqual(expected, [(83, 2), (203, 2)])
            np.testing.assert_array_equal(rows[:, 0], pts)
            np.testing.assert_allclose(rows[:, 1], scores, atol=1e-5)
            self.assertEqual([(int(f), int(hit)) for f, _, hit in rows if hit], expected)

    def test_sure_hit_takes_priority_and_a_new_clip_resets_the_detector(self):
        scores = np.array([0.6] * 7 + [1.0] * 4 + [0.6] * 11)
        clips = np.repeat([0, 1], 11)
        events = train.trigger_events(scores, np.arange(22), clips, 0.9, 4, 0.5)
        self.assertEqual(list(events), [(10, 1), (21, 2)])

    def test_evaluation_only_uses_checkpoint_and_reports_real_negatives(self):
        with tempfile.TemporaryDirectory() as directory:
            data, checkpoint = Path(directory) / "data.npz", Path(directory) / "net.pt"
            torch.save(constant_net().state_dict(), checkpoint)
            groups = ["pos_eval", "neg_speech_eval", "neg_real_eval"]
            labels = np.zeros(300, np.int8)
            labels[65:78] = 1
            np.savez(data, mel=np.zeros((300, 40), np.float16), lab=labels,
                     grp=np.repeat([train.GROUPS.index(g) for g in groups], 100),
                     clip=np.repeat(np.arange(3), 100))
            with patch.object(sys, "argv", ["train.py", str(data), "-", "--eval-only", "--hidden", "8",
                                            "--init", str(checkpoint)]), contextlib.redirect_stdout(io.StringIO()) as log:
                train.main()
            report = log.getvalue()
            self.assertIn("neg_real_eval", report)
            self.assertIn("| -  1/1", report)
            self.assertIn("| -  0/1", report)

    def test_evaluation_rejects_random_weights(self):
        with patch.object(sys, "argv", ["train.py", "data.npz", "-", "--eval-only"]), \
                contextlib.redirect_stderr(io.StringIO()) as log, self.assertRaises(SystemExit):
            train.main()
        self.assertIn("--init", log.getvalue())


if __name__ == "__main__":
    unittest.main()
