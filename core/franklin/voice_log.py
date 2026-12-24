"""What was said between the user and Franklin itself in one voice conversation, for Junto's history.

Only while the user has that turned on in Junto. Requests that went to an agent are left out (they're
saved on their own), and so are quick commands and anything Franklin didn't answer, like people talking nearby.
"""

from __future__ import annotations

import time

MAX_EXCHANGES = 30


class VoiceLog:
    def __init__(self) -> None:
        self.at = int(time.time() * 1000)
        self._said: list[dict] = []         # {"you": ..., "t2": ..., "skip": bool}
        self._skip_next = False

    def add(self, role: str, text: str) -> None:
        """A piece of the transcript, as it arrives."""
        if role == "user":
            if not self._said or self._said[-1]["t2"].strip():
                if not text.strip():
                    return
                self._said.append({"you": "", "t2": "", "skip": self._skip_next})
                self._skip_next = False
            self._said[-1]["you"] += text
        elif self._said:
            self._said[-1]["t2"] += text

    def leave_out(self) -> None:
        """What the user just asked for isn't a conversation with Franklin itself."""
        if self._said and not self._said[-1]["t2"].strip():
            self._said[-1]["skip"] = True
        else:
            self._skip_next = True          # the model acts before the words are transcribed

    def exchanges(self) -> list[dict]:
        kept = []
        for said in self._said:
            you, t2 = " ".join(said["you"].split()), " ".join(said["t2"].split())
            if you and t2 and not said["skip"]:
                kept.append({"you": you[:1000], "t2": t2[:2000]})
        return kept[:MAX_EXCHANGES]
