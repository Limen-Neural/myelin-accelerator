# Copyright 2026 Raul Montoya Cardenas
# SPDX-License-Identifier: MIT OR Apache-2.0
'''Regenerate the interoperability trace from a local Spikenaut-SNN clone.'''

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

PIN = "6965e12a6e46d29783e69f6b0fda3dda1058bd29"
FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/snn/spikenaut"


def generate():
    from hamming_const import f32
    from hamming_lif import LifBank, keep_lif_step
    from q88_core import decode_q88

    def load(name):
        words = (FIXTURE / f"parameters{name}.mem").read_text(encoding="ascii").splitlines()
        return [decode_q88(int(word, 16)) for word in words]

    weights = load("_weights")
    bank = LifBank("merged_v2", [weights[i:i+16] for i in range(0, 256, 16)],
                   load("_decay"), load(""), 0.05)
    readout = load("_output_weights")
    with (FIXTURE / "trace.csv").open("w", encoding="ascii", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        for tick in range(96):
            stim = [f32(x * (0.5 if (tick+j) % 4 == 0 else 1))
                    for j, x in enumerate((0.8, 0.5, 0.3, 0.6, 0.45))] + [0.0] * 11
            spikes = keep_lif_step(bank, stim, k=None)
            prediction = [sum(readout[3*n+o] for n in range(16) if spikes[n]) for o in range(3)]
            writer.writerow([tick, *map(int, spikes), *bank.v, *prediction])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for module in ("hamming_const.py", "hamming_lif.py", "q88_core.py"):
            source = subprocess.check_output(
                ["git", "-C", sys.argv[1], "show", f"{PIN}:tools/{module}"]
            )
            (Path(tmp) / module).write_bytes(source)
        sys.path.insert(0, tmp)
        generate()
