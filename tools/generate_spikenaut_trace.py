# Copyright 2026 Raul Montoya Cardenas
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Regenerate the trace from a pinned Spikenaut-SNN source export."""

import csv
import hashlib
import sys
import tempfile
from pathlib import Path

PIN = "18cd1c2b08bcccbbbbf4d5c2a286f90d35dcfad8"
MODULES = {
    "decision_core.py": "783761f1141cca2f59f8293f916119ee0bd5ffcf41181d860bcd3539acf81774",
    "hamming_lif.py": "87358dcf2b7d8af4ee2c6770416e26272e8850641dc2593e20c8361c291d4cc2",
    "hamming_const.py": "6ba0b4309577eb994420d685f789b84668c777fdf437505ccf5819b1cacb4206",
    "q88_core.py": "b0cfd65b1ee08e60674ce14c2991b58b827211b9a80f089e16c762edd7d8acc9",
}
FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/snn/spikenaut"


def generate() -> None:
    """Write the 96 analog-input ticks and per-tick projections."""
    from decision_core import score_readout
    from hamming_const import f32
    from hamming_lif import LifBank, keep_lif_step
    from q88_core import decode_q88

    def load(name: str) -> list[float]:
        words = (FIXTURE / f"parameters{name}.mem").read_text(encoding="ascii").splitlines()
        return [decode_q88(int(word, 16)) for word in words]

    weights = load("_weights")
    bank = LifBank(
        "merged_v2",
        [weights[i : i + 16] for i in range(0, 256, 16)],
        load("_decay"),
        load(""),
        0.05,
    )
    readout = load("_output_weights")
    with tempfile.TemporaryDirectory(dir=FIXTURE) as work:
        trace = Path(work) / "trace.csv"
        with trace.open("w", encoding="ascii", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            for tick in range(96):
                stim = [f32(x * (0.5 if (tick + j) % 4 == 0 else 1))
                        for j, x in enumerate((0.8, 0.5, 0.3, 0.6, 0.45))] + [0.0] * 11
                spikes = keep_lif_step(bank, stim, k=None)
                readout_values = score_readout(readout, spikes)
                writer.writerow([tick, *map(int, spikes), *bank.v, *(format(x, ".17g") for x in readout_values)])
        trace.replace(FIXTURE / "trace.csv")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: generate_spikenaut_trace.py PATH_TO_SPIKENAUT_EXPORT")
    export = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        for module, expected in MODULES.items():
            source = (export / "tools" / module).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(source).hexdigest() != expected:
                raise ValueError(f"Unexpected source for {module} at {PIN}")
            (Path(tmp) / module).write_bytes(source)
        sys.path.insert(0, tmp)
        generate()
