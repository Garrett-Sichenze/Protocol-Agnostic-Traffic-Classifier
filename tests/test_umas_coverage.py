"""UMAS coverage of the training data.

Every UMAS sub-function the rule labeller knows (documented codes plus the
unnamed codes seen in the CS480 capture) must appear in the simulated
training data for EVERY training seed, and the simulator's label must agree
with the rule labeller's label for every UMAS packet. If someone adds a code
to the rules without teaching the simulator to produce it, this fails.
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from labelers.rules import ModbusRules, rules_for          # noqa: E402
from sessionize import sessionize                          # noqa: E402
from simnet.scenarios import generate_dataset              # noqa: E402
from umas_eval import umas_subfn_per_packet                # noqa: E402

TRAIN_SEEDS = (11, 12, 13)          # run.py train defaults
TRAIN_SCENARIOS = 24


def _umas_packets(seed):
    sessions = sessionize(generate_dataset(vendors=["schneider_umas"],
                                           scenarios_per_vendor=TRAIN_SCENARIOS, seed=seed))
    for s in sessions:
        r = rules_for(s)
        rule = r.label_session(s) if r else [None] * len(s)
        for p, sub, lab in zip(s, umas_subfn_per_packet(s), rule):
            if sub is not None and p.label:
                yield sub, p.label, lab


def test_every_umas_code_in_every_training_seed():
    needed = set(ModbusRules.UMAS) | set(ModbusRules.UMAS_OBSERVED)
    for seed in TRAIN_SEEDS:
        seen = Counter(sub for sub, _, _ in _umas_packets(seed))
        missing = sorted(needed - set(seen))
        assert not missing, f"seed {seed}: no training data for " + ", ".join(f"0x{m:02X}" for m in missing)


def test_simulator_and_rules_agree_on_umas_labels():
    for seed in TRAIN_SEEDS:
        bad = Counter((f"0x{sub:02X}", sim, rule) for sub, sim, rule in _umas_packets(seed) if sim != rule)
        assert not bad, f"seed {seed}: label disagreements {dict(bad)}"


def test_writes_while_stopped_are_logic_download():
    assert ModbusRules.umas_label(0x29) == "io_transfer"
    assert ModbusRules.umas_label(0x29, stopped=True) == "logic_download"
    assert ModbusRules.umas_label(0x28) == "polling"
    assert ModbusRules.umas_label(0x99) == "unknown"
