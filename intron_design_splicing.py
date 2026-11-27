#!/usr/bin/env python3
"""Runnable Python version of examples/jsons/intron_design_splicing.json.

Designs a 297 bp intron, embedded in a fixed AAV-style expression cassette, so
that the spliced mRNA has HIGH splicing efficiency in BRAIN and LOW splicing
efficiency in BLOOD.

Three SpliceTransformer constraints are optimized jointly by MCMC:
  1. intron_boundary  - reward the canonical donor/acceptor, punish cryptic
                        splice sites inside the intron
  2. specificity      - tissue=BRAIN, direction=max
  3. specificity      - tissue=BLOOD, direction=min

Only the middle segment is mutable; the two flanks stay fixed.

Usage
-----
    # smoke test (Mac, CPU, 5 steps)
    PROTO_DEVICE=cpu PROTO_STEPS=5 python intron_design_splicing.py

    # full run (Colab, GPU, 500 steps)
    PROTO_DEVICE=cuda PROTO_STEPS=500 python intron_design_splicing.py

    # point at the JSON if the repo is somewhere else
    PROTO_JSON=/path/to/intron_design_splicing.json python intron_design_splicing.py

Sequences and the two 4000 bp plasmid contexts are read from the official JSON
rather than retyped, so this stays faithful to the published example.
"""

import json
import os
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------- settings ---

# "cpu" | "cuda" | "mps" (mps is untested: SpliceTransformer has no MPS path)
DEVICE = os.environ.get("PROTO_DEVICE", "cpu")

# 5 to measure per-step cost; 500 for the real campaign
NUM_STEPS = int(os.environ.get("PROTO_STEPS", "5"))

# Where the official JSON lives
DEFAULT_JSON = Path("proto-language/examples/jsons/intron_design_splicing.json")
JSON_PATH = Path(os.environ.get("PROTO_JSON", DEFAULT_JSON))

OUT_DIR = Path(os.environ.get("PROTO_OUT", "intron_results"))

# ------------------------------------------------------------------ inputs ---

if not JSON_PATH.is_file():
    sys.exit(
        f"Cannot find {JSON_PATH}\n"
        "Clone the repo next to this script:\n"
        "  git clone --depth 1 https://github.com/evo-design/proto-language.git\n"
        "or set PROTO_JSON=/path/to/intron_design_splicing.json"
    )

spec = json.loads(JSON_PATH.read_text())
segments_spec = {s["id"]: s for s in spec["constructs"][0]["segments"]}
constraints_spec = {c["label"]: c for c in spec["optimization_stages"][0]["constraints"]}

LEFT_FLANK = segments_spec["left_flank"]["sequence"]
INTRON_SEED = segments_spec["intron"]["sequence"]
RIGHT_FLANK = segments_spec["right_flank"]["sequence"]

# All three constraints share the same 4 kb plasmid contexts
boundary_cfg = constraints_spec["splice_boundary"]["config"]
LEFT_CONTEXT = boundary_cfg["left_context"]
RIGHT_CONTEXT = boundary_cfg["right_context"]
DONOR_POS = boundary_cfg["donor_pos"]
ACCEPTOR_POS = boundary_cfg["acceptor_pos"]
SPLICE_POS = constraints_spec["splice_specificity_brain_max"]["config"]["splice_pos"]

assert len(LEFT_CONTEXT) == 4000, f"left_context must be 4000 bp, got {len(LEFT_CONTEXT)}"
assert len(RIGHT_CONTEXT) == 4000, f"right_context must be 4000 bp, got {len(RIGHT_CONTEXT)}"

# ------------------------------------------------------------------ imports --

from proto_language.constraint import (  # noqa: E402
    splice_transformer_intron_boundary,
    splice_transformer_specificity,
)
from proto_language.core import Constraint, Construct, Program, Segment  # noqa: E402
from proto_language.generator import (  # noqa: E402
    MaskingStrategy,
    RandomNucleotideGenerator,
    RandomNucleotideGeneratorConfig,
)
from proto_language.optimizer import MCMCOptimizer, MCMCOptimizerConfig  # noqa: E402

# ----------------------------------------------------------------- program ---

# Three segments. What makes a segment designable is having a generator
# assigned to it, not how it was constructed -- the two flanks get no
# generator, so they stay fixed.
left_flank = Segment(sequence=LEFT_FLANK, sequence_type="dna")
intron = Segment(sequence=INTRON_SEED, sequence_type="dna")
right_flank = Segment(sequence=RIGHT_FLANK, sequence_type="dna")

construct = Construct([left_flank, intron, right_flank])

# Mutate 1 base per step, anywhere in the intron, drawing from all 4 bases
generator = RandomNucleotideGenerator(
    RandomNucleotideGeneratorConfig(
        masking_strategy=MaskingStrategy(method="random", num_mutations=1, temperature=1),
        substitution_scheme="N",
    )
)
generator.assign(intron)

# Every constraint sees the full 1000 bp concatenation plus the 4 kb flanking
# contexts, so all three need all three segments as inputs.
ALL_SEGMENTS = [left_flank, intron, right_flank]
SHARED = {
    "left_context": LEFT_CONTEXT,
    "right_context": RIGHT_CONTEXT,
    "splice_transformer_config": {"device": DEVICE},
}

# Explicit labels matter: both specificity constraints share one function, and
# an unlabelled Constraint defaults to function.__name__ -- so without these the
# BRAIN and BLOOD entries would collide in _constraints_metadata. The official
# JSON labels them for the same reason.
boundary_constraint = Constraint(
    inputs=ALL_SEGMENTS,
    function=splice_transformer_intron_boundary,
    function_config={**SHARED, "donor_pos": DONOR_POS, "acceptor_pos": ACCEPTOR_POS},
    label="splice_boundary",
)

brain_constraint = Constraint(
    inputs=ALL_SEGMENTS,
    function=splice_transformer_specificity,
    function_config={**SHARED, "splice_pos": SPLICE_POS, "tissue": "BRAIN", "direction": "max"},
    label="splice_specificity_brain_max",
)

blood_constraint = Constraint(
    inputs=ALL_SEGMENTS,
    function=splice_transformer_specificity,
    function_config={**SHARED, "splice_pos": SPLICE_POS, "tissue": "BLOOD", "direction": "min"},
    label="splice_specificity_blood_min",
)


def log_step(step, outputs):
    """Print each constraint's score once per step.

    Wrapped defensively: a logging error must not kill a 500-step run.
    """
    try:
        seq = outputs[0].proposal_sequences[0]
        scores = " ".join(
            f"{label}={meta['score']:.4f}" for label, meta in seq._constraints_metadata.items()
        )
        print(f"step {step:4d} | {scores}", flush=True)
    except Exception as exc:  # noqa: BLE001 -- logging must never abort the run
        print(f"step {step:4d} | (logging failed: {exc})", flush=True)


optimizer = MCMCOptimizer(
    constructs=[construct],
    generators=[generator],
    constraints=[boundary_constraint, brain_constraint, blood_constraint],
    config=MCMCOptimizerConfig(
        num_steps=NUM_STEPS,
        proposals_per_result=1,
        max_temperature=1.0,
        min_temperature=0.001,
        temperature_schedule="exponential",
        verbose=True,
    ),
    custom_logging=log_step,
)

program = Program(optimizers=[optimizer], num_results=1)

# --------------------------------------------------------------------- run ---

if __name__ == "__main__":
    print(f"device={DEVICE}  num_steps={NUM_STEPS}")
    print(f"intron {len(INTRON_SEED)} bp, construct {len(LEFT_FLANK) + len(INTRON_SEED) + len(RIGHT_FLANK)} bp")
    print("first run downloads the SpliceTransformer checkpoint (120 MB) and builds its env\n")

    t0 = time.perf_counter()
    program.run()
    elapsed = time.perf_counter() - t0

    print(f"\n{NUM_STEPS} steps in {elapsed:.1f}s  ->  {elapsed / NUM_STEPS:.2f}s per step")
    print(f"extrapolated 500 steps: {elapsed / NUM_STEPS * 500 / 60:.1f} min")

    final = program.constructs[0].joined_sequences[0]
    designed_intron = str(final.sequence)[len(LEFT_FLANK) : len(LEFT_FLANK) + len(INTRON_SEED)]
    print(f"\n--------- DESIGNED INTRON ({len(designed_intron)} bp) ---------")
    print(designed_intron)

    out = program.export(path=OUT_DIR)
    print(f"\nexported to {out}")
