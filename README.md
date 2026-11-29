# A Word Apart, Worlds Away

**The cross-modal two-hop curse in vision-language models**

Teach a vision-language model a new creature's *name* from captioned pictures,
and its *properties* from text. It learns both links almost perfectly. Now
show it a new picture and ask about a property. It answers at chance, unless
the name is written out first.

| Qwen2.5-VL-3B, held-out pictures (3 seeds) | Accuracy |
|---|---|
| picture → name | 1.00 |
| name → property | 0.99 |
| picture → property, answered directly | **0.19** (chance 0.18) |
| picture → property, name written first | 0.98 |

This repository holds the code for the paper: a synthetic testbed of creatures
with pseudoword names, the teaching and evaluation pipeline, the probes used to
look inside the model, and the remedies we test.

## What's in here

```
seen_never_said/     the library
  generator/         synthetic creatures: ontology, pseudoword names, vector renderer, dataset builder
  real/              the real-photo variant (familiar objects under their own word or a new one)
  teach/             LoRA and in-context teaching, plus the GPU jobs (layers, bridge, distillation, ...)
  eval/              test items and probes: recall, composition, cloze, extraction ladder, layer probes
configs/             dataset configuration (pilot.yaml)
data/                concept lists for both datasets; images are generated, not stored
experiments/         GPU job entry points and the launcher used to run them
baselines/           in-context, text-only and contrastive-encoder controls
analysis/            reports, statistics and paper figures from the run outputs
tests/               unit tests for the generator, items and reports
```

Each folder with something to run has its own short README.

## Getting started

Python 3.11 or newer.

```bash
pip install -r requirements.txt

# build the synthetic creature set (CPU only, a few minutes)
python -m seen_never_said.generator.build --config configs/pilot.yaml --sheets

# run the tests (some need the dataset built above)
python -m pytest tests -q
```

The build writes `data/tier0_pilot/`: the concepts, test items for each
teaching regime, rendered images, contact sheets and an `audit.json` that
checks each regime teaches exactly what it should (it should report 0
problems). See [data/README.md](data/README.md) for the design of the set.

Training and evaluation need a GPU and `torch`, `transformers`, `accelerate`
and `peft`. See [experiments/README.md](experiments/README.md).

## The setup in brief

Each creature has eight attributes (shape, color, pattern, material, size,
legs, habitat, diet) and a made-up name like *kusnib*. A teaching **regime**
decides which modality carries what:

| Regime | Pictures teach | Text teaches |
|---|---|---|
| `V` | the name and every attribute ("This is a kusnib.") | — |
| `T` | — | the name and every attribute |
| `Tr` | — | the same facts with the name last ("... Its name is kusnib.") |
| `S` | the name, shape, pattern, material, one more attribute | the other four attributes |

The split regime `S` is the main case. The pictures *never show* the
text-taught attributes (gray body, legs behind grass, no size reference, plain
backdrop, no food), so the only route from a picture to those facts goes
through the name.

Models are taught with LoRA (rank 16 on the language model, vision tower frozen
unless noted) until in-modality mastery reaches 0.95, or in context. They are
then tested in both directions with multiple-choice items and likelihood
probes.

## Main findings

1. **Stores are directed.** Text that puts the name last transfers to pictures;
   the same facts with the name first do not.
2. **The two-hop curse.** Picture → name and name → property both succeed, but
   picture → property fails unless the name is produced. This holds at 7B, in a
   second model family, for familiar words used as names, for creatures described
   in words, and on real photographs.
3. **The name arrives too late.** A picture evokes the creature's identity from
   the first layer, but its taught name only in the last few, after the point
   where the facts filed under it could be retrieved.
4. **Remedies must make the name explicit.** Printing the name in the picture,
   reading it out early, or training the model to name what it sees first all
   restore the answer. Distilling a printed name into the clean picture helps
   only when the vision encoder is trained too.

## Citation

```bibtex
@inproceedings{anonymous2026wordapart,
  title     = {A Word Apart, Worlds Away: The Cross-Modal Two-Hop Curse in Vision-Language Models},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2026}
}
```
