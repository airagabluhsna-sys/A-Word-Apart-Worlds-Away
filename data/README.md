# Data

Only the concept lists are stored here. Images and test items are generated
(see the commands below) and are ignored by git.

## `tier0_pilot/`: synthetic creatures

30 creatures (20 test, 10 distractors), each with eight attributes and a
pseudoword name. Any two creatures differ in at least three attributes.

```bash
python -m seen_never_said.generator.build --config configs/pilot.yaml --sheets
```

This writes `concepts.jsonl`, `items_{regime}.jsonl`, `images/` (40 pictures
per creature, 448 px), `sheets/` (contact sheets) and `audit.json`.

**Hiding an attribute.** In the split regime the pictures must say nothing
about the text-taught attributes. Each one is hidden by absence:

| Attribute | How the picture hides it |
|---|---|
| color | the creature is drawn gray |
| legs | tall grass in front |
| size | no reference object |
| habitat | plain studio backdrop |
| diet | no food in the scene |

Shape, pattern and material can't be hidden, so pictures always teach them.
Two ablations hide the same attributes with a fixed default (`S-neutral`) or a
random value (`S-random`).

The hiding style was chosen with a *silence audit*
([analysis/silence_audit.py](../analysis/silence_audit.py)) on the untaught
model. The audit checks that the hidden value does not leak, that the model
doesn't lock onto one answer, and that the visible attributes stay readable.
Values the model perceives by default ("grey", "0 legs", cup-sized) are left
out of the vocabulary, so a perceived default never matches a true value.

Size is only ever shown next to a reference object (cat, chair, car, house),
and the text uses the same objects ("about the size of a cat").

## `real_v1/`: real photographs

36 familiar objects and animals (24 test, 12 control) from Caltech-101. Facts are taught either
under the object's own word (`K`) or under a new pseudoword (`A`), so we can
ask whether a fact reaches the photo when the name is new.

```bash
python -m seen_never_said.real.build --caltech data/real_raw/caltech-101 \
    --tier0 data/tier0_pilot --out data/real_v1
```

Caltech-101 has to be downloaded separately into `data/real_raw/`.
