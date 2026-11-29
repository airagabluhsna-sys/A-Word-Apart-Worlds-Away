# Experiments

GPU jobs and the launcher that runs them. We ran everything as batch
notebooks on Kaggle (2× T4, 30 GPU hours a week), so the job scripts read
their inputs from `/kaggle/input` and write to `/kaggle/working`. Each job
folder has the script and its `kernel-metadata.json`.

| Folder | What it runs |
|---|---|
| `teach/` | the main job: teach one regime and seed (LoRA or in-context), then evaluate. With `METHOD=` it also runs the eval-only, layer-probe, bridge, distillation and remedy jobs from `seen_never_said/teach/`. |
| `readout/` | untaught-model read-out of the pictures: what can the model see? Used for the silence audit. |
| `icl_cpu/` | CPU job for the in-context baselines in [`baselines/`](../baselines) |
| `notebook/` | packs data, code and adapters into one zip with a ready notebook, for any Jupyter GPU machine |

## Launching

`launch.py` uploads the dataset and code, fills settings into the job, and
starts it. Settings are environment variables (`--set KEY=VALUE`).

```bash
# teach the split regime, seed 0, with LoRA on Qwen2.5-VL-3B
python experiments/launch.py --kernel experiments/teach --code --skip-data \
    --name teach-s-s0 --set REGIME=S --set SEED=0

# score saved adapters again (attach the finished runs)
python experiments/launch.py --kernel experiments/teach --code --skip-data \
    --name teach-eval --set METHOD=eval --kernel-source teach-s-s0
```

Useful settings for `teach/`: `REGIME` (V, T, Tr, S, ...), `METHOD` (lora,
icl, eval, layers, bridge, ...), `SEED`, `MODEL` (any Hugging Face
image-text-to-text model, default `Qwen/Qwen2.5-VL-3B-Instruct`), `EPOCHS`,
`MASTERY`, `RANK`, `LR`. `JOBS="name@hours:KEY=VAL;..."` runs a queue of jobs in
one session. The full list is in the docstring at the top of `teach/teach.py`.

`launch.py` needs the Kaggle CLI and a logged-in account (`--user` sets the
username). `SNSAID_CODE_DIR` uploads a frozen copy of the package, so a queue
of runs keeps one code version while you keep editing.

Download each run's output into `outputs/<run>/` to analyse it (see
[`analysis/`](../analysis)).
