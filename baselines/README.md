# Baselines and controls

Controls that ask whether the curse is specific to cross-modal knowledge in
the weights. Most run on CPU, through [Ollama](https://ollama.com) or small
models. Results go to `outputs/offline/`.

| Script | Question |
|---|---|
| `ollama_icl.py` | Text only, in context: do two separately stated facts compose? |
| `ollama_icl_world.py` | Does the in-context result depend on how many creatures are in the prompt? |
| `ollama_icl_multihop.py` | Does the failure grow from two unwritten hops to three? |
| `ollama_vlm_icl.py` | Pictures and text in context, across VLM families |
| `text_lora.py` | Text only, trained into the weights (Qwen2.5-0.5B): is the two-hop curse there too? |
| `clip_baseline.py` | Contrastive encoder: do a creature's pictures and words meet in one space? |
| `clip_probe.py` | Do attribute directions learned on pictures transfer to text in that space? |

```bash
python baselines/ollama_icl.py qwen2.5:3b-instruct
python baselines/text_lora.py split 4
python baselines/clip_baseline.py
```

The Ollama scripts expect a running Ollama server with the model pulled. To run
them as a remote CPU job instead, see `experiments/icl_cpu/`.
