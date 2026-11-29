# Analysis

Scripts that turn run outputs (`outputs/<run>/`) into tables, statistics and
figures. All of them run on CPU.

| Script | Produces |
|---|---|
| `teach_report.py` | transfer report for teaching runs: accuracy per level and direction, transfer ratios, bootstrap intervals over concepts |
| `silence_audit.py` | the silence audit that picks how pictures hide an attribute |
| `readout_rates.py` | side-by-side summary of untaught-model read-outs |
| `direction_table.py` | the direction-of-storage table (name first vs. name last vs. pictures) |
| `predictor.py` | analyses that test the account behind the composition failure (called by `build.py`) |
| `build.py` | every number in the paper (`paper/numbers.tex`, `numbers.json`) from the raw outputs, plus an HTML summary of each run in `analysis/site/` |
| `schematics.py` | the illustrated schematic figures |

```bash
python analysis/teach_report.py outputs/teach_v_s0 outputs/teach_t_s0
python analysis/silence_audit.py outputs/audit_3b outputs/audit_7b
python analysis/build.py
```
