# Does a Diffusion Imputer Know When It Doesn't Know?

Code for the STAT 363 project (simulation-based, graduate). We test whether the sample spread of the
CSDI diffusion imputer grows when the hidden values are anomalous. The report and slides are submitted
separately.

## Layout

```
src/csdiu/
  data.py         synthetic generator and ETTh1 loader
  anomalies.py    five anomaly types with matched magnitude
  masks.py        training and test masks
  model.py        PyPOTS CSDI core with our own training and sampling loop
  paired.py       paired evaluation: each anomalous window vs its clean twin under the same mask
  metrics.py      spread ratio, coverage, matched AUROC, bootstrap CIs
experiments/
  train.py        train one model
  run.py          one evaluation -> results/
  pipeline.sh     every training and evaluation step of the report
analysis/
  summarize.py    results -> tables
  figures.py      report figures
  examples.py     example sample bands (appendix figure)
  tail_events.py  anomaly-like events in C2's heavy-tailed training noise
  style.py        shared plot style
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
curl -L -o data/ETTh1.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
bash experiments/pipeline.sh                  # ~12 h on Apple M4 Pro (MPS); restartable
.venv/bin/python analysis/summarize.py
.venv/bin/python analysis/figures.py && .venv/bin/python analysis/examples.py
.venv/bin/python analysis/tail_events.py
```

Seeds for data, masks, anomaly placement and sampling are derived from the condition name, so every
model is evaluated on identical windows and masks. Checkpoints, results and figures are not stored in
this repository.
