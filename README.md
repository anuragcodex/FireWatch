# FireWatch

FireWatch detects early wildfire smoke in fixed-camera imagery. It compares frozen DINOv2 patch features with a camera's recent history, then scores candidate frames with a lightweight classification head.

## Results

The offline FIgLib benchmark covers 292 recordings, 156 fires, and 75 camera sites.

| Metric | FireWatch | Matched motion baseline |
|---|---:|---:|
| ROC-AUC | 0.830 | 0.794 |
| First 10 minutes ROC-AUC | 0.727 | 0.694 |
| Recordings detected at a validation target of 2 false alarms per camera-day | 72.8% | 55.9% |
| Estimated test false alarms per camera-day at that operating point | 2.45 | 4.00 |

Daily false-alarm rates are extrapolated from 114 hours of no-smoke footage. Live performance remains unverified. See the [full results](Results/tables/table_R1_main.csv) and [significance tests](Results/tables/table_R2_significance.csv).

![FireWatch benchmark results](Results/figures/fig_R1_main.png)

## Recompute benchmark tables

Install the core dependencies and run from the repository root.

```sh
python -m pip install numpy pandas scikit-learn matplotlib torch pytest
cp -R Data firewatch-replay
python Code/scripts/recompute_from_predictions.py --out firewatch-replay
python Code/scripts/research_report.py --out firewatch-replay
cd Code
python -m pytest -q
```

The saved scores and predictions let you recompute the tables on a CPU. Use [the run notebook](Notebook/FireWatch_Run.ipynb) for GPU training. Download the repository ZIP from GitHub and upload it to Google Drive before running the notebook in Colab. The Colab notebook downloads the source imagery from HPWREN and trains the model weights.

## Data attribution

Fire Ignition images Library (FIgLib), High Performance Wireless Research and Education Network (HPWREN), University of California San Diego. The [dataset](https://www.hpwren.ucsd.edu/FIgLib/) is governed by the [HPWREN data-use terms](https://www.hpwren.ucsd.edu/cc.html). The [FIgLib and SmokeyNet paper](https://doi.org/10.3390/rs14041007) describes the benchmark.
