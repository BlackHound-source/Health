# R-CSNF Cardiac & Physiological Early-Warning Engine (`rcsnf_cardiac.py`)

A self-contained extension of the **Recurrent Continuous Schrödinger Neural Field (R-CSNF v3)** for non-invasive, continuous early-warning risk scoring across coupled physiological time series—covering cardiac arrhythmias, respiratory failure/desaturation, acute hypotension, sepsis deterioration, and pre-ictal seizure precursors.

> **Research disclaimer:** This code is a research prototype, not a clinical diagnostic device. Non-invasive wearables cannot reliably predict sudden plaque-rupture myocardial infarction (heart attack), and the benchmark results below are not sufficient for clinical deployment.

---

## What Changed Over Raw `rcsnf.py`

| Area | Raw `rcsnf.py` | Patched `rcsnf_cardiac.py` |
| --- | --- | --- |
| **Feature encoding** | `np.clip(val, 0.0, 1.0)` with overlapping `(i * 0.15) + f / D` phase regions | Fold-fit `RobustScaler` + smooth `tanh` mapping into **disjoint, non-wrapping spatial bands** on $S^1$ |
| **Velocity term** | Angular `arctan2(sin(diff), cos(diff))` | Amplitude-safe `tanh(0.7 * diff)` |
| **Periodic distance** | Hard-coded for $L = 2\pi$ | Exact shortest signed distance for any ring length $L$ |
| **Quantum evolution** | Missing $\cos(\|c\|)$ on diagonal and in-place `psi` overwrite (`2.224e-03` norm drift/step) | Symmetric Strang potential half-step + exact $SU(2)$ coupling rotation (**`0.000e+00`** norm drift/step) |
| **Artifact / `NaN` handling** | Replaces `NaN` with raw `0.0` (injects spurious wave jumps) | Holds prior reservoir state on invalid windows; pre-fills leading `NaN`s with training median (`scaler.center_`) |
| **Effective memory** | `num_lags=3`, `alpha_inject=0.60` (~70% state retention/step) | Configurable `num_lags` and lower `alpha_inject` (e.g., `0.15–0.25`) |
| **Readout & calibration** | Unweighted SVD $L_2$ ridge regression | Multi-endpoint class-weighted `LogisticRegression` over **one shared reservoir pass**, plus optional patient-grouped monotonic out-of-fold Platt calibration |
| **Validation guards** | Silent `zip` truncation and unchecked labels | Strict `ValueError` checks on shapes, binary `{0, 1}` labels (with `NaN`/`-1` masking), single-class endpoints, and empty post-washout splits |

---

## Requirements

- Python 3.9+
- `numpy`
- `scikit-learn`

Optional (only if reproducing the PhysioNet benchmarks):
- `scipy`
- `wfdb`

```bash
pip install numpy scikit-learn
```

---

## Quick Start

### Single endpoint (with preset)

```python
import numpy as np
from rcsnf_cardiac import RecurrentCSNFCardiac

# train_seqs: list of (T_i, D) arrays; train_labels: list of (T_i,) binary {0, 1} arrays
# groups: patient/subject IDs matching len(train_seqs) for leak-free OOF calibration
model = RecurrentCSNFCardiac(
    input_dim=6,
    preset="cardiac_af",
    calibrate=True,
)
model.fit_sequences(train_seqs, train_labels, groups=patient_ids)

probs = model.predict_prob(test_seq)  # shape: (T_test,)
```

### Multiple endpoints over ONE shared reservoir pass

```python
from rcsnf_cardiac import RecurrentCSNFCardiac

model = RecurrentCSNFCardiac(input_dim=8, num_lags=8, alpha_inject=0.20, calibrate=True)
model.fit_multi_endpoint(
    train_seqs,
    endpoint_labels={
        "cardiac_vf_vt": y_vf_list,
        "respiratory_failure": y_resp_list,
        "acute_hypotension": y_hypo_list,
    },
    valid_masks=optional_bool_masks,  # None or list of (T_i,) bool arrays
    groups=patient_ids,
)

# Single FFT reservoir pass returns risk probabilities for every head
risk_dict = model.predict_multi_endpoint(test_seq)
```

> **Note:** Labels may contain `np.nan` or `-1` to mask out specific windows per endpoint. Explicit `num_lags` and `alpha_inject` keyword arguments always override `preset` defaults.

---

## Built-in Endpoint Presets (`ENDPOINT_PRESETS`)

| Preset | Recommended non-invasive channels | Window / Stride | Horizon | `num_lags` / `alpha` | Example public dataset |
| --- | --- | --- | --- | --- | --- |
| `cardiac_vf_vt` | `ecg_std`, `ecg_iqr`, `ecg_skew`, `ecg_kurt`, `lf_power`, `hf_power`, `zcr` | 10 s / 5 s | 60 s | `6` / `0.25` | PhysioNet CUDB |
| `cardiac_af` | `hr_bpm`, `rr_std_ms`, `rmssd_ms`, `pnn50_pct`, `rr_min_ms`, `rr_max_ms` | 30 s / 15 s | 5 min | `6` / `0.25` | PhysioNet AFPDB / LTAFDB |
| `respiratory_failure` | `resp_rate`, `resp_amp_std`, `spo2_pct`, `spo2_slope`, `hr_bpm`, `rmssd_ms` | 30 s / 10 s | 3 min | `8` / `0.20` | Apnea-ECG / BIDMC PPG & Resp |
| `acute_hypotension` | `map_est`, `sbp_slope`, `hr_bpm`, `ptt_ms`, `ppg_amp_std`, `resp_rate` | 30 s / 10 s | 5 min | `8` / `0.20` | MIMIC-III/IV Waveform |
| `sepsis_deterioration` | `hr_bpm`, `resp_rate`, `spo2_pct`, `temp_c`, `map_est`, `hrv_rmssd` | 5 min / 1 min | 4 hr | `12` / `0.15` | PhysioNet/CinC 2019 |
| `neuro_seizure` | `eeg_delta`, `eeg_theta`, `eeg_alpha`, `eeg_beta`, `line_length`, `hr_bpm` | 10 s / 5 s | 3 min | `6` / `0.25` | CHB-MIT |

Share one reservoir only across endpoints on the **same timescale** (e.g., 10–30 s windows). For slow deterioration such as `sepsis_deterioration`, instantiate a separate model on 1-minute summaries.

---

## Verified Benchmark Results (PhysioNet, 5-Fold Patient-Disjoint `GroupKFold`)

Evaluated out-of-fold with no patient overlap between train and test:
- **AFPDB (`afpdb/1.0.0`):** 100 half-hour recordings across 50 subjects (25 PAF patients vs. 25 healthy controls; 30 s window / 15 s stride, `n = 11,500`, `pos_rate = 0.500`).
- **CUDB (`cudb/1.0.0`):** 32 patients with $\ge 90$ s single-lead ECG strictly *before* annotated VF/VT onset (10 s window / 5 s stride, `n = 1,994`, `pos_rate = 0.193`, target = final 60 s before onset).

| Dataset | Model | AUROC | AUPRC | Brier | BalAcc (@0.5) | Sens @ 10% FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **AFPDB Clean** | `RCSNF_Raw` | 0.4519 | 0.4654 | 0.2597 | 0.4644 | 0.0617 |
| **AFPDB Clean** | `RCSNF_Raw_MinMax` | 0.4321 | 0.4367 | 0.2591 | 0.4546 | 0.0191 |
| **AFPDB Clean** | `RCSNF_Cardiac (NoCal)` | 0.6107 | 0.5435 | 0.2508 | 0.5696 | 0.0960 |
| **AFPDB Clean** | `RCSNF_Cardiac (OOFPlatt)` | 0.5938 | 0.5350 | 0.2489 | 0.5940 | 0.0824 |
| **AFPDB Clean** | `LogReg_6Lags` (median-fill) | 0.6176 | 0.5516 | 0.2456 | 0.5685 | 0.1165 |
| **AFPDB 15% NaN** | `RCSNF_Raw` | 0.4722 | 0.4765 | 0.2647 | 0.4850 | 0.0863 |
| **AFPDB 15% NaN** | `RCSNF_Cardiac (NoCal)` | 0.6095 | 0.5453 | 0.2518 | 0.5683 | 0.1103 |
| **AFPDB 15% NaN** | `LogReg_6Lags` (median-fill) | 0.6141 | 0.5509 | 0.2468 | 0.5646 | 0.1290 |
| **CUDB Pre-VF/VT (60 s)** | `RCSNF_Raw` | 0.4665 | 0.1786 | 0.1572 | 0.5000 | 0.0703 |
| **CUDB Pre-VF/VT (60 s)** | `RCSNF_Raw_MinMax` | 0.5187 | 0.2063 | 0.1557 | 0.5000 | 0.1302 |
| **CUDB Pre-VF/VT (60 s)** | `RCSNF_Cardiac (NoCal)` | **0.6495** | **0.2962** | 0.2356 | **0.6059** | **0.2396** |
| **CUDB Pre-VF/VT (60 s)** | `RCSNF_Cardiac (OOFPlatt)` | 0.6408 | 0.2845 | **0.1508** | 0.4992 | 0.2109 |
| **CUDB Pre-VF/VT (60 s)** | `LogReg_6Lags` (median-fill) | 0.5169 | 0.2009 | 0.2552 | 0.5178 | 0.1120 |

### Practical Takeaways
- **Clean stationary HRV screening (AFPDB):** Linear `LogReg_6Lags` matches `RCSNF_Cardiac` (`0.618` vs. `0.611` AUROC) and runs much faster.
- **Nonlinear pre-arrhythmia dynamics (CUDB):** `RCSNF_Cardiac` outperforms both `RCSNF_Raw` (`+0.183` AUROC) and `LogReg_6Lags` (`+0.133` AUROC, more than double the sensitivity at 10% FPR).
- **Thresholding imbalanced endpoints:** With `calibrate=True`, probabilities reflect true base rate (lowering CUDB Brier to `0.1508`, below the constant-baseline `0.1557`). Choose alarm thresholds from the ROC/precision-recall curve for your target false-alarm rate instead of hard-coding `0.5`.

---

## Verified Invariants

All checks passed on the patched `rcsnf_cardiac.py`:
- Explicit `num_lags` / `alpha_inject` override preset defaults; `alpha_inject` property stays synced with `cfg.alpha_inject`
- Exact $SU(2)$ + Strang potential unitary norm drift before renormalization: **`0.000e+00`** (vs. `2.224e-03` in the original code)
- Leading `NaN` rows pre-fill with training median (`0.0` scaled) instead of raw `0.0`
- Periodic distance handles arbitrary ring lengths $L \ne 2\pi$
- `fit_sequences` and `fit_multi_endpoint` produce bit-identical predictions
- 100% `NaN` test sequences stay finite in `[0, 1]`
- Clean `ValueError` guards for mismatched lengths, non-binary labels, single-class folds, empty post-washout data, and bad `valid_mask` shapes
