# Predicting Spectrum Occupancy with a Small Causal Sequence Model

**DNN Challenge 2 — Team_Transformer** (Arnav Makarand Yadnopavit, Prajwal Nara, Rachana S, Rohan Gupta)

A 49,221-parameter causal next-token predictor for 6-sub-band spectrum occupancy. Each token (0–63) packs six busy/idle bits, one per sub-band. The model predicts the next slot's token from the history so far. It reaches **78.35% top-1 accuracy** on 200 held-out validation sequences.

## Architecture

The 6 sub-bands are processed as 6 parallel streams that **share one set of weights**. Each stream sees the other bands through a band-relative window, so what the model learns about a transmitter on one band transfers to all bands.

```
tokens (B, L) → unpack 6 bits → band-relative window (±5) → Linear 22→40 + band embedding
  → S4D block → BandMix → GRU block → S4D block → BandMix → S4D block → RMSNorm
  → per-band busy scores  s·C  (factorised over bits)  +  joint 64-way correction  → logits (B, L, 64)
```

| Component | Params |
|---|---|
| Gated S4D blocks ×3 (RMSNorm → in-proj → causal conv(4) → S4D → SiLU gate → out-proj) | 23,040 |
| GRU block (GRU 40→48, projection back to 40) | 14,920 |
| BandMix ×2 (each band reads its neighbours and the band mean) | 7,396 |
| Input and output layers | 3,865 |
| **Total** | **49,221** |

Every operation is either per-slot or strictly causal in time: a left-padded convolution, a zero-padded FFT convolution and a forward-only GRU. So the output at slot *t* depends only on tokens 0..*t*.

The output head computes `logits = s @ C + joint(mean_band(f))`, where `C` is the fixed ±1 bit-code table. On its own, the first term factorises exactly into six independent per-band Bernoullis. The joint term adds co-occurrence patterns between bands.

## Training

- AdamW, peak lr 1.5e-2 with a 300-step warmup, and a **wall-clock-driven cosine** schedule that always ends exactly when the time budget runs out.
- S4D dynamics (`log_dt`, `logA_re`, `A_im`) train at 0.1× lr with no weight decay.
- **Crop curriculum:** random 512-slot windows for the first half of the budget, then full 1024-slot sequences.
- Weight EMA (0.999), gradient clipping at 1.0, batch 32, fp32, `torch.compile`.
- The model trains on `train.npz` + `val.npz[:800]`; the last 200 validation sequences are held out.

| Step | Time (min) | Held-out acc | Held-out CE |
|---|---|---|---|
| 2,000 | 2.2 | 67.48% | 1.103 |
| 8,000 | 8.4 | 75.40% | 0.854 |
| 14,150 (final) | 19.8 | **78.35%** | **0.762** |

Per-band bit accuracy is 95.2–96.1% across all six bands. 

## Repository

| File | Contents |
|---|---|
| `model.py` | `BandModel`: S4D, GRU, BandMix and the factorised head |
| `train.py` | Training script (time-budgeted, writes `weights.pt`) |
| `weights.pt` | Trained EMA weights (`state_dict`) |

## Usage

The challenge data (`train.npz`, `val.npz`) is not included.

```bash
pip install torch numpy
python train.py --data-dir path/to/data            # ~18 min budget; writes weights.pt
python train.py --minutes 5 --no-use-val            # quick run that trains on train.npz only
```

To load the trained model:

```python
import torch
from model import build_model

model = build_model()
model.load_state_dict(torch.load("weights.pt"))
model.eval()
logits = model(x)      # x: (B, L) int64 tokens in 0..63  →  (B, L, 64); logits[:, t] scores x[:, t+1]
```
