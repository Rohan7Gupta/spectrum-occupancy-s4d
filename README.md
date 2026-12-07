# Predicting Spectrum Occupancy with a Small State-Space Model

A 49k-parameter causal sequence model (gated S4D + GRU, no attention) that predicts which of 6 sub-bands will be busy in the next time slot.
**79.5% next-slot accuracy on a 2,000-sequence hidden test set.**

## Problem

- **Input:** sequences of 1024 slots; each slot is a token 0–63 packing 6 busy/idle bits
- **Task:** causal next-token prediction, scored by top-1 accuracy on slots 32–1023
- **Data:** 8,000 train / 1,000 val sequences
- **Constraints:** ≤ 50,000 parameters, strict causality, training from scratch in ≤ 20 min on a Colab T4

## Architecture

```mermaid
flowchart TD
    X["Tokens x: B × L, values 0–63"] --> U["Unpack 6 busy/idle bits<br/>band-relative window ±5 + validity mask<br/>B × L × 6 × 22"]
    U --> I["Linear 22→40 + band embedding<br/>B × 6 × L × 40: one stream per band"]
    I --> S1["S4D block 1"]
    S1 --> M1["BandMix 1: neighbours + band mean"]
    M1 --> G["GRU block: GRU 40→48, project to 40"]
    G --> S2["S4D block 2"]
    S2 --> M2["BandMix 2"]
    M2 --> S3["S4D block 3"]
    S3 --> N["Final RMSNorm"]
    N --> BH["Bit head 40→1 per band<br/>scores s · ±1 code table C"]
    N --> JH["Joint head 40→64<br/>on the band mean"]
    BH --> O(("+"))
    JH --> O
    O --> Y["Logits B × L × 64<br/>position t scores token t+1"]
```

**Gated S4D block:**

```mermaid
flowchart LR
    xin["x"] --> n["RMSNorm"] --> p["In-proj 40→80"]
    p -->|v| c["Causal conv k=4"] --> a["SiLU"] --> s["S4D, 16 states<br/>FFT convolution"]
    p -->|g| ga["SiLU"]
    s --> m(("×"))
    ga --> m
    m --> op["Out-proj 40→40"] --> r(("+"))
    xin -->|residual| r
```

| Component | Params |
|---|---|
| Input linear + band embedding | 1,160 |
| Gated S4D blocks ×3 | 23,040 |
| GRU block | 14,920 |
| BandMix ×2 | 7,396 |
| Final norm + bit head + joint head | 2,705 |
| **Total** | **49,221** |

## Training

```mermaid
flowchart TD
    A["Load train + val[:800] to GPU · hold out val[800:]<br/>build model · torch.compile · init EMA · start clock"] --> B["Shuffle; next batch of 32 sequences"]
    B --> P{"p = elapsed / budget<br/>p ≥ 1?"}
    P -->|yes| Z["Final eval of EMA weights on hold-out<br/>save EMA weights to weights.pt"]
    P -->|no| L["Set LR: 300-step warmup,<br/>then cosine driven by p"]
    L --> Q{"p < 0.5?"}
    Q -->|yes| C["Crop to one random 513-token window"]
    Q -->|no| F["Full 1024-token sequences"]
    C --> E["Forward · next-token cross-entropy"]
    F --> E
    E --> G["Backward · clip grad norm 1.0 · AdamW step"]
    G --> H["EMA update, decay 0.999"]
    H --> R{"step mod 2000 = 0?"}
    R -->|yes| V["Score EMA weights on hold-out"] --> B
    R -->|no| B
```

| Setting | Value |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.98) |
| Peak LR | 1.5e-2 (S4D dynamics at 0.1×) |
| Schedule | 300-step linear warmup → wall-clock cosine to 2% |
| Weight decay | 0.05 (matrices only) |
| Batch size | 32 sequences |
| Crop curriculum | 512-slot crops for first 50% of budget, then full 1024 |
| Gradient clipping | 1.0 |
| EMA decay | 0.999 |
| Precision / compile | fp32 / `torch.compile` |
| Training data | train + val[:800]; val[800:] held out |
| Hardware / time | Colab T4 / 18–20 min |

## Results

Hidden test set (2,000 sequences): **79.54%** top-1 next-slot accuracy.

| Sub-band | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Bit accuracy | 96.1% | 95.5% | 95.3% | 95.4% | 95.2% | 95.6% |

Training progress on the 200 held-out sequences:

| Step | Time (min) | Accuracy | Cross-entropy |
|---|---|---|---|
| 2,000 | 2.2 | 67.5% | 1.103 |
| 6,000 | 6.3 | 74.6% | 0.878 |
| 10,000 | 11.1 | 76.8% | 0.811 |
| 14,150 | 19.8 | 78.4% | 0.762 |

## Repository

| File | Contents |
|---|---|
| `model.py` | `BandModel`: S4D, GRU, BandMix and output heads |
| `train.py` | Time-budgeted training script |
| `weights.pt` | Trained EMA weights |
| `requirements.txt` | Python dependencies |

## Usage

```bash
pip install -r requirements.txt
python train.py --data-dir path/to/data            # writes weights.pt
python train.py --minutes 5 --no-use-val            # quick run on train.npz only
```

```python
import torch
from model import build_model

model = build_model()
model.load_state_dict(torch.load("weights.pt"))
model.eval()
logits = model(x)      # x: (B, L) int64 tokens 0..63 → (B, L, 64); logits[:, t] scores x[:, t+1]
```

## Team

| Member | GitHub |
|---|---|
| Arnav Makarand Yadnopavit | [@ArnavYadnopavit](https://github.com/ArnavYadnopavit) |
| Prajwal Nara | [@naraprajwal](https://github.com/naraprajwal) |
| Rachana S | |
| Rohan Gupta | [@Rohan7Gupta](https://github.com/Rohan7Gupta) |

Built for DNN Challenge 2 of [EE6380 Deep Learning](https://people.iith.ac.in/shashankvatedka/html/courses/2026/EE6380/DL_challenge2.html), IIT Hyderabad, 2026.

---

*This README was created with the help of [Claude](https://claude.ai) (Anthropic).*
