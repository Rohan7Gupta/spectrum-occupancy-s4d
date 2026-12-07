
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import build_model, count_params

FINAL_FIT = True   # train on train.npz + val.npz[:-200]; the last 200 val sequences are kept for evaluation
MINUTES = 18.0     # wall-clock training budget, evaluation included (about 18.1 min total; limit 20)
LR = 1.5e-2
WD = 0.05
BS = 32
WARMUP = 300
MIN_LR_FRAC = 0.02
SSM_LR_MULT = 0.1
EMA = 0.999
CLIP = 1.0
CROP_LEN = 512     # crop curriculum: random 512-slot windows ...
CROP_FRAC = 0.5    # ... during the first half of the time budget, full sequences afterwards
EVAL_N = 200       # val sequences used by the periodic evaluations (the final one uses the whole eval set)
T0 = 32            # targets x[:, 32:] are scored


@torch.no_grad()
def evaluate(model, x, bs=100):
    model.eval()
    hit = nll = n = 0.0
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        lg = model(xb)[:, T0 - 1:-1].float()
        y = xb[:, T0:]
        hit += (lg.argmax(-1) == y).sum().item()
        nll += F.cross_entropy(lg.reshape(-1, 64), y.reshape(-1), reduction="sum").item()
        n += y.numel()
    return hit / n, nll / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="weights.pt")
    ap.add_argument("--minutes", type=float, default=MINUTES)
    ap.add_argument("--use-val", dest="use_val", action="store_true", default=FINAL_FIT)
    ap.add_argument("--no-use-val", dest="use_val", action="store_false")
    ap.add_argument("--holdout", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    xtr = torch.from_numpy(np.load(os.path.join(a.data_dir, "train.npz"))["x"].astype(np.int64)).to(device)
    xva = torch.from_numpy(np.load(os.path.join(a.data_dir, "val.npz"))["x"].astype(np.int64)).to(device)
    if a.use_val:
        xtr = torch.cat([xtr, xva[:-a.holdout]])
        xva = xva[-a.holdout:]
    print(f"train {tuple(xtr.shape)} | eval {tuple(xva.shape)} | device {device} | fp32", flush=True)

    model = build_model().to(device)
    n_params = count_params(model)
    print(f"parameters: {n_params:,} / 50,000", flush=True)
    assert n_params <= 50_000, "over the parameter budget"
    fwd = torch.compile(model, dynamic=False)  # training forward only; evaluation uses the eager model

    # parameter groups: weight decay on matrices only; the S4D dynamics get a smaller learning rate, no decay
    decay, no_decay, slow = [], [], []
    for name, p in model.named_parameters():
        last = name.split(".")[-1]
        if last in ("log_dt", "logA_re", "A_im"):
            slow.append(p)
        elif p.ndim < 2 or ".ssm." in name or last == "bias":
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=WD, lr_mult=1.0),
                             dict(params=no_decay, weight_decay=0.0, lr_mult=1.0),
                             dict(params=slow, weight_decay=0.0, lr_mult=SSM_LR_MULT)], lr=LR, betas=(0.9, 0.98))
    params = list(model.parameters())
    ema = [p.detach().clone() for p in params]

    def swap(src):
        with torch.no_grad():
            for p, s in zip(params, src):
                p.copy_(s)

    def eval_ema(n=None):
        backup = [p.detach().clone() for p in params]
        swap(ema)
        res = evaluate(model, xva if n is None else xva[:n])
        swap(backup)
        return res

    gen = torch.Generator(device=device).manual_seed(a.seed)
    crop_gen = torch.Generator().manual_seed(a.seed + 1)
    budget = a.minutes * 60.0
    t0 = time.time()
    step, run_loss, run_n, f, done, tokens = 0, torch.zeros((), device=device), 0, 0.0, False, 0

    def report(final=False):
        nonlocal run_loss, run_n
        acc, ce = eval_ema(None if final else EVAL_N)
        print(f"step {step:6d} | {(time.time() - t0) / 60:5.1f} min | lr x{f:.3f} | "
              f"train loss {(run_loss / max(run_n, 1)).item():.4f} | {'FINAL ' if final else ''}val acc {acc:.4f} | "
              f"val CE {ce:.4f} | {tokens / max(time.time() - t0, 1e-9) / 1e6:.2f} M tok/s", flush=True)
        run_loss, run_n = torch.zeros((), device=device), 0
        return acc, ce

    while not done:
        for idx in torch.randperm(len(xtr), device=device, generator=gen).split(BS):
            p = (time.time() - t0) / budget
            if p >= 1.0:
                done = True
                break
            f = (step + 1) / WARMUP if step < WARMUP else MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * p))
            for g in opt.param_groups:
                g["lr"] = LR * f * g["lr_mult"]

            model.train()
            xb = xtr[idx]
            if p < CROP_FRAC:  # crop curriculum: one random 512-slot window per batch
                off = int(torch.randint(0, xb.shape[1] - CROP_LEN, (1,), generator=crop_gen))
                xb = xb[:, off:off + CROP_LEN + 1]
            try:
                lg = fwd(xb[:, :-1])
            except Exception as e:  # torch.compile unavailable or failing: train eagerly instead
                if fwd is model:
                    raise
                print(f"torch.compile failed ({type(e).__name__}); continuing without it", flush=True)
                fwd = model
                lg = fwd(xb[:, :-1])
            loss = F.cross_entropy(lg.reshape(-1, 64), xb[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            opt.step()
            step += 1

            d = min(EMA, (1 + step) / (10 + step))
            torch._foreach_mul_(ema, d)
            torch._foreach_add_(ema, [p.detach() for p in params], alpha=1 - d)

            tokens += xb.shape[0] * (xb.shape[1] - 1)
            run_loss += loss.detach()
            run_n += 1
            if step % a.eval_every == 0:
                report()

    acc, ce = report(final=True)
    swap(ema)
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, a.out)
    print(f"done | val acc {acc:.4f} | val CE {ce:.4f} | params {n_params:,} | steps {step} | "
          f"{(time.time() - t0) / 60:.1f} min -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
