import sys
import time
import numpy as np
import torch
from unet_model import SmallUNet
from ablation_model import SmallUNetNoSkip

TRAIN_NPZ = sys.argv[1]
N_VAL = int(sys.argv[2])
MODEL_NAME = sys.argv[3]        # "main" or "noskip"
OUT_CKPT = sys.argv[4]
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0

torch.manual_seed(SEED)
np.random.seed(SEED)

d = np.load(TRAIN_NPZ)
pseudo = d["pseudo_img"]
gt = d["gt_field"]
mask = d["gt_mask"]

N = len(pseudo)
idx = np.random.permutation(N)
val_idx, tr_idx = idx[:N_VAL], idx[N_VAL:]
print(f"[{MODEL_NAME}] N={N}, train={len(tr_idx)}, val={len(val_idx)}", flush=True)

pmean, pstd = pseudo[tr_idx].mean(), pseudo[tr_idx].std()
X = (pseudo - pmean) / pstd
X = X[:, None, :, :].astype(np.float32)

logY = np.zeros_like(gt, dtype=np.float32)
logY[mask] = np.log(gt[mask])
logY = logY[:, None, :, :]
M = mask[:, None, :, :].astype(np.float32)

Xt = torch.tensor(X); Yt = torch.tensor(logY); Mt = torch.tensor(M)
Xtr, Ytr, Mtr = Xt[tr_idx], Yt[tr_idx], Mt[tr_idx]
Xva, Yva, Mva = Xt[val_idx], Yt[val_idx], Mt[val_idx]

model = SmallUNet() if MODEL_NAME == "main" else SmallUNetNoSkip()
print(f"[{MODEL_NAME}] params: {model.count_params()}", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

def masked_mse(pred, target, mask):
    diff2 = (pred - target) ** 2 * mask
    return diff2.sum() / mask.sum().clamp_min(1.0)

batch_size = 32
n_epochs = 150
best_val = float("inf")
best_state = None
patience = 20
no_improve = 0
t0 = time.time()

for epoch in range(n_epochs):
    model.train()
    perm = torch.randperm(len(Xtr))
    tr_loss = 0.0
    for i in range(0, len(Xtr), batch_size):
        b = perm[i:i + batch_size]
        opt.zero_grad()
        pred = model(Xtr[b])
        loss = masked_mse(pred, Ytr[b], Mtr[b])
        loss.backward()
        opt.step()
        tr_loss += loss.item() * len(b)
    tr_loss /= len(Xtr)

    model.eval()
    with torch.no_grad():
        pred_va = model(Xva)
        val_loss = masked_mse(pred_va, Yva, Mva).item()

    if val_loss < best_val:
        best_val = val_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1

    if epoch % 5 == 0 or epoch == n_epochs - 1:
        print(f"[{MODEL_NAME}] epoch {epoch}: train_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
              f"best_val={best_val:.4f} no_improve={no_improve} elapsed={time.time()-t0:.0f}s", flush=True)

    if no_improve >= patience:
        print(f"[{MODEL_NAME}] early stopping at epoch {epoch}, best_val={best_val:.4f}", flush=True)
        break

model.load_state_dict(best_state)
torch.save({"state_dict": best_state, "pmean": pmean, "pstd": pstd, "model_name": MODEL_NAME}, OUT_CKPT)
print(f"[{MODEL_NAME}] saved {OUT_CKPT}, best val loss = {best_val:.4f}, total time {time.time()-t0:.0f}s", flush=True)
