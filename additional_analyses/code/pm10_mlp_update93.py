"""Retrain the PM10 MLP (MSE and smoothing) to update 93 and filter the MSE forecasts.
Usage: python3 pm10_mlp_update93.py CACHE_DIR OUT_DIR   (CACHE_DIR holds X.npy and Y4.npy)
Columns: lead, beta, seed, RMSE, MAE, increment MAE (all, large), directional accuracy (large);
for beta = 0 the same five follow for the filtered forecasts."""
import os, sys
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
print("torch", torch.__version__, torch.cuda.get_device_name(0))
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.set_per_process_memory_fraction(.30)
C = os.path.join(sys.argv[1], "")
O = sys.argv[2]
os.makedirs(O, exist_ok=True)
class MLP(nn.Module):
  def __init__(self):
    super().__init__()
    self.fc1 = nn.Linear(4865, 128)
    self.fc2 = nn.Linear(128, 64)
    self.head = nn.Linear(64, 4)
  def forward(self, x):
    return self.head(F.relu(self.fc2(F.relu(self.fc1(x.flatten(1))))))
tr = np.arange(15684)
te = np.arange(20940, 26153)
raw = np.load(C + "X.npy", mmap_mode="r").reshape(-1, 5, 973)
y = np.load(C + "Y4.npy")
n = min(len(y), len(raw) - 17)
E = np.diff(np.eye(4), axis=0)
K = np.linalg.inv(np.eye(4) + 40 / 3 * E.T @ E)
Y = y[te].astype(float)
dy = np.diff(Y, axis=1)
L = abs(dy) >= 12
def m(p):
  q = np.diff(p, axis=1)
  g = abs(q - dy)
  c = np.sign(q) == np.sign(dy)
  o = [((p-Y)**2).mean()**.5, abs(p-Y).mean(), g.mean(), g[L].mean(), c[L].mean()]
  return " ".join("%.4f" % v for v in o)
def fit(seed, beta):
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  net = MLP().cuda()
  opt = torch.optim.Adam(net.parameters(), lr=.001)
  gen = torch.Generator().manual_seed(10000 + seed)
  k = 0
  while k < 93:
    order = tr[torch.randperm(len(tr), generator=gen).numpy()]
    for off in range(0, len(order), 256):
      b = order[off:off+256]
      a, t = net(X[b]), Z[b]
      lp, lq = F.log_softmax(t/3, 1), F.log_softmax(a/3, 1)
      z = F.mse_loss(a, t) + 0.*9*(lp.exp()*(lp-lq)).sum(1).mean()
      z = z + beta*torch.diff(a, dim=1).square().mean()
      opt.zero_grad(set_to_none=True)
      z.backward()
      nn.utils.clip_grad_norm_(net.parameters(), 5)
      opt.step()
      k += 1
      if k == 93: break
  with torch.no_grad():
    p = torch.cat([net(X[b]) for b in np.array_split(te, 11)])
  return p.cpu().numpy() * ys + ym
for lead in (4, 8):
  x = np.array(raw[np.arange(n) + 14 - lead], dtype=np.float32)
  mu = x[tr].mean((0, 1), dtype=np.float64)
  sd = x[tr].std((0, 1), dtype=np.float64)
  sd[sd < 1e-8] = 1
  ym = float(y[tr].mean(dtype=np.float64))
  ys = float(y[tr].std(dtype=np.float64))
  x = (x - mu.astype(np.float32)) / sd.astype(np.float32)
  X = torch.tensor(x, device="cuda")
  Z = torch.tensor((y[:n] - ym) / ys, device="cuda")
  for beta in (0., 10.):
    for seed in range(4300, 4316):
      p = fit(seed, beta)
      np.save(f"{O}/lead{lead}_b{beta:g}_s{seed}.npy", p)
      p = p.astype(float)
      print(lead, int(beta), seed, m(p), m(p @ K) if beta == 0 else "", flush=True)
