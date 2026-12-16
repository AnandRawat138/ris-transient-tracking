"""Neural surrogates: MLP, 1-D CNN (spectrum decoder) and the physics-constrained model.

Physics-constrained neural network (PCNN). "Physics-informed" is used in the broad
sense of Karniadakis et al. (2021): physics enters through
  (i)  an inductive bias in the output layer that makes every prediction passive,
       |Gamma|^2 + |T|^2 <= 1 (hard constraint, cannot be violated);
  (ii) a structural prior: ground-backed cells have T = 0 exactly;
  (iii) an observational/learning bias: the network learns the residual on top of an
       equivalent-circuit model (ECM) whose three parameters are fitted on the
       training states only (no test leakage).
There is no governing PDE residual in the loss; we do NOT call this a PDE-residual PINN.
Each switch can be disabled for the ablation study.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from ..machine_learning.features import Standardizer


def pick_device(prefer: str = "auto") -> torch.device:
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _mlp(n_in, n_out, width=128, depth=4, act=nn.SiLU):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), act()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


@dataclass
class PhysicsConfig:
    passivity_layer: bool = True
    structural_zero_T: bool = True
    ecm_prior: bool = True


class PCNN(nn.Module):
    def __init__(self, n_in, phys: PhysicsConfig, width=128, depth=4):
        super().__init__()
        self.phys = phys
        extra = 3 if phys.ecm_prior else 0     # prior re, im, prior-available flag
        self.net = _mlp(n_in + extra, 4, width, depth)

    def forward(self, x, prior, ground):
        """x: standardised features; prior: (N,2) ECM Gamma (re,im) or zeros; ground: (N,) 0/1."""
        if self.phys.ecm_prior:
            avail = (prior.abs().sum(1, keepdim=True) > 0).float()
            h = self.net(torch.cat([x, prior, avail], 1))
            y = h + torch.cat([prior, torch.zeros_like(prior)], 1)
        else:
            y = self.net(x)
        if self.phys.structural_zero_T:
            mask = torch.stack([torch.ones_like(ground), torch.ones_like(ground), 1 - ground, 1 - ground], 1)
            y = y * mask
        if self.phys.passivity_layer:
            n2 = (y ** 2).sum(1, keepdim=True)
            y = y / torch.sqrt(1 + torch.relu(n2 - 1))   # exact projection onto ||y|| <= 1
        return y


class SpectrumCNN(nn.Module):
    """Configuration vector -> full spectrum (4 channels x n_f) with a 1-D conv decoder."""

    def __init__(self, n_cfg, n_f, ch=64):
        super().__init__()
        self.n_f = n_f
        self.l0 = 32
        self.fc = nn.Sequential(nn.Linear(n_cfg, 128), nn.SiLU(), nn.Linear(128, ch * self.l0), nn.SiLU())
        self.ch = ch
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(ch, ch, 4, 2, 1), nn.SiLU(),        # 64
            nn.ConvTranspose1d(ch, ch, 4, 2, 1), nn.SiLU(),        # 128
            nn.ConvTranspose1d(ch, ch // 2, 4, 2, 1), nn.SiLU(),   # 256
            nn.Conv1d(ch // 2, 4, 5, padding=2))

    def forward(self, c):
        h = self.fc(c).view(-1, self.ch, self.l0)
        return self.dec(h)[:, :, : self.n_f]


@dataclass
class TrainConfig:
    epochs: int = 400
    batch: int = 1024
    lr: float = 2e-3
    weight_decay: float = 1e-6
    patience: int = 40
    width: int = 128
    depth: int = 4
    seed: int = 0
    device: str = "auto"
    history: list = field(default_factory=list)


def _train_loop(model, make_batches, val_fn, tc: TrainConfig, dev):
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=tc.patience // 3)
    best, best_state, bad = np.inf, None, 0
    tc.history = []
    for ep in range(tc.epochs):
        model.train()
        tl = []
        for loss_fn in make_batches():
            opt.zero_grad()
            loss = loss_fn()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        model.eval()
        with torch.no_grad():
            vl = float(val_fn())
        sched.step(vl)
        tc.history.append((ep, float(np.mean(tl)), vl))
        if vl < best - 1e-7:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad > tc.patience:
                break
    model.load_state_dict(best_state)
    return model


class PointwiseNN:
    """MLP (physics off) or PCNN (physics on) trained on per-frequency rows."""

    def __init__(self, phys: PhysicsConfig | None, tc: TrainConfig | None = None, name=None):
        self.phys = phys or PhysicsConfig(False, False, False)
        self.tc = tc or TrainConfig()
        self.name = name or ("PCNN" if any(vars(self.phys).values()) else "MLP")

    def fit(self, X, Y, Xv, Yv, prior=None, prior_v=None):
        tc = self.tc
        torch.manual_seed(tc.seed)
        np.random.seed(tc.seed)
        dev = pick_device(tc.device)
        self.dev = dev
        self.sx = Standardizer().fit(X)
        ground_col = 5
        T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
        xt, yt, gt = T(self.sx.transform(X)), T(Y), T(X[:, ground_col])
        xv, yv, gv = T(self.sx.transform(Xv)), T(Yv), T(Xv[:, ground_col])
        pt = T(prior if prior is not None else np.zeros((len(X), 2)))
        pv = T(prior_v if prior_v is not None else np.zeros((len(Xv), 2)))
        self.model = PCNN(X.shape[1], self.phys, tc.width, tc.depth).to(dev)
        mse = nn.MSELoss()
        n = len(xt)
        g = torch.Generator(device="cpu").manual_seed(tc.seed)

        def batches():
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, tc.batch):
                b = perm[i: i + tc.batch].to(dev)
                yield lambda b=b: mse(self.model(xt[b], pt[b], gt[b]), yt[b])

        t0 = time.perf_counter()
        _train_loop(self.model, batches, lambda: mse(self.model(xv, pv, gv), yv), tc, dev)
        self.train_time_s = time.perf_counter() - t0
        return self

    def predict(self, X, prior=None):
        dev = self.dev
        T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
        p = T(prior if prior is not None else np.zeros((len(X), 2)))
        self.model.eval()
        with torch.no_grad():
            y = self.model(T(self.sx.transform(X)), p, T(X[:, 5])).cpu().numpy()
        return y.astype(np.float64), None


class SpectrumCNNSurrogate:
    name = "1-D CNN"

    def __init__(self, tc: TrainConfig | None = None):
        self.tc = tc or TrainConfig(batch=16, lr=1e-3, epochs=1500, patience=150)

    def fit(self, Xs, Ys, Xsv, Ysv):
        """Xs: (S, F, n_feat) per-state features; Ys: (S, F, 4)."""
        tc = self.tc
        torch.manual_seed(tc.seed)
        dev = pick_device(tc.device)
        self.dev = dev
        cfg = Xs[:, 0, 1:]
        self.sc = Standardizer().fit(cfg)
        T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
        c, y = T(self.sc.transform(cfg)), T(Ys.transpose(0, 2, 1))
        cv, yv = T(self.sc.transform(Xsv[:, 0, 1:])), T(Ysv.transpose(0, 2, 1))
        self.model = SpectrumCNN(cfg.shape[1], Ys.shape[1]).to(dev)
        mse = nn.MSELoss()
        g = torch.Generator().manual_seed(tc.seed)

        def batches():
            perm = torch.randperm(len(c), generator=g)
            for i in range(0, len(c), tc.batch):
                b = perm[i: i + tc.batch].to(dev)
                yield lambda b=b: mse(self.model(c[b]), y[b])

        t0 = time.perf_counter()
        _train_loop(self.model, batches, lambda: mse(self.model(cv), yv), tc, dev)
        self.train_time_s = time.perf_counter() - t0
        return self

    def predict_states(self, Xs):
        T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.dev)  # noqa: E731
        self.model.eval()
        with torch.no_grad():
            y = self.model(T(self.sc.transform(Xs[:, 0, 1:]))).cpu().numpy()
        return y.transpose(0, 2, 1).astype(np.float64)


class DeepEnsemble:
    """Ensemble of PointwiseNN members -> mean and epistemic std (Lakshminarayanan-style)."""

    def __init__(self, member_factory, n_members=5):
        self.factory, self.n = member_factory, n_members

    def fit(self, *args, **kw):
        t0 = time.perf_counter()
        self.members = [self.factory(seed).fit(*args, **kw) for seed in range(self.n)]
        self.train_time_s = time.perf_counter() - t0
        self.name = self.members[0].name + f" (ensemble x{self.n})"
        return self

    def predict(self, X, prior=None):
        ps = np.stack([m.predict(X, prior)[0] for m in self.members])
        return ps.mean(0), ps.std(0)
