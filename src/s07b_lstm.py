"""Etapa 7b - Modelo de sequência (LSTM bidirecional) sobre a trajetória de 72 h de cada emissão.

Uma amostra = uma emissão (local, I). Entrada: as mesmas variáveis do LightGBM (G012345) em cada
um dos 72 passos (as variáveis da emissão — T/UR medidas, médias móveis, viés — se repetem em todos
os passos). A LSTM é bidirecional ao longo do horizonte: é legítimo, porque a previsão numérica
das 72 h inteiras já está disponível na emissão. Saída: P(verde/amarelo/vermelho) em cada hora,
prevista de uma vez para a trajetória inteira (coerência temporal das janelas).

Experimentos (mesmos do LightGBM, com cache por arquivo -> retomável):
  oof            3 dobras espaço-temporais de 2024 -> limiares (state/thr__lstm.json)
  holdout        treino 2024 (12 locais) -> teste 2025
  loso_<s>/lro_<s>  validação espacial

Roda no ambiente .venv_lstm (PyTorch 2.2.2 é a última versão para Mac Intel e exige numpy < 2).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from features import feature_set  # noqa: E402
from mlib import (SITES, TEST_YEAR, TRAIN_YEAR, feats, have, load, log, lro_train_sites, pred_path,  # noqa: E402
                  save_pred, save_thr, st_folds, tune_thresholds)
from common import SEED, N_JOBS  # noqa: E402

NAME = "lstm"
HID = int(os.environ.get("LSTM_HID", 64))
MAX_EP = int(os.environ.get("LSTM_EPOCHS", 30))
PATIENCE = 4
BATCH = 128
LR = 2e-3
torch.set_num_threads(N_JOBS)


class Net(nn.Module):
    def __init__(self, n_in, hid=HID):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, hid), nn.GELU(), nn.Dropout(0.1))
        self.rnn = nn.LSTM(hid, hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.out = nn.Sequential(nn.Dropout(0.1), nn.Linear(2 * hid, 3))

    def forward(self, x):
        z, _ = self.rnn(self.inp(x))
        return self.out(z)


def to_seq(df, fc, mu, sd):
    """Linhas (local, I, h) -> tensores [n_emissões, 72, n_var]; y = -1 nas horas ausentes."""
    df = df.sort_values(["site", "I", "h"]).reset_index(drop=True)
    sid = df.groupby(["site", "I"], sort=False).ngroup().values
    hi = df.h.values.astype(int) - 1
    n = sid.max() + 1
    Z = ((df[fc].values.astype("float32") - mu) / sd)
    Z = np.nan_to_num(np.clip(Z, -10, 10), nan=0.0).astype("float32")
    X = np.zeros((n, 72, len(fc)), "float32")
    Y = np.full((n, 72), -1, "int64")
    X[sid, hi] = Z
    Y[sid, hi] = df.y.values
    return df, torch.from_numpy(X), torch.from_numpy(Y), sid, hi


def fit_predict(tr, te, fc, tag=""):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    A = tr[fc].values.astype("float64")
    mu, sd = np.nanmean(A, 0), np.nanstd(A, 0)
    mu, sd = np.nan_to_num(mu).astype("float32"), np.where(np.nan_to_num(sd) > 1e-6, sd, 1).astype("float32")
    # validação para parada antecipada: últimas ~12 % das emissões no tempo (com 4 dias de folga)
    iss = np.sort(tr.I.unique())
    cut = iss[int(len(iss) * 0.88)]
    trn = tr[tr.I < cut - pd.Timedelta(days=4)]
    val = tr[tr.I >= cut]
    _, Xt, Yt, _, _ = to_seq(trn, fc, mu, sd)
    _, Xv, Yv, _, _ = to_seq(val, fc, mu, sd)
    # pesos de classe suaves (raiz do inverso da frequência) para o verde raro
    f = np.bincount(Yt[Yt >= 0].numpy(), minlength=3) / (Yt >= 0).sum().item()
    w = torch.tensor((1 / np.sqrt(f)) / (1 / np.sqrt(f)).mean(), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
    evalf = nn.CrossEntropyLoss(ignore_index=-1)
    net = Net(len(fc))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(SEED)
    for ep in range(MAX_EP):
        t0 = time.time()
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        tl = 0.0
        for k in range(0, len(perm), BATCH):
            b = perm[k:k + BATCH]
            opt.zero_grad()
            loss = lossf(net(Xt[b]).reshape(-1, 3), Yt[b].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            vl = np.mean([evalf(net(Xv[k:k + 512]).reshape(-1, 3), Yv[k:k + 512].reshape(-1)).item()
                          for k in range(0, len(Xv), 512)])
        sched.step(vl)
        log(f"    {tag} época {ep + 1}: treino {tl / len(Xt):.4f}  val {vl:.4f}  ({time.time() - t0:.0f} s)")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    # os pesos de classe distorcem as probabilidades: recalibra por temperatura + viés de classe na validação
    net.eval()
    with torch.no_grad():
        Lv = torch.cat([net(Xv[k:k + 512]) for k in range(0, len(Xv), 512)]).reshape(-1, 3)
    yv = Yv.reshape(-1)
    Lv, yv = Lv[yv >= 0], yv[yv >= 0]
    T = torch.ones(1, requires_grad=True)
    bias = torch.zeros(3, requires_grad=True)
    o2 = torch.optim.LBFGS([T, bias], lr=0.1, max_iter=200)

    def closure():
        o2.zero_grad()
        l_ = evalf(Lv / T.clamp(min=0.05) + bias, yv)
        l_.backward()
        return l_
    o2.step(closure)
    log(f"    {tag} calibração: T={T.item():.2f} viés={bias.detach().numpy().round(2)}")
    # predição
    ted, Xe, _, sid, hi = to_seq(te, fc, mu, sd)
    with torch.no_grad():
        L = torch.cat([net(Xe[k:k + 512]) for k in range(0, len(Xe), 512)])
        P = torch.softmax(L / T.clamp(min=0.05) + bias, -1).numpy()
    return ted, P[sid, hi]


if __name__ == "__main__":
    only = sys.argv[1:]  # opcional: lista de experimentos (oof holdout loso lro)
    cols = feature_set("G012345")
    log("carregando dados")
    tr = load("real", SITES, [TRAIN_YEAR], cols)
    te_all = load("real", SITES, [TEST_YEAR], cols)
    fc = feats("G012345", tr)
    log(f"treino {len(tr):,} linhas / {tr.groupby(['site', 'I']).ngroups:,} emissões; {len(fc)} variáveis")

    if not only or "oof" in only:
        if not have("oof", NAME):
            parts = []
            for k, (a, b) in enumerate(st_folds(tr)):
                if len(a) == 0 or len(b) == 0:
                    continue
                log(f"  oof dobra {k + 1}/3")
                d, P = fit_predict(tr.iloc[a], tr.iloc[b], fc, f"oof{k + 1}")
                d = d[["site", "I", "t", "h", "y"]].copy()
                d["p0"], d["p1"], d["p2"] = P[:, 0], P[:, 1], P[:, 2]
                parts.append(d)
            pd.concat(parts, ignore_index=True).to_parquet(pred_path("oof", NAME))
        save_thr(NAME, tune_thresholds(pd.read_parquet(pred_path("oof", NAME))))

    if not only or "holdout" in only:
        if not have("holdout", NAME):
            log("  holdout 2025")
            d, P = fit_predict(tr, te_all, fc, "holdout")
            save_pred("holdout", NAME, d, P)

    for scheme in ("loso", "lro"):
        if only and scheme not in only:
            continue
        for s in SITES:
            exp = f"{scheme}_{s}"
            if have(exp, NAME):
                continue
            ts = [o for o in SITES if o != s] if scheme == "loso" else lro_train_sites(s)
            log(f"  {exp}: treino {len(ts)} locais")
            d, P = fit_predict(tr[tr.site.isin(ts)], te_all[te_all.site == s], fc, exp)
            save_pred(exp, NAME, d, P)
    log("ok")
