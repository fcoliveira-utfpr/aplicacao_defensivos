"""Etapa 4 - Linhas de base + ablação de grupos de variáveis (LightGBM multiclasse).

exp 'oof'     : CV espaço-temporal dentro de 2024 (3 dobras diagonais bloco x grupo de locais, purga 4 dias)
exp 'holdout' : treino 2024 (todos os locais) -> teste 2025 (todos os locais)
A escolha do melhor conjunto usa SÓ o OOF (Brier multiclasse), nunca o teste.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import RES, STATE  # noqa: E402
from features import feature_set  # noqa: E402
from mlib import (B1c, SITES, TEST_YEAR, TRAIN_YEAR, feats, fit_lgb_mc, have, load, log, pred_B0, pred_B1,  # noqa: E402
                  pred_clim, save_pred, save_thr, st_folds, tune_thresholds, pred_path)

SETS = ["G0", "G01", "G012", "G0123", "G01234", "G012345", "NOLOCAL"]


def brier(df):
    P = df[["p0", "p1", "p2"]].values
    Y = np.eye(3)[df.y.values]
    return float(((P - Y) ** 2).sum(1).mean())


def run_oof(model, tr, folds, fit_pred):
    if have("oof", model):
        return pd.read_parquet(pred_path("oof", model))
    parts = []
    for k, (a, b) in enumerate(folds):
        if len(b) == 0 or len(a) == 0:
            continue
        log(f"  {model} oof dobra {k + 1}/3 (treino {len(a):,}, val {len(b):,})")
        P = fit_pred(tr.iloc[a], tr.iloc[b])
        d = tr.iloc[b][["site", "I", "t", "h", "y"]].copy()
        d["p0"], d["p1"], d["p2"] = P[:, 0], P[:, 1], P[:, 2]
        parts.append(d)
    oof = pd.concat(parts, ignore_index=True)
    oof.to_parquet(pred_path("oof", model))
    return oof


if __name__ == "__main__":
    cols = feature_set("G012345")
    log("carregando dados")
    tr = load("real", SITES, [TRAIN_YEAR], cols, frac=0.5)
    te = load("real", SITES, [TEST_YEAR], cols)
    folds = st_folds(tr)
    log(f"treino {len(tr):,}  teste {len(te):,}")

    # ---------------- linhas de base
    for name, fn in [("B0", pred_B0), ("Bclim", pred_clim), ("B1", pred_B1)]:
        if not have("holdout", name):
            save_pred("holdout", name, te, fn(te))
        oof = run_oof(name, tr, folds, lambda a, b, fn=fn: fn(b))
        save_thr(name, tune_thresholds(oof))
    if not have("holdout", "B1c"):
        save_pred("holdout", "B1c", te, B1c().fit(tr).predict(te))
    oof = run_oof("B1c", tr, folds, lambda a, b: B1c().fit(a).predict(b))
    save_thr("B1c", tune_thresholds(oof))

    # ---------------- ablação
    scores = {}
    for S in SETS:
        model = f"lgb_{S}"
        fc = feats(S, tr)
        log(f"{model}: {len(fc)} variáveis")
        oof = run_oof(model, tr, folds, lambda a, b, fc=fc: fit_lgb_mc(a, fc).predict_proba(b[fc]))
        save_thr(model, tune_thresholds(oof))
        scores[S] = brier(oof)
        if not have("holdout", model):
            m = fit_lgb_mc(tr, fc)
            save_pred("holdout", model, te, m.predict_proba(te[fc]))
            imp = pd.Series(m.booster_.feature_importance("gain"), index=fc).sort_values(ascending=False)
            imp.to_csv(RES / f"imp_{model}.csv")
        log(f"  Brier OOF {scores[S]:.4f}")
    cand = {k: v for k, v in scores.items() if k != "NOLOCAL"}
    # parcimônia: menor conjunto cujo Brier OOF esteja a <= 0,5 % do melhor
    bmin = min(cand.values())
    best = next(S for S in SETS if S in cand and cand[S] <= bmin * 1.005)
    cfg = {"set": best, "oof_brier": scores}
    (STATE / "best_cfg.json").write_text(json.dumps(cfg, indent=1))
    log(f"melhor conjunto (OOF): {best}")
