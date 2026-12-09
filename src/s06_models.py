"""Etapa 6 - Demais formulações com o melhor conjunto/parâmetros:
  lgb_bin    : binário P(verde)
  mos_lin    : MOS linear (Ridge + escala por lead x hora + logística p/ chuva) + cenários + regra
  mos_lgb    : MOS LightGBM (média + escala heterocedástica) + cenários + regra
  rep_xgb    : RÉPLICA do original - XGBoost, só Paranaguá, treino ERA5+ruído 2015-2022, pesos no 2023
  lgb_synth  : LightGBM treinado só com ERA5+ruído de todos os locais (2015-2023)
  lgb_preft  : pré-treino ERA5+ruído (todos os locais) + ajuste fino com previsões reais de 2024
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).parent))
from common import N_JOBS, SEED, STATE  # noqa: E402
from features import feature_set  # noqa: E402
from mlib import (MOS, SITES, TEST_YEAR, TRAIN_YEAR, best_cfg, feats, fit_lgb_bin, fit_lgb_mc, have, load,  # noqa: E402
                  log, pred_bin, pred_path, save_pred, save_thr, st_folds, tune_thresholds)
from s04_ablation import run_oof  # noqa: E402

if __name__ == "__main__":
    cfg = best_cfg()
    S, prm = cfg["set"], cfg.get("params", {})
    allc = list(dict.fromkeys(feature_set("G012345") + feature_set("ORIG")))
    tr = load("real", SITES, [TRAIN_YEAR], allc, frac=0.5)
    te = load("real", SITES, [TEST_YEAR], allc)
    folds = st_folds(tr)
    fc = feats(S, tr)

    # ---------------- binário
    oof = run_oof("lgb_bin", tr, folds, lambda a, b: pred_bin(fit_lgb_bin(a, fc, prm), b, fc))
    save_thr("lgb_bin", tune_thresholds(oof))
    if not have("holdout", "lgb_bin"):
        save_pred("holdout", "lgb_bin", te, pred_bin(fit_lgb_bin(tr, fc, prm), te, fc))

    # ---------------- MOS + regra
    for kind in ("lin", "lgb"):
        model = f"mos_{kind}"
        oof = run_oof(model, tr, folds, lambda a, b, k=kind: MOS(k).fit(a, fc).predict(b))
        save_thr(model, tune_thresholds(oof))
        if not have("holdout", model):
            log(f"{model} holdout")
            save_pred("holdout", model, te, MOS(kind).fit(tr, fc).predict(te))

    # ---------------- réplica do original (Paranaguá)
    if not have("rep", "rep_xgb"):
        log("réplica XGBoost (Paranaguá, ERA5+ruído)")
        fo = feats("ORIG", te)
        syn = load("synth", ["paranagua"], range(2015, 2024), fo)
        a, v = syn[syn.t.dt.year <= 2022], syn[syn.t.dt.year == 2023]
        m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, n_jobs=N_JOBS, random_state=SEED, tree_method="hist")
        m.fit(a[fo], a.y.values)
        vv = v[["site", "I", "t", "h", "y"]].copy()
        Pv = m.predict_proba(v[fo])
        vv["p0"], vv["p1"], vv["p2"] = Pv[:, 0], Pv[:, 1], Pv[:, 2]
        save_thr("rep_xgb", tune_thresholds(vv))  # pesos/limiares no ano de validação 2023 (como o original)
        rp = load("real", ["paranagua"], [2024, 2025], fo)
        save_pred("rep", "rep_xgb", rp, m.predict_proba(rp[fo]))
        from mlib import pred_B0, pred_B1
        save_pred("rep", "B0", rp, pred_B0(rp))
        save_pred("rep", "B1", rp, pred_B1(rp))
        pr25 = te[te.site == "paranagua"]
        save_pred("holdout", "rep_xgb", pr25, m.predict_proba(pr25[fo]))
        del syn, a, v

    # ---------------- sintético pooled e pré-treino + ajuste fino
    fs = [c for c in fc if not c.endswith(("_ecmwf", "_gfs", "_sd", "_mm"))]
    if not (have("holdout", "lgb_synth") and have("holdout", "lgb_preft")):
        log("sintético pooled 2015-2023")
        syn = pd.concat([load("synth", ["paranagua"], range(2015, 2024), fs, frac=0.25),
                         load("synth", [x for x in SITES if x != "paranagua"], range(2015, 2024), fs)],
                        ignore_index=True)
        ms = fit_lgb_mc(syn, fs, prm)
        del syn
        ms.booster_.save_model(str(STATE / "lgb_synth.txt"))
        save_pred("holdout", "lgb_synth", te, ms.predict_proba(te[fs]))
        d = tr[["site", "I", "t", "h", "y"]].copy()
        P = ms.predict_proba(tr[fs])
        d["p0"], d["p1"], d["p2"] = P[:, 0], P[:, 1], P[:, 2]
        save_thr("lgb_synth", tune_thresholds(d))  # 2024 real não foi usado no treino
        init = str(STATE / "lgb_synth.txt")
        oof = run_oof("lgb_preft", tr, folds,
                      lambda a, b: fit_lgb_mc(a, fs, prm, init_model=init, n_estimators=200).predict_proba(b[fs]))
        save_thr("lgb_preft", tune_thresholds(oof))
        mf = fit_lgb_mc(tr, fs, prm, init_model=init, n_estimators=200)
        save_pred("holdout", "lgb_preft", te, mf.predict_proba(te[fs]))
    log("ok")
