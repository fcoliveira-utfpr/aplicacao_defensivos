"""Etapa 5 - Busca aleatória de hiperparâmetros (LightGBM multiclasse, melhor conjunto) na CV
espaço-temporal de 2024; ajusta o modelo final 'lgb_best' e grava parâmetros em state/best_cfg.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import RES, SEED, STATE  # noqa: E402
from features import feature_set  # noqa: E402
from mlib import (SITES, TEST_YEAR, TRAIN_YEAR, best_cfg, feats, fit_lgb_mc, have, load, log,  # noqa: E402
                  pred_path, save_pred, save_thr, st_folds, tune_thresholds)
from s04_ablation import brier, run_oof  # noqa: E402

N_CFG = 6

if __name__ == "__main__":
    cfg = best_cfg()
    S = cfg["set"]
    tr = load("real", SITES, [TRAIN_YEAR], feature_set("G012345"), frac=0.5)
    folds = st_folds(tr)
    fc = feats(S, tr)
    rng = np.random.default_rng(SEED)
    grid = [dict(num_leaves=63, min_child_samples=500, learning_rate=0.05, n_estimators=400)]  # padrão
    for _ in range(N_CFG - 1):
        grid.append(dict(num_leaves=int(rng.choice([15, 31, 63, 127, 255])),
                         min_child_samples=int(rng.choice([100, 300, 1000, 3000])),
                         learning_rate=float(rng.choice([0.03, 0.05, 0.1])),
                         n_estimators=int(rng.choice([200, 400, 800])),
                         colsample_bytree=float(rng.choice([0.5, 0.7, 0.9])),
                         reg_lambda=float(rng.choice([0, 1, 10]))))
    res = []
    for i, p in enumerate(grid):
        model = f"tune{i}"
        log(f"{model}: {p}")
        oof = run_oof(model, tr, folds, lambda a, b, p=p: fit_lgb_mc(a, fc, p).predict_proba(b[fc]))
        res.append((brier(oof), i))
        log(f"  Brier OOF {res[-1][0]:.4f}")
    b, i = min(res)
    cfg["params"] = grid[i]
    cfg["tune"] = [{"brier": r, **grid[j]} for r, j in res]
    (STATE / "best_cfg.json").write_text(json.dumps(cfg, indent=1))
    # modelo final
    oof = pd.read_parquet(pred_path("oof", f"tune{i}"))
    oof.to_parquet(pred_path("oof", "lgb_best"))
    save_thr("lgb_best", tune_thresholds(oof))
    if not have("holdout", "lgb_best"):
        te = load("real", SITES, [TEST_YEAR], feature_set("G012345"))
        m = fit_lgb_mc(tr, fc, grid[i])
        save_pred("holdout", "lgb_best", te, m.predict_proba(te[fc]))
        m.booster_.save_model(str(STATE / "lgb_best.txt"))
        # contribuições (SHAP via pred_contrib) numa amostra do teste
        smp = te.sample(20000, random_state=SEED)
        C = m.booster_.predict(smp[fc], pred_contrib=True)
        k = len(fc) + 1
        shap_g = np.abs(C[:, :k - 1]).mean(0)  # classe verde
        pd.Series(shap_g, index=fc).sort_values(ascending=False).to_csv(RES / "shap_lgb_best_verde.csv")
    log(f"melhor config #{i}: {grid[i]}")
