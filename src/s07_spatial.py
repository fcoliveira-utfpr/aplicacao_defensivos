"""Etapa 7 - Validação espaço-temporal: o local de teste nunca é visto no treino e o período é futuro.

exp 'loso_<s>' : treino 2024 com todos os outros locais -> teste local s em 2025
exp 'lro_<s>'  : treino 2024 sem a região de s e sem locais a < 100 km -> teste local s em 2025
Modelos re-treinados: B1c, lgb_best, lgb_bin, mos_lgb.
(B0, Bclim e B1 não têm treino: usam-se as predições do holdout filtradas pelo local.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from features import feature_set  # noqa: E402
from mlib import (MOS, SITES, TEST_YEAR, TRAIN_YEAR, B1c, best_cfg, feats, fit_lgb_bin, fit_lgb_mc, have,  # noqa: E402
                  load, log, lro_train_sites, pred_bin, save_pred)

if __name__ == "__main__":
    cfg = best_cfg()
    S, prm = cfg["set"], cfg.get("params", {})
    cols = feature_set("G012345")
    tr_all = load("real", SITES, [TRAIN_YEAR], cols, frac=0.5)
    te_all = load("real", SITES, [TEST_YEAR], cols)
    fc = feats(S, tr_all)
    models = {
        "B1c": lambda a, b: B1c().fit(a).predict(b),
        "lgb_best": lambda a, b: fit_lgb_mc(a, fc, prm).predict_proba(b[fc]),
        "lgb_bin": lambda a, b: pred_bin(fit_lgb_bin(a, fc, prm), b, fc),
        "mos_lgb": lambda a, b: MOS("lgb").fit(a, fc).predict(b),
    }
    for s in SITES:
        te = te_all[te_all.site == s]
        for scheme, train_sites in (("loso", [o for o in SITES if o != s]), ("lro", lro_train_sites(s))):
            exp = f"{scheme}_{s}"
            tr = tr_all[tr_all.site.isin(train_sites)]
            for name, fp in models.items():
                if have(exp, name):
                    continue
                log(f"{exp} {name}: treino {len(train_sites)} locais ({len(tr):,} linhas)")
                save_pred(exp, name, te, fp(tr, te))
    log("ok")
