"""Etapa 3 - Pares (emissão, horizonte) por local.

real_<site>.parquet  : previsões reais (Previous Runs) 22/01/2024-28/12/2025, emissões 00/06/12/18 h,
                        best_match + ECMWF + GFS (G5).
synth_<site>.parquet : ERA5 + ruído AR(1) calibrado com erros de 2024 (réplica do original),
                        2015-2023; Paranaguá com 4 emissões/dia (igual ao original),
                        demais locais com 1 emissão/dia sorteada (pré-treino).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import FC_START, PAIRS, SEED, TRAIN_YEAR, log  # noqa: E402
from features import (build_pairs, calibrate_noise, clim_table, issue_times, load_fcst_real,  # noqa: E402
                      load_obs, make_fcst_sint)
from sites import SITES  # noqa: E402

CLIM_YEARS = list(range(2015, 2024))

if __name__ == "__main__":
    noise_pars = {}
    for i, s in enumerate(SITES):
        out_r, out_s = PAIRS / f"real_{s}.parquet", PAIRS / f"synth_{s}.parquet"
        if out_r.exists() and out_s.exists():
            continue
        log(f"pares {s}")
        obs = load_obs(s)
        clim = clim_table(obs, CLIM_YEARS)
        fc = load_fcst_real(s, "best_match")
        if not out_r.exists():
            extra = {"ecmwf": load_fcst_real(s, "ecmwf_ifs025"), "gfs": load_fcst_real(s, "gfs_seamless")}
            iss = issue_times(FC_START, "2025-12-28")
            X = build_pairs(s, obs, fc, iss, clim=clim, extra_fc=extra, orig=True)
            X.to_parquet(out_r)
            log(f"  real: {len(X):,} linhas, {X.shape[1]} colunas")
            del X, extra
        if not out_s.exists():
            # calibração do ruído só com o ano de treino (2024)
            fc24 = {d: f[f.index.year == TRAIN_YEAR] for d, f in fc.items()}
            pars = calibrate_noise(obs, fc24)
            noise_pars[s] = pars
            rng = np.random.default_rng(SEED + i)
            fs = make_fcst_sint(obs, pars, rng, s)
            if s == "paranagua":
                iss = issue_times("2015-01-02", "2023-12-28")
            else:
                iss = issue_times("2015-01-02", "2023-12-28", hours=(0,))
                iss = iss + np.array([np.timedelta64(int(h), "h") for h in rng.choice([0, 6, 12, 18], len(iss))])
            X = build_pairs(s, obs, fs, iss, clim=clim, orig=True)
            X.to_parquet(out_s)
            log(f"  synth: {len(X):,} linhas")
            del X, fs
        (PAIRS / f"noise_{s}.json").write_text(json.dumps(noise_pars.get(s, {}), default=float))
    log("ok")
