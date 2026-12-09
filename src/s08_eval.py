"""Etapa 8 - Avaliação: métricas horárias, de janela (48/72 h), bootstrap por blocos de dias,
Diebold-Mariano (Brier diário) e Wilcoxon entre locais (validação espacial)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from common import BANDS, PREDS, RES, SEED, log  # noqa: E402
from labels import GREEN, RED, YELLOW, windows  # noqa: E402
from mlib import load_thr  # noqa: E402
from sites import SITES  # noqa: E402

KEYS = ["site", "I", "t", "h"]
N_BOOT = 1000
WIN_ISSUE_HOURS = (6, 18)


def read(exp, model):
    p = PREDS / f"{exp}__{model}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def models_of(exp):
    return sorted(p.name.split("__")[1][:-8] for p in PREDS.glob(f"{exp}__*.parquet"))


def with_clim(df, clim):
    c = clim[KEYS + ["p0", "p1", "p2"]].rename(columns={"p0": "c0", "p1": "c1", "p2": "c2"})
    return df.merge(c, on=KEYS, how="left")


def brier_rows(df):
    Y = np.eye(3)[df.y.values]
    out = pd.DataFrame(index=df.index)
    g = (df.y.values == GREEN).astype(float)
    out["bg"] = (df.p0.values - g) ** 2
    out["bgc"] = (df.c0.values - g) ** 2
    if not df.p1.isna().any():
        out["b3"] = ((df[["p0", "p1", "p2"]].values - Y) ** 2).sum(1)
    else:
        out["b3"] = np.nan
    out["b3c"] = ((df[["c0", "c1", "c2"]].values - Y) ** 2).sum(1)
    return out


def hourly(df, model, label):
    thr = load_thr(model)
    rows = []
    for band, (a, b) in BANDS.items():
        d = df[(df.h >= a) & (df.h <= b)]
        if d.empty:
            continue
        y = d.y.values
        g = y == GREEN
        br = brier_rows(d)
        r = {"exp": label, "model": model, "band": band, "n": len(d)}
        r["BSS_verde"] = 1 - br.bg.mean() / br.bgc.mean()
        r["Brier_verde"] = br.bg.mean()
        hard = np.isin(d.p0.values, [0, 1]).all()
        if not hard and g.any() and (~g).any():
            r["AUC_verde"] = roc_auc_score(g, d.p0.values)
            r["AP_verde"] = average_precision_score(g, d.p0.values)
        pf = thr.get("p_f1", 0.5) if not hard else 0.5
        pv = d.p0.values >= pf
        tp, fp, fn = (pv & g).sum(), (pv & ~g).sum(), (~pv & g).sum()
        r["p*"] = pf
        r["prec_verde@p*"] = tp / max(tp + fp, 1)
        r["rec_verde@p*"] = tp / max(tp + fn, 1)
        r["F1_verde@p*"] = 2 * tp / max(2 * tp + fp + fn, 1)
        if not d.p1.isna().any():
            P = d[["p0", "p1", "p2"]].values
            r["Brier3"] = br.b3.mean()
            r["BSS3"] = 1 - br.b3.mean() / br.b3c.mean()
            yh = np.argmax(P, 1)
            r["acc"] = (yh == y).mean()
            r["F1_macro"] = f1_score(y, yh, average="macro", labels=[0, 1, 2])
            w = np.array(thr.get("w", (1, 1, 1)))
            yw = np.argmax(P * w, 1)
            r["F1_macro_w"] = f1_score(y, yw, average="macro", labels=[0, 1, 2])
            r["rec_verm_w"] = ((yw == RED) & (y == RED)).sum() / max((y == RED).sum(), 1)
            r["rec_verde_w"] = ((yw == GREEN) & g).sum() / max(g.sum(), 1)
            r["prec_verde_w"] = ((yw == GREEN) & g).sum() / max((yw == GREEN).sum(), 1)
        rows.append(r)
    return rows


def window_eval(df, model, label, dec="p_f1"):
    """Simulação operacional: emissões às 06 h e 18 h; janelas >= 2 h verdes em 0-48 h e 0-72 h."""
    thr = load_thr(model)
    hard = np.isin(df.p0.values, [0, 1]).all()
    p = 0.5 if hard else (thr.get(dec) or thr.get("p_f1", 0.5))
    d = df[df.I.dt.hour.isin(WIN_ISSUE_HOURS)]
    out, per_day = [], []
    for H in (48, 72):
        hits = miss = false = 0
        rec_h = {GREEN: 0, YELLOW: 0, RED: 0}
        st_err = []
        for (s, I), g in d[d.h <= H].groupby(["site", "I"], sort=False):
            yo = np.full(H, -1)
            yp = np.zeros(H, bool)
            yo[g.h.values - 1] = g.y.values
            yp[g.h.values - 1] = g.p0.values >= p
            wo = windows(np.where(yo == GREEN, GREEN, 9))
            wp = windows(np.where(yp, GREEN, 9))
            ok_o = [any(a < d2 and c < b for c, d2 in wp) for a, b in wo]
            ok_p = [any(a < d2 and c < b for c, d2 in wo) for a, b in wp]
            h_, m_, f_ = sum(ok_o), len(ok_o) - sum(ok_o), len(ok_p) - sum(ok_p)
            hits, miss, false = hits + h_, miss + m_, false + f_
            for a, b in wo:
                ov = [c for c, d2 in wp if a < d2 and c < b]
                if ov:
                    st_err.append(min(abs(c - a) for c in ov))
            for a, b in wp:
                for k in range(a, b):
                    if yo[k] in rec_h:
                        rec_h[yo[k]] += 1
            if H == 72:
                per_day.append({"site": s, "day": I.normalize(), "hit": h_, "miss": m_, "false": f_})
        nrec = sum(rec_h.values())
        out.append({"exp": label, "model": model, "H": H, "dec": dec, "p": p,
                    "jan_obs": hits + miss, "jan_prev": hits + false, "acertos": hits,
                    "POD": hits / max(hits + miss, 1), "FAR": false / max(hits + false, 1),
                    "CSI": hits / max(hits + miss + false, 1),
                    "erro_inicio_med_h": float(np.median(st_err)) if st_err else np.nan,
                    "horas_recom": nrec, "horas_verdes_aproveit": rec_h[GREEN],
                    "%recom_verde": 100 * rec_h[GREEN] / max(nrec, 1),
                    "%recom_vermelho": 100 * rec_h[RED] / max(nrec, 1)})
    return out, pd.DataFrame(per_day)


def daily_stats(df, model):
    thr = load_thr(model)
    hard = np.isin(df.p0.values, [0, 1]).all()
    pf = 0.5 if hard else thr.get("p_f1", 0.5)
    br = brier_rows(df)
    g = df.y.values == GREEN
    pv = df.p0.values >= pf
    x = pd.DataFrame({"site": df.site.values, "day": df.I.dt.normalize().values,
                      "bg": br.bg.values, "bgc": br.bgc.values, "b3": br.b3.values, "b3c": br.b3c.values,
                      "tp": (pv & g), "fp": (pv & ~g), "fn": (~pv & g), "n": 1})
    return x.groupby(["site", "day"]).sum(numeric_only=True)


def bootstrap(stats, wins, ref_names=("B1", "B1c")):
    """Reamostra dias (blocos) com os mesmos índices para todos os modelos."""
    days = sorted(set.intersection(*[set(s.index.get_level_values("day")) for s in stats.values()]))
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(days), (N_BOOT, len(days)))
    days = np.array(days)

    def agg(m):
        s = stats[m].groupby(level="day").sum().reindex(days).fillna(0)
        w = wins[m].groupby("day")[["hit", "miss", "false"]].sum().reindex(days).fillna(0)
        return s, w

    vals = {}
    for m in stats:
        s, w = agg(m)
        S = {k: s[k].values[idx].sum(1) for k in ("bg", "bgc", "b3", "b3c", "tp", "fp", "fn")}
        W = {k: w[k].values[idx].sum(1) for k in ("hit", "miss", "false")}
        vals[m] = {"BSS_verde": 1 - S["bg"] / S["bgc"],
                   "BSS3": 1 - S["b3"] / S["b3c"] if np.isfinite(S["b3"]).all() and S["b3"].sum() > 0 else None,
                   "F1_verde": 2 * S["tp"] / (2 * S["tp"] + S["fp"] + S["fn"]),
                   "CSI72": W["hit"] / (W["hit"] + W["miss"] + W["false"])}
    rows = []
    for m, v in vals.items():
        for k, arr in v.items():
            if arr is None:
                continue
            r = {"model": m, "metric": k, "mean": np.mean(arr), "ci_lo": np.percentile(arr, 2.5),
                 "ci_hi": np.percentile(arr, 97.5)}
            for ref in ref_names:
                if ref in vals and vals[ref].get(k) is not None and m != ref:
                    dlt = arr - vals[ref][k]
                    r[f"d_vs_{ref}"] = dlt.mean()
                    r[f"d_vs_{ref}_lo"], r[f"d_vs_{ref}_hi"] = np.percentile(dlt, [2.5, 97.5])
                    r[f"p_vs_{ref}"] = min(1.0, 2 * min((dlt <= 0).mean(), (dlt >= 0).mean()))
            rows.append(r)
    return pd.DataFrame(rows)


def diebold_mariano(stats, ref="B1c", lag=7):
    rows = []
    r = stats[ref].groupby(level="day").sum()
    for m, s in stats.items():
        if m == ref:
            continue
        s = s.groupby(level="day").sum()
        j = s.join(r, rsuffix="_r", how="inner")
        d = (j.bg / j.n - j.bg_r / j.n_r).values  # Brier verde diário (modelo - ref)
        n = len(d)
        dc = d - d.mean()
        gam = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(lag + 1)]
        v = gam[0] + 2 * sum((1 - k / (lag + 1)) * gam[k] for k in range(1, lag + 1))
        stat = d.mean() / np.sqrt(v / n)
        rows.append({"model": m, "ref": ref, "dif_media_brier_verde": d.mean(), "DM": stat,
                     "p": 2 * (1 - norm.cdf(abs(stat)))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    clim = read("holdout", "Bclim")
    H_rows, W_rows = [], []
    # ---------------- holdout (todos os locais, 2025)
    stats, wins = {}, {}
    for m in models_of("holdout"):
        df = with_clim(read("holdout", m), clim)
        if df.site.nunique() < len(SITES):  # rep_xgb só tem Paranaguá
            H_rows += hourly(df, m, "holdout_paranagua")
            w, _ = window_eval(df, m, "holdout_paranagua")
            W_rows += w
            continue
        log(f"holdout {m}")
        H_rows += hourly(df, m, "holdout")
        for dec in ("p_f1", "p_prec60"):
            w, pdw = window_eval(df, m, "holdout", dec)
            W_rows += w
            if dec == "p_f1":
                wins[m] = pdw
        stats[m] = daily_stats(df, m)
    # Paranaguá: todos os modelos no mesmo recorte (comparação com a réplica)
    for m in models_of("holdout"):
        df = with_clim(read("holdout", m), clim)
        if df.site.nunique() == len(SITES):
            df = df[df.site == "paranagua"]
            H_rows += hourly(df, m, "holdout_paranagua")
            W_rows += window_eval(df, m, "holdout_paranagua")[0]
    # réplica 2024-2025 (comparável à Tabela 1 do original)
    for m in models_of("rep"):
        # sem climatologia para 2024 no arquivo: BSS não é interpretado neste recorte
        df = read("rep", m).assign(c0=0.1, c1=0.15, c2=0.75)
        H_rows += hourly(df, m, "rep_2024_2025")
    log("bootstrap e DM")
    boot = bootstrap(stats, wins)
    boot.to_csv(RES / "m_bootstrap.csv", index=False)
    diebold_mariano(stats).to_csv(RES / "m_dm.csv", index=False)

    # ---------------- validação espacial
    site_rows = []
    for scheme in ("loso", "lro"):
        allp = {}
        for s in SITES:
            for m in models_of(f"{scheme}_{s}"):
                allp.setdefault(m, []).append(read(f"{scheme}_{s}", m))
        for m in ("B0", "Bclim", "B1"):  # sem treino: holdout por local
            allp[m] = [read("holdout", m)]
        for m, parts in allp.items():
            df = with_clim(pd.concat(parts, ignore_index=True), clim)
            H_rows += hourly(df, m, f"{scheme}_all")
            W_rows += window_eval(df, m, f"{scheme}_all")[0]
            for s, g in df.groupby("site"):
                r = [x for x in hourly(g, m, scheme) if x["band"] == "1-72"][0]
                w = window_eval(g, m, scheme)[0]
                r.update({"site": s, "CSI48": w[0]["CSI"], "CSI72": w[1]["CSI"], "POD72": w[1]["POD"],
                          "FAR72": w[1]["FAR"]})
                site_rows.append(r)
    sites_df = pd.DataFrame(site_rows)
    sites_df.to_csv(RES / "m_sites.csv", index=False)
    wil = []
    for scheme in ("loso", "lro"):
        d = sites_df[sites_df.exp == scheme]
        for ref in ("B1", "B1c"):
            rr = d[d.model == ref].set_index("site")
            for m in d.model.unique():
                if m == ref:
                    continue
                mm = d[d.model == m].set_index("site")
                for k in ("BSS_verde", "CSI72"):
                    j = mm[[k]].join(rr[[k]], rsuffix="_r").dropna()
                    if len(j) >= 5 and (j[k] != j[f"{k}_r"]).any():
                        st = wilcoxon(j[k], j[f"{k}_r"])
                        wil.append({"esquema": scheme, "model": m, "ref": ref, "metric": k, "n_locais": len(j),
                                    "mediana_dif": float((j[k] - j[f"{k}_r"]).median()),
                                    "locais_melhor": int((j[k] > j[f"{k}_r"]).sum()), "p": st.pvalue})
    pd.DataFrame(wil).to_csv(RES / "m_wilcoxon.csv", index=False)

    H = pd.DataFrame(H_rows)
    W = pd.DataFrame(W_rows)
    H.to_csv(RES / "m_hourly.csv", index=False)
    W.to_csv(RES / "m_windows.csv", index=False)

    # ---------------- melhor modelo: média por local na validação espaço-temporal (LOSO)
    d = sites_df[sites_df.exp == "loso"].groupby("model")[["BSS_verde", "CSI72", "F1_verde@p*"]].mean()
    d["score"] = d.BSS_verde.rank() + d.CSI72.rank()
    best = d.sort_values(["score", "BSS_verde"], ascending=False).index[0]
    json.dump({"best_model_loso": best, "ranking_loso": d.sort_values("score", ascending=False).round(4).to_dict()},
              open(RES / "best_model.json", "w"), indent=1, default=float)
    log(f"melhor modelo (LOSO): {best}")
