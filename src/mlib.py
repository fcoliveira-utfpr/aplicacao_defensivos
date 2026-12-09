"""Biblioteca de modelagem: dados, CV espaço-temporal, modelos e predições."""
import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import (BUFFER_KM, FC_START, N_JOBS, PAIRS, PREDS, PURGE_DAYS, REGIONS, SEED, SITE_FOLDS,  # noqa: E402
                    STATE, TEST_YEAR, TRAIN_YEAR, log)
from features import feature_set  # noqa: E402
from labels import GREEN, RED, YELLOW, _band  # noqa: E402
from sites import SITES  # noqa: E402

warnings.filterwarnings("ignore")
KEYS = ["site", "I", "t", "h"]
TGT = ["y", "y_T", "y_RH", "y_U2", "y_rain_red", "y_rain_yel"]
TRAIN_ISSUE_FRAC = 0.5  # fração das emissões usadas no treino (redundância entre emissões vizinhas)

LGB_DEFAULT = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=500,
                   subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                   n_jobs=N_JOBS, verbose=-1, random_state=SEED)


# ------------------------------------------------------------------ dados
def load(kind, sites, years, cols, frac=None, seed=SEED):
    need = list(dict.fromkeys(KEYS + TGT + ["pers_cls", "fcls", "fc_chuva", "clim_g", "clim_y", "clim_r",
                                            "fT", "fRH", "fU2", "bias_T", "bias_RH", "bias24_T",
                                            "bias24_RH", "hr", "lead"] + list(cols)))
    out = []
    for s in sites:
        p = PAIRS / f"{kind}_{s}.parquet"
        X = pd.read_parquet(p, columns=[c for c in need if c in _schema(p)])
        X = X[X.I.dt.year.isin(years) & X.t.dt.year.isin(years)]  # emissão e alvo no mesmo período
        if frac is not None and frac < 1:
            iss = X.I.unique()
            rng = np.random.default_rng(seed + sum(map(ord, s)))
            keep = rng.choice(iss, int(len(iss) * frac), replace=False)
            X = X[X.I.isin(keep)]
        out.append(X)
    return pd.concat(out, ignore_index=True)


_SCHEMA = {}


def _schema(p):
    if p not in _SCHEMA:
        import pyarrow.parquet as pq
        _SCHEMA[p] = set(pq.read_schema(p).names)
    return _SCHEMA[p]


def haversine(a, b):
    la1, lo1, _ = SITES[a]
    la2, lo2, _ = SITES[b]
    la1, lo1, la2, lo2 = map(np.deg2rad, (la1, lo1, la2, lo2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def lro_train_sites(s):
    """Deixa a região de fora + zona de exclusão de BUFFER_KM."""
    return [o for o in SITES if REGIONS[o] != REGIONS[s] and haversine(o, s) > BUFFER_KM]


# ------------------------------------------------------------------ CV espaço-temporal (dentro de 2024)
def st_folds(df):
    """3 dobras diagonais: bloco temporal k x grupo de locais k. Treino exclui o bloco (± purga)
    e o grupo de locais. Devolve lista de (idx_treino, idx_val)."""
    t0 = pd.Timestamp(FC_START)
    edges = [t0, pd.Timestamp("2024-05-15"), pd.Timestamp("2024-09-05"), pd.Timestamp("2025-01-01")]
    folds = []
    for k in range(3):
        a, b = edges[k], edges[k + 1]
        in_blk = (df.I >= a) & (df.I < b)
        near = (df.I >= a - pd.Timedelta(days=PURGE_DAYS)) & (df.I < b + pd.Timedelta(days=PURGE_DAYS))
        grp = df.site.isin(SITE_FOLDS[k])
        val = np.where(in_blk & grp)[0]
        tr = np.where(~near & ~grp)[0]
        folds.append((tr, val))
    return folds


# ------------------------------------------------------------------ salvar/ler predições
def pred_path(exp, model):
    return PREDS / f"{exp}__{model}.parquet"


def save_pred(exp, model, df, P):
    out = df[KEYS + ["y"]].copy()
    P = np.asarray(P, dtype="float32")
    out["p0"], out["p1"], out["p2"] = P[:, 0], P[:, 1], P[:, 2]
    out.to_parquet(pred_path(exp, model))


def have(exp, model):
    return pred_path(exp, model).exists()


# ------------------------------------------------------------------ baselines
def onehot(c):
    P = np.zeros((len(c), 3), dtype="float32")
    c = np.asarray(c)
    ok = c >= 0
    P[np.where(ok)[0], c[ok].astype(int)] = 1
    return P, ok


def pred_B0(df):
    P, ok = onehot(df.pers_cls.fillna(-1).values)
    P[~ok] = df[["clim_g", "clim_y", "clim_r"]].values[~ok]
    return P


def pred_clim(df):
    P = df[["clim_g", "clim_y", "clim_r"]].values.astype("float32")
    return P / P.sum(1, keepdims=True)


def pred_B1(df):
    return onehot(df.fcls.values)[0]


def classify_continuous(T, RH, U2, rain_cls):
    from labels import delta_t
    dt = delta_t(T, RH)
    parts = [_band(U2, [(3.2, 6.5)], [(3.0, 3.2), (6.5, 10.0)]), _band(RH, [(60, 1000)], [(55, 60)]),
             _band(T, [(-100, 28)], [(28, 30)]), _band(dt, [(2, 8)], [(8, 10)]), rain_cls.astype(np.int8)]
    return np.vstack(parts).max(axis=0)


class B1c:
    """Regra sobre a NWP corrigida (MOS linear determinístico): viés por hora x lead +
    persistência do erro medido em I (T, UR) com decaimento no horizonte."""

    def _X(self, df, v):
        hr = pd.get_dummies(df.hr.astype(int)).reindex(columns=range(24), fill_value=0).values
        ld = pd.get_dummies(df["lead"].astype(int)).reindex(columns=[1, 2, 3], fill_value=0).values
        cols = [hr, ld]
        if v in ("T", "RH"):
            b = df[f"bias_{v}"].fillna(0).values[:, None]
            b24 = df[f"bias24_{v}"].fillna(0).values[:, None]
            h = df.h.values[:, None]
            cols += [b, b * np.exp(-h / 6), b * np.exp(-h / 24), b24, b24 * np.exp(-h / 24)]
        else:
            cols += [df.fU2.values[:, None]]
        return np.hstack(cols).astype(float)

    def fit(self, df):
        self.m = {}
        for v, fv in (("T", "fT"), ("RH", "fRH"), ("U2", "fU2")):
            y = (df[f"y_{v}"] - df[fv]).values
            ok = np.isfinite(y)
            self.m[v] = Ridge(alpha=1.0).fit(self._X(df[ok], v), y[ok])
        return self

    def predict(self, df):
        T = df.fT.values + self.m["T"].predict(self._X(df, "T"))
        RH = np.clip(df.fRH.values + self.m["RH"].predict(self._X(df, "RH")), 1, 100)
        U2 = np.clip(df.fU2.values + self.m["U2"].predict(self._X(df, "U2")), 0, None)
        return onehot(classify_continuous(T, RH, U2, df.fc_chuva.values))[0]


# ------------------------------------------------------------------ LightGBM direto
def fit_lgb_mc(df, cols, params=None, init_model=None, n_estimators=None):
    p = dict(LGB_DEFAULT, **(params or {}))
    if n_estimators:
        p["n_estimators"] = n_estimators
    m = lgb.LGBMClassifier(objective="multiclass", num_class=3, **p)
    m.fit(df[cols], df.y.values, init_model=init_model)
    return m


def fit_lgb_bin(df, cols, params=None):
    p = dict(LGB_DEFAULT, **(params or {}))
    m = lgb.LGBMClassifier(objective="binary", **p)
    m.fit(df[cols], (df.y.values == GREEN).astype(int))
    return m


def pred_bin(m, df, cols):
    pg = m.predict_proba(df[cols])[:, 1]
    P = np.full((len(df), 3), np.nan, dtype="float32")
    P[:, 0] = pg
    return P


# ------------------------------------------------------------------ MOS + regra (cenários)
def _nearest_corr(c):
    c = np.nan_to_num(c)
    np.fill_diagonal(c, 1.0)
    w, v = np.linalg.eigh((c + c.T) / 2)
    c = v @ np.diag(np.clip(w, 1e-4, None)) @ v.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


class MOS:
    """Prevê distribuição de T, UR, U2 (gaussiana: média + escala) e P(chuva vermelho/amarelo);
    gera cenários com cópula gaussiana (correlação dos resíduos padronizados por lead) e aplica a regra."""

    def __init__(self, kind="lgb", n_samp=60, params=None):
        self.kind, self.n_samp = kind, n_samp
        self.params = dict(LGB_DEFAULT, n_estimators=300, **(params or {}))

    def _reg(self):
        if self.kind == "lgb":
            return lgb.LGBMRegressor(objective="l2", **self.params)
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))

    def _clf(self):
        if self.kind == "lgb":
            return lgb.LGBMClassifier(objective="binary", **self.params)
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=300, C=1.0))

    def fit(self, df, cols):
        """Média ajustada em todo o treino; escala, P(chuva) residual e correlações estimadas com
        resíduos FORA DA AMOSTRA (2 dobras por meses alternados), para não subestimar a incerteza."""
        self.cols = cols
        X = df[cols]
        fold = (df.I.dt.month.values % 2)
        self.mu, self.sc, res = {}, {}, {}
        for v, fv in (("T", "fT"), ("RH", "fRH"), ("U2", "fU2")):
            y = (df[f"y_{v}"] - df[fv]).values
            ok = np.isfinite(y)
            r = np.full(len(df), np.nan)
            for k in (0, 1):
                a, b = ok & (fold != k), fold == k
                r[b] = y[b] - self._reg().fit(X[a], y[a]).predict(X[b])
            self.mu[v] = self._reg().fit(X[ok], y[ok])
            okr = np.isfinite(r)
            if self.kind == "lgb":
                self.sc[v] = self._reg().fit(X[okr], np.abs(r[okr]))
                s = np.full(len(df), np.nan)
                for k in (0, 1):  # escala também fora da amostra, só para as correlações
                    a, b = okr & (fold != k), fold == k
                    s[b] = self._reg().fit(X[a], np.abs(r[a])).predict(X[b])
                s = np.maximum(s, 0.05) * np.sqrt(np.pi / 2)
            else:  # escala por lead x hora
                g = pd.DataFrame({"l": df["lead"].values, "hr": df.hr.values, "a": np.abs(r)})
                self.sc[v] = g.groupby(["l", "hr"]).a.mean() * np.sqrt(np.pi / 2)
                s = self.sc[v].reindex(pd.MultiIndex.from_arrays([g.l, g.hr])).values
            res[v] = r / s
        self.pr = {}
        for k in ("rain_red", "rain_yel"):
            y = df[f"y_{k}"].values
            ok = np.isfinite(y)
            p = np.full(len(df), np.nan)
            for f in (0, 1):
                a, b = ok & (fold != f), fold == f
                p[b] = self._clf().fit(X[a], y[a].astype(int)).predict_proba(X[b])[:, 1]
            self.pr[k] = self._clf().fit(X[ok], y[ok].astype(int))
            p = np.clip(p, 1e-3, 1 - 1e-3)
            res[k] = (y - p) / np.sqrt(p * (1 - p))
        R = pd.DataFrame(res)
        R["lead"] = df["lead"].values
        self.C = {l: _nearest_corr(g.drop(columns="lead").corr().values) for l, g in R.groupby("lead")}
        return self

    def _scale(self, v, df):
        X = df[self.cols]
        if self.kind == "lgb":
            return np.maximum(self.sc[v].predict(X), 0.05) * np.sqrt(np.pi / 2)
        s = self.sc[v].reindex(pd.MultiIndex.from_arrays([df["lead"].values, df.hr.values])).values
        return np.nan_to_num(s, nan=np.nanmean(self.sc[v].values))

    def predict(self, df, chunk=50_000):
        out = np.zeros((len(df), 3), dtype="float32")
        rng = np.random.default_rng(SEED)
        for a in range(0, len(df), chunk):
            d = df.iloc[a:a + chunk]
            X = d[self.cols]
            mu = {v: d[fv].values + self.mu[v].predict(X) for v, fv in (("T", "fT"), ("RH", "fRH"), ("U2", "fU2"))}
            sd = {v: self._scale(v, d) for v in mu}
            pr = {k: self.pr[k].predict_proba(X)[:, 1] for k in self.pr}
            n = len(d)
            counts = np.zeros((n, 3))
            L = {l: np.linalg.cholesky(c) for l, c in self.C.items()}
            leads = d["lead"].values
            for _ in range(self.n_samp):
                Z = rng.standard_normal((n, 5))
                for l, Lc in L.items():
                    m = leads == l
                    Z[m] = Z[m] @ Lc.T
                T = mu["T"] + sd["T"] * Z[:, 0]
                RH = np.clip(mu["RH"] + sd["RH"] * Z[:, 1], 1, 100)
                U2 = np.clip(mu["U2"] + sd["U2"] * Z[:, 2], 0, None)
                Uq = norm.cdf(Z[:, 3:])
                red = Uq[:, 0] > 1 - pr["rain_red"]
                yel = Uq[:, 1] > 1 - pr["rain_yel"]
                rc = np.where(red, RED, np.where(yel, YELLOW, GREEN))
                c = classify_continuous(T, RH, U2, rc)
                counts[np.arange(n), np.clip(c, 0, 2)] += 1
            out[a:a + n] = counts / self.n_samp
        return out


# ------------------------------------------------------------------ limiares (a partir de OOF)
def tune_thresholds(oof):
    """p*: limiar de P(verde) que maximiza F1 do verde; p60: menor limiar com precisão >= 0,60;
    w: pesos de classe que maximizam F1 macro (como no original)."""
    y = oof.y.values
    pg = oof.p0.values
    g = y == GREEN
    best, p_f1 = -1, 0.5
    p60 = None
    for p in np.arange(0.05, 0.96, 0.01):
        pred = pg >= p
        tp = (pred & g).sum()
        prec = tp / max(pred.sum(), 1)
        rec = tp / max(g.sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if f1 > best:
            best, p_f1 = f1, p
        if p60 is None and prec >= 0.60 and pred.sum() > 50:
            p60 = p
    out = {"p_f1": float(p_f1), "p_prec60": float(p60) if p60 is not None else None}
    if not np.isnan(oof.p1.values).any():
        P = oof[["p0", "p1", "p2"]].values
        bw, bs = (1, 1, 1), -1
        for w0 in np.arange(0.6, 4.01, 0.2):
            for w1 in np.arange(0.6, 3.01, 0.2):
                s = f1_score(y, np.argmax(P * [w0, w1, 1], 1), average="macro")
                if s > bs:
                    bs, bw = s, (float(w0), float(w1), 1.0)
        out["w"] = bw
    return out


def save_thr(model, thr):
    (STATE / f"thr__{model}.json").write_text(json.dumps(thr))


def load_thr(model):
    p = STATE / f"thr__{model}.json"
    return json.loads(p.read_text()) if p.exists() else {"p_f1": 0.5, "p_prec60": 0.5, "w": (1, 1, 1)}


def best_cfg():
    p = STATE / "best_cfg.json"
    return json.loads(p.read_text()) if p.exists() else {}


def feats(name, df):
    return [c for c in feature_set(name) if c in df.columns]


__all__ = ["load", "st_folds", "save_pred", "have", "pred_B0", "pred_clim", "pred_B1", "B1c",
           "fit_lgb_mc", "fit_lgb_bin", "pred_bin", "MOS", "tune_thresholds", "save_thr", "load_thr",
           "lro_train_sites", "feats", "best_cfg", "TRAIN_YEAR", "TEST_YEAR", "log", "SITES"]
