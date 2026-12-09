"""Montagem dos pares (emissão I, horizonte h) -> hora-alvo t = I + h.

Condição operacional: no instante I o usuário dispõe de
  - T e UR medidas no local (aqui: ERA5 no ponto; fase INMET: estação);
  - previsão numérica (NWP) para 72 h;
Vento e chuva NÃO são medidos: vêm só da NWP.

Lead estrito: para o horizonte h usa-se a coluna previous_dayN com
N = min(3, ceil((h + 4) / 24)), de modo que a janela de chuva t-2..t+4
venha de rodada já disponível em I (vazamento máximo de 4 h para h > 68).

Grupos de variáveis (cumulativos nas ablações):
  G0 bruto     : h, calendário, lat/lon/elev, T e UR medidas em I, NWP em t (T, UR, U2, rajada, chuva, nuvem, chuva t-2..t+4)
  G1 físico    : es, ea, DPV, ΔT, Td, T-Td, umidade absoluta (medidos e previstos); margens aos limiares; classes por critério
  G2 temporal  : médias móveis/amplitudes/tendências de T, UR, ΔT medidos (<= I); chuva prevista passada (24/72 h), horas sem chuva
  G3 erro local: medido - NWP em I e média 24 h
  G4 NWP deriv.: mín/máx do vento e chuva em t-6..t+4, amplitude prevista, elevação solar, índice de inversão
  G5 multi-NWP : ECMWF IFS e GFS (T, UR, U2, chuva, ΔT) e dispersão entre modelos
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
import warnings
warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, ISSUE_HOURS  # noqa: E402
from labels import GREEN, U10_TO_U2, delta_t, rain_flags, classify_vars, vpd  # noqa: E402
from sites import SITES  # noqa: E402

FV = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_gusts_10m",
      "precipitation", "cloud_cover"]


def lead_for(h):
    return int(min(3, np.ceil((h + 4) / 24)))


def es_(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def dewpoint(t, rh):
    a, b = 17.27, 237.3
    g = np.log(np.clip(rh, 1, 100) / 100) + a * t / (b + t)
    return b * g / (a - g)


def solar_elev(times, lat, lon):
    """Elevação solar aproximada (graus). times em hora local UTC-3."""
    utc = times + pd.Timedelta(hours=3)
    doy = utc.dayofyear.values
    hr = utc.hour.values + utc.minute.values / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    tst = hr * 60 + eqt + 4 * lon
    ha = np.deg2rad(tst / 4 - 180)
    la = np.deg2rad(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    return np.rad2deg(np.arcsin(np.clip(cz, -1, 1)))


def elevations():
    p = DATA / "elev.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ---------------------------------------------------------------- observação
def load_obs(site):
    df = pd.read_parquet(DATA / "era5" / f"{site}.parquet").set_index("time")
    df = df[~df.index.duplicated()].asfreq("h")
    o = pd.DataFrame(index=df.index)
    o["T"] = df.temperature_2m
    o["RH"] = df.relative_humidity_2m
    o["U2"] = df.wind_speed_10m * U10_TO_U2
    o["P"] = df.precipitation
    nn, near = rain_flags(o.P)
    cls, parts = classify_vars(o["T"].values, o.RH.values, o.U2.values, nn, near)
    o["cls"] = cls
    for k, v in parts.items():
        o[f"c_{k}"] = v
    o["rain_red"], o["rain_yel"] = nn.astype(float), near.astype(float)
    # --- G1 físico (medido)
    o["DT"] = delta_t(o["T"], o.RH)
    o["es"] = es_(o["T"])
    o["ea"] = o.es * o.RH / 100
    o["VPD"] = o.es - o.ea
    o["Td"] = dewpoint(o["T"], o.RH)
    o["dep"] = o["T"] - o.Td
    o["AH"] = 2165 * o.ea / (o["T"] + 273.15)  # g/m3
    # --- G2 temporal (medido, só passado)
    for w in (3, 6, 12, 24):
        for v in ("T", "RH", "DT"):
            o[f"m{w}_{v}"] = o[v].rolling(w, min_periods=1).mean()
    o["amp24_T"] = o["T"].rolling(24, min_periods=12).max() - o["T"].rolling(24, min_periods=12).min()
    o["amp24_RH"] = o.RH.rolling(24, min_periods=12).max() - o.RH.rolling(24, min_periods=12).min()
    for v in ("T", "RH", "DT"):
        o[f"d1_{v}"] = o[v] - o[v].shift(1)
        o[f"d3_{v}"] = o[v] - o[v].shift(3)
    # --- extras usados só na réplica do original (ele usou vento/chuva observados do ERA5)
    for lag in (1, 3, 6, 12, 24):
        for v in ("T", "RH", "U2", "P"):
            o[f"lag{lag}_{v}"] = o[v].shift(lag)
    o["green"] = (o.cls == GREEN).astype(float)
    return o


OBS_G0 = ["T", "RH"]
OBS_G1 = ["DT", "es", "ea", "VPD", "Td", "dep", "AH"]
OBS_G2 = ([f"m{w}_{v}" for w in (3, 6, 12, 24) for v in ("T", "RH", "DT")]
          + ["amp24_T", "amp24_RH"] + [f"d{k}_{v}" for k in (1, 3) for v in ("T", "RH", "DT")])
OBS_ORIG = ["T", "RH", "U2", "P", "DT", "VPD"] + [f"lag{l}_{v}" for l in (1, 3, 6, 12, 24)
                                                  for v in ("T", "RH", "U2", "P")] + ["d3_T", "d3_RH"]


def clim_table(obs, years):
    d = obs[obs.index.year.isin(years) & (obs.cls >= 0)]
    tab = pd.crosstab([d.index.month, d.index.hour], d.cls, normalize="index")
    tab = tab.reindex(columns=[0, 1, 2], fill_value=0.0)
    tab.index.names = ["m", "hr"]
    return tab


# ---------------------------------------------------------------- previsão
def fcst_block(T, RH, U10, G, P, CC, index, lat, lon):
    f = pd.DataFrame(index=index)
    f["fT"], f["fRH"] = T, np.clip(RH, 1, 100)
    f["fU2"] = np.asarray(U10) * U10_TO_U2
    f["fG"], f["fP"], f["fCC"] = G, P, CC
    P_s = pd.Series(np.asarray(P, float), index=index)
    nn, near = rain_flags(P_s)
    cls, parts = classify_vars(f.fT.values, f.fRH.values, f.fU2.values, nn, near)
    f["fcls"] = cls
    for k, v in parts.items():
        f[f"fc_{k}"] = v
    f["fPwin"] = sum(P_s.shift(-k) for k in range(-2, 5))
    # G1 previsto
    f["fDT"] = delta_t(f.fT, f.fRH)
    f["fVPD"] = vpd(f.fT, f.fRH)
    f["fTd"] = dewpoint(f.fT, f.fRH)
    f["fdep"] = f.fT - f.fTd
    f["mg_dt_lo"], f["mg_dt_hi"] = f.fDT - 2, 8 - f.fDT
    f["mg_rh"], f["mg_t"] = f.fRH - 60, 28 - f.fT
    f["mg_u_lo"], f["mg_u_hi"] = f.fU2 - 3.2, 6.5 - f.fU2
    # G4 derivados (janela t-6..t+4)
    u = f.fU2
    win = lambda s, fn: pd.concat([s.shift(-k) for k in range(-6, 5)], axis=1).agg(fn, axis=1)  # noqa: E731
    f["fU2_min"], f["fU2_max"] = win(u, "min"), win(u, "max")
    f["fT_amp"] = win(f.fT, "max") - win(f.fT, "min")
    f["fRH_max"] = win(f.fRH, "max")
    f["fCC_mean"] = win(f.fCC, "mean")
    f["sol_elev"] = solar_elev(index, lat, lon)
    night = (f.sol_elev < 5).astype(float)
    f["inv_idx"] = night * (f.fCC < 30) * (f.fU2 < 3.2) * (1 + f.fT_amp / 10)
    # chuva prevista passada (para usar no instante I)
    f["fP24_past"] = P_s.rolling(24, min_periods=1).sum()
    f["fP72_past"] = P_s.rolling(72, min_periods=1).sum()
    wet = (P_s >= 0.2)
    grp = wet.cumsum()
    f["h_since_rain"] = np.minimum(wet.groupby(grp).cumcount().where(~wet, 0), 72)
    return f.astype({c: "float32" for c in f.columns if f[c].dtype == "float64"})


def load_fcst_real(site, model="best_match"):
    lat, lon, _ = SITES[site]
    df = pd.read_parquet(DATA / "fcst" / f"{site}__{model}.parquet").set_index("time")
    df = df[~df.index.duplicated()].asfreq("h")
    out = {}
    for d in (1, 2, 3):
        cols = [f"{v}_previous_day{d}" for v in FV]
        vals = [df[c].values if c in df else np.full(len(df), np.nan) for c in cols]
        out[d] = fcst_block(*vals, index=df.index, lat=lat, lon=lon)
    return out


def calibrate_noise(obs, fc_real):
    pars = {}
    for d, f in fc_real.items():
        j = f[["fT", "fRH", "fU2", "fP"]].join(obs[["T", "RH", "U2", "P"]], how="inner").dropna()
        e = {"T": j.fT - j["T"], "RH": j.fRH - j.RH, "U2": j.fU2 - j.U2}
        pars[d] = {k: (float(v.mean()), float(v.std()), float(v.autocorr(1))) for k, v in e.items()}
        pars[d]["Pscale"] = float(np.log((j.fP + 0.1) / (j.P + 0.1)).std())
    return pars


def make_fcst_sint(obs, pars, rng, site, keep_bias=False):
    """ERA5 + ruído AR(1) (réplica do trabalho original: ruído de média zero)."""
    lat, lon, _ = SITES[site]
    n = len(obs)

    def ar1(mu, sd, rho):
        a = np.sqrt(max(1 - rho ** 2, 1e-6))
        x = lfilter([a], [1, -rho], rng.standard_normal(n))
        return (mu if keep_bias else 0.0) + sd * x

    out = {}
    for d, p in pars.items():
        T = obs["T"].values + ar1(*p["T"])
        RH = np.clip(obs.RH.values + ar1(*p["RH"]), 5, 100)
        U2 = np.clip(obs.U2.values + ar1(*p["U2"]), 0, None)
        P = np.clip((obs.P.values + 0.1) * np.exp(p["Pscale"] * ar1(0, 1, 0.8)) - 0.1, 0, None)
        G = U2 / U10_TO_U2 * 1.6
        CC = np.full(n, np.nan)
        out[d] = fcst_block(T, RH, U2 / U10_TO_U2, G, P, CC, obs.index, lat, lon)
    return out


FC_G0 = ["fT", "fRH", "fU2", "fG", "fP", "fCC", "fPwin", "fcls"]
FC_G1 = ["fDT", "fVPD", "fTd", "fdep", "mg_dt_lo", "mg_dt_hi", "mg_rh", "mg_t", "mg_u_lo", "mg_u_hi",
         "fc_vento", "fc_ur", "fc_temp", "fc_dt", "fc_chuva"]
FC_G4 = ["fU2_min", "fU2_max", "fT_amp", "fRH_max", "fCC_mean", "sol_elev", "inv_idx"]
FC_PAST = ["fP24_past", "fP72_past", "h_since_rain"]  # avaliados em I (G2)
MM_VARS = ["fT", "fRH", "fU2", "fP", "fPwin", "fDT"]


# ---------------------------------------------------------------- pares
def build_pairs(site, obs, fc, issues, horizons=range(1, 73), clim=None, extra_fc=None, orig=False):
    lat, lon, _ = SITES[site]
    elev = elevations().get(site, np.nan)
    obs_cols = OBS_G0 + OBS_G1 + OBS_G2 + (OBS_ORIG if orig else [])
    obs_cols = list(dict.fromkeys(obs_cols))
    oI = obs[obs_cols].reindex(issues).reset_index(drop=True)
    oI.columns = [f"o_{c}" for c in oI.columns]
    oI["o_cls_I"] = obs.cls.reindex(issues).values  # só para B0/réplica
    # erro local recente (G3): NWP lead-1 vs medido nas 24 h até I
    e24 = {}
    f1 = fc[1]
    for v, fv in (("T", "fT"), ("RH", "fRH"), ("DT", "fDT")):
        err = (f1[fv] - obs[v]).rolling(24, min_periods=6).mean()
        e24[f"bias24_{v}"] = err.reindex(issues).values
    past = f1[FC_PAST].reindex(issues).reset_index(drop=True)
    tgt_cols = ["T", "RH", "U2", "P", "rain_red", "rain_yel", "cls"]
    rows = []
    for h in horizons:
        d = lead_for(h)
        t = issues + pd.Timedelta(hours=h)
        X = pd.DataFrame({"I": issues, "t": t, "h": np.int16(h), "lead": np.int8(d)})
        F = fc[d][FC_G0 + FC_G1 + FC_G4].reindex(t).reset_index(drop=True)
        FI = fc[d][["fT", "fRH", "fDT"]].reindex(issues).values
        parts = [X, F, oI, past]
        G3 = pd.DataFrame({"bias_T": FI[:, 0] - oI["o_T"].values,
                           "bias_RH": FI[:, 1] - oI["o_RH"].values,
                           "bias_DT": FI[:, 2] - oI["o_DT"].values, **e24})
        parts.append(G3)
        if extra_fc:
            mm = []
            for name, fcm in extra_fc.items():
                Fm = fcm[d][MM_VARS].reindex(t).reset_index(drop=True)
                Fm.columns = [f"{c}_{name}" for c in MM_VARS]
                mm.append(Fm)
            M = pd.concat(mm, axis=1)
            for v in ("fT", "fRH", "fU2", "fDT"):
                allv = np.column_stack([F[v].values] + [M[f"{v}_{n}"].values for n in extra_fc])
                M[f"{v}_sd"] = np.nanstd(allv, axis=1)
                M[f"{v}_mm"] = np.nanmean(allv, axis=1)
            parts.append(M)
        k = int(np.ceil(h / 24))
        Y = obs[tgt_cols].reindex(t).reset_index(drop=True)
        Y.columns = [f"y_{c}" for c in tgt_cols]
        parts.append(Y)
        P = pd.DataFrame({"pers_cls": obs.cls.reindex(t - pd.Timedelta(hours=24 * k)).values})
        parts.append(P)
        rows.append(pd.concat(parts, axis=1))
    X = pd.concat(rows, ignore_index=True)
    X.insert(0, "site", site)
    hr, doy = X.t.dt.hour, X.t.dt.dayofyear
    X["hr"] = hr.astype("int8")
    X["sin_h"], X["cos_h"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    X["sin_d"], X["cos_d"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    X["lat"], X["lon"], X["elev"] = lat, lon, elev
    if clim is not None:
        c = clim.reindex(pd.MultiIndex.from_arrays([X.t.dt.month, hr])).values
        X["clim_g"], X["clim_y"], X["clim_r"] = c[:, 0], c[:, 1], c[:, 2]
    X = X[(X.y_cls >= 0) & (X.fcls >= 0)].reset_index(drop=True)
    X["y"] = X.pop("y_cls").astype("int8")
    f64 = X.select_dtypes("float64").columns
    X[f64] = X[f64].astype("float32")
    return X


def issue_times(start, end, hours=ISSUE_HOURS):
    days = pd.date_range(start, end, freq="D")
    return pd.DatetimeIndex(sorted(dd + pd.Timedelta(hours=hh) for dd in days for hh in hours))


# ---------------------------------------------------------------- conjuntos de variáveis
BASE = ["h", "lead", "sin_h", "cos_h", "sin_d", "cos_d", "lat", "lon", "elev"]
G = {
    "G0": BASE + ["o_T", "o_RH"] + FC_G0,
    "G1": [f"o_{c}" for c in OBS_G1] + FC_G1,
    "G2": [f"o_{c}" for c in OBS_G2] + FC_PAST,
    "G3": ["bias_T", "bias_RH", "bias_DT", "bias24_T", "bias24_RH", "bias24_DT"],
    "G4": FC_G4 + ["clim_g", "clim_y", "clim_r"],
}
MM_NAMES = ["ecmwf", "gfs"]
G["G5"] = ([f"{c}_{n}" for n in MM_NAMES for c in MM_VARS]
           + [f"{v}_{s}" for v in ("fT", "fRH", "fU2", "fDT") for s in ("sd", "mm")])
LOCAL = ["o_T", "o_RH"] + G["G1"][:7] + G["G2"][:-3] + G["G3"]  # tudo que depende de T/UR medidos


def feature_set(name):
    """'G0', 'G01', 'G012', ..., 'G012345', 'ORIG', 'NOLOCAL'."""
    if name == "ORIG":
        return (BASE + ["o_T", "o_RH"] + FC_G0 + ["fDT", "fVPD"]
                + [f"o_{c}" for c in OBS_ORIG if c not in ("T", "RH")])
    if name == "NOLOCAL":
        return [c for c in feature_set("G012345") if c not in LOCAL]
    cols = []
    for ch in name[1:]:
        cols += G[f"G{ch}"]
    return list(dict.fromkeys(cols))
