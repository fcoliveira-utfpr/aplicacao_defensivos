"""Critérios do semáforo (Quadro 4 da qualificação) e variáveis derivadas."""
import numpy as np
import pandas as pd

GREEN, YELLOW, RED = 0, 1, 2
RAIN_MM = 0.2  # "hora com chuva" (mm/h); 0,2 reproduz os 10,8 % verdes de Paranaguá do original
U10_TO_U2 = 4.87 / np.log(67.8 * 10 - 5.42)  # FAO-56, z = 10 m  (~0.748)


def wet_bulb_stull(t, rh):
    rh = np.clip(rh, 5, 100)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh)
            - np.arctan(rh - 1.676331) + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh)
            - 4.686035)


def delta_t(t, rh):
    return t - wet_bulb_stull(t, rh)


def vpd(t, rh):
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    return es * (1 - rh / 100)


def _band(x, green, yellow):
    """green/yellow: listas de intervalos [lo, hi). Fora deles = vermelho."""
    c = np.full(x.shape, RED, dtype=np.int8)
    for lo, hi in yellow:
        c[(x >= lo) & (x < hi)] = YELLOW
    for lo, hi in green:
        c[(x >= lo) & (x <= hi)] = GREEN
    c[np.isnan(x)] = -1
    return c


def classify_vars(t, rh, u2, rain_now_or_next, rain_near):
    """Classe por hora. Vetores numpy alinhados.
    rain_now_or_next: chuva na hora t ou t+1 (vermelho)
    rain_near: chuva em t+2..t+4 ou t-2..t-1 (amarelo)
    Retorna (classe, dict de classes por critério)."""
    dt = delta_t(t, rh)
    parts = {
        "vento": _band(u2, [(3.2, 6.5)], [(3.0, 3.2), (6.5, 10.0)]),
        "ur":    _band(rh, [(60, 1000)], [(55, 60)]),
        "temp":  _band(t, [(-100, 28)], [(28, 30)]),
        "dt":    _band(dt, [(2, 8)], [(8, 10)]),
    }
    rain = np.where(rain_now_or_next, RED, np.where(rain_near, YELLOW, GREEN)).astype(np.int8)
    parts["chuva"] = rain
    stack = np.vstack(list(parts.values()))
    cls = stack.max(axis=0)
    cls[(stack == -1).any(axis=0)] = -1
    return cls, parts


def rain_flags(p, thr=RAIN_MM):
    """p: série horária de precipitação (pd.Series, índice contínuo)."""
    r = (p >= thr).astype(float)
    r[p.isna()] = np.nan
    now_next = pd.concat([r, r.shift(-1)], axis=1).max(axis=1) > 0
    near = pd.concat([r.shift(-k) for k in (2, 3, 4)] + [r.shift(k) for k in (1, 2)], axis=1).max(axis=1) > 0
    return now_next.values, near.values


def label_frame(df, t="temperature_2m", rh="relative_humidity_2m", u10="wind_speed_10m",
                p="precipitation"):
    """Rotula um DataFrame horário contínuo (ERA5 ou previsão)."""
    u2 = df[u10].values * U10_TO_U2
    nn, near = rain_flags(df[p])
    cls, parts = classify_vars(df[t].values, df[rh].values, u2, nn, near)
    return cls, parts


def windows(cls_seq, min_len=2):
    """Lista de janelas (ini, fim_exclusivo) com >= min_len horas verdes seguidas."""
    out, start = [], None
    for i, c in enumerate(list(cls_seq) + [99]):
        if c == GREEN and start is None:
            start = i
        elif c != GREEN and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out
