"""Etapa 2 - Climatologia das janelas de aplicação por local (ERA5 2015-2025) + figuras."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import FIGS, RES, log  # noqa: E402
from features import load_obs  # noqa: E402
from labels import GREEN, RED, YELLOW, windows  # noqa: E402
from sites import SITES  # noqa: E402

MESES = "J F M A M J J A S O N D".split()


def resumo(site, d):
    d = d[d.cls >= 0]
    row = {"local": site, "uf": SITES[site][2]}
    row["%verde"] = 100 * (d.cls == GREEN).mean()
    row["%amarelo"] = 100 * (d.cls == YELLOW).mean()
    row["%vermelho"] = 100 * (d.cls == RED).mean()
    nw, dur, dias_com = [], [], 0
    for _, g in d.groupby(d.index.date):
        w = windows(g.cls.values)
        nw.append(len(w))
        dur += [b - a for a, b in w]
        dias_com += len(w) > 0
    row["janelas/dia"] = np.mean(nw)
    row["dur_media_h"] = np.mean(dur) if dur else np.nan
    row["%dias_c_janela"] = 100 * dias_com / len(nw)
    mens = d.groupby(d.index.month).cls.apply(lambda s: 100 * (s == GREEN).mean())
    row["melhor_mes"], row["%verde_melhor_mes"] = int(mens.idxmax()), mens.max()
    row["pior_mes"], row["%verde_pior_mes"] = int(mens.idxmin()), mens.min()
    # impedimentos: % das horas em que cada critério está vermelho
    row["imp_vento_fraco"] = 100 * ((d.c_vento == RED) & (d.U2 < 3.0)).mean()
    row["imp_vento_forte"] = 100 * ((d.c_vento == RED) & (d.U2 > 10)).mean()
    row["imp_dT_baixo"] = 100 * ((d.c_dt == RED) & (d.DT < 2)).mean()
    row["imp_dT_alto"] = 100 * ((d.c_dt == RED) & (d.DT > 10)).mean()
    row["imp_chuva"] = 100 * (d.c_chuva == RED).mean()
    row["imp_temp"] = 100 * (d.c_temp == RED).mean()
    row["imp_ur"] = 100 * (d.c_ur == RED).mean()
    mh = d.groupby([d.index.month, d.index.hour]).cls.apply(lambda s: 100 * (s == GREEN).mean()).unstack()
    return row, mens, mh


if __name__ == "__main__":
    rows, mensal, heat = [], {}, {}
    for s in SITES:
        log(f"climatologia {s}")
        o = load_obs(s)
        r, m, mh = resumo(s, o)
        rows.append(r)
        mensal[s], heat[s] = m, mh
    t = pd.DataFrame(rows).set_index("local")
    t.round(2).to_csv(RES / "t1_climatologia.csv")
    pd.DataFrame(mensal).round(2).to_csv(RES / "t1_verde_mensal.csv")
    print(t.round(1).to_string())

    # figura 1: heatmaps mês x hora
    fig, axs = plt.subplots(3, 4, figsize=(16, 10), sharex=True, sharey=True)
    vmax = max(h.values.max() for h in heat.values())
    for ax, (s, h) in zip(axs.flat, heat.items()):
        im = ax.imshow(h.values, aspect="auto", cmap="Greens", vmin=0, vmax=vmax, origin="upper")
        ax.set_title(f"{s} ({SITES[s][2]}) — {t.loc[s, '%verde']:.1f}% verde", fontsize=10)
        ax.set_yticks(range(12), MESES)
        ax.set_xticks(range(0, 24, 3))
    for ax in axs[-1]:
        ax.set_xlabel("hora local")
    fig.colorbar(im, ax=axs, shrink=0.6, label="% de horas verdes")
    fig.suptitle("Horas aptas à pulverização por mês e hora (ERA5 2015–2025, regra do Quadro 4)")
    fig.savefig(FIGS / "f01_clim_heatmap.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # figura 2: % verde, janelas/dia e impedimentos
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    tt = t.sort_values("%verde")
    axs[0].barh(tt.index, tt["%verde"], color="#2e7d32")
    for i, (v, w) in enumerate(zip(tt["%verde"], tt["janelas/dia"])):
        axs[0].text(v + 0.3, i, f"{w:.2f} jan/dia", va="center", fontsize=8)
    axs[0].set_xlabel("% de horas verdes")
    imp = tt[[c for c in tt.columns if c.startswith("imp_")]]
    imp.columns = [c[4:] for c in imp.columns]
    imp.plot.barh(ax=axs[1], stacked=False, width=0.8)
    axs[1].set_xlabel("% das horas com o critério vermelho")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "f02_clim_resumo.png", dpi=130)
    plt.close(fig)
    log("ok")
