"""Etapa 9 - Figuras de resultados (results/figs)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import FIGS, RES, STATE, log  # noqa: E402
from labels import GREEN  # noqa: E402
from s08_eval import read, with_clim  # noqa: E402

MAIN = ["Bclim", "B1", "B1c", "lgb_best", "lgb_bin", "mos_lin", "mos_lgb", "lgb_preft", "lgb_synth",
        "lgb_NOLOCAL", "lstm"]
COL = {"Bclim": "#9e9e9e", "B1": "#e53935", "B1c": "#fb8c00", "lgb_best": "#1e88e5", "lgb_bin": "#3949ab",
       "mos_lin": "#8e24aa", "mos_lgb": "#43a047", "lgb_preft": "#00acc1", "lgb_synth": "#6d4c41",
       "lgb_NOLOCAL": "#90caf9", "B0": "#bdbdbd", "rep_xgb": "#000000", "lstm": "#d81b60"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    H = pd.read_csv(RES / "m_hourly.csv")
    W = pd.read_csv(RES / "m_windows.csv")
    clim = read("holdout", "Bclim")
    avail = [m for m in MAIN if (RES / "preds" / f"holdout__{m}.parquet").exists()]

    # f03 ablação
    cfg = json.loads((STATE / "best_cfg.json").read_text())
    ab = pd.Series(cfg["oof_brier"])
    hb = H[(H.exp == "holdout") & (H.band == "1-72") & H.model.str.startswith("lgb_G")].set_index("model")
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].bar(ab.index, ab.values, color=["#1e88e5" if k == cfg["set"] else "#90a4ae" for k in ab.index])
    axs[0].set_ylim(ab.min() * 0.97, ab.max() * 1.01)
    axs[0].set_title("Brier multiclasse na CV espaço-temporal 2024 (menor = melhor)")
    axs[0].tick_params(axis="x", rotation=30)
    v = hb.reindex([f"lgb_{k}" for k in ab.index if k != "NOLOCAL"] + ["lgb_NOLOCAL"])
    axs[1].bar([i.replace("lgb_", "") for i in v.index], v.BSS_verde, color="#43a047")
    axs[1].set_title("BSS do verde no teste 2025 (maior = melhor)")
    axs[1].tick_params(axis="x", rotation=30)
    save(fig, "f03_ablacao.png")

    # f04 habilidade por horizonte
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    for m in avail:
        df = with_clim(read("holdout", m), clim)
        df["hb"] = ((df.h - 1) // 6) * 6 + 3
        g = (df.y == GREEN).astype(float)
        df["bg"], df["bgc"] = (df.p0 - g) ** 2, (df.c0 - g) ** 2
        s = df.groupby("hb")[["bg", "bgc"]].mean()
        axs[0].plot(s.index, 1 - s.bg / s.bgc, "-o", ms=3, label=m, color=COL.get(m))
        if not np.isin(df.p0.values, [0, 1]).all():
            from sklearn.metrics import roc_auc_score
            a = df.groupby("hb").apply(lambda x: roc_auc_score(x.y == GREEN, x.p0))
            axs[1].plot(a.index, a.values, "-o", ms=3, label=m, color=COL.get(m))
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set(xlabel="horizonte (h)", ylabel="BSS do verde vs. climatologia", title="Habilidade por horizonte (teste 2025)")
    axs[1].set(xlabel="horizonte (h)", ylabel="AUC-ROC do verde", title="Discriminação por horizonte")
    for x in (24, 48):
        axs[0].axvline(x, color="#ccc", ls=":")
        axs[1].axvline(x, color="#ccc", ls=":")
    axs[0].legend(fontsize=8, ncol=2)
    save(fig, "f04_horizonte.png")

    # f05 confiabilidade
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    bins = np.linspace(0, 1, 11)
    for m in avail:
        df = read("holdout", m)
        if np.isin(df.p0.values, [0, 1]).all():
            continue
        b = np.clip(np.digitize(df.p0, bins) - 1, 0, 9)
        r = pd.DataFrame({"b": b, "p": df.p0, "o": df.y == GREEN}).groupby("b").agg(p=("p", "mean"), o=("o", "mean"), n=("o", "size"))
        r = r[r.n > 200]
        ax.plot(r.p, r.o, "-o", ms=3, label=m, color=COL.get(m))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="P(verde) prevista", ylabel="frequência observada", title="Diagrama de confiabilidade (teste 2025)")
    ax.legend(fontsize=8)
    save(fig, "f05_confiabilidade.png")

    # f06 janelas
    w = W[(W.exp == "holdout") & (W.dec == "p_f1") & W.model.isin(avail)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, k in zip(axs, ("POD", "FAR", "CSI")):
        p = w.pivot(index="model", columns="H", values=k).reindex(avail)
        p.plot.bar(ax=ax, color=["#90caf9", "#1565c0"], width=0.75)
        ax.set_title({"POD": "Janelas detectadas (POD)", "FAR": "Falsos alarmes (FAR)", "CSI": "Índice crítico (CSI)"}[k])
        ax.tick_params(axis="x", rotation=45)
        ax.legend(title="horas", fontsize=8)
    save(fig, "f06_janelas.png")

    # f07 qualidade das horas recomendadas
    w72 = w[w.H == 72].set_index("model").reindex(avail)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(w72.index, w72["%recom_verde"], color="#43a047", label="verde")
    ax.bar(w72.index, 100 - w72["%recom_verde"] - w72["%recom_vermelho"], bottom=w72["%recom_verde"], color="#fdd835", label="amarelo")
    ax.bar(w72.index, w72["%recom_vermelho"], bottom=100 - w72["%recom_vermelho"], color="#e53935", label="vermelho")
    for i, n in enumerate(w72.horas_recom):
        ax.text(i, 101, f"{int(n)} h", ha="center", fontsize=7)
    ax.set(ylabel="% das horas recomendadas (72 h)", title="Condição observada nas horas recomendadas para aplicar")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    save(fig, "f07_horas_recomendadas.png")

    # f08 validação espacial
    S = pd.read_csv(RES / "m_sites.csv")
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, sch in zip(axs, ("loso", "lro")):
        d = S[S.exp == sch]
        piv = d.pivot(index="site", columns="model", values="BSS_verde")
        order = piv.mean().sort_values().index
        for i, m in enumerate(order):
            ax.scatter(piv[m], np.full(len(piv), i) + np.random.uniform(-0.15, 0.15, len(piv)), s=14, color=COL.get(m, "#555"))
            ax.plot(piv[m].median(), i, "k|", ms=14, mew=2)
        ax.set_yticks(range(len(order)), order)
        ax.axvline(0, color="k", lw=0.6)
        ax.set(xlabel="BSS do verde por local (teste 2025)",
               title={"loso": "Deixa um local de fora", "lro": "Deixa a região de fora (+100 km)"}[sch])
    save(fig, "f08_espacial.png")

    # f09 importância (SHAP)
    p = RES / "shap_lgb_best_verde.csv"
    if p.exists():
        sh = pd.read_csv(p, index_col=0).iloc[:20, 0][::-1]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.barh(sh.index, sh.values, color="#1e88e5")
        ax.set(xlabel="|SHAP| médio (classe verde)", title="Variáveis mais importantes — lgb_best")
        save(fig, "f09_shap.png")

    # f10 exemplo de previsão
    best = json.loads((RES / "best_model.json").read_text())["best_model_loso"]
    ex = read("holdout", best)
    b1 = read("holdout", "B1")
    site_ex = "medianeira" if "medianeira" in set(ex.site) else ex.site.iloc[0]
    cand = ex[(ex.site == site_ex) & (ex.I.dt.hour == 6)]
    gs = cand.groupby("I").apply(lambda g: (g.y == GREEN).sum())
    I0 = gs[gs.between(8, 20)].index[len(gs[gs.between(8, 20)]) // 2] if (gs.between(8, 20)).any() else gs.idxmax()
    e = cand[cand.I == I0].sort_values("h")
    eb = b1[(b1.site == site_ex) & (b1.I == I0)].sort_values("h")
    fig, ax = plt.subplots(figsize=(13, 3.8))
    cm = {0: "#43a047", 1: "#fdd835", 2: "#e53935"}
    ax.bar(e.h, 0.15, bottom=-0.25, color=[cm[c] for c in e.y], width=1)
    ax.bar(eb.h, 0.15, bottom=-0.45, color=[cm[int(c)] for c in np.argmax(eb[["p0", "p1", "p2"]].values, 1)], width=1)
    ax.plot(e.h, e.p0, color=COL.get(best, "#1e88e5"), lw=2, label=f"P(verde) — {best}")
    ax.axhline(json.loads((STATE / f"thr__{best}.json").read_text()).get("p_f1", 0.5), color="#1e88e5", ls="--", lw=0.8, label="limiar p*")
    ax.set_yticks([-0.175, -0.375, 0, 0.5, 1], ["observado", "regra na NWP (B1)", "0", "0,5", "1"])
    ax.set(xlabel=f"horas após a emissão ({I0:%d/%m/%Y %H h}, {site_ex})", xlim=(0.5, 72.5))
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "f10_exemplo.png")
    log("ok")
