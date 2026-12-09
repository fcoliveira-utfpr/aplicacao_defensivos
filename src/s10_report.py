"""Etapa 10 - Relatório técnico (results/relatorio_tecnico.md e .html, com figuras embutidas).
A seção 'Discussão' é preenchida a partir de results/discussao.md, se existir
(escrita após a leitura dos resultados)."""
import base64
import json
import re
import sys
import time
from pathlib import Path

import markdown
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import BUFFER_KM, FIGS, PURGE_DAYS, RES, STATE, log  # noqa: E402
from sites import SITES  # noqa: E402

NOMES = {
    "B0": "B0 Persistência", "Bclim": "Bclim Climatologia (mês × hora)", "B1": "B1 Regra na NWP bruta",
    "B1c": "B1c Regra na NWP corrigida (MOS linear)", "lgb_best": "LightGBM multiclasse (melhor conjunto, ajustado)",
    "lgb_bin": "LightGBM binário P(verde)", "mos_lin": "MOS linear + cenários + regra",
    "mos_lgb": "MOS LightGBM + cenários + regra", "lgb_synth": "LightGBM treinado só com ERA5+ruído",
    "lgb_preft": "LightGBM pré-treino ERA5+ruído + ajuste fino real", "lgb_NOLOCAL": "LightGBM sem T/UR medidas",
    "lstm": "LSTM bidirecional sobre a trajetória de 72 h",
    "rep_xgb": "Réplica do original (XGBoost, Paranaguá, ERA5+ruído)",
}


def tab(df, cols=None, fmt=3):
    d = df if cols is None else df[[c for c in cols if c in df.columns]]
    return d.round(fmt).to_markdown(index=False)


def fig(name, cap):
    return f"\n![{cap}](figs/{name})\n\n*{cap}*\n" if (FIGS / name).exists() else ""


if __name__ == "__main__":
    H = pd.read_csv(RES / "m_hourly.csv")
    W = pd.read_csv(RES / "m_windows.csv")
    B = pd.read_csv(RES / "m_bootstrap.csv")
    DM = pd.read_csv(RES / "m_dm.csv")
    try:
        WX = pd.read_csv(RES / "m_wilcoxon.csv")
    except pd.errors.EmptyDataError:
        WX = pd.DataFrame({"obs": ["sem locais suficientes"]})
    C = pd.read_csv(RES / "t1_climatologia.csv")
    cfg = json.loads((STATE / "best_cfg.json").read_text())
    best = json.loads((RES / "best_model.json").read_text())
    disc = (RES / "discussao.md").read_text() if (RES / "discussao.md").exists() else \
        "_(a preencher após a leitura dos resultados)_"

    h72 = H[(H.exp == "holdout") & (H.band == "1-72")].copy()
    h72["modelo"] = h72.model.map(NOMES).fillna(h72.model)
    main = h72[~h72.model.str.startswith("lgb_G")].sort_values("BSS_verde", ascending=False)
    abl = h72[h72.model.str.startswith("lgb_G") | (h72.model == "lgb_NOLOCAL")]
    hb = H[(H.exp == "holdout") & H.model.isin(main.model) & H.band.isin(["1-24", "25-48", "49-72"])]
    hb_p = hb.pivot(index="model", columns="band", values="BSS_verde").round(3).reset_index()
    w = W[(W.exp == "holdout")].copy()
    w["modelo"] = w.model.map(NOMES).fillna(w.model)
    rep = H[(H.exp == "rep_2024_2025")]
    par = H[(H.exp == "holdout_paranagua") & (H.band == "1-72")]
    sp = H[H.exp.isin(["loso_all", "lro_all"]) & (H.band == "1-72")]
    spw = W[W.exp.isin(["loso_all", "lro_all"]) & (W.H == 72)]

    md = f"""# Previsão de janelas de pulverização (48 h e 72 h) com aprendizado de máquina
## Relatório técnico — testes de método sobre a proposta HDS

*Gerado automaticamente em {time.strftime('%d/%m/%Y %H:%M')} a partir de `run_all.sh`.*

## 1. Objetivo

Avaliar formulações de aprendizado de máquina para prever, a partir de um instante qualquer, a classe
do semáforo de pulverização (regra do Quadro 4 da qualificação: vento, UR, T, ΔT e chuva) em cada hora
das próximas 72 h e, a partir dela, as janelas de aplicação (≥ 2 h verdes consecutivas) em 0–48 h e
0–72 h. **Condição operacional:** no momento da decisão o usuário dispõe apenas de **T e UR medidas no
local** (últimas 24 h) e da **previsão numérica do tempo (NWP)**; vento e chuva vêm só da NWP. Exige-se que o
modelo funcione em **local e período não vistos no treino**.

## 2. Dados

- **Locais ({len(SITES)}):** {", ".join(f"{k} ({v[2]})" for k, v in SITES.items())}.
- **Verdade (rótulo) e "medição local":** reanálise ERA5 horária (Open-Meteo), 2015–2025; vento 10 m → 2 m pelo
  perfil logarítmico da FAO-56; ΔT por Stull (2011); chuva ≥ 0,2 mm/h (reproduz os 10,8 % de horas verdes de Paranaguá do original).
- **Previsões reais:** Open-Meteo *Previous Runs* (best_match, ECMWF IFS 0,25°, GFS), 22/01/2024–31/12/2025.
  Para o horizonte h usa-se apenas a rodada disponível na emissão (`previous_day = ceil((h+4)/24)`).
- **Previsão sintética:** ERA5 + ruído AR(1) de média zero calibrado nos erros reais de 2024 (réplica do método original).
- **Emissões:** 00, 06, 12 e 18 h; 72 horizontes por emissão (50 % das emissões usadas no treino).

### 2.1 Climatologia das janelas (ERA5 2015–2025)

{tab(C, ["local", "uf", "%verde", "%amarelo", "%vermelho", "janelas/dia", "dur_media_h", "%dias_c_janela", "melhor_mes", "pior_mes"], 2)}
{fig("f01_clim_heatmap.png", "Figura 1 – Porcentagem de horas verdes por mês e hora em cada local.")}
{fig("f02_clim_resumo.png", "Figura 2 – Horas verdes, janelas por dia e frequência de cada impedimento.")}

## 3. Desenho experimental

**Validação no tempo.** 2025 é o teste final e não é usado em nenhuma escolha. Dentro de 2024, uma validação
cruzada espaço-temporal com 3 dobras (bloco temporal × grupo de locais), com purga de {PURGE_DAYS} dias entre treino
e validação (as 72 h-alvo de emissões vizinhas se sobrepõem), escolhe o conjunto de variáveis, os hiperparâmetros,
o limiar de decisão p* (máximo F1 do verde) e os pesos de classe (máximo F1 macro, como no original).

**Validação no espaço.** (i) *Deixa um local de fora* (LOSO): treino 2024 nos demais locais → teste do local em 2025;
(ii) *Deixa a região de fora* (LRO): retira do treino a região do local e qualquer local a menos de {BUFFER_KM} km.
Em ambos o local é novo **e** o período é futuro.

**Estatística.** Bootstrap por blocos de dias (1000 reamostragens, mesmos dias para todos os modelos) para
intervalos de 95 %; teste de Diebold–Mariano (Brier diário do verde, HAC lag 7) contra B1c; teste de Wilcoxon
pareado entre locais na validação espacial.

**Métricas.** BSS do verde e BSS multiclasse vs. climatologia; AUC-ROC e AUC-PR do verde; F1/precisão/recall do
verde no limiar p*; F1 macro e acurácia (comparação com o original); janelas em 48 e 72 h (POD, FAR, CSI,
erro do início, condição observada das horas recomendadas), em emissões às 06 h e 18 h.

## 4. Modelos

| Código | Descrição |
|---|---|
""" + "\n".join(f"| {k} | {v} |" for k, v in NOMES.items()) + f"""

**Grupos de variáveis (ablação, cumulativos):** G0 bruto (T/UR medidas, NWP em t, calendário, local);
G1 físico (es, ea, DPV, ΔT, Td, T−Td, umidade absoluta, margens aos limiares, classes por critério);
G2 temporal (médias móveis, amplitudes e tendências de T/UR/ΔT; chuva prevista passada);
G3 erro local (medido − NWP em I e média 24 h); G4 derivados da NWP (mín/máx vento e chuva na janela,
amplitude prevista, elevação solar, índice de inversão, climatologia do local); G5 multi-NWP (ECMWF, GFS, dispersão).

## 5. Resultados

### 5.1 Ablação de variáveis

Conjunto escolhido na validação de 2024: **{cfg['set']}**. Hiperparâmetros: `{cfg.get('params', {})}`.

{tab(abl, ["model", "BSS_verde", "AUC_verde", "BSS3", "F1_macro_w", "F1_verde@p*"])}
{fig("f03_ablacao.png", "Figura 3 – Ablação dos grupos de variáveis.")}

### 5.2 Comparação dos modelos — teste 2025, todos os locais (1–72 h)

{tab(main, ["modelo", "BSS_verde", "BSS3", "AUC_verde", "AP_verde", "F1_verde@p*", "prec_verde@p*", "rec_verde@p*", "F1_macro_w", "acc", "rec_verm_w"])}

BSS do verde por faixa de horizonte:

{hb_p.to_markdown(index=False)}
{fig("f04_horizonte.png", "Figura 4 – Habilidade (BSS) e discriminação (AUC) do verde por horizonte.")}
{fig("f05_confiabilidade.png", "Figura 5 – Confiabilidade das probabilidades de verde.")}

### 5.3 Janelas de aplicação (48 h e 72 h)

{tab(w[w.dec == "p_f1"], ["modelo", "H", "p", "jan_obs", "acertos", "POD", "FAR", "CSI", "erro_inicio_med_h", "horas_recom", "%recom_verde", "%recom_vermelho"])}

Com limiar conservador (precisão do verde ≥ 60 % na validação):

{tab(w[w.dec == "p_prec60"], ["modelo", "H", "p", "POD", "FAR", "CSI", "horas_recom", "%recom_verde", "%recom_vermelho"])}
{fig("f06_janelas.png", "Figura 6 – Detecção de janelas em 48 e 72 h.")}
{fig("f07_horas_recomendadas.png", "Figura 7 – Condição observada nas horas recomendadas.")}

### 5.4 Significância (bootstrap por dias, teste 2025)

{tab(B, ["model", "metric", "mean", "ci_lo", "ci_hi", "d_vs_B1", "p_vs_B1", "d_vs_B1c", "d_vs_B1c_lo", "d_vs_B1c_hi", "p_vs_B1c"])}

Diebold–Mariano (Brier diário do verde, modelo − B1c; negativo = modelo melhor):

{tab(DM, None, 4)}

### 5.5 Generalização espacial (local novo + período futuro)

{tab(sp, ["exp", "model", "BSS_verde", "BSS3", "AUC_verde", "F1_verde@p*", "F1_macro_w"])}

Janelas em 72 h:

{tab(spw, ["exp", "model", "POD", "FAR", "CSI", "%recom_verde", "%recom_vermelho"])}

Wilcoxon pareado entre locais:

{tab(WX, None, 4)}
{fig("f08_espacial.png", "Figura 8 – BSS do verde por local na validação espacial (traço = mediana).")}

**Melhor modelo pela validação espaço-temporal (LOSO, média dos postos de BSS do verde e CSI 72 h): `{best['best_model_loso']}`.**

### 5.6 Réplica do método original (Paranaguá)

Réplica (XGBoost treinado com ERA5+ruído, só Paranaguá) avaliada nas previsões reais de 2024–2025,
comparável à Tabela 1 da qualificação (original: XGBoost F1 macro 0,541; B1 0,506; B0 0,423):

{tab(rep, ["model", "band", "acc", "F1_macro", "F1_macro_w", "rec_verm_w", "rec_verde_w", "prec_verde_w"])}

Paranaguá em 2025 com todos os modelos:

{tab(par, ["model", "BSS_verde", "AUC_verde", "F1_verde@p*", "F1_macro_w"])}

### 5.7 Interpretação

{fig("f09_shap.png", "Figura 9 – Importância das variáveis (|SHAP| médio, classe verde).")}
{fig("f10_exemplo.png", "Figura 10 – Exemplo de previsão de 72 h: observado, regra na NWP e P(verde) do melhor modelo.")}

## 6. Discussão e conclusões

{disc}

## 7. Limitações

- Rótulos e "medições locais" vêm do ERA5 (~31 km), não de estação: o modelo aprende o semáforo da reanálise.
  A fase seguinte substitui ambos por estações automáticas do INMET.
- Previsões arquivadas só de 2024–2025: um ano de treino real.
- Chuva da janela t+1…t+4 pode usar até 4 h de rodada posterior à emissão para h > 68 (afeta todos os métodos igualmente).
- A cópula dos cenários (MOS) usa correlação dos resíduos por lead, sem dependência temporal explícita (Schaake shuffle).

## 8. Reprodutibilidade

Código em `src/`, orquestrado por `run_all.sh` (retomável; marcadores em `state/`). Predições em
`results/preds/`, métricas em `results/m_*.csv`, figuras em `results/figs/`.
"""
    (RES / "relatorio_tecnico.md").write_text(md)

    # HTML com imagens embutidas
    html = markdown.markdown(md, extensions=["tables"])
    def emb(m):
        p = RES / m.group(1)
        return f'src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"' if p.exists() else m.group(0)
    html = re.sub(r'src="(figs/[^"]+)"', emb, html)
    css = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;line-height:1.5;color:#222}"
           "table{border-collapse:collapse;font-size:12px;margin:1em 0}td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}"
           "th{background:#f3f3f3}img{max-width:100%}code{background:#f3f3f3;padding:1px 4px}")
    (RES / "relatorio_tecnico.html").write_text(
        f"<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'><title>Relatório técnico — janelas de pulverização</title>"
        f"<style>{css}</style></head><body>{html}</body></html>")
    log("relatório gerado")
