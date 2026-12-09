# Previsão de janelas de pulverização (48 h e 72 h) com aprendizado de máquina
## Relatório técnico — testes de método sobre a proposta HDS

*Gerado automaticamente em 08/12/2026 13:04 a partir de `run_all.sh`.*

## 1. Objetivo

Avaliar formulações de aprendizado de máquina para prever, a partir de um instante qualquer, a classe
do semáforo de pulverização (regra do Quadro 4 da qualificação: vento, UR, T, ΔT e chuva) em cada hora
das próximas 72 h e, a partir dela, as janelas de aplicação (≥ 2 h verdes consecutivas) em 0–48 h e
0–72 h. **Condição operacional:** no momento da decisão o usuário dispõe apenas de **T e UR medidas no
local** (últimas 24 h) e da **previsão numérica do tempo (NWP)**; vento e chuva vêm só da NWP. Exige-se que o
modelo funcione em **local e período não vistos no treino**.

## 2. Dados

- **Locais (12):** paranagua (PR), medianeira (PR), cascavel (PR), toledo (PR), londrina (PR), ponta_grossa (PR), guarapuava (PR), pato_branco (PR), passo_fundo (RS), dourados (MS), rio_verde (GO), sorriso (MT).
- **Verdade (rótulo) e "medição local":** reanálise ERA5 horária (Open-Meteo), 2015–2025; vento 10 m → 2 m pelo
  perfil logarítmico da FAO-56; ΔT por Stull (2011); chuva ≥ 0,2 mm/h (reproduz os 10,8 % de horas verdes de Paranaguá do original).
- **Previsões reais:** Open-Meteo *Previous Runs* (best_match, ECMWF IFS 0,25°, GFS), 22/01/2024–31/12/2025.
  Para o horizonte h usa-se apenas a rodada disponível na emissão (`previous_day = ceil((h+4)/24)`).
- **Previsão sintética:** ERA5 + ruído AR(1) de média zero calibrado nos erros reais de 2024 (réplica do método original).
- **Emissões:** 00, 06, 12 e 18 h; 72 horizontes por emissão (50 % das emissões usadas no treino).

### 2.1 Climatologia das janelas (ERA5 2015–2025)

| local        | uf   |   %verde |   %amarelo |   %vermelho |   janelas/dia |   dur_media_h |   %dias_c_janela |   melhor_mes |   pior_mes |
|:-------------|:-----|---------:|-----------:|------------:|--------------:|--------------:|-----------------:|-------------:|-----------:|
| paranagua    | PR   |    10.82 |      13.9  |       75.28 |          0.65 |          3.48 |            47.88 |            7 |         10 |
| medianeira   | PR   |     9.03 |      20.52 |       70.46 |          0.56 |          3.34 |            41.11 |            4 |          6 |
| cascavel     | PR   |     8.61 |      17.05 |       74.34 |          0.51 |          3.61 |            38.58 |            4 |          6 |
| toledo       | PR   |     7.44 |      19.91 |       72.65 |          0.45 |          3.41 |            35.37 |            4 |          8 |
| londrina     | PR   |    11.96 |      19.23 |       68.81 |          0.69 |          3.66 |            49.68 |            4 |         11 |
| ponta_grossa | PR   |     8.55 |      13.3  |       78.15 |          0.53 |          3.32 |            39.12 |            4 |          1 |
| guarapuava   | PR   |     6.88 |      13.34 |       79.77 |          0.42 |          3.25 |            32.06 |            7 |          1 |
| pato_branco  | PR   |     7.42 |      16.41 |       76.17 |          0.45 |          3.15 |            34.07 |            4 |          6 |
| passo_fundo  | RS   |     4.95 |      13.66 |       81.39 |          0.31 |          2.94 |            26.58 |            4 |         10 |
| dourados     | MS   |    16.07 |      19.6  |       64.34 |          0.92 |          3.78 |            61.6  |            4 |          8 |
| rio_verde    | GO   |    16.49 |      14.91 |       68.61 |          0.88 |          4.08 |            56.35 |            6 |          9 |
| sorriso      | MT   |    14.36 |      12.23 |       73.41 |          0.77 |          4.01 |            50.55 |            6 |          1 |

![Figura 1 – Porcentagem de horas verdes por mês e hora em cada local.](figs/f01_clim_heatmap.png)

*Figura 1 – Porcentagem de horas verdes por mês e hora em cada local.*


![Figura 2 – Horas verdes, janelas por dia e frequência de cada impedimento.](figs/f02_clim_resumo.png)

*Figura 2 – Horas verdes, janelas por dia e frequência de cada impedimento.*


## 3. Desenho experimental

**Validação no tempo.** 2025 é o teste final e não é usado em nenhuma escolha. Dentro de 2024, uma validação
cruzada espaço-temporal com 3 dobras (bloco temporal × grupo de locais), com purga de 4 dias entre treino
e validação (as 72 h-alvo de emissões vizinhas se sobrepõem), escolhe o conjunto de variáveis, os hiperparâmetros,
o limiar de decisão p* (máximo F1 do verde) e os pesos de classe (máximo F1 macro, como no original).

**Validação no espaço.** (i) *Deixa um local de fora* (LOSO): treino 2024 nos demais locais → teste do local em 2025;
(ii) *Deixa a região de fora* (LRO): retira do treino a região do local e qualquer local a menos de 100 km.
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
| B0 | B0 Persistência |
| Bclim | Bclim Climatologia (mês × hora) |
| B1 | B1 Regra na NWP bruta |
| B1c | B1c Regra na NWP corrigida (MOS linear) |
| lgb_best | LightGBM multiclasse (melhor conjunto, ajustado) |
| lgb_bin | LightGBM binário P(verde) |
| mos_lin | MOS linear + cenários + regra |
| mos_lgb | MOS LightGBM + cenários + regra |
| lgb_synth | LightGBM treinado só com ERA5+ruído |
| lgb_preft | LightGBM pré-treino ERA5+ruído + ajuste fino real |
| lgb_NOLOCAL | LightGBM sem T/UR medidas |
| lstm | LSTM bidirecional sobre a trajetória de 72 h |
| rep_xgb | Réplica do original (XGBoost, Paranaguá, ERA5+ruído) |

**Grupos de variáveis (ablação, cumulativos):** G0 bruto (T/UR medidas, NWP em t, calendário, local);
G1 físico (es, ea, DPV, ΔT, Td, T−Td, umidade absoluta, margens aos limiares, classes por critério);
G2 temporal (médias móveis, amplitudes e tendências de T/UR/ΔT; chuva prevista passada);
G3 erro local (medido − NWP em I e média 24 h); G4 derivados da NWP (mín/máx vento e chuva na janela,
amplitude prevista, elevação solar, índice de inversão, climatologia do local); G5 multi-NWP (ECMWF, GFS, dispersão).

## 5. Resultados

### 5.1 Ablação de variáveis

Conjunto escolhido na validação de 2024: **G012345**. Hiperparâmetros: `{'num_leaves': 15, 'min_child_samples': 1000, 'learning_rate': 0.03, 'n_estimators': 200, 'colsample_bytree': 0.7, 'reg_lambda': 10.0}`.

| model       |   BSS_verde |   AUC_verde |   BSS3 |   F1_macro_w |   F1_verde@p* |
|:------------|------------:|------------:|-------:|-------------:|--------------:|
| lgb_G0      |       0.131 |       0.87  |  0.149 |        0.563 |         0.454 |
| lgb_G01     |       0.133 |       0.872 |  0.152 |        0.566 |         0.456 |
| lgb_G012    |       0.141 |       0.876 |  0.161 |        0.569 |         0.459 |
| lgb_G0123   |       0.141 |       0.877 |  0.164 |        0.57  |         0.462 |
| lgb_G01234  |       0.144 |       0.879 |  0.179 |        0.58  |         0.451 |
| lgb_G012345 |       0.204 |       0.905 |  0.247 |        0.619 |         0.512 |
| lgb_NOLOCAL |       0.202 |       0.903 |  0.241 |        0.615 |         0.509 |

![Figura 3 – Ablação dos grupos de variáveis.](figs/f03_ablacao.png)

*Figura 3 – Ablação dos grupos de variáveis.*


### 5.2 Comparação dos modelos — teste 2025, todos os locais (1–72 h)

| modelo                                            |   BSS_verde |    BSS3 |   AUC_verde |   AP_verde |   F1_verde@p* |   prec_verde@p* |   rec_verde@p* |   F1_macro_w |     acc |   rec_verm_w |
|:--------------------------------------------------|------------:|--------:|------------:|-----------:|--------------:|----------------:|---------------:|-------------:|--------:|-------------:|
| LSTM bidirecional sobre a trajetória de 72 h      |       0.209 |   0.233 |       0.902 |      0.506 |         0.506 |           0.395 |          0.704 |        0.61  |   0.794 |        0.843 |
| LightGBM sem T/UR medidas                         |       0.202 |   0.241 |       0.903 |      0.495 |         0.509 |           0.398 |          0.707 |        0.615 |   0.796 |        0.826 |
| MOS LightGBM + cenários + regra                   |       0.2   |   0.241 |       0.89  |      0.482 |         0.511 |           0.423 |          0.645 |        0.618 |   0.797 |        0.853 |
| LightGBM multiclasse (melhor conjunto, ajustado)  |       0.192 |   0.23  |       0.897 |      0.478 |         0.496 |           0.378 |          0.719 |        0.613 |   0.793 |        0.837 |
| LightGBM binário P(verde)                         |       0.19  | nan     |       0.896 |      0.479 |         0.501 |           0.401 |          0.668 |      nan     | nan     |      nan     |
| MOS linear + cenários + regra                     |       0.165 |   0.207 |       0.879 |      0.437 |         0.49  |           0.42  |          0.586 |        0.602 |   0.785 |        0.86  |
| LightGBM pré-treino ERA5+ruído + ajuste fino real |       0.142 |   0.173 |       0.873 |      0.432 |         0.463 |           0.371 |          0.615 |        0.573 |   0.775 |        0.789 |
| LightGBM treinado só com ERA5+ruído               |       0.095 |   0.114 |       0.86  |      0.425 |         0.45  |           0.398 |          0.517 |        0.557 |   0.753 |        0.797 |
| Bclim Climatologia (mês × hora)                   |       0     |   0     |       0.766 |      0.27  |         0.323 |           0.217 |          0.63  |        0.459 |   0.752 |        0.806 |
| B1c Regra na NWP corrigida (MOS linear)           |      -0.507 |  -0.508 |     nan     |    nan     |         0.38  |           0.38  |          0.379 |        0.536 |   0.721 |        0.824 |
| B0 Persistência                                   |      -0.748 |  -0.757 |     nan     |    nan     |         0.282 |           0.282 |          0.282 |        0.45  |   0.675 |        0.81  |
| B1 Regra na NWP bruta                             |      -0.764 |  -0.55  |     nan     |    nan     |         0.262 |           0.267 |          0.257 |        0.471 |   0.713 |        0.859 |

BSS do verde por faixa de horizonte:

| model       |   1-24 |   25-48 |   49-72 |
|:------------|-------:|--------:|--------:|
| B0          | -0.637 |  -0.764 |  -0.844 |
| B1          | -0.754 |  -0.768 |  -0.771 |
| B1c         | -0.457 |  -0.513 |  -0.552 |
| Bclim       |  0     |   0     |   0     |
| lgb_NOLOCAL |  0.224 |   0.198 |   0.183 |
| lgb_best    |  0.213 |   0.189 |   0.173 |
| lgb_bin     |  0.211 |   0.188 |   0.172 |
| lgb_preft   |  0.161 |   0.139 |   0.126 |
| lgb_synth   |  0.114 |   0.091 |   0.079 |
| lstm        |  0.235 |   0.207 |   0.186 |
| mos_lgb     |  0.229 |   0.196 |   0.175 |
| mos_lin     |  0.194 |   0.163 |   0.139 |

![Figura 4 – Habilidade (BSS) e discriminação (AUC) do verde por horizonte.](figs/f04_horizonte.png)

*Figura 4 – Habilidade (BSS) e discriminação (AUC) do verde por horizonte.*


![Figura 5 – Confiabilidade das probabilidades de verde.](figs/f05_confiabilidade.png)

*Figura 5 – Confiabilidade das probabilidades de verde.*


### 5.3 Janelas de aplicação (48 h e 72 h)

| modelo                                            |   H |    p |   jan_obs |   acertos |   POD |   FAR |   CSI |   erro_inicio_med_h |   horas_recom |   %recom_verde |   %recom_vermelho |
|:--------------------------------------------------|----:|-----:|----------:|----------:|------:|------:|------:|--------------------:|--------------:|---------------:|------------------:|
| B0 Persistência                                   |  48 | 0.5  |      8841 |      3129 | 0.354 | 0.645 | 0.215 |                   1 |         34280 |         31.371 |            46.339 |
| B0 Persistência                                   |  72 | 0.5  |     13260 |      4428 | 0.334 | 0.665 | 0.201 |                   1 |         51566 |         29.335 |            49.178 |
| B1 Regra na NWP bruta                             |  48 | 0.5  |      8841 |      2938 | 0.332 | 0.653 | 0.204 |                   1 |         30883 |         27.099 |            39.034 |
| B1 Regra na NWP bruta                             |  72 | 0.5  |     13260 |      4305 | 0.325 | 0.657 | 0.2   |                   1 |         45993 |         26.65  |            39.643 |
| B1c Regra na NWP corrigida (MOS linear)           |  48 | 0.5  |      8841 |      4204 | 0.476 | 0.514 | 0.317 |                   1 |         34424 |         40.37  |            37.881 |
| B1c Regra na NWP corrigida (MOS linear)           |  72 | 0.5  |     13260 |      6231 | 0.47  | 0.521 | 0.311 |                   1 |         51970 |         39.325 |            38.886 |
| Bclim Climatologia (mês × hora)                   |  48 | 0.13 |      8841 |      6270 | 0.709 | 0.678 | 0.284 |                   1 |        110669 |         21.909 |            58.979 |
| Bclim Climatologia (mês × hora)                   |  72 | 0.13 |     13260 |      9456 | 0.713 | 0.673 | 0.289 |                   1 |        166659 |         21.921 |            58.981 |
| lgb_G0                                            |  48 | 0.16 |      8841 |      6467 | 0.731 | 0.53  | 0.401 |                   1 |         66328 |         36.974 |            40.521 |
| lgb_G0                                            |  72 | 0.16 |     13260 |      9594 | 0.724 | 0.529 | 0.399 |                   1 |         99757 |         36.549 |            41.242 |
| lgb_G01                                           |  48 | 0.16 |      8841 |      6500 | 0.735 | 0.53  | 0.402 |                   1 |         66549 |         37.171 |            40.267 |
| lgb_G01                                           |  72 | 0.16 |     13260 |      9616 | 0.725 | 0.531 | 0.398 |                   1 |         99862 |         36.625 |            41.052 |
| lgb_G012                                          |  48 | 0.15 |      8841 |      6661 | 0.753 | 0.532 | 0.406 |                   1 |         69844 |         36.894 |            40.18  |
| lgb_G012                                          |  72 | 0.15 |     13260 |      9895 | 0.746 | 0.531 | 0.405 |                   1 |        105225 |         36.277 |            41.121 |
| lgb_G0123                                         |  48 | 0.17 |      8841 |      6350 | 0.718 | 0.516 | 0.407 |                   1 |         62159 |         38.754 |            38.823 |
| lgb_G0123                                         |  72 | 0.17 |     13260 |      9404 | 0.709 | 0.516 | 0.404 |                   1 |         93462 |         38.074 |            39.805 |
| lgb_G01234                                        |  48 | 0.12 |      8841 |      7077 | 0.8   | 0.547 | 0.407 |                   1 |         82663 |         34.033 |            42.373 |
| lgb_G01234                                        |  72 | 0.12 |     13260 |     10505 | 0.792 | 0.544 | 0.407 |                   1 |        124076 |         33.59  |            43.204 |
| lgb_G012345                                       |  48 | 0.16 |      8841 |      7110 | 0.804 | 0.486 | 0.457 |                   1 |         67352 |         41.443 |            34.845 |
| lgb_G012345                                       |  72 | 0.16 |     13260 |     10536 | 0.795 | 0.484 | 0.456 |                   1 |        100606 |         40.937 |            35.708 |
| LightGBM sem T/UR medidas                         |  48 | 0.16 |      8841 |      7115 | 0.805 | 0.487 | 0.457 |                   1 |         67619 |         41.228 |            35.119 |
| LightGBM sem T/UR medidas                         |  72 | 0.16 |     13260 |     10535 | 0.794 | 0.485 | 0.455 |                   1 |        101042 |         40.756 |            35.765 |
| LightGBM multiclasse (melhor conjunto, ajustado)  |  48 | 0.16 |      8841 |      7253 | 0.82  | 0.495 | 0.455 |                   1 |         74228 |         38.646 |            38.011 |
| LightGBM multiclasse (melhor conjunto, ajustado)  |  72 | 0.16 |     13260 |     10647 | 0.803 | 0.489 | 0.454 |                   1 |        109243 |         38.481 |            38.402 |
| LightGBM binário P(verde)                         |  48 | 0.19 |      8841 |      6864 | 0.776 | 0.473 | 0.457 |                   1 |         64905 |         40.994 |            36.372 |
| LightGBM binário P(verde)                         |  72 | 0.19 |     13260 |     10017 | 0.755 | 0.468 | 0.454 |                   1 |         95184 |         40.85  |            36.668 |
| LightGBM pré-treino ERA5+ruído + ajuste fino real |  48 | 0.19 |      8841 |      6254 | 0.707 | 0.507 | 0.409 |                   1 |         63311 |         38.143 |            39.12  |
| LightGBM pré-treino ERA5+ruído + ajuste fino real |  72 | 0.19 |     13260 |      9232 | 0.696 | 0.505 | 0.407 |                   1 |         93890 |         37.851 |            39.808 |
| LightGBM treinado só com ERA5+ruído               |  48 | 0.36 |      8841 |      5283 | 0.598 | 0.504 | 0.372 |                   1 |         48756 |         41.058 |            31.022 |
| LightGBM treinado só com ERA5+ruído               |  72 | 0.36 |     13260 |      7792 | 0.588 | 0.502 | 0.369 |                   1 |         71951 |         40.831 |            31.756 |
| LSTM bidirecional sobre a trajetória de 72 h      |  48 | 0.21 |      8841 |      7193 | 0.814 | 0.457 | 0.483 |                   1 |         69970 |         40.304 |            36     |
| LSTM bidirecional sobre a trajetória de 72 h      |  72 | 0.21 |     13260 |     10563 | 0.797 | 0.455 | 0.478 |                   1 |        103956 |         39.803 |            36.852 |
| MOS LightGBM + cenários + regra                   |  48 | 0.22 |      8841 |      6571 | 0.743 | 0.452 | 0.461 |                   1 |         57426 |         44.121 |            33.537 |
| MOS LightGBM + cenários + regra                   |  72 | 0.22 |     13260 |      9596 | 0.724 | 0.451 | 0.454 |                   1 |         84488 |         43.738 |            34.094 |
| MOS linear + cenários + regra                     |  48 | 0.24 |      8841 |      6298 | 0.712 | 0.457 | 0.446 |                   1 |         52371 |         44.082 |            33.182 |
| MOS linear + cenários + regra                     |  72 | 0.24 |     13260 |      9105 | 0.687 | 0.457 | 0.435 |                   1 |         76558 |         43.651 |            33.571 |

Com limiar conservador (precisão do verde ≥ 60 % na validação):

| modelo                                            |   H |    p |   POD |   FAR |   CSI |   horas_recom |   %recom_verde |   %recom_vermelho |
|:--------------------------------------------------|----:|-----:|------:|------:|------:|--------------:|---------------:|------------------:|
| B0 Persistência                                   |  48 | 0.5  | 0.354 | 0.645 | 0.215 |         34280 |         31.371 |            46.339 |
| B0 Persistência                                   |  72 | 0.5  | 0.334 | 0.665 | 0.201 |         51566 |         29.335 |            49.178 |
| B1 Regra na NWP bruta                             |  48 | 0.5  | 0.332 | 0.653 | 0.204 |         30883 |         27.099 |            39.034 |
| B1 Regra na NWP bruta                             |  72 | 0.5  | 0.325 | 0.657 | 0.2   |         45993 |         26.65  |            39.643 |
| B1c Regra na NWP corrigida (MOS linear)           |  48 | 0.5  | 0.476 | 0.514 | 0.317 |         34424 |         40.37  |            37.881 |
| B1c Regra na NWP corrigida (MOS linear)           |  72 | 0.5  | 0.47  | 0.521 | 0.311 |         51970 |         39.325 |            38.886 |
| Bclim Climatologia (mês × hora)                   |  48 | 0.46 | 0.074 | 0.409 | 0.07  |          5647 |         51.195 |            31.539 |
| Bclim Climatologia (mês × hora)                   |  72 | 0.46 | 0.074 | 0.412 | 0.07  |          8517 |         51.063 |            31.572 |
| lgb_G0                                            |  48 | 0.61 | 0.104 | 0.223 | 0.101 |          5077 |         68.682 |            17.51  |
| lgb_G0                                            |  72 | 0.61 | 0.102 | 0.23  | 0.099 |          7556 |         68.449 |            18.277 |
| lgb_G01                                           |  48 | 0.59 | 0.116 | 0.239 | 0.112 |          6069 |         66.403 |            20.02  |
| lgb_G01                                           |  72 | 0.59 | 0.113 | 0.245 | 0.109 |          8903 |         66.27  |            20.33  |
| lgb_G012                                          |  48 | 0.6  | 0.107 | 0.201 | 0.105 |          5329 |         70.858 |            17.226 |
| lgb_G012                                          |  72 | 0.6  | 0.103 | 0.214 | 0.101 |          7838 |         69.635 |            18.028 |
| lgb_G0123                                         |  48 | 0.59 | 0.109 | 0.216 | 0.106 |          5681 |         69.565 |            17.972 |
| lgb_G0123                                         |  72 | 0.59 | 0.106 | 0.224 | 0.103 |          8378 |         68.68  |            18.549 |
| lgb_G01234                                        |  48 | 0.52 | 0.211 | 0.31  | 0.193 |         11169 |         61.429 |            24.559 |
| lgb_G01234                                        |  72 | 0.52 | 0.207 | 0.32  | 0.189 |         16643 |         60.578 |            25.458 |
| lgb_G012345                                       |  48 | 0.51 | 0.293 | 0.296 | 0.261 |         14151 |         63.013 |            22.988 |
| lgb_G012345                                       |  72 | 0.51 | 0.284 | 0.302 | 0.253 |         20882 |         62.518 |            23.594 |
| LightGBM sem T/UR medidas                         |  48 | 0.51 | 0.297 | 0.296 | 0.264 |         14401 |         62.864 |            22.769 |
| LightGBM sem T/UR medidas                         |  72 | 0.51 | 0.29  | 0.295 | 0.259 |         21272 |         62.669 |            23.364 |
| LightGBM multiclasse (melhor conjunto, ajustado)  |  48 | 0.48 | 0.269 | 0.292 | 0.242 |         14577 |         60.685 |            25.732 |
| LightGBM multiclasse (melhor conjunto, ajustado)  |  72 | 0.48 | 0.263 | 0.289 | 0.238 |         21377 |         60.462 |            26.131 |
| LightGBM binário P(verde)                         |  48 | 0.5  | 0.245 | 0.273 | 0.224 |         12889 |         62.2   |            23.912 |
| LightGBM binário P(verde)                         |  72 | 0.5  | 0.236 | 0.273 | 0.217 |         18727 |         61.895 |            24.355 |
| LightGBM pré-treino ERA5+ruído + ajuste fino real |  48 | 0.48 | 0.222 | 0.332 | 0.2   |         12761 |         58.898 |            26.636 |
| LightGBM pré-treino ERA5+ruído + ajuste fino real |  72 | 0.48 | 0.217 | 0.336 | 0.196 |         18904 |         58.511 |            27.142 |
| LightGBM treinado só com ERA5+ruído               |  48 | 0.66 | 0.141 | 0.288 | 0.133 |          7457 |         65.777 |            18.613 |
| LightGBM treinado só com ERA5+ruído               |  72 | 0.66 | 0.136 | 0.285 | 0.129 |         10824 |         65.382 |            19.235 |
| LSTM bidirecional sobre a trajetória de 72 h      |  48 | 0.5  | 0.397 | 0.288 | 0.342 |         19355 |         60.553 |            22.47  |
| LSTM bidirecional sobre a trajetória de 72 h      |  72 | 0.5  | 0.374 | 0.287 | 0.325 |         27340 |         60.673 |            22.849 |
| MOS LightGBM + cenários + regra                   |  48 | 0.56 | 0.238 | 0.275 | 0.219 |         10558 |         67.153 |            19.833 |
| MOS LightGBM + cenários + regra                   |  72 | 0.56 | 0.216 | 0.269 | 0.2   |         14344 |         67.192 |            19.75  |
| MOS linear + cenários + regra                     |  48 | 0.52 | 0.164 | 0.296 | 0.153 |          6504 |         65.959 |            21.064 |
| MOS linear + cenários + regra                     |  72 | 0.52 | 0.138 | 0.292 | 0.131 |          8049 |         65.834 |            21.158 |

![Figura 6 – Detecção de janelas em 48 e 72 h.](figs/f06_janelas.png)

*Figura 6 – Detecção de janelas em 48 e 72 h.*


![Figura 7 – Condição observada nas horas recomendadas.](figs/f07_horas_recomendadas.png)

*Figura 7 – Condição observada nas horas recomendadas.*


### 5.4 Significância (bootstrap por dias, teste 2025)

| model       | metric    |   mean |   ci_lo |   ci_hi |   d_vs_B1 |   p_vs_B1 |   d_vs_B1c |   d_vs_B1c_lo |   d_vs_B1c_hi |   p_vs_B1c |
|:------------|:----------|-------:|--------:|--------:|----------:|----------:|-----------:|--------------:|--------------:|-----------:|
| B0          | BSS_verde | -0.747 |  -0.807 |  -0.693 |     0.016 |     0.646 |     -0.241 |        -0.304 |        -0.181 |      0     |
| B0          | BSS3      | -0.756 |  -0.794 |  -0.72  |    -0.207 |     0     |     -0.249 |        -0.288 |        -0.215 |      0     |
| B0          | F1_verde  |  0.282 |   0.263 |   0.303 |     0.02  |     0.044 |     -0.098 |        -0.114 |        -0.083 |      0     |
| B0          | CSI72     |  0.2   |   0.184 |   0.218 |     0     |     0.982 |     -0.111 |        -0.127 |        -0.095 |      0     |
| B1          | BSS_verde | -0.763 |  -0.822 |  -0.708 |   nan     |   nan     |     -0.257 |        -0.306 |        -0.207 |      0     |
| B1          | BSS3      | -0.549 |  -0.574 |  -0.524 |   nan     |   nan     |     -0.042 |        -0.063 |        -0.021 |      0     |
| B1          | F1_verde  |  0.262 |   0.251 |   0.273 |   nan     |   nan     |     -0.118 |        -0.134 |        -0.099 |      0     |
| B1          | CSI72     |  0.2   |   0.189 |   0.21  |   nan     |   nan     |     -0.111 |        -0.128 |        -0.093 |      0     |
| B1c         | BSS_verde | -0.507 |  -0.539 |  -0.476 |     0.257 |     0     |    nan     |       nan     |       nan     |    nan     |
| B1c         | BSS3      | -0.507 |  -0.529 |  -0.485 |     0.042 |     0     |    nan     |       nan     |       nan     |    nan     |
| B1c         | F1_verde  |  0.38  |   0.364 |   0.395 |     0.118 |     0     |    nan     |       nan     |       nan     |    nan     |
| B1c         | CSI72     |  0.311 |   0.295 |   0.328 |     0.111 |     0     |    nan     |       nan     |       nan     |    nan     |
| Bclim       | BSS_verde |  0     |   0     |   0     |     0.763 |     0     |      0.507 |         0.476 |         0.539 |      0     |
| Bclim       | BSS3      |  0     |   0     |   0     |     0.549 |     0     |      0.507 |         0.485 |         0.529 |      0     |
| Bclim       | F1_verde  |  0.323 |   0.309 |   0.338 |     0.061 |     0     |     -0.057 |        -0.07  |        -0.044 |      0     |
| Bclim       | CSI72     |  0.289 |   0.275 |   0.304 |     0.089 |     0     |     -0.022 |        -0.037 |        -0.007 |      0.004 |
| lgb_G0      | BSS_verde |  0.131 |   0.122 |   0.141 |     0.895 |     0     |      0.638 |         0.608 |         0.668 |      0     |
| lgb_G0      | BSS3      |  0.149 |   0.14  |   0.158 |     0.699 |     0     |      0.656 |         0.638 |         0.674 |      0     |
| lgb_G0      | F1_verde  |  0.454 |   0.44  |   0.468 |     0.192 |     0     |      0.074 |         0.064 |         0.084 |      0     |
| lgb_G0      | CSI72     |  0.399 |   0.382 |   0.415 |     0.199 |     0     |      0.088 |         0.075 |         0.099 |      0     |
| lgb_G01     | BSS_verde |  0.133 |   0.123 |   0.143 |     0.896 |     0     |      0.639 |         0.61  |         0.67  |      0     |
| lgb_G01     | BSS3      |  0.152 |   0.144 |   0.161 |     0.702 |     0     |      0.66  |         0.642 |         0.678 |      0     |
| lgb_G01     | F1_verde  |  0.456 |   0.443 |   0.469 |     0.193 |     0     |      0.076 |         0.066 |         0.086 |      0     |
| lgb_G01     | CSI72     |  0.398 |   0.382 |   0.414 |     0.198 |     0     |      0.087 |         0.074 |         0.098 |      0     |
| lgb_G012    | BSS_verde |  0.141 |   0.131 |   0.15  |     0.904 |     0     |      0.647 |         0.618 |         0.678 |      0     |
| lgb_G012    | BSS3      |  0.162 |   0.153 |   0.17  |     0.711 |     0     |      0.669 |         0.652 |         0.687 |      0     |
| lgb_G012    | F1_verde  |  0.459 |   0.446 |   0.472 |     0.197 |     0     |      0.079 |         0.068 |         0.09  |      0     |
| lgb_G012    | CSI72     |  0.405 |   0.389 |   0.421 |     0.205 |     0     |      0.094 |         0.081 |         0.106 |      0     |
| lgb_G0123   | BSS_verde |  0.141 |   0.132 |   0.151 |     0.905 |     0     |      0.648 |         0.619 |         0.678 |      0     |
| lgb_G0123   | BSS3      |  0.165 |   0.156 |   0.173 |     0.714 |     0     |      0.672 |         0.655 |         0.69  |      0     |
| lgb_G0123   | F1_verde  |  0.462 |   0.449 |   0.476 |     0.2   |     0     |      0.083 |         0.073 |         0.093 |      0     |
| lgb_G0123   | CSI72     |  0.404 |   0.388 |   0.42  |     0.204 |     0     |      0.093 |         0.081 |         0.104 |      0     |
| lgb_G01234  | BSS_verde |  0.144 |   0.134 |   0.155 |     0.908 |     0     |      0.651 |         0.621 |         0.682 |      0     |
| lgb_G01234  | BSS3      |  0.179 |   0.17  |   0.188 |     0.729 |     0     |      0.686 |         0.669 |         0.704 |      0     |
| lgb_G01234  | F1_verde  |  0.451 |   0.439 |   0.464 |     0.189 |     0     |      0.072 |         0.061 |         0.082 |      0     |
| lgb_G01234  | CSI72     |  0.407 |   0.392 |   0.424 |     0.207 |     0     |      0.096 |         0.084 |         0.108 |      0     |
| lgb_G012345 | BSS_verde |  0.204 |   0.194 |   0.216 |     0.968 |     0     |      0.711 |         0.684 |         0.741 |      0     |
| lgb_G012345 | BSS3      |  0.247 |   0.238 |   0.257 |     0.797 |     0     |      0.754 |         0.737 |         0.772 |      0     |
| lgb_G012345 | F1_verde  |  0.512 |   0.5   |   0.524 |     0.25  |     0     |      0.132 |         0.122 |         0.143 |      0     |
| lgb_G012345 | CSI72     |  0.456 |   0.44  |   0.472 |     0.256 |     0     |      0.145 |         0.131 |         0.158 |      0     |
| lgb_NOLOCAL | BSS_verde |  0.202 |   0.191 |   0.212 |     0.965 |     0     |      0.708 |         0.681 |         0.737 |      0     |
| lgb_NOLOCAL | BSS3      |  0.241 |   0.232 |   0.251 |     0.791 |     0     |      0.749 |         0.731 |         0.766 |      0     |
| lgb_NOLOCAL | F1_verde  |  0.509 |   0.497 |   0.521 |     0.247 |     0     |      0.129 |         0.119 |         0.14  |      0     |
| lgb_NOLOCAL | CSI72     |  0.455 |   0.439 |   0.471 |     0.255 |     0     |      0.144 |         0.13  |         0.157 |      0     |
| lgb_best    | BSS_verde |  0.192 |   0.182 |   0.202 |     0.955 |     0     |      0.698 |         0.671 |         0.727 |      0     |
| lgb_best    | BSS3      |  0.23  |   0.221 |   0.239 |     0.779 |     0     |      0.737 |         0.72  |         0.754 |      0     |
| lgb_best    | F1_verde  |  0.496 |   0.483 |   0.508 |     0.234 |     0     |      0.116 |         0.106 |         0.127 |      0     |
| lgb_best    | CSI72     |  0.454 |   0.438 |   0.471 |     0.254 |     0     |      0.143 |         0.129 |         0.156 |      0     |
| lgb_bin     | BSS_verde |  0.19  |   0.181 |   0.201 |     0.954 |     0     |      0.697 |         0.67  |         0.726 |      0     |
| lgb_bin     | F1_verde  |  0.501 |   0.489 |   0.514 |     0.239 |     0     |      0.122 |         0.112 |         0.132 |      0     |
| lgb_bin     | CSI72     |  0.454 |   0.437 |   0.471 |     0.254 |     0     |      0.143 |         0.13  |         0.155 |      0     |
| lgb_preft   | BSS_verde |  0.142 |   0.132 |   0.152 |     0.905 |     0     |      0.649 |         0.619 |         0.679 |      0     |
| lgb_preft   | BSS3      |  0.173 |   0.165 |   0.182 |     0.722 |     0     |      0.68  |         0.663 |         0.697 |      0     |
| lgb_preft   | F1_verde  |  0.463 |   0.45  |   0.477 |     0.201 |     0     |      0.084 |         0.075 |         0.092 |      0     |
| lgb_preft   | CSI72     |  0.407 |   0.39  |   0.425 |     0.207 |     0     |      0.096 |         0.085 |         0.107 |      0     |
| lgb_synth   | BSS_verde |  0.095 |   0.081 |   0.109 |     0.858 |     0     |      0.601 |         0.578 |         0.628 |      0     |
| lgb_synth   | BSS3      |  0.114 |   0.104 |   0.125 |     0.663 |     0     |      0.621 |         0.607 |         0.636 |      0     |
| lgb_synth   | F1_verde  |  0.45  |   0.435 |   0.465 |     0.187 |     0     |      0.07  |         0.061 |         0.079 |      0     |
| lgb_synth   | CSI72     |  0.369 |   0.353 |   0.386 |     0.169 |     0     |      0.058 |         0.046 |         0.07  |      0     |
| lstm        | BSS_verde |  0.209 |   0.198 |   0.221 |     0.973 |     0     |      0.716 |         0.691 |         0.744 |      0     |
| lstm        | BSS3      |  0.233 |   0.223 |   0.244 |     0.783 |     0     |      0.74  |         0.723 |         0.758 |      0     |
| lstm        | F1_verde  |  0.506 |   0.494 |   0.518 |     0.244 |     0     |      0.127 |         0.116 |         0.138 |      0     |
| lstm        | CSI72     |  0.478 |   0.462 |   0.496 |     0.278 |     0     |      0.167 |         0.153 |         0.181 |      0     |
| mos_lgb     | BSS_verde |  0.2   |   0.189 |   0.212 |     0.964 |     0     |      0.707 |         0.681 |         0.734 |      0     |
| mos_lgb     | BSS3      |  0.241 |   0.231 |   0.251 |     0.79  |     0     |      0.748 |         0.732 |         0.765 |      0     |
| mos_lgb     | F1_verde  |  0.511 |   0.498 |   0.524 |     0.249 |     0     |      0.131 |         0.122 |         0.141 |      0     |
| mos_lgb     | CSI72     |  0.454 |   0.437 |   0.471 |     0.254 |     0     |      0.143 |         0.131 |         0.155 |      0     |
| mos_lin     | BSS_verde |  0.165 |   0.155 |   0.177 |     0.929 |     0     |      0.672 |         0.646 |         0.699 |      0     |
| mos_lin     | BSS3      |  0.207 |   0.196 |   0.217 |     0.756 |     0     |      0.714 |         0.698 |         0.73  |      0     |
| mos_lin     | F1_verde  |  0.489 |   0.477 |   0.503 |     0.227 |     0     |      0.11  |         0.101 |         0.119 |      0     |
| mos_lin     | CSI72     |  0.435 |   0.419 |   0.451 |     0.235 |     0     |      0.124 |         0.112 |         0.136 |      0     |

Diebold–Mariano (Brier diário do verde, modelo − B1c; negativo = modelo melhor):

| model       | ref   |   dif_media_brier_verde |       DM |   p |
|:------------|:------|------------------------:|---------:|----:|
| B0          | B1c   |                  0.0189 |   5.5554 |   0 |
| B1          | B1c   |                  0.0202 |   5.2846 |   0 |
| Bclim       | B1c   |                 -0.0397 | -13.2426 |   0 |
| lgb_G0      | B1c   |                 -0.05   | -15.0694 |   0 |
| lgb_G01     | B1c   |                 -0.0502 | -15.2154 |   0 |
| lgb_G012    | B1c   |                 -0.0508 | -15.3579 |   0 |
| lgb_G0123   | B1c   |                 -0.0508 | -15.3658 |   0 |
| lgb_G01234  | B1c   |                 -0.0511 | -14.8896 |   0 |
| lgb_G012345 | B1c   |                 -0.0558 | -15.9625 |   0 |
| lgb_NOLOCAL | B1c   |                 -0.0555 | -15.8889 |   0 |
| lgb_best    | B1c   |                 -0.0548 | -16.1262 |   0 |
| lgb_bin     | B1c   |                 -0.0547 | -16.0972 |   0 |
| lgb_preft   | B1c   |                 -0.0509 | -15.2488 |   0 |
| lgb_synth   | B1c   |                 -0.0472 | -14.5157 |   0 |
| lstm        | B1c   |                 -0.0561 | -16.1223 |   0 |
| mos_lgb     | B1c   |                 -0.0554 | -15.6193 |   0 |
| mos_lin     | B1c   |                 -0.0527 | -16.2901 |   0 |

### 5.5 Generalização espacial (local novo + período futuro)

| exp      | model    |   BSS_verde |    BSS3 |   AUC_verde |   F1_verde@p* |   F1_macro_w |
|:---------|:---------|------------:|--------:|------------:|--------------:|-------------:|
| loso_all | B1c      |      -0.526 |  -0.519 |     nan     |         0.373 |        0.532 |
| loso_all | lgb_best |       0.17  |   0.212 |       0.887 |         0.482 |        0.603 |
| loso_all | lgb_bin  |       0.168 | nan     |       0.886 |         0.488 |      nan     |
| loso_all | lstm     |       0.171 |   0.212 |       0.89  |         0.492 |        0.601 |
| loso_all | mos_lgb  |       0.157 |   0.205 |       0.875 |         0.485 |        0.596 |
| loso_all | B0       |      -0.748 |  -0.757 |     nan     |         0.282 |        0.45  |
| loso_all | Bclim    |       0     |   0     |       0.766 |         0.323 |        0.459 |
| loso_all | B1       |      -0.764 |  -0.55  |     nan     |         0.262 |        0.471 |
| lro_all  | B1c      |      -0.549 |  -0.525 |     nan     |         0.372 |        0.53  |
| lro_all  | lgb_best |       0.168 |   0.211 |       0.886 |         0.479 |        0.601 |
| lro_all  | lgb_bin  |       0.168 | nan     |       0.886 |         0.485 |      nan     |
| lro_all  | lstm     |       0.159 |   0.202 |       0.886 |         0.483 |        0.595 |
| lro_all  | mos_lgb  |       0.154 |   0.202 |       0.874 |         0.482 |        0.594 |
| lro_all  | B0       |      -0.748 |  -0.757 |     nan     |         0.282 |        0.45  |
| lro_all  | Bclim    |       0     |   0     |       0.766 |         0.323 |        0.459 |
| lro_all  | B1       |      -0.764 |  -0.55  |     nan     |         0.262 |        0.471 |

Janelas em 72 h:

| exp      | model    |   POD |   FAR |   CSI |   %recom_verde |   %recom_vermelho |
|:---------|:---------|------:|------:|------:|---------------:|------------------:|
| loso_all | B1c      | 0.466 | 0.527 | 0.307 |         38.568 |            38.901 |
| loso_all | lgb_best | 0.777 | 0.496 | 0.441 |         37.601 |            38.722 |
| loso_all | lgb_bin  | 0.733 | 0.472 | 0.443 |         40.139 |            36.962 |
| loso_all | lstm     | 0.725 | 0.439 | 0.462 |         40.171 |            35.585 |
| loso_all | mos_lgb  | 0.692 | 0.473 | 0.427 |         41.935 |            34.546 |
| loso_all | B0       | 0.334 | 0.665 | 0.201 |         29.335 |            49.178 |
| loso_all | Bclim    | 0.713 | 0.673 | 0.289 |         21.921 |            58.981 |
| loso_all | B1       | 0.325 | 0.657 | 0.2   |         26.65  |            39.643 |
| lro_all  | B1c      | 0.471 | 0.528 | 0.309 |         37.895 |            38.557 |
| lro_all  | lgb_best | 0.779 | 0.498 | 0.44  |         37.069 |            38.702 |
| lro_all  | lgb_bin  | 0.733 | 0.474 | 0.442 |         39.561 |            37.022 |
| lro_all  | lstm     | 0.731 | 0.458 | 0.452 |         38.893 |            36.419 |
| lro_all  | mos_lgb  | 0.693 | 0.475 | 0.426 |         41.37  |            34.472 |
| lro_all  | B0       | 0.334 | 0.665 | 0.201 |         29.335 |            49.178 |
| lro_all  | Bclim    | 0.713 | 0.673 | 0.289 |         21.921 |            58.981 |
| lro_all  | B1       | 0.325 | 0.657 | 0.2   |         26.65  |            39.643 |

Wilcoxon pareado entre locais:

| esquema   | model    | ref   | metric    |   n_locais |   mediana_dif |   locais_melhor |      p |
|:----------|:---------|:------|:----------|-----------:|--------------:|----------------:|-------:|
| loso      | B1c      | B1    | BSS_verde |         12 |        0.2332 |              10 | 0.0024 |
| loso      | B1c      | B1    | CSI72     |         12 |        0.1073 |              12 | 0.0005 |
| loso      | lgb_best | B1    | BSS_verde |         12 |        0.9871 |              12 | 0.0005 |
| loso      | lgb_best | B1    | CSI72     |         12 |        0.2302 |              12 | 0.0005 |
| loso      | lgb_bin  | B1    | BSS_verde |         12 |        0.9857 |              12 | 0.0005 |
| loso      | lgb_bin  | B1    | CSI72     |         12 |        0.2391 |              12 | 0.0005 |
| loso      | lstm     | B1    | BSS_verde |         12 |        0.9922 |              12 | 0.0005 |
| loso      | lstm     | B1    | CSI72     |         12 |        0.2598 |              12 | 0.0005 |
| loso      | mos_lgb  | B1    | BSS_verde |         12 |        0.9739 |              12 | 0.0005 |
| loso      | mos_lgb  | B1    | CSI72     |         12 |        0.2326 |              12 | 0.0005 |
| loso      | B0       | B1    | BSS_verde |         12 |        0.0437 |               7 | 0.5693 |
| loso      | B0       | B1    | CSI72     |         12 |       -0.0208 |               4 | 0.4238 |
| loso      | Bclim    | B1    | BSS_verde |         12 |        0.8057 |              12 | 0.0005 |
| loso      | Bclim    | B1    | CSI72     |         12 |        0.0682 |               9 | 0.0161 |
| loso      | lgb_best | B1c   | BSS_verde |         12 |        0.6906 |              12 | 0.0005 |
| loso      | lgb_best | B1c   | CSI72     |         12 |        0.1384 |              12 | 0.0005 |
| loso      | lgb_bin  | B1c   | BSS_verde |         12 |        0.6891 |              12 | 0.0005 |
| loso      | lgb_bin  | B1c   | CSI72     |         12 |        0.1413 |              12 | 0.0005 |
| loso      | lstm     | B1c   | BSS_verde |         12 |        0.6957 |              12 | 0.0005 |
| loso      | lstm     | B1c   | CSI72     |         12 |        0.1596 |              12 | 0.0005 |
| loso      | mos_lgb  | B1c   | BSS_verde |         12 |        0.6773 |              12 | 0.0005 |
| loso      | mos_lgb  | B1c   | CSI72     |         12 |        0.1246 |              12 | 0.0005 |
| loso      | B0       | B1c   | BSS_verde |         12 |       -0.1923 |               1 | 0.0024 |
| loso      | B0       | B1c   | CSI72     |         12 |       -0.1257 |               1 | 0.001  |
| loso      | Bclim    | B1c   | BSS_verde |         12 |        0.5141 |              12 | 0.0005 |
| loso      | Bclim    | B1c   | CSI72     |         12 |       -0.0549 |               3 | 0.2036 |
| loso      | B1       | B1c   | BSS_verde |         12 |       -0.2332 |               2 | 0.0024 |
| loso      | B1       | B1c   | CSI72     |         12 |       -0.1073 |               0 | 0.0005 |
| lro       | B1c      | B1    | BSS_verde |         12 |        0.2332 |              10 | 0.0024 |
| lro       | B1c      | B1    | CSI72     |         12 |        0.1084 |              12 | 0.0005 |
| lro       | lgb_best | B1    | BSS_verde |         12 |        0.9911 |              12 | 0.0005 |
| lro       | lgb_best | B1    | CSI72     |         12 |        0.2302 |              12 | 0.0005 |
| lro       | lgb_bin  | B1    | BSS_verde |         12 |        0.9892 |              12 | 0.0005 |
| lro       | lgb_bin  | B1    | CSI72     |         12 |        0.2401 |              12 | 0.0005 |
| lro       | lstm     | B1    | BSS_verde |         12 |        0.9654 |              12 | 0.0005 |
| lro       | lstm     | B1    | CSI72     |         12 |        0.2489 |              12 | 0.0005 |
| lro       | mos_lgb  | B1    | BSS_verde |         12 |        0.973  |              12 | 0.0005 |
| lro       | mos_lgb  | B1    | CSI72     |         12 |        0.2341 |              12 | 0.0005 |
| lro       | B0       | B1    | BSS_verde |         12 |        0.0437 |               7 | 0.5693 |
| lro       | B0       | B1    | CSI72     |         12 |       -0.0208 |               4 | 0.4238 |
| lro       | Bclim    | B1    | BSS_verde |         12 |        0.8057 |              12 | 0.0005 |
| lro       | Bclim    | B1    | CSI72     |         12 |        0.0682 |               9 | 0.0161 |
| lro       | lgb_best | B1c   | BSS_verde |         12 |        0.6877 |              12 | 0.0005 |
| lro       | lgb_best | B1c   | CSI72     |         12 |        0.1314 |              12 | 0.0005 |
| lro       | lgb_bin  | B1c   | BSS_verde |         12 |        0.6858 |              12 | 0.0005 |
| lro       | lgb_bin  | B1c   | CSI72     |         12 |        0.138  |              12 | 0.0005 |
| lro       | lstm     | B1c   | BSS_verde |         12 |        0.6957 |              12 | 0.0005 |
| lro       | lstm     | B1c   | CSI72     |         12 |        0.1463 |              12 | 0.0005 |
| lro       | mos_lgb  | B1c   | BSS_verde |         12 |        0.6733 |              12 | 0.0005 |
| lro       | mos_lgb  | B1c   | CSI72     |         12 |        0.1239 |              12 | 0.0005 |
| lro       | B0       | B1c   | BSS_verde |         12 |       -0.1923 |               3 | 0.0093 |
| lro       | B0       | B1c   | CSI72     |         12 |       -0.1283 |               1 | 0.001  |
| lro       | Bclim    | B1c   | BSS_verde |         12 |        0.5073 |              12 | 0.0005 |
| lro       | Bclim    | B1c   | CSI72     |         12 |       -0.0529 |               3 | 0.2036 |
| lro       | B1       | B1c   | BSS_verde |         12 |       -0.2332 |               2 | 0.0024 |
| lro       | B1       | B1c   | CSI72     |         12 |       -0.1084 |               0 | 0.0005 |

![Figura 8 – BSS do verde por local na validação espacial (traço = mediana).](figs/f08_espacial.png)

*Figura 8 – BSS do verde por local na validação espacial (traço = mediana).*


**Melhor modelo pela validação espaço-temporal (LOSO, média dos postos de BSS do verde e CSI 72 h): `lstm`.**

### 5.6 Réplica do método original (Paranaguá)

Réplica (XGBoost treinado com ERA5+ruído, só Paranaguá) avaliada nas previsões reais de 2024–2025,
comparável à Tabela 1 da qualificação (original: XGBoost F1 macro 0,541; B1 0,506; B0 0,423):

| model   | band   |   acc |   F1_macro |   F1_macro_w |   rec_verm_w |   rec_verde_w |   prec_verde_w |
|:--------|:-------|------:|-----------:|-------------:|-------------:|--------------:|---------------:|
| B0      | 1-24   | 0.691 |      0.457 |        0.457 |        0.822 |         0.265 |          0.266 |
| B0      | 25-48  | 0.656 |      0.409 |        0.409 |        0.795 |         0.205 |          0.205 |
| B0      | 49-72  | 0.651 |      0.403 |        0.403 |        0.791 |         0.194 |          0.194 |
| B0      | 1-72   | 0.666 |      0.423 |        0.423 |        0.803 |         0.221 |          0.222 |
| B0      | 1-6    | 0.691 |      0.457 |        0.457 |        0.823 |         0.265 |          0.266 |
| B1      | 1-24   | 0.737 |      0.514 |        0.514 |        0.865 |         0.333 |          0.32  |
| B1      | 25-48  | 0.731 |      0.505 |        0.505 |        0.86  |         0.318 |          0.311 |
| B1      | 49-72  | 0.724 |      0.496 |        0.496 |        0.854 |         0.307 |          0.294 |
| B1      | 1-72   | 0.731 |      0.505 |        0.505 |        0.86  |         0.32  |          0.308 |
| B1      | 1-6    | 0.738 |      0.514 |        0.514 |        0.866 |         0.335 |          0.32  |
| rep_xgb | 1-24   | 0.77  |      0.573 |        0.566 |        0.803 |         0.589 |          0.336 |
| rep_xgb | 25-48  | 0.756 |      0.552 |        0.551 |        0.793 |         0.552 |          0.32  |
| rep_xgb | 49-72  | 0.751 |      0.545 |        0.545 |        0.787 |         0.528 |          0.31  |
| rep_xgb | 1-72   | 0.759 |      0.557 |        0.554 |        0.794 |         0.556 |          0.322 |
| rep_xgb | 1-6    | 0.779 |      0.589 |        0.58  |        0.808 |         0.629 |          0.348 |

Paranaguá em 2025 com todos os modelos:

| model       |   BSS_verde |   AUC_verde |   F1_verde@p* |   F1_macro_w |
|:------------|------------:|------------:|--------------:|-------------:|
| rep_xgb     |       0.04  |       0.825 |         0.389 |        0.554 |
| B0          |      -0.885 |     nan     |         0.209 |        0.422 |
| B1          |      -0.643 |     nan     |         0.312 |        0.508 |
| B1c         |      -0.77  |     nan     |         0.355 |        0.529 |
| Bclim       |       0     |       0.716 |         0.292 |        0.487 |
| lgb_G0      |       0.082 |       0.816 |         0.39  |        0.548 |
| lgb_G01     |       0.086 |       0.818 |         0.395 |        0.549 |
| lgb_G012    |       0.092 |       0.823 |         0.404 |        0.55  |
| lgb_G0123   |       0.097 |       0.825 |         0.404 |        0.551 |
| lgb_G01234  |       0.11  |       0.838 |         0.405 |        0.56  |
| lgb_G012345 |       0.158 |       0.866 |         0.464 |        0.596 |
| lgb_NOLOCAL |       0.158 |       0.865 |         0.462 |        0.589 |
| lgb_best    |       0.128 |       0.854 |         0.445 |        0.582 |
| lgb_bin     |       0.129 |       0.854 |         0.444 |      nan     |
| lgb_preft   |       0.102 |       0.831 |         0.416 |        0.556 |
| lgb_synth   |       0.052 |       0.809 |         0.377 |        0.535 |
| lstm        |       0.149 |       0.854 |         0.448 |        0.581 |
| mos_lgb     |       0.141 |       0.848 |         0.452 |        0.589 |
| mos_lin     |       0.101 |       0.83  |         0.401 |        0.552 |

### 5.7 Interpretação


![Figura 9 – Importância das variáveis (|SHAP| médio, classe verde).](figs/f09_shap.png)

*Figura 9 – Importância das variáveis (|SHAP| médio, classe verde).*


![Figura 10 – Exemplo de previsão de 72 h: observado, regra na NWP e P(verde) do melhor modelo.](figs/f10_exemplo.png)

*Figura 10 – Exemplo de previsão de 72 h: observado, regra na NWP e P(verde) do melhor modelo.*


## 6. Discussão e conclusões

### 6.1 A regra aplicada direto na previsão numérica é o ponto fraco do método atual

- **Verde é raro.** Pelo Quadro 4, a hora verde ocorre em 5–16 % do tempo conforme o local (Tabela 1). O critério que mais derruba a classe é o ΔT < 2 °C (ar úmido e frio, de 26 a 54 % das horas), seguido de vento fora da faixa e chuva. Prever a condição boa é, portanto, um problema de evento raro.
- **A regra na NWP crua (B1, o caminho do HDS) erra mais do que acerta.**
  - Taxa de acerto do verde: 0,26.
  - CSI das janelas de 72 h: 0,20.
  - BSS de −0,76 em relação à climatologia. Ou seja, uma previsão sim/não que é pior do que usar a frequência histórica.
  - Os pequenos erros de T, UR, vento e chuva da NWP mudam a classe porque os limiares são estreitos. Exemplo: a faixa verde do vento vai de 3,2 a 6,5 km/h.
- **Corrigir o viés antes de aplicar a regra (B1c) melhora, mas não resolve.** O F1 do verde vai de 0,26 para 0,38 e o CSI72 de 0,20 para 0,31. A previsão continua determinística e o BSS continua negativo (−0,51).

### 6.2 Prever a probabilidade da classe muda o patamar

Todos os modelos probabilísticos treinados com previsões reais superam B1 e B1c com folga. Os ganhos são significativos no bootstrap por dias (IC 95 % fora de zero), no teste de Diebold–Mariano (p < 0,001 em todos) e no teste de Wilcoxon por local, com 12 de 12 locais melhores.

Teste 2025, 12 locais, 1–72 h:

| | BSS verde | F1 verde | CSI 72 h | POD 72 h | FAR 72 h |
|---|---|---|---|---|---|
| B1 (regra na NWP, HDS) | −0,76 | 0,26 | 0,20 | 0,33 | 0,66 |
| B1c (regra na NWP corrigida) | −0,51 | 0,38 | 0,31 | 0,47 | 0,52 |
| LightGBM G012345 | **0,204** [0,194–0,216] | **0,51** | **0,456** | 0,80 | 0,49 |
| MOS-LightGBM + regra | 0,200 [0,189–0,212] | 0,51 | 0,454 | 0,72 | **0,45** |
| LightGBM binário P(verde) | 0,190 | 0,50 | 0,454 | 0,76 | 0,47 |

Três modelos empatam no topo dentro do IC: o classificador direto de 3 classes (LightGBM com todas as variáveis), o binário de P(verde) e o MOS, que pós-processa T, UR, vento e chuva e aplica a regra sobre cenários.

- **Vantagem do MOS:** dá a menor taxa de falso alarme e as horas recomendadas com maior proporção de verde.
- **Vantagem do classificador direto:** mais simples, com melhor discriminação (AUC 0,905 contra 0,890).
- **Validação espacial:** o critério pré-registrado (posto médio de BSS e CSI72 na validação deixando um local de fora) escolheu o lgb_best, empatado com o binário.

A habilidade cai pouco com o horizonte. O BSS do verde vai de 0,24 (1–6 h) a 0,18 (49–72 h), e a AUC fica acima de 0,88 até 72 h (Figura 4). A previsão para 48 h e para 72 h tem praticamente a mesma qualidade.

### 6.2.1 Modelo de sequência (LSTM bidirecional)

A LSTM recebe as mesmas 100 variáveis do LightGBM, mas trata as 72 h de cada emissão como uma sequência e prevê a trajetória inteira de uma vez.

- **Probabilidade hora a hora: empate com o LightGBM.**
  - BSS do verde de 0,209 [0,198–0,221], contra 0,204 do LightGBM G012345.
  - Diferença pareada de +0,005 (IC −0,000 a +0,010). Diebold–Mariano p = 0,30.
  - O BSS das 3 classes é um pouco pior (0,233 contra 0,247): a LSTM separa pior o amarelo do vermelho, o que importa pouco para a decisão.
- **Janelas: ganho pequeno, mas significativo.**
  - CSI72 de 0,478, contra 0,456 do LightGBM (diferença de +0,023, IC +0,017 a +0,028), com menos falsos alarmes (FAR 0,455 contra 0,484).
  - A vantagem aparece sobretudo no modo conservador (limiar ≈ 0,5, cerca de 61 % das horas recomendadas verdes). Nesse modo a LSTM detecta 37 % das janelas, contra 28 % do LightGBM, com a mesma precisão.
  - **Por que isso acontece:** prever a sequência inteira dá probabilidades mais coerentes de uma hora para a outra, e as janelas saem menos fragmentadas.
- **Espaço.**
  - Deixando um local de fora (LOSO), ficou empatada no BSS (0,171 contra 0,170) e melhor no CSI72 (0,459 contra 0,437). Pelo critério pré-registrado (posto de BSS + CSI72 no LOSO), a LSTM passa a ser o modelo escolhido.
  - Deixando a região de fora (LRO), ficou um pouco abaixo no BSS (0,159 contra 0,168): com menos locais no treino, a rede sofre mais do que as árvores.
- **Custo e leitura.**
  - Cerca de 3 min por treino em CPU, contra cerca de 1 min do LightGBM, e uma dependência a mais (PyTorch).
  - A rede é menos interpretável: não há SHAP direto.
  - **Leitura:** a LSTM não muda o patamar, que foi dado pelas previsões reais e pelo conjunto de modelos numéricos. Ela acrescenta um refinamento na forma das janelas, que é justamente a saída operacional.

### 6.3 O que pesou: as variáveis derivadas e o conjunto de modelos numéricos

A ablação (Figura 3), feita no teste 2025, sem tocar nos dados de teste para escolher, mostra o ganho de cada grupo de variáveis:

| Grupo adicionado | BSS do verde | Efeito |
|---|---|---|
| G0, variáveis brutas | 0,131 | ponto de partida |
| + G1, físicas (es, ea, VPD, ΔT, Td e margens aos limiares) | 0,133 | praticamente nulo |
| + G2, temporais (médias móveis, amplitude, horas desde a chuva) | 0,141 | pequeno |
| + G3, erro local medido − NWP na emissão | 0,141 | nulo no agregado |
| + G4, derivadas da NWP (mínimo e máximo da janela, elevação solar, climatologia) | 0,144 | pequeno |
| + G5, várias NWP (ECMWF, GFS e o espalhamento entre elas) | **0,204** | o maior salto |

- **Variáveis derivadas da física.** A intuição de usar es, ea e DPV estava certa no sentido físico, mas o modelo de árvores já reconstrói essas relações a partir de T e UR. O ganho real veio de ter mais de uma previsão numérica e da discordância entre elas, que funciona como um indicador de incerteza.
- **Medição local de T e UR.** O modelo sem nenhuma variável que dependa da medição local (NOLOCAL) teve BSS de 0,202, contra 0,204 com ela. A medição só ajuda nas primeiras horas: na faixa 1–6 h, o BSS é 0,240 com a medição e 0,228 sem.
- **Consequência prática.** Para 48–72 h, o sistema pode funcionar só com as previsões numéricas e a climatologia do ponto. A medição local vale como correção de curto prazo e como fonte de rótulo para recalibrar o modelo, não como entrada indispensável.
- **Hiperparâmetros.** A configuração ajustada (árvores rasas e mais regularizadas) venceu na validação cruzada de 2024, mas ficou um pouco abaixo da configuração padrão no teste 2025 (0,192 contra 0,204). A diferença é pequena. Ela indica que a escolha do conjunto de variáveis importa mais do que o ajuste fino dos hiperparâmetros.

### 6.4 O modelo generaliza para locais e regiões não vistos

Dois esquemas de validação espacial:

- **LOSO:** treina com 11 locais em 2024 e prevê o 12º em 2025.
- **LRO:** retira também a região do local testado, com um raio de 100 km.

Resultados:

- A perda em relação ao teste com o local presente no treino foi pequena: BSS de 0,192 no teste comum, 0,170 no LOSO e 0,168 no LRO. O CSI72 foi de 0,454, 0,437 e 0,44, respectivamente.
- Todos os 12 locais tiveram BSS positivo no LOSO, inclusive os de fora do Paraná (Dourados, Rio Verde e Sorriso).
- O local mais difícil é Paranaguá (BSS de 0,05 a 0,08). É litorâneo, tem ΔT quase sempre baixo e brisa marítima mal representada na grade de 25–31 km.
- **Leitura.** Um único modelo regional, treinado com vários pontos, pode ser aplicado em uma propriedade nova sem dados históricos locais, com perda pequena. Isso é exatamente o que um estudo com uma única cidade não consegue demonstrar.

### 6.5 Por que o método original rende pouco

A réplica (Paranaguá, XGBoost treinado em ERA5 + ruído AR(1)) reproduziu os números da Tabela 1 da qualificação. O F1 macro foi de 0,557, contra 0,541 no original, e B0/B1 ficaram iguais.

| Modelo, no mesmo teste de Paranaguá 2025 | BSS do verde | CSI72 |
|---|---|---|
| Réplica (XGBoost, ERA5 + ruído) | 0,040 | 0,385 |
| LightGBM com previsões reais e vários locais (lgb_best) | 0,128 | 0,433 |
| LightGBM G012345 (configuração padrão) | 0,158 | — |

O controle mostra que a principal limitação não é o algoritmo: é o treino com ruído sintético.

- O LightGBM treinado só com ERA5 + ruído (lgb_synth) caiu para 0,095 no conjunto de locais.
- Pré-treinar no sintético e ajustar no real (lgb_preft) também ficou abaixo do treino direto no real (0,142 contra 0,204).
- O ruído sintético não reproduz a estrutura dos erros da NWP: eles dependem do regime meteorológico, do horário e do evento de chuva.
- Um ano de previsões arquivadas reais vale mais do que nove anos de reanálise com ruído.

### 6.6 Recomendação operacional para janelas de 48 h e 72 h

1. **Modelo.** O essencial é usar previsões de pelo menos dois modelos numéricos (best_match, ECMWF e GFS) e as variáveis temporais e derivadas, com treino em vários locais e retreino anual à medida que o arquivo de previsões cresce. A escolha do algoritmo é secundária:
   - **LSTM bidirecional:** dá as melhores janelas (CSI72 0,48) e é a escolha se o objetivo principal é indicar janelas.
   - **LightGBM:** empata na probabilidade horária, é mais simples, mais rápido e interpretável. É a referência robusta e generaliza um pouco melhor para regiões sem nenhum local no treino.
   - **MOS + regra:** a opção quando se quer mostrar ao usuário as variáveis previstas.
   - **Combinação:** a média das probabilidades da LSTM e do LightGBM é um passo seguinte natural.
2. **Saída.** Publicar P(verde) por hora, não apenas a cor, e marcar como janela 2 horas ou mais seguidas acima do limiar. Há dois modos de limiar:
   - **Modo "não perder janelas" (p* ≈ 0,16–0,22, máximo F1):**
     - detecta cerca de 75–80 % das janelas reais;
     - cerca de metade das janelas indicadas é falso alarme;
     - só 38–44 % das horas recomendadas são de fato verdes, e 34–38 % são vermelhas.
   - **Modo conservador (p* ≈ 0,5, precisão do verde ≥ 60 %):**
     - 60–67 % das horas recomendadas são verdes e o vermelho cai para 20–26 %;
     - detecta só cerca de 25 % das janelas.
   - O modo conservador é o adequado para decidir a aplicação. O outro serve para o planejamento logístico ("pode surgir janela amanhã à tarde").
3. **Expectativa realista.** Mesmo o melhor modelo explica cerca de 20 % da incerteza do verde em relação à climatologia. Ao longo de 72 h, a hora verde segue difícil de cravar porque depende de quatro variáveis próximas de limiares estreitos ao mesmo tempo. O sistema deve ser apresentado como apoio à decisão com probabilidade, e a confirmação no momento da aplicação continua com a medição local.

### 6.7 Próximos passos

- Trocar os rótulos e as "medições" de ERA5 por estações automáticas do INMET, que estava previsto como fase T4. É o teste decisivo, porque o semáforo da reanálise é mais suave do que o de um ponto real.
- Ampliar o arquivo de previsões quando 2026 estiver disponível, para ter dois anos de treino real.
- Recalibrar o limiar por local ou por estação do ano, e avaliar o valor econômico (custo de reaplicação contra custo de espera) para escolher p* por cultura e produto.


## 7. Limitações

- Rótulos e "medições locais" vêm do ERA5 (~31 km), não de estação: o modelo aprende o semáforo da reanálise.
  A fase seguinte substitui ambos por estações automáticas do INMET.
- Previsões arquivadas só de 2024–2025: um ano de treino real.
- Chuva da janela t+1…t+4 pode usar até 4 h de rodada posterior à emissão para h > 68 (afeta todos os métodos igualmente).
- A cópula dos cenários (MOS) usa correlação dos resíduos por lead, sem dependência temporal explícita (Schaake shuffle).

## 8. Reprodutibilidade

Código em `src/`, orquestrado por `run_all.sh` (retomável; marcadores em `state/`). Predições em
`results/preds/`, métricas em `results/m_*.csv`, figuras em `results/figs/`.
