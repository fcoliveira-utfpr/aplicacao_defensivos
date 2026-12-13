# aplicacao_defensivos

# Previsão de janelas de aplicação de defensivos (48 h e 72 h)

Testes de método para prever, hora a hora, a **classe do semáforo de pulverização** (verde / amarelo / vermelho) e as **janelas de aplicação** (≥ 2 h verdes seguidas) para as próximas 48 e 72 h. As entradas são previsões numéricas do tempo (NWP) e a temperatura e a umidade medidas no local.

O trabalho reavalia o método de ML de uma qualificação de mestrado (sistema HDS, UTFPR). Esse método usava uma única cidade, treino com ERA5 + ruído sintético e XGBoost de 3 classes. Aqui ele foi ampliado para 12 locais produtores de grãos, treino com previsões reais arquivadas e validação cruzada no tempo **e** no espaço.

## Pergunta operacional

Num instante qualquer *I* (quando o usuário abre o app), dispõe-se de:

- **medição local**: T e UR das últimas 24 h (estação de baixo custo);
- **NWP** para as próximas 72 h: T, UR, vento, rajada, chuva, nebulosidade (best_match, ECMWF IFS, GFS);
- **local e calendário**: lat/lon/altitude, hora, dia do ano.

Prever, para *t* = *I*+1 … *I*+72, a classe pela regra do semáforo (Quadro 4: ΔT, UR, T, vento a 2 m e chuva) e a probabilidade de existir janela em 0–48 h e 0–72 h.

## Principais resultados

Teste em 2025, 12 locais, horizonte de 1–72 h (detalhes em [results/discussao.md](results/discussao.md)):

| Modelo | BSS verde | F1 verde | CSI janelas 72 h |
|---|---|---|---|
| B1: regra aplicada à NWP bruta (método atual) | −0,76 | 0,26 | 0,20 |
| B1c: regra na NWP com correção de viés | −0,51 | 0,38 | 0,31 |
| LightGBM, todas as variáveis (G012345) | 0,204 | 0,51 | 0,456 |
| MOS-LightGBM + regra sobre cenários | 0,200 | 0,51 | 0,454 |
| **LSTM bidirecional** | **0,209** | — | **0,478** |

- Os modelos probabilísticos superam B1 e B1c com folga. Os ganhos são significativos no bootstrap, no teste de Diebold–Mariano e em 12 de 12 locais.
- O maior ganho vem de usar **várias NWP** e o espalhamento entre elas (grupo G5). As variáveis físicas derivadas pouco acrescentam.
- A medição local de T/UR só ajuda nas primeiras ~6 h.
- O modelo **generaliza para locais e regiões não vistos**: BSS de 0,17 deixando um local de fora e também deixando a região de fora.
- A principal fraqueza do método original é o **treino com ruído sintético**, não o algoritmo.

O relatório completo, com tabelas e figuras, está em [results/relatorio_tecnico.md](results/relatorio_tecnico.md). A versão HTML, com as figuras embutidas, é [results/relatorio_tecnico.html](results/relatorio_tecnico.html).

## Estrutura

```
.
├── README.md
├── run_all.sh              # pipeline retomável (s01 → s10)
├── run_full.sh             # repete o download até completar e depois roda run_all.sh
├── requirements.txt        # ambiente principal (.venv)
├── requirements-lstm.txt   # ambiente da LSTM (.venv_lstm, PyTorch)
├── docs/
│   ├── PLANO.md            # desenho experimental completo
│   └── RETOMAR.md          # como retomar uma execução interrompida
├── src/
│   ├── common.py           # caminhos, anos de treino/teste, horizontes, regiões, dobras
│   ├── sites.py            # os 12 locais (coordenadas)
│   ├── labels.py           # regra do semáforo, ΔT, DPV, janelas
│   ├── features.py         # pares (emissão × horizonte) e grupos de variáveis G0–G5
│   ├── mlib.py             # CV espaço-temporal, modelos, predições
│   └── s01_… s10_*.py      # etapas do pipeline
├── data/
│   ├── csv/                # espelho CSV compactado e versionado
│   ├── era5/, fcst/        # cache Parquet (recriado de data/csv/)
│   └── pairs/              # cache Parquet (recriado de data/csv/)
├── results/                # métricas (m_*.csv), figuras, relatório, discussão
│   └── preds/              # predições por experimento (não versionado)
├── state/                  # marcadores de etapa e configurações escolhidas (não versionado)
└── logs/                   # logs por etapa (não versionado)
```

## Pipeline

| Etapa | O que faz | Saídas |
|---|---|---|
| `s01_download` | ERA5 2015–2025 + Open-Meteo Previous Runs 2024–25 (3 NWP), 12 locais | `data/era5`, `data/fcst` |
| `s02_climatologia` | % de horas verdes, janelas por dia, impedimentos | `results/t1_*.csv`, f01–f02 |
| `s03_pairs` | pares emissão × horizonte com grupos G0–G5 (real e sintético) | `data/pairs` |
| `s04_ablation` | linhas de base (B0, Bclim, B1, B1c) + LightGBM G0…G012345 e sem medição local | `results/preds`, `state/best_cfg.json` |
| `s05_tune` | busca aleatória de hiperparâmetros (CV espaço-temporal em 2024) | `lgb_best` |
| `s06_models` | binário, MOS linear/LGBM + cenários + regra, réplica XGB, sintético, pré-treino + ajuste fino | `results/preds` |
| `s07_spatial` | deixa um local de fora (LOSO); deixa a região de fora com raio de 100 km (LRO) | `results/preds/loso_*`, `lro_*` |
| `s07b_lstm` | LSTM bidirecional sobre a trajetória de 72 h (OOF, teste, LOSO/LRO) | `results/preds/*__lstm` |
| `s08_eval` | métricas horárias e de janelas, bootstrap, Diebold–Mariano, Wilcoxon | `results/m_*.csv`, `best_model.json` |
| `s09_figs` | figuras f03–f10 | `results/figs` |
| `s10_report` | relatório técnico (md + html), com a discussão de `results/discussao.md` | `results/relatorio_tecnico.*` |

### Desenho de validação

- **Tempo:** treino em 2024 e teste final intocado em 2025. A seleção de variáveis, hiperparâmetros e limiar usa só a CV interna de 2024, com purga de 4 dias entre blocos.
- **Espaço:** LOSO (12 dobras) e LRO (sem a região e sem locais a menos de 100 km).
- **Lead estrito:** para o horizonte *h* usa-se só a rodada disponível em *I*.
- **Incerteza:** bootstrap por blocos de dias, Diebold–Mariano (Brier diário) e Wilcoxon entre locais.

## Como executar

Requisitos: macOS ou Linux, [uv](https://docs.astral.sh/uv/), Python 3.12 e acesso à internet (API Open-Meteo). Os ambientes `.venv` e `.venv_lstm` são criados automaticamente na primeira execução.

```bash
./run_all.sh                 # roda (ou retoma) todas as etapas pendentes
./run_all.sh status          # mostra o que já foi feito
./run_all.sh refazer s08     # apaga o marcador de s08 e das etapas seguintes

# em segundo plano (pode fechar o terminal)
nohup ./run_all.sh > logs/run_all.out 2>&1 &
```

Cada etapa grava `state/<etapa>.done` ao terminar. Dentro das etapas longas, os resultados parciais (por local e por modelo) são reaproveitados, então basta rodar de novo depois de uma interrupção. O script usa `caffeinate` para o Mac não dormir; no Linux, remova esse prefixo em `run_all.sh`.

Execução completa em CPU (Mac Intel): cerca de 11 h de modelagem depois do download, das quais ~5 h na LSTM. Espaço em disco: cerca de 1,3 GB.

Uma etapa pode ser rodada isoladamente, com um subconjunto de locais e saída separada (`results/` e `state/` vão para `HDS_OUT`):

```bash
HDS_SITES=paranagua,cascavel HDS_OUT=/tmp/teste_hds .venv/bin/python src/s04_ablation.py
```

Isso não funciona via `run_all.sh`, que sempre lê os marcadores em `state/` na raiz.

## Dados

- Os espelhos CSV estão em `data/csv/`, comprimidos como `.csv.gz`. Os CSVs de `data/csv/pairs/` ficam no asset `aplicacao_defensivos_pairs_csv_v1.tar` da [Release `dados-csv-v1`](https://github.com/fcoliveira-utfpr/aplicacao_defensivos/releases/tag/dados-csv-v1); o checksum e a contagem estão em `src/data_release.json`. Os demais CSVs pequenos continuam no repositório. Para recriar os espelhos a partir dos Parquet locais, execute `./.venv/bin/python src/export_csv.py`.
- `s01_download.py` restaura os Parquet ausentes: baixa os CSVs pairs da Release e os demais CSVs do GitHub quando faltam. Para fazer essa restauração explicitamente, execute `./.venv/bin/python src/import_csv.py --download`.
- **ERA5** (reanálise, via Open-Meteo Historical Weather API), 2015–2025: faz o papel de “medição local” e de verdade (rótulo).
- **Previous Runs API** (Open-Meteo), 22/01/2024 a 28/12/2025, rodadas D1–D3 de best_match, ECMWF IFS 0,25° e GFS: as previsões usadas como entrada.
- **Locais:** Paranaguá (referência do trabalho original), Medianeira, Cascavel, Toledo, Londrina, Ponta Grossa, Guarapuava, Pato Branco (PR), Passo Fundo (RS), Dourados (MS), Rio Verde (GO) e Sorriso (MT).

## Próximos passos

- Trocar rótulos e medições do ERA5 por estações automáticas do INMET (fase T4).
- Incluir 2026 no arquivo de previsões para ter dois anos de treino real.
- Calibrar o limiar por local ou estação do ano e avaliar o valor econômico (curva custo/perda).
