# Como retomar

**Você (terminal):**

```bash
cd aplicacao_defensivo
./run_all.sh status      # o que já foi feito
nohup ./run_all.sh > logs/run_all.out 2>&1 &   # roda/retoma em segundo plano (pode fechar o terminal)
```

**No Claude Code:** abra esta pasta e diga **"retomar"**. O Claude deve:

1. Ler `state/STATUS.txt` (ou rodar `./run_all.sh status`) e o fim do log da etapa pendente em `logs/`.
2. Se alguma etapa deu erro: ler o log, corrigir o script em `src/` e relançar `./run_all.sh`.
3. Se ainda está rodando: informar o progresso (`tail logs/<etapa>.log`).
4. Se completou: ler `results/m_*.csv`, `results/best_model.json` e as figuras; escrever a análise em
   `results/discussao.md` (melhor modelo, ganhos com IC, generalização espacial, papel das variáveis derivadas
   e da medição local, recomendação operacional para 48/72 h); rodar `./run_all.sh refazer s10` e
   `./run_all.sh` para regenerar o relatório com a discussão.

## Etapas

| Etapa | O que faz | Saídas |
|---|---|---|
| s01_download | ERA5 2015–2025 + Previous Runs 2024–25 (3 NWP), 12 locais | `data/era5`, `data/fcst` |
| s02_climatologia | % horas verdes, janelas/dia, impedimentos | `results/t1_*.csv`, f01–f02 |
| s03_pairs | pares emissão × horizonte com grupos G0–G5 (real e sintético) | `data/pairs` |
| s04_ablation | B0, Bclim, B1, B1c + LightGBM G0…G012345 e sem medição local | `results/preds`, `state/best_cfg.json` |
| s05_tune | busca aleatória de hiperparâmetros (CV espaço-temporal 2024) | `lgb_best` |
| s06_models | binário, MOS linear/LGBM + cenários + regra, réplica XGB, sintético, pré-treino+ajuste fino | `results/preds` |
| s07_spatial | deixa um local de fora; deixa a região de fora (+100 km) | `results/preds/loso_*`, `lro_*` |
| s08_eval | métricas horárias e de janelas, bootstrap, Diebold–Mariano, Wilcoxon | `results/m_*.csv` |
| s09_figs | figuras f03–f10 | `results/figs` |
| s10_report | relatório técnico md + html | `results/relatorio_tecnico.*` |

Plano completo: [PLANO.md](PLANO.md). Visão geral: [README](../README.md).
