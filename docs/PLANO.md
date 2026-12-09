# Plano — previsão de janelas de pulverização (48 h e 72 h)

## 1. Pergunta operacional (o que o modelo precisa responder)

Num instante qualquer **I** (quando o usuário abre o app), com:

- **medido no local**: temperatura (T) e umidade relativa (UR) das últimas 24 h (estação de baixo custo);
- **previsão numérica (NWP)** para as próximas 72 h: T, UR, vento, rajada, chuva, nebulosidade;
- **local e calendário**: lat/lon/altitude, hora, dia do ano;

prever, para cada hora t = I+1 … I+72, a **classe do semáforo pela regra existente** (Quadro 4) e,
a partir dela, as **janelas (≥ 2 h verdes seguidas)** em 0–48 h e 0–72 h, com probabilidade.

Consequências para o desenho:
- Vento e chuva **não** são medidos com confiança no local → vêm só da NWP. A medição local entra
  para corrigir T, UR e ΔT (e, indiretamente, o regime do dia).
- A emissão pode ocorrer em **qualquer hora** → treinar com emissões em várias horas do dia (não só 06 h).
- A regra é parametrizável → preferir modelos que preveem as **variáveis** e aplicam a regra depois
  (não ficam presos aos limiares).

## 2. Dados

| Papel | Fase 1 (ERA5) | Fase 2 (INMET) |
|---|---|---|
| "Medição local" T/UR (entradas) | ERA5 no ponto | T/UR da estação automática INMET |
| Verdade (rótulo) | regra aplicada ao ERA5 | regra aplicada à estação INMET (vento 10 m→2 m, chuva do pluviômetro) |
| Previsão (entradas) | Open-Meteo Previous Runs D1–D3 (best_match, ECMWF IFS, GFS), 2024–2025 | idem |
| Treino longo / pré-treino | ERA5 2015–2023 + ruído calibrado (réplica do original) | idem |

- Fase 1: 12 locais (já baixando). Fase 2: ampliar para 30–50 estações INMET em regiões de grãos
  (PR, SC, RS, MS, GO, MT), com controle de qualidade e falhas, para que a validação espacial tenha
  locais suficientes.
- Limitação: previsões arquivadas só cobrem 2024–2025. Mitigações: muitos locais juntos; pré-treino
  com ERA5+ruído e ajuste fino com previsão real; testar a API Historical Forecast (2022+) como
  extensão.
- Lead estrito: para horizonte h, usar só a rodada disponível em I
  (previous_day = ceil((h+4)/24), incluindo a janela de chuva t−2…t+4).

## 3. Modelos a testar

**A. Linhas de base**
- B0 Persistência (mesma hora, último dia observado).
- Bclim Climatologia P(classe | local, mês, hora).
- B1 Regra aplicada à NWP bruta (o que os apps fazem).
- B1c Regra aplicada à NWP com correção simples de viés (regressão linear / mapeamento de quantis por
  local × hora × lead + último erro medido de T/UR). Linha de base forte: se o ML não bater esta,
  não agrega valor.

**B. Classificação direta (formulação do original, melhorada)**
- LightGBM/XGBoost multiclasse, um modelo com todos os locais, h como variável.
- Variante binária P(verde), já que a janela depende só do verde.
- Entradas extras: várias NWP (ECMWF+GFS+best_match), viés atual da NWP em I, climatologia do local.
- Réplica do original: treino ERA5+ruído (Paranaguá só) → mostra o efeito da diferença treino/teste.

**C. Pós-processamento das variáveis + regra (proposta principal)**
- Prever a distribuição de T, UR (ou ΔT), vento a 2 m e ocorrência de chuva em cada t:
  - C1 MOS/EMOS linear (Gaussiana para T/UR, truncada para vento, logística para chuva);
  - C2 LightGBM de quantis ou NGBoost (distribucional, não linear).
- Gerar cenários com dependência entre variáveis (cópula gaussiana dos resíduos) e no tempo
  (ordem de postos / Schaake shuffle) → aplicar a regra a cada cenário → P(verde) por hora e
  **P(existir janela)** por período.
- Vantagens: vale para qualquer critério configurado; a medição local de T/UR entra naturalmente como
  correção de viés que se dissipa com o horizonte; interpretável.

**D. Modelos de sequência (só se B/C estabilizarem)**
- Seq2seq (LSTM/TCN ou Transformer pequeno): entrada = 24 h medidas + 72 h de NWP, saída = 72 h de
  variáveis corrigidas ou de classes. Prevê a trajetória inteira de uma vez (coerência temporal
  das janelas).

**E. Calibração e decisão (para todos)**
- Calibração isotônica por faixa de horizonte.
- Limiar de P(verde) escolhido por objetivo operacional (ex.: precisão do verde ≥ 60 %, ou curva de
  valor econômico custo/perda), e não por F1 macro.

**Grupos de variáveis (testados de forma incremental, desde o início)**
- G0 bruto: T, UR medidas em I; NWP em t; calendário; h.
- G1 físico (de T e UR): es, ea, DPV, ΔT, Tw, Td, T − Td, umidade absoluta; distância a cada limiar
  da regra (ΔT − 2, 8 − ΔT, UR − 60, 28 − T, U2 − 3,2, 6,5 − U2), no medido e no previsto.
- G2 temporal (só passado ≤ I): médias móveis 3/6/12/24 h, amplitude 24 h (Tmax − Tmin, URmax − URmin),
  tendências (Δ 1 h, 3 h), horas desde a última chuva, chuva acumulada 24/72 h.
- G3 erro local: diferença medido − NWP em I e sua média móvel 24 h (viés recente da previsão).
- G4 NWP derivado: ΔT/DPV previstos, amplitude prevista do dia-alvo, mín./máx. da janela t−2…t+4,
  posição solar (elevação do sol / horas desde o nascer) em vez de só a hora.
- Indicador de inversão: noite + nebulosidade baixa + vento previsto fraco + amplitude alta.

**Ablações**
- Com × sem medição local de T/UR (ganho por horizonte: esperado alto em 0–12 h, pequeno em 48–72 h).
- Uma NWP × várias NWP.
- Treino ERA5+ruído × previsão real × pré-treino + ajuste fino.
- Um local × todos os locais juntos.

## 4. Validação cruzada no tempo e no espaço

Objetivo: estimar o desempenho em **local novo** e **período futuro**, que é o uso real.

**Tempo**
- Teste final intocado: **2025**. Nada de ajuste olhando 2025.
- Dentro do treino: blocos mensais com origem móvel (*rolling origin*) e **intervalo de 4 dias**
  (≥ 72 h de alvo + 24 h de defasagens) entre treino e validação, porque emissões vizinhas
  compartilham horas-alvo e janelas.
- Agrupar por data de emissão (todas as 72 h de uma emissão no mesmo bloco).
- Para o pré-treino ERA5: deixar um ano de fora (2015–2023).

**Espaço**
- Deixar um local de fora (LOSO).
- **Blocos espaciais / regiões** (Oeste PR, Centro-Sul PR, Norte PR, Litoral, RS, MS, GO, MT),
  com zona de exclusão (ex.: tirar do treino locais a < 100 km do teste), porque células ERA5
  (~31 km) e estações vizinhas são correlacionadas.

**Espaço × tempo (avaliação principal)**
- Treino: locais ≠ s, período ≤ 2024 → teste: local s em 2025. Repetir para todo s.
- Ajuste de hiperparâmetros e de limiar sempre **aninhado** dentro das dobras de treino.

**Incerteza e comparação**
- Bootstrap por blocos de dias para intervalos de confiança.
- Teste de Diebold–Mariano (Brier) entre modelo e B1/B1c.
- Resultados por local, estação do ano e faixa de horizonte (1–24, 25–48, 49–72 h).

## 5. Métricas

- **Por hora**: Brier skill score vs. climatologia, diagrama de confiabilidade, AUC-ROC e AUC-PR do
  verde, recall do vermelho, precisão do verde; F1 macro e acurácia só para comparar com o original.
- **Por janela (o que importa ao produtor)**, em 0–48 h e 0–72 h:
  - acerto (POD), falso alarme (FAR) e CSI de janelas (sobreposição ≥ 1 h);
  - erro no horário de início;
  - % das horas recomendadas que de fato foram verdes / vermelhas;
  - horas aptas aproveitadas.
- **Valor econômico** (curva custo/perda de Richardson).

## 6. Etapas

1. **F0 Dados** — ERA5 + Previous Runs 12 locais (em andamento); climatologia de janelas.
2. **F1 Baselines + réplica** do original (Paranaguá e todos os locais).
3. **F2 Classificação direta** juntando todos os locais + ablações.
4. **F3 Pós-processamento + regra** (C1, C2, cenários).
5. **F4 Calibração, limiar operacional** e simulação diária (emissões em várias horas, janelas 48/72 h).
6. **F5 INMET** como verdade e como "medição local"; ampliar para 30–50 estações; repetir F1–F4.
7. **F6 Sequência** (opcional) e síntese: tabelas, figuras, recomendação de modelo.
