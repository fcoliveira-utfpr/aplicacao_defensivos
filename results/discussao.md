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
