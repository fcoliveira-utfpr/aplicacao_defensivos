#!/bin/bash
# Pipeline retomável: previsão de janelas de pulverização (48/72 h) — testes de método.
#
#   ./run_all.sh            roda (ou retoma) todas as etapas pendentes
#   ./run_all.sh status     mostra o que já foi feito
#   ./run_all.sh refazer sNN  apaga o marcador da etapa sNN e das seguintes (não apaga saídas parciais)
#
# Cada etapa grava state/<etapa>.done ao terminar; dentro das etapas longas os resultados
# parciais (por local/modelo) também são reaproveitados. Se a máquina desligar, basta rodar de novo.

cd "$(dirname "$0")" || exit 1
PY=".venv/bin/python"
STEPS=(s01_download s02_climatologia s03_pairs s04_ablation s05_tune s06_models s07_spatial s07b_lstm s08_eval s09_figs s10_report)
DESC=("baixar ERA5 + previsões arquivadas" "climatologia das janelas" "pares emissão x horizonte"
      "linhas de base + ablação de variáveis" "busca de hiperparâmetros" "MOS, binário, réplica, pré-treino"
      "validação espacial (LOSO e região)" "LSTM sequencial (OOF, teste, LOSO/LRO)"
      "métricas e estatística" "figuras" "relatório técnico")
mkdir -p state logs

status() {
  echo "== status $(date '+%d/%m/%Y %H:%M') =="
  for i in "${!STEPS[@]}"; do
    s=${STEPS[$i]}
    if [ -f "state/$s.done" ]; then m="FEITO  $(python3 -c "import json;print(json.load(open('state/$s.done'))['t'])" 2>/dev/null)"
    elif [ -f "state/$s.running" ]; then m="INTERROMPIDO/RODANDO (ver logs/$s.log)"
    else m="pendente"; fi
    printf "  %-18s %-40s %s\n" "$s" "${DESC[$i]}" "$m"
  done
}

if [ "$1" == "status" ]; then status; exit 0; fi
if [ "$1" == "refazer" ]; then
  apagar=0
  for s in "${STEPS[@]}"; do
    [[ "$s" == "$2"* ]] && apagar=1
    [ $apagar -eq 1 ] && rm -f "state/$s.done"
  done
  status; exit 0
fi

# ambiente
if [ ! -x ".venv_lstm/bin/python" ]; then
  echo "criando ambiente .venv_lstm (PyTorch para Mac Intel exige numpy < 2)"
  uv venv .venv_lstm --python 3.12 -q && uv pip install -q --python .venv_lstm/bin/python -r requirements-lstm.txt || exit 1
fi
if [ ! -x "$PY" ]; then
  echo "criando ambiente .venv"
  uv venv .venv --python 3.12 -q && uv pip install -q --python $PY -r requirements.txt || exit 1
fi

for i in "${!STEPS[@]}"; do
  s=${STEPS[$i]}
  [ -f "state/$s.done" ] && continue
  echo "$(date '+%H:%M:%S') >> $s — ${DESC[$i]}"
  touch "state/$s.running"
  tries=1; [ "$s" == "s01_download" ] && tries=3
  ok=0
  for t in $(seq 1 $tries); do
    # caffeinate impede o Mac de dormir enquanto a etapa roda
    PYS=$PY; [ "$s" == "s07b_lstm" ] && PYS=".venv_lstm/bin/python"
    if caffeinate -i $PYS -u "src/$s.py" >> "logs/$s.log" 2>&1; then ok=1; break; fi
    echo "   tentativa $t falhou (ver logs/$s.log)"; sleep 60
  done
  rm -f "state/$s.running"
  if [ $ok -eq 1 ]; then
    echo "{\"t\": \"$(date '+%Y-%m-%d %H:%M:%S')\"}" > "state/$s.done"
  else
    echo "ERRO em $s — ver logs/$s.log. Corrija e rode ./run_all.sh de novo."
    status > state/STATUS.txt
    exit 1
  fi
  status > state/STATUS.txt
done
echo "PIPELINE COMPLETO. Relatório: results/relatorio_tecnico.html"
status > state/STATUS.txt
