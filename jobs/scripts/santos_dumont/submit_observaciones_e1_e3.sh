#!/usr/bin/env bash
# Envía los experimentos E1, E2 y E3 de observaciones-tesis/experimentos_pendientes.md.
#
#   E1  RFG k=10 en NarrativeQA-RAG (test), modelos base, consulta concatenada.
#   E2  RFG k en {1,3,5,7,10} en la partición dev, 4 datasets, modelos base.
#   E3  Embeddings cientes de contexto, k en {1,3,5,7,10}, partición dev, 4 datasets.
#
# Un trabajo por GPU. La QOS normal_h100 limita a 8 GPUs simultáneas por usuario,
# así que los trabajos se envían del más largo al más corto y Slurm los va
# arrancando en ese orden a medida que se liberan GPUs.
#
# Uso (desde la raíz del repo):
#   DRY_RUN=1 bash jobs/scripts/santos_dumont/submit_observaciones_e1_e3.sh   # solo imprime
#   bash jobs/scripts/santos_dumont/submit_observaciones_e1_e3.sh
#   ONLY=E3 bash jobs/scripts/santos_dumont/submit_observaciones_e1_e3.sh      # un grupo
#
# Seguridad de resultados:
#   - E1 escribe k10 junto a k1..k7 existentes (misma revisión que la tesis).
#   - E2 usa revisiones con sufijo -dev (experiments_concat_dev.yaml).
#   - E3 usa revisiones con sufijo -dev y un directorio de salida propio.
#   Ningún trabajo reescribe resultados de test ya usados en la disertación.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ACCOUNT="${ACCOUNT:-smartassistant}"
PARTITION="${PARTITION:-ict-h100}"
CPUS_PER_TASK="${CPUS_PER_TASK:-4}"
MEM="${MEM:-65536M}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/slurm}"
PYTHON_RUNNER="${PYTHON_RUNNER:-uv run python}"
DRY_RUN="${DRY_RUN:-0}"
ONLY="${ONLY:-}"
MANIFEST="${LOG_DIR}/observaciones_e1_e3_jobs.tsv"

RFG_SCRIPT="scripts/query_expansion/run_rfg_concat_experiment.py"
CTX_SCRIPT="scripts/evaluation/mteb/run_mteb_context_retrieval.py"
CFG_DEV="scripts/query_expansion/configs/experiments_concat_dev.yaml"
CFG_B64="scripts/query_expansion/configs/experiments_concat_b64.yaml"

mkdir -p "$LOG_DIR"

submit() {
  local group="$1" job_name="$2" time_limit="$3"
  shift 3
  if [[ -n "$ONLY" && "$ONLY" != "$group" ]]; then
    return
  fi
  local cmd
  cmd="$(printf ' %q' "$@")"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[dry-run] %-34s %-9s%s\n' "$job_name" "$time_limit" "$cmd"
    return
  fi
  local job_id
  job_id=$(sbatch --parsable \
    --job-name="$job_name" \
    --account="$ACCOUNT" \
    --partition="$PARTITION" \
    --time="$time_limit" \
    --cpus-per-task="$CPUS_PER_TASK" \
    --mem="$MEM" \
    --gres=gpu:1 \
    --chdir="$ROOT" \
    --output="${LOG_DIR}/${job_name}-%j.out" \
    --error="${LOG_DIR}/${job_name}-%j.err" \
    --wrap="set -euo pipefail
cd '${ROOT}'
export CUDA_VISIBLE_DEVICES=0
echo SLURM_JOB_ID=\$SLURM_JOB_ID
echo Node: \$(hostname)
echo Started: \$(date -Is)
${PYTHON_RUNNER}${cmd}
echo Finished: \$(date -Is)")
  printf '%s\t%s\t%s\t%s\n' "$job_id" "$group" "$job_name" "$(date -Is)" >> "$MANIFEST"
  echo "Submitted ${job_id}  ${job_name}"
}

rfg() {  # rfg <config> <dataset> <k>
  echo "$RFG_SCRIPT" --config "$1" \
    --experiment "$2-rfg-emb-base-gen-base-concat" \
    --expansion-k "$3" --skip-stage1
}

ctx() {  # ctx <dataset>
  local ds="$1"
  echo "$CTX_SCRIPT" --dataset "$ds" \
    --lora-path "DinoStackAI/Qwen3-Emb-4b-lora-ctx-${ds}" \
    --context-k 1 3 5 7 10 --stage1-top-k 10 \
    --max-doc-tokens 512 --no-truncate-stage2-total \
    --splits dev \
    --model-revision-template 'ctx-lora-{dataset}-k{k}-512-notrunc-dev' \
    --output-dir "results/mteb/context_512_notrunc_dev/${ds}/Qwen3-Emb-4b-lora-ctx-${ds}"
}

# Orden: del trabajo más largo al más corto (estimado con logs anteriores).
# shellcheck disable=SC2046
{
  submit E1 obs-e1-narrativeqa-test-k10 24:00:00 $(rfg "$CFG_B64" narrativeqa 10)

  for k in 10 7 5 3 1; do
    submit E2 "obs-e2-narrativeqa-dev-k${k}" 08:00:00 $(rfg "$CFG_DEV" narrativeqa "$k")
  done
  submit E3 obs-e3-narrativeqa-dev 06:00:00 $(ctx narrativeqa)

  for ds in bioasq-resplit qasper telco-dpr; do
    for k in 10 7 5 3 1; do
      submit E2 "obs-e2-${ds}-dev-k${k}" 04:00:00 $(rfg "$CFG_DEV" "$ds" "$k")
    done
  done

  for ds in bioasq-resplit qasper telco-dpr; do
    submit E3 "obs-e3-${ds}-dev" 03:00:00 $(ctx "$ds")
  done
}

if [[ "$DRY_RUN" != "1" ]]; then
  echo
  echo "Manifiesto: ${MANIFEST}"
  echo "Monitor:    squeue -u \$USER -o '%.10i %.34j %.8T %.10M %R'"
fi
