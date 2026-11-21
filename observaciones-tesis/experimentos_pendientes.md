# Experimentos pendientes para la versión final

Experimentos para ejecutar en segundo plano mientras se corrige el texto de la disertación. Cada uno indica qué hacer, para qué sirve, qué observación de la banca atiende y en qué etapa del plan (`plan_correcciones.md`) se usa el resultado.

## Principios

- **Ningún experimento reentrena modelos**, salvo el opcional de semillas (E9).
- **Se reutiliza todo lo cacheado.** Recuperaciones de primer estágio, expansiones del RFG, adaptadores LoRA publicados en Hugging Face y respuestas generadas.
- **Para elegir k no hace falta volver a evaluar en test.** Todos los valores de k ya están medidos en test. Solo falta medirlos en validación y leer el resultado de test del k elegido.

---

## E0 — Prerrequisito: código actualizado en la rama de correcciones

**Estado: completado (2026-11-17).** `fix/observaciones` está al día con `main`, que ya incluye `feature/result-analysis` (PR #5). La fusión es el commit `7b6b29c` y no tuvo conflictos. La carpeta de la tesis no cambió respecto a la etiqueta `tesis-original`.

Recursos que usan los experimentos siguientes y ya están en la rama:

- Código del RFG, HyDE, Query2Doc y embeddings cientes de contexto: `scripts/query_expansion/` y `src/tesis_unicamp/`.
- Scripts de Slurm por k: `run_rfg_concat_by_k_h100.sh`, `run_rfg_by_k_h100.sh` y `run_mteb_context_retrieval_*.sh`.
- Reportes con las tablas de k: `reports/rfg_k_v1/` y `reports/context_k_v1/`.
- Puntajes de generación **por consulta**: `results/ragas-reference/**/reference_traditional_scores.json`.

Pendiente menor: `main` incluye el archivo sobrante `uv.lock.conflicted.bak`, que se puede borrar en un commit aparte.

---

## Resumen y prioridad

| ID | Experimento | Obs. | GPU estimada | Prioridad |
|---|---|---|---|---|
| E1 | RFG con k=10 en NarrativeQA-RAG (test) | 2.11 | 1 trabajo, 12–24 h | Alta |
| E2 | Selección de k del RFG en validación | 1.4 | 20 trabajos de 2–24 h | Alta |
| E3 | Selección de k de los embeddings cientes de contexto en validación | 1.4 | 4 trabajos de ~1–3 h | Alta |
| E4 | Reevaluar el segundo estágio guardando rankings por consulta | 2.10, 1.13 | ~8 trabajos de ~1 h, solo embeddings | Alta |
| E5 | Evaluación Oracle de la generación | 1.14 | 8 corridas de generación | Media |
| E6 | Evidencia del resplit de BioASQ | 2.4 | 1–2 trabajos de ~1 h | Media |
| E7 | Generación con top-10 frente a top-5 | 2.5 | 4 corridas de generación | Media-baja |
| E8 | Medición de costo y latencia en inferencia | 2.6, 1.2 | 1–2 trabajos de ~2 h | Media-baja |
| E9 | Semillas múltiples del recuperador (opcional) | 1.5 | ~30 h en total | Baja |

**Orden sugerido de envío:** E1, E2, E3 y E4 a la vez. Cuando terminen, E5 y E6. E7, E8 y E9 solo si queda tiempo.

---

## E1 — RFG con k=10 en NarrativeQA-RAG (test)

**Observación:** 2.11, una curva llega a k=7 y las demás a k=10.
**Etapa del plan:** 3.9, que pasa de explicar la ausencia a completar el dato.

**Situación encontrada.** En `reports/rfg_k_v1/rfg_full_metrics.csv` faltan las filas `narrativeqa, base, base, k=10`. El trabajo `rfg-narrativeqa-rfg-emb-base-gen-base-k10` se canceló a las 4 h porque el script envía trabajos de 4 h por defecto (`TIME=04:00:00`). La partición `ict-h100` no tiene límite de tiempo. NarrativeQA tiene 10.479 consultas de test, por eso tarda más que los demás.

**Qué hacer.** Volver a enviar solo esa combinación con un límite de tiempo mayor. La primera recuperación ya está hecha.

```bash
K_VALUES=10 TIME=48:00:00 bash jobs/scripts/santos_dumont/run_rfg_concat_by_k_h100.sh \
  --experiment narrativeqa-rfg-emb-base-gen-base-concat --skip-stage1
```

La Figura `rfg_k` usa la variante con concatenación de la consulta original (`plot_rfg_k_concat.py`). La variante sin concatenación solo se usa con k=7 en la ablación, así que no hace falta para k=10.

**Finalidad.**
- Completar la Figura `rfg_k` y la tabla del apéndice.
- Recalcular el promedio macro por k y confirmar si k=7 sigue siendo el mejor valor global.

**Dónde se usa.** `7_paper_2.tex`: figura `fig:rfg_k`, párrafos de las líneas 190–192 y la limitación de la línea 384, que dejaría de mencionar el k=10 faltante.

**Salida esperada:** `datasets/query_expansion/narrativeqa/…-concat/k10/` y el JSON de MTEB correspondiente en `results/mteb/`.

---

## E2 — Selección de k del RFG en validación

**Observación:** 1.4, k elegido sobre test.
**Etapa del plan:** 4.1, 4.7, 5.2 y 6.2.

**Qué hacer.**
1. Crear `scripts/query_expansion/configs/experiments_concat_dev.yaml`, copia de `experiments_concat.yaml` con dos cambios:
   - `split: dev`
   - `stage2_model_revision_template: "rfg-{dataset}-emb-{embedding}-gen-{generation}-concat-k{k}-dev"`, para no sobrescribir los resultados de test.
2. Ejecutar solo la configuración base/base, que es la usada para elegir k, en los cuatro datasets con k ∈ {1, 3, 5, 7, 10}. **Sin** `--skip-stage1`, porque la primera recuperación sobre `dev` todavía no existe para el RFG.

```bash
TIME=24:00:00 bash jobs/scripts/santos_dumont/run_rfg_concat_by_k_h100.sh \
  --dataset <dataset> --config scripts/query_expansion/configs/experiments_concat_dev.yaml
```

Hay que filtrar los experimentos base/base de cada dataset. Antes de enviar, conviene verificar con `--list` que el wrapper transmite `--config`.

**Datos disponibles para validación.** La recuperación base sobre `dev` existe en los cuatro datasets (`datasets/retrieved_inmemory/<ds>/vllm-offline-b128*/dev`).

| Dataset | Consultas en dev |
|---|---|
| BioASQ-RAG-Resplit | 916 |
| NarrativeQA-RAG | 3.425 |
| Qasper-RAG | 890 |
| Telco-DPR-RAG | 243 |

**Finalidad.**
- Elegir k por dataset y por promedio macro usando validación.
- Leer en las tablas existentes de test el nDCG@10 del k elegido y compararlo con el k elegido sobre test.
- La diferencia mide el sesgo optimista que señaló la banca. Si es pequeña, la conclusión del capítulo se sostiene.

**Dónde se usa.** Una frase y una tabla pequeña en `7_paper_2.tex` o en el apéndice, y la limitación de la línea 384.

---

## E3 — Selección de k de los embeddings cientes de contexto en validación

**Observación:** 1.4.
**Etapa del plan:** 4.1, 5.2 y 6.2.

**Qué hacer.** Ejecutar la evaluación de dos estágios sobre `dev` con los mismos adaptadores y parámetros que en test, que corresponden a la configuración de 512 tokens sin truncamiento.

```bash
uv run python scripts/evaluation/mteb/run_mteb_context_retrieval.py \
  --dataset <dataset> \
  --lora-path <adaptador ctx del dataset> \
  --splits dev \
  --context-k 1 3 5 7 10 --stage1-top-k 10 --max-doc-tokens 512 \
  --model-revision-template 'ctx-lora-{dataset}-k{k}-512-notrunc-dev'
```

Para Qasper hay que añadir `--paper-scoped`. Se puede partir de `jobs/scripts/santos_dumont/run_mteb_context_retrieval_512_notrunc_h100.sh` cambiando `--splits` y el sufijo del template.

**Finalidad.** La misma que E2, aplicada al cap. 6. En test el mejor k varió por dataset y se eligió k=5 como compromiso (`8_paper_3.tex:276` y `:384`). Este experimento dice qué k se habría elegido sin mirar el test.

**Costo.** Bajo. Solo se codifican embeddings, sin LLM generativo.

---

## E4 — Reevaluar el segundo estágio guardando rankings por consulta

**Observación:** 2.10 (significancia) y 1.13 (análisis pareado por consulta).
**Etapa del plan:** 5.3, 5.5 y 6.1.

**Situación encontrada.**

| Componente | ¿Hay rankings por consulta? |
|---|---|
| Recuperación de primer estágio, base y LoRA | Sí, en `retrieved_docs.json` y `stage1_retrieved.json` |
| Generación | Sí, en `results/ragas-reference/**/reference_traditional_scores.json` |
| Segundo estágio del RFG, HyDE, Query2Doc y embeddings con contexto | **No**, MTEB solo guardó métricas agregadas |

**Qué hacer.**
1. Activar en el runner de MTEB el guardado de predicciones por consulta. Es un cambio pequeño en `src/tesis_unicamp/evaluation/mteb/runner.py` y `context_retrieval.py`, con la opción de predicciones de MTEB 2.x.
2. Reevaluar solo las configuraciones que se citan en la disertación:
   - RFG k=7, HyDE y Query2Doc con modelos base, en 4 datasets. Las expansiones ya están en `datasets/query_expansion/`, así que **no se vuelve a llamar al LLM**.
   - Embeddings con contexto: primer y segundo estágio con k=5, en 4 datasets.

**Finalidad.** Calcular nDCG@10 por consulta para aplicar pruebas pareadas (permutación o Wilcoxon, con intervalo bootstrap). Permite afirmar, por ejemplo, si la mejora de 0,78 del segundo estágio es significativa o debe tratarse como equivalencia.

**Control de calidad.** El nDCG@10 medio recalculado debe coincidir con las tablas de la tesis antes de usarlo.

---

## E5 — Evaluación Oracle de la generación

**Observación:** 1.14, separar errores de recuperación y de generación.
**Etapa del plan:** 5.6 y 5.7.

**Qué hacer.**
1. Script nuevo, `scripts/analysis/build_oracle_retrieval.py`. Para cada consulta de test toma el top-5 del recuperador Dense-FT y, si no contiene ninguna passagem relevante, reemplaza la de rango 5 por una passagem gold de los qrels. Esto implementa el "oracle parcial" que propuso la banca: al menos una passagem relevante en el contexto. Guarda el resultado en `datasets/retrieved_inmemory/<ds>/oracle-dense-ft/test/retrieved_docs.json`, con el mismo formato.
2. Generar con `run_rag_generation.py` apuntando `--retrieved-dir` a esa carpeta, con top-5, para el generador base y para CA-FT. Son 8 corridas.
3. Calcular las métricas con `run_rag_reference_metrics_traditional.sh`.

**Finalidad.**
- La distancia entre el pipeline real y el Oracle mide cuánto se pierde por errores de recuperación.
- La distancia entre el Oracle y una respuesta perfecta mide cuánto se pierde en la generación.
- Mientras corre, la versión barata del plan (5.6) estratifica los resultados existentes según si el top-5 ya contenía una passagem relevante.

**Costo.** Similar a las corridas top-5 ya hechas. Solo inferencia con vLLM.

---

## E6 — Evidencia del resplit de BioASQ

**Observación:** 2.4.
**Etapa del plan:** 3.2.

**Situación encontrada.** El texto actual justifica el resplit por el tamaño reducido del test golden (`5_E2E-RAGBench.tex:122`). En la defensa la justificación fue otra: el nDCG cercano a 0,98 del test original frente a valores menores en otra partición. No encontré ese resultado guardado en `results/` ni en `logs/`.

**Qué hacer.** Evaluar el recuperador base, y opcionalmente el Dense-FT, sobre el BioASQ-RAG original con sus particiones originales, usando `--dataset bioasq` en el runner de MTEB. Reportar el nDCG@10 por partición frente al del resplit.

**Finalidad.** Documentar con números la anomalía que motivó el resplit y alinear el texto con la explicación dada a la banca.

**Costo.** Bajo. Solo embeddings. Si el corpus original no está indexado, hay que indexarlo primero.

---

## E7 — Generación con top-10 frente a top-5

**Observación:** 2.5.
**Etapa del plan:** 3.6.

**Qué hacer.** Repetir la generación del pipeline final, Dense-FT con CA-FT, usando `top_k: 10` en los 4 datasets. Registrar tiempo total y tokens de prompt.

**Finalidad.** Justificar el top-5 con datos: cuánto cambia la calidad y cuánto crece el costo. Si no se ejecuta, el plan conserva la justificación textual de costo de contexto.

---

## E8 — Medición de costo y latencia en inferencia

**Observación:** 2.6 (costos) y 1.2 (afirmaciones de eficiencia).
**Etapa del plan:** 5.1 y 6.3.

**Qué hacer.** Script nuevo de medición sobre una muestra fija de 500 consultas de test por dataset. Medir tiempo por consulta y memoria máxima de GPU en cuatro configuraciones:

| Configuración | Qué incluye |
|---|---|
| Recuperación densa de un estágio | Solo embeddings |
| Embeddings con contexto | Primer y segundo estágio |
| RFG | Primera recuperación, generación con Qwen3-8B y segunda recuperación |
| HyDE | Generación de 8 passagens y recuperación |

**Finalidad.**
- Respaldar con números la afirmación de que los embeddings con contexto evitan el costo de llamar a un LLM.
- Complementar la tabla de costo de entrenamiento, que sale de los logs sin cómputo (plan 5.1).

---

## E9 — Semillas múltiples del recuperador (opcional)

**Observación:** 1.5.
**Etapa del plan:** 4.2 y 4.7.

**Qué hacer.** Reentrenar solo el recuperador Dense-FT con dos semillas adicionales y evaluar con MTEB. Tiempos de una corrida, según los logs:

| Dataset | Tiempo por corrida |
|---|---|
| Telco-DPR-RAG | 0,7 h |
| Qasper-RAG | 2,1 h |
| NarrativeQA-RAG | 4,5 h |
| BioASQ-RAG-Resplit | 7,1 h |

El total aproximado es de 30 h de GPU. Los generadores y los embeddings con contexto quedan fuera porque cada corrida tarda entre 5 y más de 30 h.

**Finalidad.** Reportar media y desviación estándar del componente más barato, como evidencia parcial de estabilidad. El resto queda como trabajo futuro.

---

## Análisis sin GPU que dependen de estos experimentos

Son scripts del plan (Etapa 5) que corren en CPU. Pueden empezar con los datos ya disponibles y actualizarse cuando terminen los experimentos.

| Análisis | Datos ya disponibles | Se completa con |
|---|---|---|
| Tabla de costo de entrenamiento (5.1) | `logs/*.log` y `logs/slurm/` | E8 |
| Calibración de k (5.2) | Tablas de k en test y cálculo leave-one-dataset-out | E1, E2 y E3 |
| Significancia en recuperación (5.3) | Primer estágio base y LoRA | E4 |
| Significancia en generación (5.4) | `reference_traditional_scores.json` | — |
| Análisis pareado por consulta (5.5) | Generación por consulta | E4 |
| Separación de errores (5.6) | `retrieved_docs.json` y generación por consulta | E5 |

---

## Ejecución de E1, E2 y E3 (2026-11-17)

Se enviaron los tres experimentos con un único script:

```bash
bash jobs/scripts/santos_dumont/submit_observaciones_e1_e3.sh       # DRY_RUN=1 para solo imprimir
```

- **Un trabajo por GPU, 25 en total.** La QOS `normal_h100` limita a 8 GPUs simultáneas por usuario, así que Slurm los va arrancando en el orden de envío: del más largo al más corto.
- **Manifiesto de IDs:** `logs/slurm/observaciones_e1_e3_jobs.tsv`. Los logs se llaman `logs/slurm/obs-e*-*.out|err`.
- **Configuraciones nuevas del RFG:**
  - `experiments_concat_b64.yaml` (E1): igual a la original, con lote de generación 64.
  - `experiments_concat_dev.yaml` (E2): partición `dev`, lote 64 y revisión MTEB con sufijo `-dev`.
- **Lote de generación de 8 a 64.** La decodificación es greedy, con temperatura 0. El lote solo cambia cuántos prompts recibe vLLM a la vez, y con 8 la H100 quedaba subutilizada. Las salidas pueden diferir mínimamente por efectos numéricos del lote, sin cambiar el método.
- **E3 no usa `run_mteb_context_retrieval_512_notrunc_h100.sh`.** Ese wrapper agrega su propio `--model-revision-template` al final, que pisaría el sufijo `-dev`. Como MTEB sobrescribe por defecto, habría borrado los resultados de test de la tesis. Por eso el script llama directamente a `run_mteb_context_retrieval.py` con los mismos parámetros, y guarda en `results/mteb/context_512_notrunc_dev/`.
- **Resultados de referencia verificados.** Los valores de la tesis coinciden con `results/mteb/rfg/` (RFG con concatenación) y `results/mteb/context_512_notrunc/` (cap. 6). La validación replica exactamente esas configuraciones.

| Experimento | Dónde quedan los resultados |
|---|---|
| E1 | `datasets/query_expansion/narrativeqa/narrativeqa-rfg-emb-base-gen-base-concat/k10/test/` y `results/mteb/rfg/narrativeqa/`, revisión `…-concat-k10` |
| E2 | `datasets/query_expansion/<ds>/<ds>-rfg-emb-base-gen-base-concat/k*/dev/` y `results/mteb/rfg/<ds>/`, revisión `…-concat-k*-dev` |
| E3 | `results/mteb/context_512_notrunc_dev/<ds>/` |

## Resultados de E1, E2 y E3 (2026-11-18)

Los 25 trabajos terminaron sin errores. Ningún resultado de test usado en la disertación fue modificado. Solo se agregó k=10 de NarrativeQA.

Análisis reproducible:

```bash
uv run python scripts/analysis/k_selection_dev.py
```

Salidas en `reports/k_selection_dev/`: `k_grid.csv` con todos los valores, `selection.csv` con el k de cada regla y `resumen.md` con las tablas.

### E1: k=10 en NarrativeQA-RAG (test)

nDCG@10 = **80,38**, mayor que con k=7 (79,35). Con los cuatro datasets completos, el promedio macro en test queda así:

| k | Macro test | Ganancia frente a la recuperación sin expansión (65,65) |
|---|---|---|
| 5 | 68,49 | +2,83 |
| 7 | 68,89 | +3,23 |
| 10 | **69,41** | **+3,76** |

**Consecuencia para el cap. 5.** La tesis eligió k=7 porque el promedio de k=10 no era comparable (`7_paper_2.tex:190–192`). Con el dato completo, k=10 es el mejor valor macro, y NarrativeQA-RAG también alcanza su mejor resultado con k=10. Sin embargo, en BioASQ-RAG el RFG con k=10 (78,36) queda por debajo de la recuperación sin expansión (78,47). Con k=7 superaba la línea base en los cuatro datasets.

**Decisión del autor (2026-11-21):** mantener k=7 en las tablas del cap. 5 como compromiso. Solo k=5 y k=7 superan la recuperación sin expansión en los cuatro datasets, y k=7 tiene el mayor promedio de los dos. El texto explicará que k=10 tiene el mejor promedio macro. Los cambios concretos están en `plan_correcciones.md`, micropasos 3.8b a 3.9d.

Nota: E1 usó lote de generación 64 y las corridas de k=1 a 7 usaron lote 8. Con decodificación greedy la diferencia debería ser solo numérica.

### E2: selección de k del RFG en validación

| Regla de selección | k elegido | Pérdida media en test frente al mejor k de cada dataset |
|---|---|---|
| Mejor k de test por dataset (referencia) | 5, 10, 10, 7 | 0,00 |
| Mejor k de dev por dataset | 7, 10, 10, 10 | −0,12 |
| Mejor k macro en dev | 10 | −0,23 |
| Mejor k macro en test, excluyendo cada dataset | 10 | −0,23 |

Validación elige k=10 como valor global, igual que test con los datos completos. El sesgo por elegir k en test es de 0,12 a 0,23 puntos de nDCG@10 en promedio.

### E3: selección de k de los embeddings cientes de contexto en validación

| Regla de selección | k elegido | Pérdida media en test |
|---|---|---|
| Mejor k de test por dataset (referencia) | 1, 5, 5, 7 | 0,00 |
| Mejor k de dev por dataset | 3, 7, 5, 5 | −0,19 |
| Mejor k macro en dev | **5** | −0,25 |
| Mejor k macro en test, excluyendo cada dataset | 5, 3, 7, 5 | −0,56 |

**Validación elige k=5, el mismo valor que la tesis eligió en test** (`8_paper_3.tex:384`). La conclusión del cap. 6 se mantiene sin cambios.

## Seguimiento

| ID | Enviado | Job ID | Terminado | Resultado revisado |
|---|---|---|---|---|
| E0 | [x] | — | [x] | [x] |
| E1 | [x] 2026-11-17 | 800921, límite 24 h. Reemplaza a 800895, de 12 h, cancelado a los 2 min | [x] 2 h 15 min | [x] |
| E2 | [x] 2026-11-17 | 800896–800900, 800902–800916 | [x] 5–47 min c/u | [x] |
| E3 | [x] 2026-11-17 | 800901, 800917–800919 | [x] 12–37 min c/u | [x] |
| E4 | [ ] | | [ ] | [ ] |
| E5 | [ ] | | [ ] | [ ] |
| E6 | [ ] | | [ ] | [ ] |
| E7 | [ ] | | [ ] | [ ] |
| E8 | [ ] | | [ ] | [ ] |
| E9 | [ ] | | [ ] | [ ] |
