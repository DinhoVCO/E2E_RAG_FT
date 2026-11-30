# Plan de levantamiento y correcciones — versión final de la disertación

Documento base: `tesis/Dissertation_Ronaldinho_Olivera_2026_V1_correções/`
Fuente de observaciones: `observaciones-tesis/observaciones.md`

## Principios del plan

1. **Cambios mínimos en el documento.** Se prefiere añadir una frase, una nota al pie, una línea en una leyenda o un párrafo corto antes que reestructurar secciones.
2. **Primero lo que ya está medido.** Se usan resultados existentes en `results/`, `datasets/retrieved*/`, `datasets/generated/`, `datasets/query_expansion/` y `logs/`. No se reentrena ningún modelo.
3. **Después lo fácil de replicar.** Solo se ejecuta cómputo nuevo si es inferencia barata y opcional (Oracle).
4. **Puerta de confirmación.** Antes de iniciar cada etapa se presenta la lista de micropasos y se espera tu aprobación. Puedes aprobar, descartar o modificar cada micropaso.
5. **Trazabilidad.** Cada micropaso indica la observación de la banca, el archivo y la línea aproximada, y el tipo de cambio.

Tipos de cambio: **[T]** texto nuevo o reescritura corta · **[L]** leyenda o nota al pie · **[D]** análisis con datos ya medidos · **[C]** cómputo nuevo (opcional).

---

## Diagnóstico previo (levantamiento ya realizado)

### Lo que el documento ya cubre parcialmente

| Obs. | Qué existe hoy | Qué falta |
|---|---|---|
| 1.2 / 1.7 | Discusión del cap. 4 aclara que las métricas no miden fidelidad factual (`6_paper_1.tex:730`). Limitaciones en cap. 7 lo mencionan. | El Resumo/Abstract e Introducción siguen afirmando "economicamente viável" y mitigación de alucinaciones. |
| 1.4 | Cap. 5 reconoce que K fue analizado en el test (`7_paper_2.tex:384`). | No aparece en Limitaciones generales ni en el cap. 6. |
| 1.5 / 2.10 | Cap. 6 reconoce una sola ejecución y sin significancia (`8_paper_3.tex:392`). Cap. 5 también (`7_paper_2.tex:384`). | Falta en cap. 4 y en Limitaciones generales. No hay pruebas estadísticas. |
| 1.12 | Existen figuras de distribución de contextos (`context_distribution_train.pdf`, `embedding_context_distribution_train.pdf`). | Falta justificar las proporciones y declararlas como limitación. |
| 2.4 | Hay un ítem sobre el resplit (`5_E2E-RAGBench.tex:122` y `:280`). | La justificación escrita (poder estadístico) no coincide con la dada en la defensa (nDCG ≈ 0,98 en el test original). Falta la evidencia preliminar. |
| 2.6 | Limitaciones reconocen ausencia de costos (`9_conclusions...tex:56`). | No hay ninguna cifra. Los logs sí tienen `train_runtime`. |
| 2.12 | Trabajos futuros mencionan selección dinámica de K (`9_conclusions...tex:66`). | Faltan criterios de diversidad, redundancia y entropía. |

### Datos ya disponibles que permiten análisis sin reentrenar

| Recurso | Ubicación | Sirve para |
|---|---|---|
| Recuperación por consulta con `is_relevant` por rango | `datasets/retrieved*/…/test/retrieved_docs.json`, `datasets/generated/*/retrieved_docs.json` | nDCG@10 por consulta, pruebas pareadas, análisis por consulta, estratificación hit/miss |
| Consultas expandidas por k (RFG, HyDE, Q2D) | `datasets/query_expansion/…/k{1,3,5,7,10}/` | Pruebas pareadas del cap. 5 |
| Respuestas generadas por consulta | `datasets/generated/<ds>/<config>/test/generated_answers.json` | ROUGE/EM/String Presence por consulta, McNemar, Wilcoxon |
| Resúmenes MTEB y RAGAS | `results/mteb/`, `results/ragas/` | Verificar cifras del resumen |
| Tiempos de entrenamiento | `logs/*.log` (16 con `train_runtime`), `logs/slurm/` | Tabla de costos |
| Tablas de K por dataset | Tablas de los cap. 5 y 6 | Calibración K leave-one-dataset-out sin cómputo |

### Hechos verificados que corrigen la transcripción

- **2.8:** el recuperador es `Qwen3-Embedding-4B` y el generador es `Qwen3-8B` (`6_paper_1.tex:127` y `:244`).
- **2.5:** "Figura 4.1" corresponde al capítulo `6_paper_1.tex`. El texto de top-10/top-5 está en `6_paper_1.tex:415`.
- **2.11:** el K faltante es k=10 en NarrativeQA-RAG del cap. 5 (RFG), ya mencionado sin motivo en `7_paper_2.tex:384`.

---

## Etapa 0 — Preparación (sin cambios de contenido)

Estado: **completada (2026-11-17)**.

- [x] **0.1** La carpeta `Dissertation_Ronaldinho_Olivera_2026_V1_correções` es una copia sin editar del original. Se versionó en git en la rama `fix/observaciones` (commit `58ff4be`) con la etiqueta `tesis-original`.
- [x] **0.2** Referencia visual: el `ic-tese-v3.pdf` incluido en la carpeta y el PDF del proyecto en Overleaf. El servidor no tiene LaTeX, así que la compilación se hace en Overleaf.
- [x] **0.3** Idioma: portugués en el cuerpo e inglés en el Abstract.
- [x] **0.4** Diff para la banca, en la Etapa 7: descargar el script de latexdiff, que solo requiere Perl y Perl está en el servidor. Generarlo con `latexdiff-vc --git --flatten -r tesis-original ic-tese-v3.tex`, subir `ic-tese-v3-diff.tex` a Overleaf como documento principal y compilarlo allí.

**Salida:** línea base versionada y recuperable con `git checkout tesis-original`.

---

## Etapa 1 — Resumo, Abstract y afirmaciones generales (solo texto)

Estado: **completada (2026-11-21)**. Prioridad alta. Cero cómputo. Usa cifras ya reportadas en los capítulos.

- [x] **1.1 [T] Delimitar la afirmación SOTA (Obs. 1.6).** En `2_abstract.tex:3` y `:10`, reemplazar "solução de estado da arte" por una afirmación acotada. Con nDCG@10 y bajo las mismas condiciones, el RFG supera a Query2Doc en los cuatro conjuntos y a HyDE en tres. En Telco-DPR-RAG, HyDE obtiene 55,57 y RFG 55,30 (`7_paper_2.tex:242`).
- [x] **1.2 [T] Retirar afirmaciones no medidas (Obs. 1.2).** Cambiar "economicamente viável" y "escalável" por "eficiente em parâmetros", respaldado por el 0,15 % y 0,53 % de parámetros entrenables (`6_paper_1.tex:733`). Reformular alucinaciones como motivación, no como resultado.
- [x] **1.3 [T] Añadir 2–3 cifras representativas (Obs. 2.1).** Candidatas ya medidas:
  - Recuperador ajustado: +4,17 a +15,74 nDCG@10 según el dominio (`6_paper_1.tex:470`).
  - Pipeline Dense-FT + CA-FT: +0,14 a +0,46 ROUGE-F frente al pipeline sin ajuste (`6_paper_1.tex:728`).
  - Embeddings cientes de contexto: +9,49 nDCG@10 macro frente al modelo base (`8_paper_3.tex:338`).
- [x] **1.4 [T] Destacar E2E-RAGBench (Obs. 2.2).** Añadir una o dos frases con propósito, cuatro dominios y disponibilidad pública en Hugging Face.
- [x] **1.5 [T] Aclarar entrenamiento independiente en el resumen (Obs. 1.3).** Cambiar "otimização E2E" por "avaliação E2E de componentes ajustados de forma independente".
- [x] **1.6 [T] Barrido de consistencia.** Buscar "SOTA", "estado da arte", "economicamente", "alucinaç" en Introducción y Conclusión y alinear con 1.1 y 1.2.

**Salida:** Resumo y Abstract reescritos, con cambios mínimos en el resto.

---

## Etapa 2 — Introducción: pregunta, hipótesis y alcance (solo texto)

Estado: **completada (2026-11-21)**.

- [x] **2.1 [T] Reformular la pregunta de investigación (Obs. 1.1).** En `3_introduction.tex:57`. Propuesta: "*Em que medida e sob quais condições* o ajuste fino orientado por contexto dos modelos recuperador e gerador aprimora…".
- [x] **2.2 [T] Aclarar ausencia de joint training (Obs. 1.3).** Una frase en "Objetivos e Abordagem de Solução" (~`3_introduction.tex:69`) y otra en el método del cap. 4 (`6_paper_1.tex:109`).
- [x] **2.3 [T] Separar motivación, resultados y trabajo futuro (Obs. 1.2).** Añadir un párrafo corto de "Escopo" al final de la formulación del problema. Dirá que alucinaciones, veracidad factual y costo motivan el trabajo, pero no se miden directamente.
- [x] **2.4 [T] Revisar el problema central (`3_introduction.tex:49`)** para que "mitigando alucinaciones" quede como objetivo y no como resultado comprobado.

---

## Etapa 3 — Justificaciones metodológicas (texto, leyendas y notas)

Estado: **completada (2026-11-21)**.

Cada punto es una frase o un párrafo corto en el lugar donde se describe la decisión.

### Benchmark (cap. 3, `5_E2E-RAGBench.tex`)

- [x] **3.1 [T] Procedencia de las anotaciones (Obs. 1.8).** En "Pipeline de Construção" (~línea 72), declarar que los juicios de relevancia vienen de los datasets originales, que no se generaron datos nuevos y que se priorizaron anotaciones humanas.
- [x] **3.2 [T][D] Motivo real del resplit de BioASQ (Obs. 2.4).** Corregir el ítem de la línea 122 para incluir la evidencia preliminar: nDCG ≈ 0,98 en el test golden original frente a valores menores en otra partición. **Requiere verificar** esa cifra en los logs o resultados preliminares. Reforzar el ítem de la línea 280 sobre la pérdida de comparabilidad.

### Capítulo 4 (`6_paper_1.tex`)

- [x] **3.3 [T] Criterios de selección de Qwen (Obs. 1.9 y 2.8).** Párrafo corto en "Método de Solução" (~línea 120). Criterios: posición en MTEB, familia con variantes de embedding y generación, licencia abierta, compatibilidad con LoRA y costo en una H100. Aclarar que 4B es el recuperador y 8B el generador.
- [x] **3.4 [T] Motivación del 70 % y de contextos ruidosos/ausentes (Obs. 1.11 y 2.9).** Tras la línea 258. Explicar que simula recuperación real con contextos relevantes, ruidosos y ausentes. Citar el trabajo de in-context embeddings que inspiró la decisión.
- [x] **3.5 [T][D] Proporciones efectivas (Obs. 1.12).** Reportar la proporción resultante sin contexto, con relevante y solo ruido por dataset. Ya existe `context_distribution_train.pdf`. Verificar si está incluida y, si no, añadir una frase con los valores.
- [x] **3.6 [T] Top-10 recuperado vs. top-5 al generador (Obs. 2.5).** En la línea 415 y en la leyenda de la Figura 4.1. Explicar que top-10 se usa para métricas de IR y top-5 limita longitud de contexto y tiempo de generación.
- [x] **3.7 [T] Tamaño de lote (Obs. 2.7).** Junto a la tabla de hiperparámetros (~línea 202). Explicar la limitación de memoria en H100 y referenciar el estudio de batch del artículo SBBD.

### Capítulo 5 (`7_paper_2.tex`)

- [x] **3.8 [T] Por qué respuesta hipotética (Obs. 2.3).** Párrafo corto en el método (~línea 34). Resumir los resultados del estudio previo: reescritura fue inferior y respuesta hipotética igualó al pseudodocumento con menos tokens. Mencionar el resultado negativo explícitamente.
**Decisión del autor (2026-11-21, revisada):** k se elige en la partición de validación. En validación, k=10 tiene el mayor promedio macro (68,13), pero supera a k=7 (67,75) por solo 0,38 con tres documentos más. Se adopta k=7 por equilibrio entre resultados y número de documentos, y las tablas del cap. 5 se mantienen con k=7. La línea base sin expansión en validación (macro 64,14) se recalculó desde `datasets/retrieved_inmemory/*/vllm-offline-b128*/dev/`.

- [x] **3.8b [T] Inconsistencia en la elección de k (Obs. 1.4).** `7_paper_2.tex:196` dice que se usó el mejor k de cada conjunto, pero la tabla `tab:rfg_baselines` usa k=7 en todos. Cambiar a: "foi utilizado $k=7$ em todos os conjuntos, conforme o critério de compromisso discutido na Seção anterior".
- [x] **3.9 [T] Reescribir el análisis de k con k=10 completo (Obs. 2.11 y 1.4).** En `7_paper_2.tex:190–192`:
  - Promedio macro en test: k=10 obtiene 69,41 (+3,76), k=7 68,89 (+3,23) y k=5 68,49 (+2,83).
  - NarrativeQA-RAG pasa a tener su mejor resultado con k=10 (80,38), no con k=7.
  - Justificación de k=7: solo k=5 y k=7 superan la recuperación sin expansión en los cuatro conjuntos. Con k=10, BioASQ-RAG queda en 78,36 frente a 78,47. Entre esos dos, k=7 tiene el mayor promedio y usa menos contexto que k=10.
  - Eliminar la frase que dice que el promedio de k=10 no es comparable.
- [x] **3.9b [T] Completar el apéndice C (Obs. 2.11).** En `appendices/2_C.tex:34`, reemplazar la fila con guiones por:
  `& $k=10$  & \cellcolor{resultgain}80,38 (+6,02) & \cellcolor{resultgain}79,38 (+8,20) & \cellcolor{resultloss}83,53 (-0,72) \\`
- [x] **3.9c [D] Regenerar la Figura `fig:rfg_k`.** En `scripts/evaluation/mteb/plot_rfg_k_concat.py`, el promedio macro de k=10 está fijo como `np.nan` y el marcador apunta a k=7. Completar NarrativeQA k=10, recalcular el macro (+3,76) y mantener el marcador en k=7 como valor elegido. Reemplazar `images/rfg_k_delta_ndcg10_100.pdf`.
- [x] **3.9d [T] Actualizar la limitación de `7_paper_2.tex:384` (Obs. 1.4 y 2.11).** Quitar "o resultado de $k=10$ no NarrativeQA-RAG está ausente". Reemplazar "o valor de $k$ foi analisado no conjunto de teste" por el resultado de validación: en dev el mejor k macro también es 10, y elegir k en test en lugar de dev cambia el nDCG@10 en 0,12 a 0,23 puntos en promedio.
- [x] **3.12b [T] Selección de k en validación del cap. 6 (Obs. 1.4).** Una frase en `8_paper_3.tex:384`: en la partición de validación, el mejor k macro también es k=5. La elección no depende de haber mirado el test.

### Capítulo 6 (`8_paper_3.tex`)

- [x] **3.10 [T] Intervalo de 0 a 5 documentos (Obs. 2.9).** En la línea 146. Justificar que un único adaptador debe operar en ambos estágios y que cinco coincide con el top-5 del generador.
- [x] **3.11 [T] Lote 32 en el entrenamiento con contexto (Obs. 2.7).** Junto a la tabla de la línea 116. Indicar el OOM con lotes mayores por la longitud de las anclas contextualizadas.
- [x] **3.12 [T] Arquitecturas evaluadas por contribución (Obs. 1.10).** Una frase en la Discusión. Cap. 4 y 5 usaron BGE, Phi-2, Contriever, DPR y GTE en los artículos previos. Cap. 6 solo usa Qwen3-Embedding-4B.

---

## Etapa 4 — Limitaciones y trabajos futuros (cap. 7, solo texto)

Estado: **completada (2026-11-30)**, salvo 4.10 a 4.12, que quedan pendientes.

Consolidar en `9_conclusions_and_future_work.tex` lo que hoy está disperso.

### Limitaciones (`:51`)

- [x] **4.1 [T]** Selección de K sobre el conjunto de prueba y su posible sesgo (Obs. 1.4). Referenciar la calibración de la Etapa 5 si se aprueba.
- [x] **4.2 [T]** Una sola ejecución por configuración, sin semillas múltiples (Obs. 1.5).
- [x] **4.3 [T]** Limitaciones de BLEU y ROUGE con respuestas cortas (Obs. 1.7). Ampliar la frase existente.
- [x] **4.4 [T]** Dependencia de la familia Qwen en el cap. 6 (Obs. 1.10).
- [x] **4.5 [T]** Proporciones de contexto no controladas (Obs. 1.12).
- [x] **4.6 [T]** Comparabilidad limitada del BioASQ resplit (Obs. 2.4).

### Perspectivas futuras (`:63`)

- [x] **4.7 [T]** Calibración de K en validación o leave-one-dataset-out, y múltiples semillas (Obs. 1.4 y 1.5).
- [x] **4.8 [T]** Ablación de proporciones de contexto relevante, ruidoso y ausente (Obs. 1.12).
- [x] **4.9 [T]** Evaluación Oracle completa y análisis de errores (Obs. 1.13 y 1.14), si no se hacen en la Etapa 5.
- [ ] *(pendiente, fuera de esta versión, 2026-11-30)* **4.10 [T]** Ampliar el párrafo de K dinámico con relevancia, diversidad, redundancia y entropía, como MMR (Obs. 2.12).
- [ ] *(pendiente, fuera de esta versión, 2026-11-30)* **4.11 [T]** Combinación o selección adaptativa de múltiples recuperadores y generadores (Obs. 2.13).
- [ ] *(pendiente, fuera de esta versión, 2026-11-30)* **4.12 [T]** Aplicación al dominio de petróleo y gas (Obs. 3.3).
- [x] **4.13 [T]** Embeddings cientes de contexto con otras familias (Obs. 1.10).
- [x] **4.14 [T]** En "Disseminação dos Resultados" (`:34`), mencionar publicaciones previstas sobre E2E-RAGBench y el cap. 6 (Obs. 3.1 y 3.2).

---

## Etapa 5 — Análisis con datos ya medidos (scripts, sin reentrenar)

Estado: **fuera de la versión final (decisión del autor, 2026-11-30)**. Los análisis quedan como trabajo futuro en la Etapa 4.

Prioridad media. Cada análisis produce una tabla compacta que va a un apéndice nuevo. En el cuerpo solo se añade una frase de referencia. Los scripts quedan en `scripts/evaluation/analysis/` y las salidas en `results/analysis/`.

- [ ] **5.1 [D] Tabla de costo de entrenamiento (Obs. 2.6).** Extraer `train_runtime`, número de épocas, lote y GPU de `logs/*.log` y `logs/slurm/`. Comparar el ajuste sin contexto con el ajuste con contexto. Añadir parámetros entrenables de LoRA. Si hay logs de vLLM, añadir tiempo de inferencia por consulta.
- [ ] **5.2 [D] Calibración de K sin cómputo (Obs. 1.4).** Con las tablas de K existentes de los cap. 5 y 6, elegir K por promedio en tres datasets y evaluar en el cuarto. Reportar la pérdida frente al K óptimo del test. Esto cuantifica el sesgo con números ya medidos.
- [ ] **5.3 [D] Significancia en recuperación (Obs. 2.10).** Calcular nDCG@10 por consulta desde `retrieved_docs.json`. Aplicar prueba de permutación pareada o Wilcoxon con intervalo bootstrap del 95 %. Comparaciones clave: base vs. Dense-FT (cap. 4), sin expansión vs. RFG vs. HyDE (cap. 5), primer vs. segundo estágio (cap. 6). Verificar primero que el nDCG recalculado coincide con las tablas.
- [ ] **5.4 [D] Significancia en generación (Obs. 2.10).** Recalcular ROUGE-F, EM y String Presence por consulta desde `generated_answers.json`. McNemar para EM y String Presence. Wilcoxon para ROUGE-F. Comparaciones: pipeline base vs. Dense-FT + CA-FT, y CA-FT vs. QA-only.
- [ ] **5.5 [D] Análisis pareado por consulta (Obs. 1.13).** Conteo de victorias, empates y derrotas por consulta entre configuraciones. Desglose simple por longitud de consulta y de respuesta de referencia. Dos o tres ejemplos cualitativos.
- [ ] **5.6 [D] Separación de errores sin cómputo (Obs. 1.14, versión barata).** Estratificar la calidad de generación según si el top-5 contiene una passagem relevante. Esto aproxima un Oracle con datos existentes y separa errores de recuperación y de generación.
- [ ] **5.7 [C] Oracle completo (opcional, Obs. 1.14).** Generar con Qwen3-8B usando las passagens gold en el top-5, solo para el pipeline final. Es inferencia vLLM sin entrenamiento. Se decide tras ver 5.6.

**Salida:** un apéndice "Análises Complementares" con 3–5 tablas y frases de referencia en los cap. 4, 5 y 6. Si alguna diferencia resulta no significativa, se ajusta la redacción del capítulo correspondiente.

---

## Etapa 6 — Integración de los resultados nuevos en el texto

Estado: **fuera de la versión final (decisión del autor, 2026-11-30)**. Los análisis quedan como trabajo futuro en la Etapa 4.

- [ ] **6.1 [T]** Reemplazar en los cap. 5 y 6 "não foram realizados testes de significância" por el resultado de 5.3 y 5.4.
- [ ] **6.2 [T]** Añadir una frase en Limitaciones con el sesgo cuantificado de K (5.2).
- [ ] **6.3 [T]** Reemplazar en Limitaciones la ausencia total de costos por la tabla 5.1, manteniendo la limitación sobre latencia de inferencia si no se midió.
- [ ] **6.4 [T]** Revisar si el Resumo debe mencionar alguna significancia o costo, sin alargarlo.

---

## Etapa 7 — Revisión final y entrega

- [ ] **7.1** Compilar en Overleaf sin errores ni referencias rotas. En el servidor no hay LaTeX.
- [x] **7.2** Verificar que cada cifra del Resumo y Abstract coincide con las tablas.
- [x] **7.3** Recorrer la lista de 34 ítems de `observaciones.md` y marcar cada uno como corregido, documentado como limitación o trabajo futuro.
- [ ] **7.4** Generar `ic-tese-v3-diff.tex` contra la etiqueta `tesis-original`, compilarlo en Overleaf y preparar una tabla de respuesta a la banca con observación, cambio realizado y página.
- [ ] **7.5** Commit final en `fix/observaciones`.

---

## Correspondencia observación → micropaso

| Obs. | Micropasos | Obs. | Micropasos |
|---|---|---|---|
| 1.1 | 2.1 | 2.1 | 1.3 |
| 1.2 | 1.2, 1.6, 2.3, 2.4 | 2.2 | 1.4 |
| 1.3 | 1.5, 2.2 | 2.3 | 3.8 |
| 1.4 | 4.1, 4.7, 5.2, 6.2 | 2.4 | 3.2, 4.6 |
| 1.5 | 4.2, 4.7 | 2.5 | 3.6 |
| 1.6 | 1.1, 1.6 | 2.6 | 5.1, 6.3 |
| 1.7 | 4.3 | 2.7 | 3.7, 3.11 |
| 1.8 | 3.1 | 2.8 | 3.3 |
| 1.9 | 3.3 | 2.9 | 3.4, 3.10 |
| 1.10 | 3.12, 4.4, 4.13 | 2.10 | 5.3, 5.4, 6.1 |
| 1.11 | 3.4 | 2.11 | 3.9 |
| 1.12 | 3.5, 4.5, 4.8 | 2.12 | 4.10 |
| 1.13 | 5.5, 4.9 | 2.13 | 4.11 |
| 1.14 | 5.6, 5.7, 4.9 | 3.1–3.2 | 1.4, 4.14 |
| 4 (Allan) | 3.1 | 3.3 | 4.12 |

## Decisiones pendientes para ti

1. ~~¿Las Etapas 5 y 6 entran en la versión final?~~ No. Quedan como trabajo futuro (2026-11-30).
2. ~~¿Se ejecuta el Oracle completo (5.7)?~~ No. Queda como trabajo futuro en 4.9 (2026-11-30).
3. ¿Tienes la referencia exacta del trabajo de in-context embeddings que inspiró el 70 %, y la tabla del estudio de batch del artículo SBBD?
4. ¿Dónde está la evidencia del nDCG ≈ 0,98 en el test golden original de BioASQ?
