# Etapa 1 — Resumo, Abstract y afirmaciones generales

Propuesta para aprobación. **Todavía no se editó ningún `.tex`.**

Archivo principal: `tesis/Dissertation_Ronaldinho_Olivera_2026_V1_correções/sections/2_abstract.tex`
Archivos del barrido de consistencia: `sections/3_introduction.tex` y `sections/9_conclusions_and_future_work.tex`

## Criterios acordados

- El Resumo no tiene límite formal, pero no debe crecer. La propuesta mantiene una longitud similar a la actual.
- Se incluye **una sola cifra significativa** como evidencia concreta (Obs. 2.1).
- Se reutilizan solo resultados que ya están en las tablas de la disertación.

## Observaciones atendidas en esta etapa

| Obs. | Problema señalado por la banca | Cómo se atiende en el Resumo |
|---|---|---|
| 1.2 | Se sugieren resultados no medidos: alucinaciones, veracidad factual, viabilidad económica | Alucinaciones quedan como motivación. Se elimina "escalável e economicamente viável". Se usa "eficiente em parâmetros", respaldado por el porcentaje de parámetros de LoRA. |
| 1.3 | Parece que hay *joint training* | Se dice explícitamente que recuperador y generador se ajustan de forma independiente. |
| 1.6 | La afirmación SOTA es demasiado general | Se elimina "solução SOTA". Se reemplaza por la comparación concreta del RFG con HyDE y Query2Doc. |
| 2.1 | Faltan cifras | Se añade una cifra con dataset, métrica, valor y referencia. |
| 2.2 | E2E-RAGBench no aparece en el resumen | Se añade una frase con propósito, dominios y disponibilidad pública. |
| 1.1 | La pregunta presupone mejora | Se usa "investiga em que medida", alineado con la Etapa 2. |

## Elección de la cifra

**Cifra propuesta:** en NarrativeQA-RAG, el pipeline con recuperador y generador ajustados eleva el ROUGE-F de 10,06 a 49,61 frente al pipeline sin ajuste.

Fuente: tabla `tab:resultados_pipeline_rag`, `6_paper_1.tex`, fila Dense-FT + CA-FT.

**Por qué esta cifra:**
- Mide el sistema RAG completo, que es el objeto central de la disertación.
- Evita Telco-DPR-RAG, cuyo solapamiento del 98,8 % entre train y test la banca podría cuestionar.
- Es una diferencia grande, así que el reparo de la Obs. 2.10 sobre diferencias pequeñas sin significancia no la afecta.
- Va acompañada de "com ganhos nos quatro domínios", que también está respaldado por la tabla.

**Alternativas descartadas:**

| Alternativa | Valor | Motivo para no usarla |
|---|---|---|
| Telco-DPR-RAG, pipeline completo | ROUGE-F 8,31 → 53,97 | Mayor ganancia, pero es el dataset con solapamiento train/test. |
| BioASQ-RAG, pipeline completo | ROUGE-F 22,14 → 36,53 | Ganancia más modesta. |
| Embeddings cientes de contexto | +9,49 nDCG@10 macro sobre el modelo base | Frente al ajuste convencional sin contexto la mejora es solo 0,80. La cifra exageraría el aporte del contexto. |
| RFG frente a la recuperación sin expansión | +5,24 nDCG@10 en Qasper-RAG | Correcta, pero no representa el pipeline completo. |

Si prefieres otra cifra, solo cambia una frase del Resumo y la del Abstract.

---

## Resumo propuesto (portugués)

> Modelos de Linguagem (\textit{Language Models}, LMs) demonstram notável capacidade em tarefas de conhecimento geral, mas frequentemente enfrentam limitações significativas em domínios especializados, em que a terminologia complexa e a escassez de dados podem levar à geração de informações incorretas (alucinações). Embora a Geração Aumentada por Recuperação (\textit{Retrieval-Augmented Generation}, RAG) mitigue esses problemas ao fundamentar as respostas do modelo em bases de conhecimento externas, a efetividade do sistema depende fortemente da qualidade da informação recuperada. Em vez de tratar o uso de RAG e o Ajuste Fino (\textit{Fine-Tuning}, FT) como abordagens mutuamente exclusivas, esta dissertação investiga em que medida o ajuste fino orientado por contexto dos componentes de um sistema RAG aprimora a recuperação e a geração de respostas em domínios especializados. Para permitir comparações padronizadas, construímos o E2E-RAGBench, um \textit{benchmark} público que adapta quatro domínios especializados (biomédico, artigos científicos, narrativas e telecomunicações) para a avaliação conjunta da recuperação e da geração. A pesquisa organiza-se em três fases complementares. Primeiramente, os modelos recuperador e gerador são ajustados de forma independente e, em seguida, integrados no \textit{pipeline} RAG. Nesta fase, introduzimos uma estratégia de FT que ensina o gerador a utilizar contextos relevantes, ruidosos e ausentes, sem perder sua capacidade \textit{zero-shot}. A combinação dos dois modelos ajustados elevou o ROUGE-F de 10,06 para 49,61 no NarrativeQA-RAG em relação ao \textit{pipeline} sem ajuste, com ganhos nos quatro domínios. Em segundo lugar, propomos o RFG, uma estratégia de expansão de consultas fundamentada nos documentos recuperados que dispensa FT e superou o Query2Doc nos quatro domínios e o HyDE em três deles. Por fim, aplicamos o mesmo princípio a um modelo de \textit{embeddings} ciente de contexto (\textit{Context-Aware FT}), que incorpora os documentos recuperados à representação da consulta sem invocar um LLM externo para a expansão. Os resultados indicam que o ajuste fino ciente de contexto, implementado com LoRA ao atualizar menos de 1\% dos parâmetros dos modelos, constitui uma alternativa eficiente em parâmetros para adaptar sistemas RAG a domínios especializados.

## Abstract propuesto (inglés)

> Language Models (LMs) have demonstrated remarkable capabilities in general-domain tasks, yet they often face significant limitations in specialized domains, where complex terminology and data scarcity can lead to incorrect information (hallucinations). Although Retrieval-Augmented Generation (RAG) mitigates these issues by grounding model responses in external knowledge sources, its effectiveness depends heavily on the quality of the retrieved information. Rather than treating RAG and Fine-Tuning (FT) as mutually exclusive approaches, this M.Sc. dissertation investigates to what extent context-oriented fine-tuning of the components of a RAG system improves retrieval and answer generation in specialized domains. To enable standardized comparisons, we build E2E-RAGBench, a public benchmark that adapts four specialized domains (biomedical, scientific papers, narratives, and telecommunications) for the joint evaluation of retrieval and generation. The research is organized into three complementary phases. First, the retriever and generator models are fine-tuned independently and then integrated into the RAG pipeline. In this phase, we introduce an FT strategy that teaches the generator to handle relevant, noisy, and absent contexts while preserving its zero-shot capabilities. Combining both fine-tuned models raised ROUGE-F from 10.06 to 49.61 on NarrativeQA-RAG relative to the non-fine-tuned pipeline, with gains across all four domains. Second, we propose RFG, a query expansion strategy grounded in retrieved documents that requires no FT and outperformed Query2Doc on all four domains and HyDE on three of them. Finally, we apply the same principle to a context-aware embedding model (Context-Aware FT), which incorporates the retrieved documents into the query representation without invoking an external LLM for expansion. The results indicate that context-aware fine-tuning, implemented with LoRA while updating less than 1% of the model parameters, is a parameter-efficient alternative for adapting RAG systems to specialized domains.

## Cambios frase por frase

| Frase actual | Cambio | Obs. |
|---|---|---|
| "…integrar conhecimento não paramétrico de bases externas para fundamentar as respostas…" | Se condensa sin cambiar el sentido. | — |
| "…propõe uma evolução arquitetural e metodológica estruturada em três fases… para a otimização de ponta a ponta (E2E)…" | Pasa a "investiga em que medida…". La palabra "otimização E2E" sugería entrenamiento conjunto. | 1.1, 1.3 |
| *(no existía)* | Frase nueva sobre E2E-RAGBench. | 2.2 |
| "…a pesquisa demonstra que o ajuste individual… é a abordagem que produz os melhores resultados." | Pasa a describir el procedimiento: ajuste independiente y posterior integración. "Os melhores resultados" no tenía referencia de comparación. | 1.3, 1.6 |
| "…isso permite que o modelo seja altamente efetivo…" | Se reemplaza por la cifra de NarrativeQA-RAG. | 2.1 |
| "…resolve as limitações de outras abordagens… que pode resultar em alucinações…" | Pasa al resultado medido: RFG frente a Query2Doc y HyDE. La reducción de alucinaciones no se midió. | 1.2, 1.6 |
| "…superar… o custo computacional adicional e as alucinações decorrentes do uso de LLMs externos…" | Pasa a "sem invocar um LLM externo", que es una propiedad de la arquitectura y no un resultado medido. | 1.2 |
| "Avaliações extensivas demonstram que nossos métodos oferecem uma solução de estado da arte (SOTA)…" | Se elimina. | 1.6 |
| "…solução precisa, escalável e economicamente viável…" | Pasa a "alternativa eficiente em parâmetros", con el respaldo de menos de 1 % de parámetros (0,15 % recuperador y 0,53 % generador). | 1.2 |

**Longitud, contando también los comandos LaTeX:**

| Texto | Actual | Propuesto |
|---|---|---|
| Resumo | 362 | 326 |
| Abstract | 287 | 280 |

Ambos quedan un poco más cortos, aunque incorporan el benchmark y la cifra.

---

## Barrido de consistencia (Introducción y Conclusión)

Se corrigen solo las frases que afirman como **resultado** algo que no se midió. Las menciones como **motivación** se mantienen.

### Cambios propuestos en esta etapa

| Ubicación | Texto actual | Propuesta mínima | Obs. |
|---|---|---|---|
| `3_introduction.tex:28` | "…metodologia de solução precisa, escalável e economicamente viável para a otimização de ponta a ponta…" | "…metodologia eficiente em parâmetros para a adaptação de sistemas RAG, avaliada de ponta a ponta…" | 1.2, 1.3 |
| `3_introduction.tex:104` | "…aprimora significativamente… mitigando o custo computacional em domínios técnicos…" | "aprimora" sin "significativamente", porque no hay pruebas de significancia. "mitigando o custo computacional" pasa a "atualizando menos de 1\% dos parâmetros". | 1.2, 2.10 |
| `3_introduction.tex:106` | "Esta abordagem demonstra empiricamente que a ancoragem contextual… reduz as alucinações paramétricas…" | "Esta abordagem fundamenta a expansão em evidências do próprio corpus, com o objetivo de reduzir as alucinações paramétricas…, e melhora o desempenho de recuperadores densos". | 1.2 |
| `9_conclusions_and_future_work.tex:18` | "…os resultados obtidos confirmam a Hipótese Central de que o… Context-Aware FT maximiza tanto a precisão da busca semântica quanto a veracidade factual da geração, reduzindo sensivelmente a ocorrência de alucinações e o desvio da consulta…" | "…os resultados obtidos indicam que o ajuste fino individual e ciente do contexto… aprimora a qualidade da recuperação e a correspondência das respostas com as referências, nos domínios e métricas avaliados. A redução de alucinações e do desvio da consulta constitui uma motivação do trabalho, mas não foi medida diretamente." | 1.2, 1.6 |
| `9_conclusions_and_future_work.tex:29` | "…eliminando o custo computacional e a latência de invocar um LLM generativo externo." | "…dispensando a invocação de um LLM generativo externo durante a recuperação." | 1.2, 2.6 |

### Se mantienen sin cambios

| Ubicación | Motivo |
|---|---|
| `3_introduction.tex:20` | "SOTA" se refiere a modelos densos supervisionados de la literatura, no a la propuesta. |
| `3_introduction.tex:9, 25, 39, 44, 46` | Alucinaciones y costos aparecen como motivación. |
| `9_conclusions_and_future_work.tex:4` | Veracidad factual aparece como desafío del área. |
| `9_conclusions_and_future_work.tex:56` | Ya reconoce la ausencia de evaluación de costos. |

### Pasan a la Etapa 2

| Ubicación | Motivo |
|---|---|
| `3_introduction.tex:49` | Formulación del problema con "mitigando… alucinações". Ya está en el micropaso 2.4. |
| `3_introduction.tex:57` | Pregunta de investigación. Micropaso 2.1. |
| `3_introduction.tex:60–62` | **Hallazgo nuevo:** la sección "Hipótese Central" está comentada, pero la Conclusión (`:18`) la menciona. En la Etapa 2 hay que restaurarla con la aclaración de entrenamiento independiente, o quitar la mención en la Conclusión. |

---

## Micropasos para aprobar

- [ ] **1.1** Reemplazar el Resumo por la versión propuesta.
- [ ] **1.2** Reemplazar el Abstract por la versión propuesta.
- [ ] **1.3** Confirmar la cifra: ROUGE-F de 10,06 a 49,61 en NarrativeQA-RAG.
- [ ] **1.4** Aplicar los cinco cambios del barrido en la Introducción y la Conclusión.
- [ ] **1.5** Commit en `fix/observaciones` con los cambios de la Etapa 1.
