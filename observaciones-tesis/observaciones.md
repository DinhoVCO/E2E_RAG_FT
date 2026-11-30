Lista completa de observaciones y respuestas de la banca de maestría
Disertación: Ajuste Fino Ciente do Contexto para Sistemas RAG em Domínios Especializados

He organizado las observaciones a partir de la transcripción de la defensa, diferenciando:
- Observación o pregunta: lo que señaló el evaluador.
- Tu respuesta: la explicación que proporcionaste durante la defensa.
- Acción sugerida: lo que convendría corregir, aclarar o incorporar en la disertación.
También distingo las sugerencias para la versión final de los experimentos adicionales propuestos como trabajos futuros. En los casos donde no hubo una respuesta explícita, lo indico.

La transcripción tiene algunos errores de reconocimiento de voz, especialmente en nombres y terminología técnica. Por eso identifico a los dos evaluadores principales por su orden de intervención.

1. Primer evaluador de la banca (Prof. Joel, según las referencias de la transcripción)
1.1. Formulación de la pregunta central de investigación
Observación:

La pregunta de investigación está formulada de una manera que presupone que el fine-tuning necesariamente produce una mejora.

La pregunta comienza aproximadamente así:
Como o ajuste fino orientado para o contexto de modelos recuperador e gerador aprimora a qualidade da recuperação...

El evaluador considera que determinar si existe una mejora también forma parte de lo que debería investigar el trabajo. Propone formulaciones más abiertas:
- ¿En qué medida el fine-tuning mejora los sistemas RAG?
- ¿Bajo qué condiciones se producen esas mejoras?
- ¿En qué contextos y aspectos aparecen los beneficios?
Tu respuesta:

Explicaste que la formulación se basó en resultados previos de un artículo donde ya se habían observado mejoras mediante fine-tuning. Por eso la pregunta partía de cómo se obtenían esas mejoras.

Reconociste que otra formulación podría ser más adecuada para futuras investigaciones.

Acción sugerida: Revisar la pregunta de investigación para evitar que presuponga resultados positivos. El evaluador presentó esto principalmente como una recomendación conceptual para trabajos posteriores.
1.2. Falta de evaluación explícita de alucinaciones, veracidad factual y costos
Observación:

En la introducción se mencionan varios problemas que la investigación pretende abordar:
- Veracidad factual.
- Alucinaciones.
- Query drift.
- Viabilidad económica.
Sin embargo, el evaluador no encontró evaluaciones cuantitativas que demostraran directamente mejoras en todos estos aspectos.

También observó que algunas partes del texto podrían dar a entender que estas evaluaciones se realizaron.

Tu respuesta:

Aclaraste que no se hizo una evaluación específica de mitigación de alucinaciones y que tampoco se realizó un análisis completo de los costos computacionales.

Indicastes que estas evaluaciones quedaron fuera del alcance de la investigación y están previstas como trabajos futuros.

Acción sugerida: Revisar la introducción, el resumen, los resultados y las conclusiones para evitar afirmaciones que sugieran que se verificaron experimentalmente aspectos que no fueron medidos. Diferenciar entre motivaciones, resultados demostrados y trabajos futuros.
1.3. Ambigüedad sobre el entrenamiento conjunto de recuperador y generador
Observación:

Al leer la hipótesis central, el evaluador entendió inicialmente que la propuesta incluía un entrenamiento conjunto (joint training) del modelo de embeddings y del generador.

Posteriormente comprendió que los modelos se entrenaban independientemente y después se integraban en un pipeline RAG.

Tu respuesta:

Confirmaste que ambos modelos fueron entrenados de manera independiente, cada uno con su propio procedimiento de ajuste fino, y posteriormente utilizados en el sistema integrado.

Acción sugerida: Aclarar explícitamente en la hipótesis y en la descripción metodológica que no se realiza joint training, sino entrenamiento independiente de los componentes.
1.4. Posible sesgo por seleccionar el mejor K usando el conjunto de prueba
Observación:

El evaluador preguntó si el mejor valor de K, posteriormente utilizado en otros experimentos, fue seleccionado utilizando el conjunto de validación o el de prueba.

Señaló que seleccionar el K óptimo directamente sobre el conjunto de prueba puede producir un sesgo en las evaluaciones posteriores, porque el hiperparámetro ya fue optimizado utilizando los mismos datos de evaluación.

Propuso dos alternativas:
1. Seleccionar K con el conjunto de validación y evaluar después sobre un conjunto de prueba independiente.
2. Realizar una calibración entre datasets, utilizando varios conjuntos para elegir K y evaluando en otro que no participó en la selección (leave-one-dataset-out).
También aclaró que los resultados actuales siguen siendo útiles para analizar el comportamiento del sistema cuando se conoce el K óptimo del dataset.

Tu respuesta:

Confirmaste que los experimentos de selección se realizaron sobre el conjunto de prueba.

Reconociste que esto podía introducir un sesgo y propusiste utilizar otros datasets o dominios para determinar un valor de K y comprobar su comportamiento en un conjunto de prueba diferente.

El evaluador estuvo de acuerdo con esa posibilidad.

Acción sugerida: Documentar el procedimiento de selección de K, reconocer explícitamente el posible sesgo y considerar calibración sobre validación o evaluación entre dominios como trabajo futuro.
1.5. Ausencia de experimentos con múltiples semillas aleatorias
Observación:

El evaluador preguntó si los experimentos fueron repetidos utilizando diferentes semillas aleatorias (random seeds).

Explicó que los procesos de entrenamiento tienen componentes no deterministas, por lo que una única ejecución podría producir resultados excepcionalmente favorables o desfavorables.

Recomendó realizar múltiples ejecuciones y reportar:
- Media de las métricas.
- Desviación estándar.
- Variabilidad entre ejecuciones.
- Robustez de los resultados.
Tu respuesta:

Confirmaste que se realizó una única evaluación por configuración, sin repetir los experimentos con diferentes semillas.

Reconociste que sería importante realizar estas evaluaciones para medir la robustez, dada la naturaleza no determinista de los modelos y procedimientos utilizados.

Acción sugerida: Añadir la ausencia de múltiples ejecuciones como limitación metodológica y proponer evaluaciones con diferentes semillas como trabajo futuro.
1.6. Afirmaciones demasiado generales sobre alcanzar el estado del arte
Observación:

En el resumen y en otras partes de la disertación se afirma que la solución alcanza el estado del arte (state of the art, SOTA).

El evaluador no encontró suficientemente claro qué comparaciones respaldan esa afirmación.

La redacción podría hacer pensar que todas las propuestas de la disertación fueron comparadas con métodos del estado del arte.

Tu respuesta:

Explicaste que, particularmente en la parte de expansión de consultas fundamentada, se reprodujeron experimentos de métodos existentes, como HyDE y otras técnicas de expansión, para compararlos sobre los mismos conjuntos de datos.

Acción sugerida: Especificar en qué contribución, datasets y métricas se obtienen resultados competitivos con el estado del arte. Evitar generalizar los resultados de una propuesta a toda la disertación.
1.7. Limitaciones de métricas como BLEU y ROUGE
Observación:

El evaluador señaló que métricas basadas en coincidencia textual como BLEU y ROUGE presentan limitaciones.

Estas pueden resultar especialmente problemáticas cuando las respuestas de referencia son muy cortas, porque las puntuaciones pueden reflejar coincidencias superficiales en lugar de equivalencia semántica o corrección factual.

Reconoció, sin embargo, que son métricas ampliamente utilizadas y que no siempre existen alternativas sencillas.

Tu respuesta:

No se registra una respuesta específica sobre este punto.

Acción sugerida: Añadir una discusión sobre las limitaciones de las métricas de generación utilizadas, especialmente en datasets con respuestas cortas. Considerar evaluaciones semánticas o basadas en corrección factual como complemento futuro.
1.8. Curaduría del benchmark y garantías de relevancia de las pasagens
Observación:

El evaluador preguntó cómo se realizaron las transformaciones de los datasets originales y cómo se garantizó que las pasagens relevantes contenían evidencias suficientes para responder las consultas.

Quería distinguir entre anotaciones de relevancia originales y anotaciones creadas por tu investigación.

Tu respuesta:

Explicaste que:
- Se seleccionaron datasets que cumplían requisitos previamente establecidos.
- Los datasets fueron adaptados a un esquema estandarizado.
- No se generaron nuevos datos ni se modificó el contenido esencial de los datasets originales.
- Se aprovecharon los vínculos existentes entre consultas y pasagens relevantes.
- Se priorizaron conjuntos con anotaciones y evaluaciones humanas, evitando depender de anotaciones generadas exclusivamente por LLMs.
El evaluador confirmó que su duda principal era saber si las evidencias de relevancia provenían de los datasets originales.

Acción sugerida: Dejar explícita la procedencia de las anotaciones de relevancia, los criterios de selección y las transformaciones realizadas durante la estandarización de E2E-RAGBench.
1.9. Justificación insuficiente para seleccionar la familia Qwen
Observación:

El evaluador encontró que muchos de los experimentos recientes utilizaban modelos de la familia Qwen, pero no identificó una justificación suficientemente detallada para esa elección.

Preguntó por qué se seleccionó esa familia y no otras arquitecturas.

Tu respuesta:

Explicaste que la selección comenzó por los modelos Qwen3 Embedding, que presentaban resultados competitivos en rankings de embeddings, como MTEB.

También señalaste que utilizar una familia de modelos relacionada facilitaba la implementación y adaptación de las rutinas de entrenamiento.

Indicastes que los modelos compartían una base arquitectónica relacionada, aunque posteriormente fueron especializados para funciones diferentes, como embeddings y generación.

Reconociste que esta justificación no estaba suficientemente clara en el documento.

Acción sugerida: Incorporar una subsección o párrafo sobre los criterios de selección de modelos: rendimiento previo, arquitectura, disponibilidad de variantes, requisitos computacionales y facilidad de entrenamiento.
1.10. Generalización de los resultados a otras familias y arquitecturas
Observación:

A partir de la selección de Qwen, el evaluador preguntó cuánto dependían los resultados de la arquitectura del modelo base.

También preguntó si sería posible reproducir los experimentos con otras familias de modelos.

Tu respuesta:

Explicaste que las contribuciones anteriores ya habían sido evaluadas con arquitecturas distintas:
- BGE, como recuperador basado en encoder.
- Phi-2, como generador basado en decoder.
- Contriever, DPR, GTE y otros recuperadores, para evaluar estrategias de expansión de consultas.
Por ello, algunos resultados de la investigación ya proporcionan evidencia experimental en diferentes familias.

Sin embargo, reconociste que la propuesta más reciente de embeddings conscientes del contexto todavía podría ampliarse mediante experimentos con otras arquitecturas.

Acción sugerida: Diferenciar claramente qué contribuciones fueron evaluadas con múltiples arquitecturas y cuáles todavía dependen de una sola familia. Incorporar la evaluación de embeddings contextuales con otros modelos como trabajo futuro.
1.11. Falta de explicación de la estrategia probabilística del 70% para construir contextos
Observación:

El evaluador preguntó por qué, durante la construcción de ejemplos de entrenamiento, se utilizó una estrategia que garantizaba con una probabilidad del 70% la presencia de al menos una passagem relevante, mientras que en los casos restantes se mantenían los documentos recuperados sin intervención.

Consideró que la motivación metodológica no estaba suficientemente explicada.

Tu respuesta:

Explicaste que esta estrategia se inspiró en un trabajo previo sobre in-context embeddings, donde el modelo aprendía representaciones considerando ejemplos contextuales.

Ese trabajo también utilizaba variaciones en la presencia de contexto y otras configuraciones para evitar que el modelo dependiera siempre de ejemplos informativos.

Indicastes que la metodología sirvió de referencia para definir parámetros como la variabilidad del contexto y las restricciones de longitud.

El evaluador añadió una interpretación importante: la estrategia permite simular las condiciones reales de un sistema RAG, donde el recuperador no siempre retorna documentos relevantes y puede introducir ruido.

Acción sugerida: Explicar que esta estrategia busca entrenar el modelo bajo condiciones realistas de recuperación, incluyendo contextos relevantes, irrelevantes y ausentes. Añadir la referencia metodológica que inspiró la decisión.
1.12. Falta de control de las proporciones entre contextos útiles, ruidosos y ausentes
Observación:

Relacionado con el punto anterior, el evaluador identificó tres tipos de instancias de entrenamiento:
1. Sin contexto.
2. Con contexto útil o relevante.
3. Con contexto ruidoso o no relevante.
Observó que la estrategia probabilística produce proporciones diferentes entre los datasets, dificultando controlar su distribución.

Propuso fijar explícitamente las proporciones de estas categorías y estudiar cómo afectan el aprendizaje.

Tu respuesta:

Estuviste de acuerdo y señalaste que se podría desarrollar un estudio de sensibilidad sobre la configuración del entrenamiento, variando la probabilidad de incluir documentos relevantes y otros parámetros de construcción del contexto.

Reconociste que esto permitiría comprender mejor cuáles son las configuraciones que producen mejores resultados.

Acción sugerida: Proponer experimentos de ablación sobre las proporciones de contextos relevantes, ruidosos y ausentes, como trabajo futuro.
1.13. Necesidad de análisis pareados por consulta
Observación:

El evaluador propuso complementar los resultados agregados con análisis a nivel de cada pregunta o consulta.

La idea es comparar cómo responde cada configuración del pipeline a exactamente la misma consulta.

Esto permitiría estudiar:
- Qué tipos de preguntas se benefician de una propuesta.
- En cuáles otra configuración funciona mejor.
- Qué características de las consultas explican los cambios.
- Qué patrones de fallo presentan los diferentes métodos.
Indicó que estos análisis podrían realizarse con los resultados experimentales ya disponibles, sin necesidad de entrenar nuevamente todos los modelos.

Tu respuesta:

No se registra una respuesta explícita.

Acción sugerida: Considerar análisis pareados por consulta y análisis de errores. Podrían incorporarse en la versión final si las predicciones individuales siguen disponibles, o desarrollarse en una publicación posterior.
1.14. Evaluación Oracle para separar errores de recuperación y generación
Observación:

El evaluador sugirió realizar un experimento tipo Oracle.

La propuesta consiste en garantizar que el primer estadio de recuperación proporcione al menos una passagem relevante, simulando un recuperador ideal o parcialmente ideal.

De esta manera, sería posible analizar cuánto podría mejorar el sistema si se elimina una parte de los errores de recuperación.

Esto ayudaría a distinguir las limitaciones del recuperador de las del generador y a estimar un límite superior de desempeño bajo determinadas condiciones.

Tu respuesta:

No se registra una respuesta explícita.

Acción sugerida: Realizar una evaluación Oracle utilizando los documentos relevantes del gold standard y comparar los resultados con el pipeline de recuperación normal.

2. Segundo evaluador de la banca
2.1. Falta de resultados numéricos en el resumen
Observación:

El evaluador observó que el resumen afirma que las propuestas alcanzan resultados competitivos con el estado del arte, pero no presenta cifras concretas que permitan comprender la magnitud de las mejoras.

Sugirió incorporar algunos resultados representativos, indicando:
- El dataset utilizado.
- La métrica evaluada.
- El resultado de la propuesta.
- La mejora frente a una configuración de referencia.
El objetivo es que un lector pueda identificar rápidamente la importancia de los resultados sin tener que revisar toda la disertación.

Tu respuesta:

Estuviste de acuerdo con incorporar resultados cuantitativos en el resumen para demostrar de forma más concreta las mejoras obtenidas.

Acción sugerida: Añadir al Resumo y al Abstract dos o tres resultados numéricos representativos de las principales contribuciones.
2.2. El benchmark E2E-RAGBench no recibe suficiente destaque en el resumen
Observación:

El evaluador señaló que el benchmark desarrollado constituye una contribución central de la investigación, pero no recibe suficiente atención en el resumen.

Destacó que el benchmark es relevante para investigadores interesados en recuperación de información, generación aumentada por recuperación y evaluación conjunta de ambos componentes.

También valoró positivamente la disponibilidad pública de los recursos, por su contribución a la ciencia abierta.

Tu respuesta:

Reconociste la importancia de mencionar los datasets y explicar para qué fueron construidos.

Estuviste de acuerdo con destacar más explícitamente el benchmark entre las contribuciones principales.

Acción sugerida: Incorporar E2E-RAGBench en el resumen, indicando su propósito, los dominios cubiertos y su utilidad para evaluar sistemas RAG de extremo a extremo.
2.3. Falta de justificación de la estrategia seleccionada para expansión de consultas
Observación:

El evaluador preguntó por qué se seleccionó una determinada estrategia de generación de contenido para expandir consultas.

Consideró que la metodología describe lo que se hizo, pero no explica suficientemente por qué se escogió esa alternativa en lugar de otras.

Tu respuesta:

Explicaste que en los experimentos previos se consideraron tres estrategias de expansión:
1. Generación de un pseudodocumento hipotético.
2. Generación de una respuesta hipotética.
3. Reescritura de la consulta.
Los resultados mostraron que la reescritura de consultas no era tan efectiva como las otras alternativas.

Asimismo, la generación de respuestas hipotéticas consiguió resultados comparables a los pseudodocumentos, pero con un costo menor en tokens.

Por esa razón, se priorizó la generación de respuestas hipotéticas en la configuración presentada.

Acción sugerida: Explicar la justificación experimental de la estrategia seleccionada y mencionar los resultados de las alternativas descartadas.

El evaluador destacó que los resultados negativos también tienen valor científico, porque permiten que otros investigadores conozcan configuraciones que no funcionaron adecuadamente.
2.4. Justificación del nuevo particionamiento de BioASQ-RAG
Observación:

El evaluador preguntó por qué se realizó un nuevo particionamiento (resplit) de BioASQ, en lugar de mantener las particiones originales.

Señaló que alterar las particiones dificulta las comparaciones directas con resultados previamente publicados.

Tu respuesta:

Explicaste que, durante las evaluaciones preliminares, observaste una diferencia considerable entre los resultados obtenidos en distintas particiones.

En particular, el conjunto de prueba original presentaba valores de nDCG cercanos a 0,98, considerablemente superiores a los observados en otra partición.

Esto te hizo sospechar que el particionamiento original podía presentar algún sesgo o una distribución poco representativa.

Por ello decidiste realizar un nuevo particionamiento para obtener distribuciones más equilibradas, manteniendo las separaciones entre entrenamiento y prueba.

También reconociste que la motivación del procedimiento probablemente no estaba suficientemente documentada.

Acción sugerida: Explicar explícitamente por qué se realizó el nuevo particionamiento, reportar la evidencia preliminar que motivó la decisión y reconocer la limitación para comparar directamente con resultados obtenidos sobre las particiones originales.
2.5. Inconsistencia aparente entre Top-10 recuperado y Top-5 entregado al generador
Observación:

El evaluador señaló que en la Figura 4.1 el recuperador obtiene diez documentos, pero el generador recibe solamente los cinco primeros.

Preguntó por qué no utilizar los diez documentos recuperados.

Tu respuesta:

Explicaste que la decisión estuvo motivada principalmente por cuestiones prácticas y computacionales.

Proporcionar más documentos al generador aumenta la longitud del contexto, el procesamiento requerido y el tiempo de generación.

Esto resultaba especialmente relevante en datasets con corpus extensos y configuraciones que requerían múltiples generaciones.

Acción sugerida: Justificar explícitamente la selección de Top-5 para generación, diferenciando el número de documentos recuperados para evaluación del número efectivamente utilizado como contexto del generador.
2.6. Ausencia de análisis de costos computacionales
Observación:

El evaluador consideró importante la falta de mediciones de costo a lo largo de la disertación.

Señaló que las propuestas pueden mejorar los resultados, pero también incrementar considerablemente los recursos necesarios.

Recomendó incluir al menos una evaluación representativa que permita estimar el costo de utilizar las diferentes estrategias.

Entre los aspectos relevantes mencionó el costo de entrenamiento y de procesamiento de contextos más extensos.

Tu respuesta:

Reconociste esa limitación y explicaste que habías considerado realizar una comparación entre el entrenamiento con contexto y sin contexto.

Señalaste que los contextos largos requieren más memoria y tiempo, lo que te llevó a establecer restricciones de longitud y truncamiento.

Indicastes que sería interesante comparar los costos de las diferentes propuestas, aunque esto había quedado como trabajo futuro.

Acción sugerida: Incorporar, si los registros están disponibles, al menos una tabla de costos con tiempo de entrenamiento, recursos GPU, memoria utilizada y costos asociados al procesamiento del contexto.
2.7. Justificación del tamaño de minibatch de 32 en el aprendizaje contrastivo
Observación:

El evaluador señaló que un minibatch de 32 ejemplos puede ser pequeño para entrenamiento contrastivo.

Esto ocurre porque muchos enfoques contrastivos utilizan negativos dentro del mismo batch, y un batch mayor puede proporcionar ejemplos negativos más diversos.

Preguntó si se habían probado tamaños superiores.

Tu respuesta:

Explicaste que en el trabajo anterior presentado en SBBD se habían evaluado diferentes tamaños de batch.

Confirmaste que batches más grandes pueden beneficiar el aprendizaje contrastivo.

Sin embargo, en los experimentos actuales utilizaste un tamaño de 32 porque intentar aumentarlo provocaba errores de memoria GPU (out of memory), incluso trabajando con una GPU H100.

Acción sugerida: Justificar el tamaño de minibatch y documentar la limitación de memoria que impidió utilizar valores superiores. Si corresponde, referenciar los experimentos anteriores sobre el efecto del batch.
2.8. Falta de explicación de los tamaños de modelos Qwen de 4B y 8B
Observación:

El evaluador preguntó por qué se utilizaban modelos de diferentes tamaños, de 4 mil millones y 8 mil millones de parámetros.

Indicó que el documento no explicaba claramente que los modelos cumplían funciones distintas dentro de la arquitectura.

Esto podía llevar al lector a preguntarse por qué no se utilizó el mismo tamaño para ambos componentes.

Tu respuesta:

Aclaraste que los modelos tenían funciones diferentes: uno estaba especializado en embeddings y otro en generación de texto.

También explicaste que la disponibilidad de variantes dentro de la familia y las consideraciones de costo y capacidad computacional influyeron en la selección.

Acción sugerida: Añadir una explicación sobre las diferencias funcionales entre los modelos y justificar los tamaños seleccionados para recuperación y generación.

Nota: Conviene comprobar en las tablas originales la correspondencia exacta entre los tamaños 4B y 8B y cada componente, porque esta parte presenta errores en la transcripción automática.
2.9. Justificación de la diversidad de contextos durante el entrenamiento
Observación:

Retomando el comentario del primer evaluador sobre la estrategia probabilística del 70%, el segundo evaluador señaló que la metodología estaba bien descrita, pero faltaban sus fundamentos.

Explicó que garantizar siempre la presencia de documentos relevantes podría producir un modelo demasiado dependiente de contextos ideales.

Introducir aleatoriedad permite crear ejemplos más diversos y aproximarse a situaciones reales de recuperación.

Sin embargo, también preguntó por qué se permitía variar el número de documentos contextuales entre cero y cinco.

Tu respuesta:

La explicación principal ya había sido proporcionada al primer evaluador: la estrategia se inspiró en investigaciones previas sobre embeddings condicionados por contexto y buscaba aumentar la variabilidad de los ejemplos.

Acción sugerida: Explicar la importancia de la diversidad del contexto y justificar tanto la probabilidad de incluir evidencias relevantes como el intervalo de documentos contextuales utilizado durante el entrenamiento.
2.10. Ausencia de pruebas de significancia estadística
Observación:

El evaluador señaló que los resultados carecían de análisis de significancia estadística.

Consideró esto importante porque algunas configuraciones presentan diferencias numéricas pequeñas.

Sin una evaluación estadística, no queda claro si las diferencias representan mejoras consistentes o variaciones que podrían considerarse equivalentes.

Sugirió aplicar pruebas pareadas utilizando las predicciones que ya fueron generadas.

Mencionó específicamente el test de McNemar para comparaciones de aciertos y errores entre dos configuraciones.

Tu respuesta:

No se registra una respuesta explícita sobre esta observación.

Acción sugerida: Incorporar pruebas estadísticas apropiadas para cada métrica. McNemar puede utilizarse cuando existan resultados binarios pareados; para métricas de ranking como nDCG@10 o MAP@10 podrían considerarse pruebas pareadas de permutación, bootstrap o Wilcoxon, según las características de los datos.
2.11. Falta de explicación de por qué un experimento alcanza K=7 y otros K=10
Observación:

El evaluador identificó que algunas configuraciones presentaban experimentos hasta K=10, mientras que uno de los datasets solo tenía resultados hasta K=7.

Preguntó por qué no se mantuvo el mismo intervalo de evaluación.

Tu respuesta:

Explicaste que tenías una ventana máxima de ejecución de 24 horas en la GPU.

En ese experimento se alcanzó el límite de tiempo antes de completar todas las configuraciones hasta K=10.

Por ese motivo, solo se pudieron reportar los resultados disponibles hasta K=7.

Acción sugerida: Añadir una explicación breve en el texto o en la leyenda de la figura correspondiente, aclarando que el experimento estuvo limitado por la ventana de ejecución de 24 horas y no por una elección metodológica de K=7.
2.12. Evaluación futura de selección dinámica de K y de documentos contextuales
Observación:

El evaluador propuso estudiar mecanismos para seleccionar dinámicamente la cantidad y composición de los documentos de contexto.

Señaló que no existe necesariamente un K óptimo para todos los datasets y consultas.

En lugar de utilizar siempre un número fijo de pasagens, planteó recuperar un conjunto más amplio y seleccionar los elementos que realmente aporten información útil.

También recomendó considerar criterios adicionales a la similitud, porque documentos con alta similitud pueden ser redundantes.

Entre los criterios mencionados estuvieron:
- Relevancia.
- Diversidad.
- Redundancia.
- Entropía.
- Cantidad de información adicional.
Tu respuesta:

Propusiste utilizar un umbral de similitud, por ejemplo, seleccionar documentos con puntuaciones superiores a cierto valor.

El evaluador señaló que esto podría ayudar, pero que la similitud por sí sola no garantiza diversidad ni utilidad: un documento muy similar podría repetir información ya presente.

Acción sugerida: Añadir como trabajo futuro una estrategia de selección dinámica del contexto que considere simultáneamente relevancia, diversidad y redundancia, en lugar de depender exclusivamente de un K fijo o un umbral de similitud.
2.13. Combinación inteligente de distintos recuperadores y generadores
Observación:

El evaluador señaló que el benchmark desarrollado proporciona una infraestructura útil para experimentar con distintas combinaciones de recuperadores y generadores.

Sugirió investigar cómo combinar resultados o respuestas producidos por modelos diferentes.

Destacó que:
- Ningún modelo es necesariamente el mejor para todas las tareas.
- Algunos modelos presentan fortalezas específicas.
- Los resultados de diferentes modelos pueden ser complementarios.
- La combinación inteligente podría mejorar la calidad del sistema.
Tu respuesta:

No se registra una respuesta técnica específica.

Acción sugerida: Incorporar como trabajo futuro la combinación o selección adaptativa de múltiples modelos de recuperación y generación.

3. Observaciones del Prof. Julio Cesar dos Reis
En esta intervención predominaron las recomendaciones para extender y divulgar las contribuciones de la investigación.
3.1. Potencial de publicaciones adicionales
Observación:

El profesor señaló que muchas de las contribuciones y resultados de la disertación todavía no se reflejan en publicaciones científicas.

Destacó que existe potencial para desarrollar nuevas publicaciones en revistas internacionales, especialmente a partir de:
- Los resultados experimentales de las propuestas recientes.
- Las contribuciones metodológicas.
- El benchmark desarrollado.
- Los análisis adicionales sugeridos durante la defensa.
También recomendó aumentar la difusión internacional de los resultados mediante publicaciones en inglés.

Tu respuesta:

No se registra una respuesta específica.

Acción sugerida: Preparar publicaciones científicas adicionales, principalmente sobre las contribuciones todavía no publicadas y E2E-RAGBench.
3.2. Mayor valorización científica del benchmark
Observación:

El profesor destacó específicamente que el benchmark debería recibir mayor atención como contribución científica independiente.

Consideró importante darle visibilidad y aprovechar su potencial para nuevas investigaciones.

Tu respuesta:

No se registra una respuesta específica.

Acción sugerida: Fortalecer la presentación del benchmark dentro de la disertación y considerar una publicación centrada en su diseño, construcción y validación.
3.3. Incorporación del contexto de aplicación industrial
Observación:

El profesor recordó que parte del trabajo se desarrolló en el contexto de un proyecto de investigación vinculado a Petrobras.

Sugirió que sería interesante incorporar o explorar con mayor profundidad ese dominio de aplicación dentro de la investigación.

Tu respuesta:

No se registra una respuesta específica.

Acción sugerida: Considerar aplicaciones y evaluaciones en el dominio industrial de petróleo y gas, como una extensión futura de la investigación.

4. Observaciones del Prof. Allan Mariano de Souza
El profesor Allan no planteó nuevas correcciones técnicas específicas durante su intervención final.

Destacó principalmente la decisión de reconstruir y estandarizar las evaluaciones para conseguir resultados comparables entre propuestas.

Explicó que inicialmente existían experimentos con datasets diferentes, pero decidiste reorganizar los experimentos y repetir evaluaciones para unificar las condiciones de comparación.

También valoró la construcción del benchmark como resultado de ese proceso.

Acción sugerida: No se identificó una corrección adicional. Su intervención refuerza la importancia de explicar claramente las decisiones de estandarización experimental.

5. Resumen consolidado de correcciones
A partir de todas las intervenciones, estas son las observaciones organizadas como una lista de tareas para corregir la disertación.
Lista de seguimiento de correcciones
Marca los puntos conforme los incorpores a la disertación.
31 / 34 (actualizado 2026-11-30)



Introducción, resumen e hipótesis
[x] Revisar la formulación de la pregunta central para evitar presuponer mejoras.
Observación 1.1
→ Corregido. Pregunta con "Em que medida" (Introducción, 2.1).


[x] Distinguir problemas motivadores de aspectos efectivamente evaluados, especialmente alucinaciones, veracidad factual y costos.
Observación 1.2
→ Corregido. Párrafo de escopo, Resumo y Conclusión sin afirmar alucinaciones ni costos como resultado (1.2, 1.6, 2.3, 2.4).


[x] Aclarar que recuperador y generador se entrenan independientemente.
Observación 1.3
→ Corregido. Resumo, Introducción y método del cap. 4; el generador se entrenó con documentos del recuperador base (1.5, 2.2).


[x] Delimitar las afirmaciones de estado del arte a las contribuciones realmente comparadas.
Observación 1.6
→ Corregido. SOTA sustituido por la comparación medida con Query2Doc y HyDE (1.1).


[x] Agregar resultados cuantitativos representativos en el Resumo y el Abstract.
Observación 2.1
→ Corregido. Cifras de los cap. 4, 5 y 6 en Resumo y Abstract, verificadas contra las tablas (1.3, 7.2).


[x] Destacar E2E-RAGBench como contribución principal en el resumen.
Observación 2.2
→ Corregido. Frase sobre el benchmark, sus cuatro dominios y su publicación en Hugging Face (1.4).




Benchmark y metodología
[x] Explicar la curaduría y procedencia de las anotaciones de relevancia del benchmark.
Observación 1.8
→ Corregido. Cap. 3: anotaciones de los datasets originales, sin anotaciones nuevas (3.1).


[x] Justificar la selección de los modelos de la familia Qwen.
Observación 1.9
→ Corregido. Cap. 4: posición en MTEB, base común, licencia, LoRA y GPUs (3.3).


[x] Diferenciar la evidencia obtenida con distintas arquitecturas de la evaluación pendiente de embeddings contextuales.
Observación 1.10
→ Corregido. Discusión del cap. 6 y Limitaciones (3.12, 4.4).


[x] Explicar la motivación de la estrategia probabilística del 70%.
Observación 1.11
→ Corregido. Cap. 4: Li et al. (0 a 5) y RAFT (70 %) (3.4).


[x] Documentar las proporciones de contextos ausentes, relevantes y ruidosos, y sus limitaciones.
Observación 1.12
→ Corregido y como limitación. Proporciones esperadas frente a efectivas en el cap. 4; ablación ausente en Limitaciones (3.5, 4.5).


[x] Justificar la elección de generar respuestas hipotéticas frente a otras expansiones, incluyendo resultados negativos.
Observación 2.3
→ Corregido parcialmente. Cap. 5 cita la comparación documento frente a respuesta del artículo de KDIR; el resultado negativo de la reescritura no se incluyó por falta de datos (3.8).


[x] Explicar por qué se realizó el nuevo particionamiento de BioASQ-RAG.
Observación 2.4
→ Corregido. Cap. 3: nDCG@10 de 91,69 en el test golden frente a 77,62 y 78,32 (3.2, 4.6).


[x] Justificar la recuperación Top-10 frente al uso de Top-5 en generación.
Observación 2.5
→ Corregido. Método y leyenda de la Figura 4.1 (3.6).


[x] Justificar el minibatch de 32 y documentar la limitación de memoria GPU.
Observación 2.7
→ Corregido. Cap. 4: mini-lote de codificación e hiperparámetros no optimizados; cap. 6: límite de memoria con dos GPUs (3.7, 3.11).


[x] Aclarar los distintos tamaños y funciones de los modelos Qwen.
Observación 2.8
→ Corregido. Cap. 4: 4B como recuperador y 8B como generador (3.3).


[x] Explicar la variación de cero a cinco pasagens durante la construcción del contexto.
Observación 2.9
→ Corregido. Cap. 6: un adaptador para dos estágios, top-5 del generador y ancla de 3.072 tokens (3.10).


[x] Aclarar el experimento limitado a K=7 por la ventana GPU de 24 horas.
Observación 2.11
→ Corregido. Se completó k=10 en NarrativeQA-RAG; apéndice C, figura y análisis de k actualizados (3.9, 3.9b, 3.9c).




Resultados, evaluación y limitaciones
[x] Documentar el sesgo potencial por seleccionar K sobre el conjunto de prueba.
Observación 1.4
→ Corregido. k elegido en la partición de validación en los cap. 5 y 6; Limitaciones menciona el k único por dominio (3.9, 3.12b, 4.1).


[x] Explicitar que no hubo repetición de experimentos con múltiples semillas.
Observación 1.5
→ Como limitación. Cap. 5, cap. 6 y Limitaciones (4.2).


[x] Discutir las limitaciones de BLEU y ROUGE en respuestas cortas.
Observación 1.7
→ Como limitación. Limitaciones, con respuestas cortas de NarrativeQA-RAG y Telco-DPR-RAG (4.3).


[x] Incorporar análisis pareados por consulta, si los resultados individuales están disponibles.
Observación 1.13
→ Como trabajo futuro. Etapa 5 fuera de la versión final; análisis de errores por consulta en Perspectivas Futuras (4.9).


[x] Considerar una evaluación Oracle para separar las fuentes de error.
Observación 1.14
→ Como trabajo futuro. Evaluación con contexto oráculo en Perspectivas Futuras (4.9).


[x] Agregar un análisis representativo de costos computacionales, si existen registros suficientes.
Observación 2.6
→ Como limitación y trabajo futuro. Párrafo existente de costo no medido y de latencia y memoria; Etapa 5 fuera de la versión final.


[x] Aplicar pruebas de significancia estadística adecuadas a las métricas reportadas.
Observación 2.10
→ Como limitación y trabajo futuro. Limitaciones y Perspectivas Futuras (4.2, 4.7); Etapa 5 fuera de la versión final.




Trabajos futuros y difusión científica
[x] Evaluar K sobre validación o realizar calibración entre datasets.
Observación 1.4
→ Corregido. Ya no es trabajo futuro: k se eligió en validación (3.9, 3.12b); k por dominio en Perspectivas Futuras (4.7).


[x] Repetir experimentos con distintas semillas y reportar variabilidad.
Observación 1.5
→ Como trabajo futuro (4.7).


[x] Probar embeddings contextuales con otras familias de modelos.
Observación 1.10
→ Como trabajo futuro (4.13).


[x] Estudiar proporciones controladas de contextos relevantes, ruidosos y ausentes.
Observación 1.12
→ Como trabajo futuro (4.8).


[x] Profundizar en análisis pareados y evaluaciones Oracle.
Observación 1.13–1.14
→ Como trabajo futuro (4.9).


[ ] Evaluar selección dinámica de K y documentos mediante relevancia, diversidad y entropía.
Observación 2.12
→ Pendiente. El párrafo existente de k dinámico no menciona diversidad ni entropía; 4.10 fuera de esta versión.


[ ] Investigar combinaciones inteligentes de recuperadores y generadores.
Observación 2.13
→ Pendiente. 4.11 fuera de esta versión.


[ ] Realizar evaluaciones y aplicaciones en el dominio industrial de petróleo y gas.
Observación 3.3
→ Pendiente. 4.12 fuera de esta versión.


[x] Explorar publicaciones independientes sobre E2E-RAGBench y contribuciones todavía inéditas.
Observación 3.1–3.2
→ Corregido. Publicaciones en preparación en Disseminação dos Resultados (4.14).



 Copiar listaReiniciar

6. Qué priorizaría para la versión corregida
Las observaciones no tienen todas la misma urgencia. Para la entrega de la disertación corregida, priorizaría:

Prioridad alta: Corregir las afirmaciones del resumen e introducción, incorporar resultados numéricos, explicar las decisiones metodológicas que los evaluadores no encontraron justificadas y reconocer las limitaciones de la selección de K y de las evaluaciones sin múltiples semillas.

Prioridad media: Incorporar pruebas de significancia estadística y análisis de costos representativos, siempre que los resultados y registros necesarios ya estén disponibles.

Trabajos futuros: Nuevos entrenamientos con diferentes semillas, experimentos Oracle, selección dinámica de K, estudios con otras arquitecturas y combinación de múltiples modelos.

Una conclusión importante de la defensa es que los evaluadores no identificaron la necesidad de replantear las contribuciones centrales de la investigación. La mayoría de las correcciones están relacionadas con justificar decisiones, mejorar la precisión de las afirmaciones, documentar limitaciones y profundizar en la evaluación.