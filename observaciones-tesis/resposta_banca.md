# Resposta às observações da banca

Dissertação: versão corrigida após a defesa.
As páginas referem-se à versão compilada final e devem ser preenchidas após a compilação.

Legenda do tipo de resposta:
**C** corrigido no texto · **L** registrado como limitação · **F** registrado como trabalho futuro

## Resumo, Introdução e hipótese

| Obs. | Observação | Tipo | Alteração realizada | Local | Pág. |
|---|---|---|---|---|---|
| 1.1 | A pergunta de pesquisa pressupunha melhoria. | C | A pergunta passou a começar com "Em que medida". | Cap. 1, Formulação do Problema | |
| 1.2 | Alucinações, veracidade factual e custos eram tratados como resultados. | C, L | Esses aspectos passaram a ser apresentados como motivação. Foi incluído um parágrafo de escopo, e o Resumo, a Introdução e a Conclusão deixaram de afirmá-los como resultados. | Resumo; Cap. 1; Cap. 7, Síntese e Limitações | |
| 1.3 | Ambiguidade sobre treinamento conjunto. | C | O texto declara que recuperador e gerador são treinados de forma independente. O gerador foi treinado com documentos do recuperador base. | Resumo; Cap. 1, Objetivos; Cap. 4, Método | |
| 1.6 | Afirmação genérica de estado da arte. | C | A afirmação foi substituída pela comparação medida: o RFG supera o Query2Doc nos quatro conjuntos e o HyDE em três. | Resumo e Abstract | |
| 2.1 | Faltavam resultados numéricos no resumo. | C | Foram incluídas cifras dos Caps. 4 a 6, conferidas com as tabelas. | Resumo e Abstract | |
| 2.2 | O E2E-RAGBench tinha pouco destaque. | C | O benchmark, seus quatro domínios e sua disponibilização pública foram descritos. | Resumo e Abstract | |

## Benchmark e metodologia

| Obs. | Observação | Tipo | Alteração realizada | Local | Pág. |
|---|---|---|---|---|---|
| 1.8 | Procedência das anotações de relevância. | C | As anotações provêm dos conjuntos originais, criados ou validados por especialistas. Nenhuma anotação nova foi produzida. | Cap. 3, Seleção dos Domínios | |
| 1.9 / 2.8 | Escolha da família Qwen e dos tamanhos 4B e 8B. | C | Foram descritos os critérios: posição no MTEB, base pré-treinada comum, licença aberta, compatibilidade com LoRA e GPUs disponíveis. O modelo de 4B é o recuperador e o de 8B é o gerador. | Cap. 4, Método | |
| 1.10 | Dependência da arquitetura. | C, L, F | Foi incluída a evidência das contribuições anteriores: BGE e Phi-2 no SBBD; DPR, Contriever, GTE e BGE no RFG. A restrição ao Qwen3 é declarada, e outras famílias ficam como trabalho futuro. | Cap. 6, Discussão; Cap. 7 | |
| 1.11 | Motivação da probabilidade de 70%. | C | O sorteio de 0 a 5 documentos segue Li et al. (2025), e os 70% seguem o RAFT, no qual o valor ótimo variou entre 40% e 100%. O valor não foi ajustado. | Cap. 4, Construção dos exemplos | |
| 1.12 | Proporções de contexto não controladas. | C, L, F | Foram reportadas as proporções esperadas e efetivas por conjunto. A ausência de ablação é declarada, e a ablação fica como trabalho futuro. | Cap. 4; Cap. 7 | |
| 2.3 | Escolha da resposta hipotética como expansão. | C (parcial) | Foi citada a comparação entre documento gerado e resposta gerada do estudo original do RFG: desempenho equivalente com menos da metade dos tokens. | Cap. 5, Método | |
| 2.4 | Motivo do novo particionamento do BioASQ. | C, L | Foi descrita a avaliação preliminar: nDCG@10 de 91,69 no teste golden, frente a 77,62 no treino e 78,32 na validação. A perda de comparabilidade com a competição é declarada. | Cap. 3; Cap. 7 | |
| 2.5 | Top-10 recuperado frente a top-5 no gerador. | C | O top-10 é usado no nDCG@10. O top-5 corresponde ao máximo usado no treinamento do gerador. A legenda da Figura 4.1 foi corrigida. | Cap. 4, Método | |
| 2.7 | Minilote de 32 no aprendizado contrastivo. | C | O minilote limita apenas a codificação simultânea, e não o número de negativos. Os hiperparâmetros não foram otimizados. No Cap. 6, lotes maiores não couberam na memória de duas GPUs. | Cap. 4; Cap. 6 | |
| 2.9 | Variação de zero a cinco documentos. | C | Um único adaptador opera nos dois estágios. O limite de cinco coincide com o top-5 do gerador e com a âncora de 3.072 tokens. | Cap. 6, Método | |
| 2.11 | Ausência de k=10 no NarrativeQA-RAG. | C | O experimento foi concluído. O Apêndice C, a figura e a análise de k foram atualizados. | Cap. 5; Apêndice C | |

## Resultados, avaliação e limitações

| Obs. | Observação | Tipo | Alteração realizada | Local | Pág. |
|---|---|---|---|---|---|
| 1.4 | Seleção de k no conjunto de teste. | C, L, F | k passou a ser escolhido na partição de validação. No Cap. 5, k=7 oferece equilíbrio entre desempenho e número de documentos. No Cap. 6, k=5 tem a maior média. A figura e a tabela de k usam a validação. A limitação do k único entre domínios é declarada, e k por domínio fica como trabalho futuro. | Caps. 5 e 6; Cap. 7 | |
| 1.5 | Ausência de múltiplas sementes. | L, F | A execução única por configuração é declarada como limitação. Repetições com várias sementes ficam como trabalho futuro. | Caps. 5 e 6; Cap. 7 | |
| 1.7 | Limitações de BLEU e ROUGE. | L | Foi discutido o efeito da sobreposição lexical em respostas curtas. | Cap. 7, Limitações | |
| 1.13 | Análise pareada por consulta. | F | Análise de erros por consulta. | Cap. 7, Perspectivas Futuras | |
| 1.14 | Avaliação Oracle. | F | Avaliação com contexto oráculo, para separar erros de recuperação e de geração. | Cap. 7, Perspectivas Futuras | |
| 2.6 | Custos computacionais. | L, F | A ausência de medição de custos é declarada. Latência, memória e vazão ficam como trabalho futuro. | Cap. 7 | |
| 2.10 | Testes de significância estatística. | L, F | A ausência de testes é declarada, e eles ficam como trabalho futuro. | Caps. 5 e 6; Cap. 7 | |

## Trabalhos futuros e divulgação

| Obs. | Observação | Tipo | Alteração realizada | Local | Pág. |
|---|---|---|---|---|---|
| 2.12 | Seleção dinâmica de k por relevância, diversidade e entropia. | Não incorporado | O parágrafo de seleção dinâmica de k foi mantido como estava. | Cap. 7, Perspectivas Futuras | |
| 2.13 | Combinação de recuperadores e geradores. | Não incorporado | — | — | |
| 3.1 / 3.2 | Publicações adicionais e valorização do benchmark. | C | O E2E-RAGBench ganhou destaque no Resumo. Foram registradas duas publicações em preparação. | Resumo; Cap. 7, Disseminação | |
| 3.3 | Aplicação ao domínio de petróleo e gás. | Não incorporado | — | — | |
| 4 (Prof. Allan) | Valorização da padronização experimental. | Sem alteração | A padronização das avaliações já está descrita nos Caps. 3 e 4. | — | |
