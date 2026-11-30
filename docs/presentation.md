# Roteiro de fala — HouseValue AI (≈7 min de fala + demo ao vivo)

> Gerado por `python -m ml.build_docs` a partir dos artefatos: todos os números abaixo são os reais do projeto.
> Acompanha o deck de slides (mesma numeração, **16 slides**). A fala completa de cada slide também está nas notas do deck.
> **Fio da história (CRISP-DM):** negócio, pergunta, critérios de sucesso e hipóteses (1–2) → dados: origem e qualidade (3–4) → preparação: seleção e pipeline (5–6) → modelagem: protocolo, 9 candidatos, o vencedor e por que confiar nele (7–10) → avaliação: prova final, erros, o que aprendeu (11–13) → sistema e demo (14–15) → resposta às hipóteses (16). O número no topo de cada slide é a fase do CRISP-DM.
> **Regra de escrita:** cada número aparece uma vez, no slide onde nasce; a fala lê e comenta o slide, sem acrescentar números.
> **Antes de começar:** `.venv\Scripts\python -m uvicorn backend.main:app --port 8000` e abrir `http://localhost:8000/` (abre na página **Início**).
> **Plano B:** se o servidor não subir, o slide 14 e a tabela do slide 15 são capturas reais do sistema.
> Cores no sistema e nos gráficos: **laranja = preço real da venda**, **azul = estimativa do modelo**; verde / âmbar / vermelho = erro até 10% / 10–20% / mais de 20%.

## Parte 1 · O problema (CRISP-DM 1: entendimento do negócio)

### 1. Capa: "Quanto vale esta casa?" (≈35 s)
- Casa real da prova (Id 434, bairro Gilbert, 149 m², 3 quartos, construída em 1997, vendida em 2008): vendida por US$ 181.000; o modelo estimou US$ 184.160 (1,7%).
- "Hoje vamos mostrar como treinamos esse modelo e como provamos o quanto ele acerta." Apresentar a convenção laranja/azul.

### 2. Entendimento do negócio (≈35 s)
- **Contexto:** quem vende ou compra sabe tudo do imóvel, menos quanto ele vale; o preço sai de comparações manuais com vendas parecidas (corretores, avaliadores).
- **Pergunta de pesquisa:** em que medida características físicas, estruturais e de localização permitem estimar o preço histórico de venda?
- **Tradução para ML:** entrada = características → modelo que aprende com vendas de preço conhecido (**supervisionado**) → saída = preço em US$ (**regressão**).
- **Critérios de sucesso (definidos antes dos experimentos):** analítico, superar o baseline (mediana) em RMSLE e MAE nos simulados e na prova final; funcional, API e interface usando o mesmo pipeline salvo, com testes passando.
- Hipóteses: **H1** as características explicam boa parte do preço; **H2** modelos não lineares (árvores) erram menos que um linear; **H3** algoritmos diferentes têm desempenhos diferentes nos mesmos dados; **H4** o modelo pode virar um sistema real, com o mesmo tratamento do treino.

## Parte 2 · Entendimento dos dados (CRISP-DM 2)

### 3. Origem e estrutura dos dados (≈35 s)
- **Origem:** vendas residenciais de Ames, Iowa (EUA), 2006–2010, a partir dos registros do órgão de avaliação imobiliária da cidade; base compilada por Dean De Cock (2011) e publicada no Kaggle como **House Prices**, indicada pela disciplina.
- **Coleta no projeto:** ZIP do Kaggle conferido por SHA-256; originais não alterados (`data/source_manifest.json`).
- **Estrutura:** `train.csv` 1.460 vendas × 81 colunas (Id, 79 preditores, `SalePrice`); `test.csv` 1.459 sem preço (não serve para medir erro); `data_description.txt` com o dicionário. 79 preditores: 35 numéricos e 44 categóricos (contínuas, contagens, ordinais, nominais, temporais).
- No slide: a casa da capa como uma linha da planilha (Id 434, Gilbert, 1.604 pés², qualidade 6, 1997, 3 quartos, piscina **NA**, cerca **NA**, preço 181.000).

### 4. O que a análise exploratória revelou (≈40 s)
- **Alvo assimétrico:** média US$ 180.921 > mediana US$ 163.000; assimetria 1,88, que cai para 0,12 em log1p. **Decisão:** aprender log1p(preço).
- **Extremos:** 4 casas com mais de 4.000 pés² (≈372 m²), duas vendidas por 745–755 mil e duas por 160–185 mil (vendas `Partial`). **Mantidas** (vendas reais; removê-las tornaria a avaliação otimista).
- **Ausências:** 19 colunas com "NA". Estruturais ("não possui", pelo dicionário): PoolQC 99,5%, MiscFeature 96,3%, Alley 93,8%, Fence 80,8%, FireplaceQu 47,3%, garagem 5,6%, porão ≈2,5%. Desconhecidas de fato: LotFrontage 17,7%, MasVnr 0,55%, Electrical 0,07%.
- **Armadilha evitada:** a leitura padrão do pandas converteria o texto "None" em vazio (872 falsos ausentes em MasVnrType; o correto são 8).

## Parte 3 · Preparação dos dados (CRISP-DM 3)

### 5. Seleção de variáveis: 14 das 79 (≈30 s)
- **Triagem só na partição de desenvolvimento:** ρ de Spearman (numéricas) e √η² (categóricas) contra log1p(preço) (`artifacts/reports/eda_summary.json`).
- **Critérios:** associação forte; sem redundância (GarageArea ≈ GarageCars, 1stFlrSF/TotRmsAbvGrd ≈ GrLivArea, ExterQual ≈ KitchenQual/OverallQual); a pessoa sabe informar (BsmtQual saiu por ser difícil de informar). BedroomAbvGr e OverallCond entram por expectativa do usuário, apesar de associação baixa.
- **Por que só 14, se a base tem 79?** o mesmo modelo treinado com as 79 errou US$ 15.315 em média nos simulados (RMSLE 0,1244), contra US$ 16.747 (RMSLE 0,1325) com as 14: só US$ 1.432 a mais, com um formulário que qualquer pessoa preenche.
- Dados da venda (SaleType, SaleCondition, MoSold, YrSold) descrevem a transação, não o imóvel: ficam no conjunto de 79, fora do formulário.

### 6. Pipeline de preparação (≈35 s)
- Entrada: ficha da casa 434 (149 m², porão 86 m², terreno 1.007 m², acabamento 6, conservação 5, cozinha típica, ar central, 1997/1998, 3 quartos, 2 banheiros, 2 vagas, 1 lareira, Gilbert).
- Passos: (1) NA estrutural → "None" por regra fixa; (2) ausência real → mediana (com indicador) ou moda; (3) categorias → one-hot (Ridge, RF) ou nativas (GB); (4) padronização só no Ridge; (5) alvo → log1p, previsão volta com expm1.
- **Prevenção de vazamento:** holdout separado do treino; passos 2–4 ajustados dentro de cada fold. A triagem das 14 variáveis usou toda a partição de desenvolvimento antes da validação cruzada, o que pode tornar a CV otimista; o mesmo pipeline salvo é usado pela API.

## Parte 4 · Modelagem (CRISP-DM 4)

### 7. Treinar como quem estuda para uma prova (≈35 s)
- No slide, três passos desenhados: guardar a prova (8 de cada 10 casas para estudo; **a casa 434 caiu na prova**), 5 simulados, escolher pela nota.
1. **Holdout:** 292 casas (20%) separadas do treinamento (semente 42); já foram consultadas na versão anterior e não são uma prova totalmente inédita do projeto.
2. **Validação cruzada 5-fold** nas 1.168 casas de estudo: cada parte vira teste uma vez; a nota é a média.
3. **GridSearchCV:** os ajustes (hiperparâmetros) de cada algoritmo testados nos mesmos simulados.
4. **Critério: RMSLE** (erro em escala log, relativo ao preço); MAE em US$ para leitura.

### 8. Quem errou menos em casas novas? (≈35 s)
- No slide: duas barras por tipo de modelo (melhor versão de cada), erro nas casas estudadas × em casas novas. Tabela completa das 9 versões:

| # | Candidato | O que muda | Erro nas casas estudadas | Erro em casas novas (simulados) | RMSLE (critério) |
|---|---|---|---|---|---|
| 1 | Chute (mediana) | sempre o preço do meio | US$ 54.547 | US$ 54.573 | 0,3907 |
| 2 | Regressão linear (Ridge) | uma "reta" sobre o preço | US$ 24.071 | US$ 24.185 | 0,1755 |
| 3 | Ridge + log | aprende o preço em log | US$ 17.340 | US$ 18.575 | 0,1482 |
| 4 | Random Forest | árvores lado a lado | US$ 6.449 | US$ 17.371 | 0,1414 |
| 5 | Random Forest + log | idem, preço em log | US$ 6.524 | US$ 17.404 | 0,1378 |
| 6 | Gradient Boosting | árvores em fila | US$ 12.076 | US$ 17.325 | 0,1381 |
| 7 | Gradient Boosting + log | idem, preço em log | US$ 11.956 | US$ 17.203 | 0,1372 |
| 8 | GB + log + categorias nativas | lê o bairro direto | US$ 11.360 | US$ 16.956 | 0,1336 |
| 9 | **GB + log + nativo + monotônico** | + regras de bom senso | US$ 10.008 | US$ 16.747 | 0,1325 |

- **O log ajuda** a regressão linear; **árvores ganham da reta** (H2); **a Random Forest decora** (erro baixo nas casas estudadas, alto nas novas). O vencedor tem o menor RMSLE e decora bem menos que a Random Forest.

### 9. Como o vencedor chegou ao preço da casa 434 (≈40 s)
- No slide, valores reais do modelo salvo (`staged_predict`) para a casa 434: ponto de partida US$ 167,8 mil → 1 árvore 168,2 → 10 árvores 170,5 → 50 árvores 179,2 → 100 árvores 183,6 → 500 árvores **184,2 mil** (real: 181,0 mil).
- **Como aprende:** a 1ª árvore dá um palpite; cada árvore seguinte corrige um pouco o erro que sobrou; o preço final é a soma das correções.
- **Configuração escolhida** (learning_rate = 0.03, max_leaf_nodes = 15; max_iter = 500): taxa 0,03 = passos pequenos; 15 folhas = árvores simples; categorias nativas (bairro, cozinha, ar central); **restrições monotônicas** em Qualidade geral do acabamento, Estado de conservação, Área construída (sem porão), Área do porão, Área do terreno, Vagas na garagem, Lareiras, Banheiros completos: só podem subir o preço.

### 10. Por que confiamos na versão escolhida (≈40 s)
- **Regras de bom senso (restrições monotônicas):** com todo o resto igual, mais Qualidade geral do acabamento, Estado de conservação, Área construída (sem porão), Área do porão, Área do terreno, Vagas na garagem, Lareiras, Banheiros completos nunca baixam o preço. No slide, a casa 434 no modelo salvo mudando só a área construída: 100 m² → US$ 150.906 · 120 → 163.446 · 149 → 184.160 · 175 → 189.649 · 200 → 202.740 · 250 → 231.083 (só sobe).
- **Quartos ficaram sem regra, de propósito:** com a mesma área, mais quartos = cômodos menores. O modelo aprendeu isso sozinho: 1 quarto → US$ 195.384 · 3 → 184.160 · 5 → 175.643.
- **Resultados próximos:** o 2º colocado é o mesmo Gradient Boosting sem as restrições. Em 20 partições extras, o vencedor ganhou 16; a vantagem média foi 0,0008, com variação de 0,0020. As restrições limitam a direção de algumas respostas, mas não garantem previsões corretas.

## Parte 5 · Avaliação (CRISP-DM 5)

### 11. Na prova final, o modelo se manteve (≈35 s)
- No slide: grade de 100 quadrados (de cada 100 casas da prova: 70 até 10%, 19 de 10–20%, 11 acima de 20%).
- **70%** das casas com erro de até 10% ("7 em cada 10"); 89% com até 20%.
- **Erro mediano: 6,1%**; **MAE US$ 16.298**, contra US$ 59.568 do chute; **R² = 0,91**.
- **Tabela do slide** (simulados · prova · chute): RMSLE 0,132 · 0,1367 · 0,4323; MAE 16,7 mil · US$ 16.298 · US$ 59.568; RMSE 26,3 mil · US$ 26.766 · US$ 88.667; R² 0,88 · 0,91 · -0,02.
- **Sem otimismo** (prova ≈ simulados) e **critério de sucesso atingido** (supera o baseline em todas as métricas).
- **Cautela:** a prova tem 292 casas; entre os 5 simulados o RMSLE teve desvio-padrão ≈ 0,007, então diferenças dessa ordem não devem ser lidas como reais.

### 12. Onde ele erra (≈30 s)
1. **Nos extremos, puxa para o meio:** superestima a faixa mais barata em média US$ 6.879 e subestima a mais cara em US$ 10.758 (regressão à média).
2. **Vendas fora do normal:** casa **Id 582**, vendida ainda em construção (`Partial`) por US$ 253.293; o modelo estimou US$ 425.313 (+68%).
3. **Por isso, uma faixa:** −13% a +15%; nas casas da prova o preço real caiu dentro dela em **79,1%** (meta: 80%).

### 13. O que o modelo aprendeu (≈30 s)
- **Importância por permutação:** embaralhar uma informação de cada vez entre as casas da prova e medir o erro mediano de novo.
- Com todas as informações: erro típico **6,1%**.
- Sem: Área construída (sem porão): **13,7%** (casas com erro até 10%: 38%)
- Sem: Qualidade geral do acabamento: **10,8%** (casas com erro até 10%: 47%)
- Sem: Área do porão: **9,0%** (casas com erro até 10%: 55%)
- Sem: Bairro (Ames, Iowa): **8,4%** (casas com erro até 10%: 57%)
- Sem: Área do terreno: **7,8%** (casas com erro até 10%: 60%)
- Bairro: a mesma casa típica muda de preço só pela localização (a mesma casa típica: US$ 155.524 em Edwards, US$ 202.659 em Stone Brook). Quartos quase não mudam nada: a área já diz o tamanho. Mostra **dependência, não causa**.

## Parte 6 · Implantação (CRISP-DM 6)

### 14. Do modelo ao sistema (≈35 s)
- **Fluxo:** CSV do Kaggle → **pipeline de ML** (`ml/`, Python + scikit-learn) → **modelo salvo** (`.joblib` + hash SHA-256) → **API FastAPI** (`backend/`: confere os valores, converte m² → pés², roda o modelo, nunca treina) → **interface web** (`frontend/`, 3 abas).
- Abas: **Simular um imóvel** · **Imóveis reais** (Real × Modelo nas casas da prova) · **Como o modelo funciona**.
- **Como sabemos que funciona:** 46 testes automáticos (pytest), teste de ponta a ponta no navegador e a API recusa o modelo se o hash não conferir.

### 15. Demo ao vivo (≈2,5 min)
1. **Simular um imóvel:** mudar área construída, qualidade e bairro; a estimativa e a faixa mudam na hora. Descer até **Sua casa × casas reais vendidas** (Real | Modelo | Diferença).
2. **Imóveis reais:** clicar num ponto verde (acerto); filtrar **Erro grande** e abrir o Id 582 (venda fora do normal).
3. Opcional: **Abrir esta casa no simulador** e depois **Voltar para a casa que você montou**.

## Parte 7 · A resposta

### 16. Conclusão e perguntas (≈35 s)
- **Casa da capa:** Casa real da prova (Id 434, bairro Gilbert, 149 m², 3 quartos, construída em 1997, vendida em 2008): vendida por US$ 181.000; o modelo estimou US$ 184.160 (1,7%). Com a faixa típica, o sistema diria "provavelmente entre US$ 160.781 e US$ 211.785": o preço real caiu dentro.
- **Dá para estimar? Sim, e sabendo o quanto confiar.**
- **H1** ✔ R² 0,91 · **H2** ✔ árvores US$ 16.747 × reta US$ 18.575 · **H3** ✔ de US$ 54.573 a US$ 16.747; os 2 melhores empatam · **H4** ✔ o sistema usa o mesmo pipeline do treino.
- Limites: uma cidade dos EUA, 2006–2010; não é laudo. Próximos passos: dados locais e atuais, tipo e data da venda, faixas por tipo de casa.
- O slide fica na tela durante as perguntas ("Obrigado! Perguntas?"). Respostas prontas: `docs/HouseValue_Guia_da_Apresentacao.pdf`.
