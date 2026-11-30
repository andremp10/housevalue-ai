# Base acadêmica para apresentação — HouseValue AI

Este documento organiza os requisitos da disciplina sem constituir uma apresentação. Consulte também a [matriz de conformidade](auditoria_conformidade.md), o [model card](model_card.md), a [auditoria de dados](data_audit.md) e a [avaliação do modelo](model_evaluation.md). Números abaixo se referem aos artefatos existentes, não a uma implantação comercial.

O material do professor (Tópico V, páginas 16 e 29) admite modelos de previsão e scikit-learn como motor de inferência. Neste contexto, o HouseValue AI é um **protótipo de sistema especialista preditivo**; o conhecimento aprendido com dados não deve ser confundido com regras fornecidas por um especialista humano. Ver [processos organizacionais](processos_organizacionais.md), [estrutura da base](base_conhecimento.md) e [plano de testes](plano_testes_academico.md).

## 1. Problema e processo As-Is

O objetivo é apoiar, em contexto didático, a estimativa do preço histórico de venda de uma residência em Ames, Iowa, com base em suas características. O possível público é um estudante ou analista que compara informações de vendas. Os dados são de 2006–2010, em dólares nominais; não representam imóveis brasileiros ou preços atuais e não substituem avaliação profissional.

**As-Is hipotético:** identificar imóvel → coletar características → procurar vendas comparáveis → ajustar julgamentos manualmente → estimar preço → registrar justificativa e revisar. Não foram encontrados registros de observação, entrevistas ou medições desse processo; deve ser apresentado como cenário proposto, não como processo empiricamente mapeado.

## 2. Problemas por dimensão

| Dimensão | Hipótese de problema | Possível consequência |
|---|---|---|
| Organizacional | Critérios e registros de comparação podem variar entre pessoas | Difícil reproduzir e revisar a estimativa |
| Humana | Selecionar comparáveis e interpretar múltiplas características exige julgamento | Esforço, subjetividade e risco de interpretação equivocada |
| Tecnológica | A comparação manual pode dispersar dados e cálculos | Pouca rastreabilidade e demora para testar cenários |

São hipóteses, não resultados de pesquisa com usuários.

## 3. Necessidades, funcionalidades e interfaces

| Necessidade | Funcionalidade | Interface/evidência |
|---|---|---|
| Conhecer dados e limites | Descrição das 14 variáveis, faixas e categorias | Como o modelo funciona → Base de conhecimento |
| Estimar um imóvel | Formulário, validação e regressão | Simular um imóvel; `POST /api/predict` |
| Comparar com vendas históricas | Casas semelhantes e amostras com preço conhecido | Simulador e Imóveis reais; `GET /api/real-houses` |
| Entender precisão | Métricas, resíduos e comparações | Como o modelo funciona; `artifacts/metrics/` |
| Explorar resultado | Sensibilidade individual e comparação de cenários | Explorar o modelo; endpoints `sensitivity` e `decompose` |
| Interpretar responsabilidade | Contexto histórico, limites e avisos | Telas e model card; decisão final cabe à pessoa |

## 4. Sistema: objetivo, dados e recursos

**Entradas:** 14 características: qualidade geral, conservação, área acima do solo, área do porão, área do terreno, anos de construção e reforma, banheiros, quartos, vagas, lareiras, bairro, qualidade da cozinha e ar central. A interface recebe áreas em m² e a API converte para pés² usando 1 pé² = 0,09290304 m².

**Base de conhecimento:** CSV original de 1.460 vendas rotuladas, dicionário `data_description.txt`, metadados, distribuições e modelo ajustado em `artifacts/`. A base original possui 79 preditores, identificador e alvo `SalePrice`; `test.csv` tem 1.459 linhas sem preço e não permite calcular métricas locais. Esses arquivos e artefatos são tabelas/arquivos, não um banco relacional.

**Processamento:** validação Pydantic e de domínio → conversão de unidades → pipeline de pré-processamento e regressão persistido → previsão em USD → faixa empírica e comparações. **Saídas:** preço estimado, limites, imóveis semelhantes, métricas e gráficos. A separação, treino e seleção ocorrem offline; a API não aprende a cada requisição.

**Realimentação:** a pessoa pode alterar entradas e comparar cenários; isso não altera automaticamente os dados nem retreina o modelo. Atualizar a base e treinar exige execução explícita do pipeline e nova avaliação.

**Conhecimento e inferência:** o modelo supervisionado aprende relações estatísticas a partir das vendas; restrições monotônicas foram escolhidas pelos desenvolvedores para algumas entradas. Existem regras explícitas de validação, mas não uma base de regras de especialistas com encadeamento simbólico. O slide da disciplina apresenta modelos de previsão e scikit-learn como motor de inferência; o projeto segue essa interpretação preditiva, sem alegar conhecimento humano validado por especialista.

**Hardware e software:** computador capaz de executar Python 3.11 ou superior, dependências em `requirements.txt` e navegador moderno; Windows 11/Python 3.13.3 constam do README como ambiente utilizado. Não foram medidos requisitos mínimos de RAM, CPU ou armazenamento. Artefatos e bibliotecas são necessários; Plotly é local e fontes externas têm fallback. Treinamento e execução têm arquivos de dependências separados no README.

## 5. Protótipo, plano de testes e avaliação

**Modelo:** `HistGradientBoostingRegressor` com categorias nativas, restrições monotônicas em características selecionadas e alvo transformado por `log1p`. A seleção documentada usa validação cruzada de cinco partes na amostra de desenvolvimento e RMSLE; a aplicação usa o pipeline ajustado de 14 atributos. Metadados e versões estão em `artifacts/models/model_metadata.json` e `docs/model_card.md`.

**Cuidados metodológicos:** 1.168 casos de desenvolvimento e 292 de holdout; o holdout não treinou o modelo, mas foi consultado na v1 e não é avaliação inédita do projeto. A triagem das 14 características foi feita sobre toda a partição de desenvolvimento antes da CV: as estimativas de CV não avaliam seleção de atributos dentro de cada fold. Não há teste externo, temporal ou de uso em campo. Comparar desvio entre partições com diferença média não constitui prova estatística de equivalência.

**Exemplo pequeno reproduzível:** o exemplo de requisição no README usa o imóvel histórico Id 16, com preço real US$ 132.000; o pipeline salvo retorna aproximadamente US$ 143.567,49. Esse é um caso histórico de holdout, não dado simulado nem validação operacional. Para um cenário simulado sem preço real, abra o imóvel típico, altere uma característica e observe a nova estimativa e sensibilidade; não há valor real conhecido para calcular erro do cenário.

**Exemplo maior:** as 292 vendas reservadas são avaliadas com o pipeline salvo. Artefato `holdout_evaluation.json`: RMSLE 0,1367; MAE US$ 16.298; RMSE US$ 26.766; R² 0,907. Baseline mediana: MAE US$ 59.568. A faixa empírica, estimada com previsões fora da amostra no desenvolvimento, cobre 79,1% dessas 292 vendas; não garante cobertura para um imóvel individual ou outra população.

**Plano de testes:** executar `python -m pytest -q` para dados, pré-processamento, modelo e API; executar `python tests/e2e_ui.py` com servidor local ativo e Playwright/Edge para fluxo, validação, gráficos e navegação. Acrescentar cenários de entrada inválida, comparação direta de previsões, efeito isolado indisponível e tamanho móvel. Resultados da execução desta auditoria estão na matriz; testes automatizados não substituem pesquisa com usuários.

**Usabilidade em processo real:** não foram realizadas sessões com usuários representativos nem observação de decisões reais. A inspeção do navegador e os testes automatizados demonstram alguns fluxos, não eficácia, satisfação, acessibilidade completa ou adequação ao mercado. Para completar: recrutar usuários, definir tarefas, medir conclusão/tempo/erros e documentar consentimento e resultados.

## 6. Explicabilidade e sensibilidade

A importância por permutação mede mudança do erro ao embaralhar uma variável no holdout; variáveis correlacionadas podem compartilhar importância. A curva ICE varia um campo de cada vez e mantém os demais fixos: combinações podem ser pouco realistas. O botão **Comparar com imóvel típico** usa como cenário A medianas arredondadas e categorias mais frequentes da partição de desenvolvimento; também é possível fixar uma referência própria. Cada efeito compara a previsão de A à previsão alterando uma característica de cada vez, e depende da referência escolhida. A soma dos efeitos isolados pode diferir do total. Se algum efeito isolado viola a regra dos anos, o restante inclui efeito não calculado e possíveis interações, sem atribuição causal. Nenhuma dessas análises prova que uma mudança no mundo real produzirá o valor mostrado.

## 7. Processo To-Be

**Proposta não validada em campo:** consultar origem e limites → informar imóvel → validar valores → executar previsão → analisar faixa, comparáveis e sensibilidade → revisar casos e métricas → registrar decisão humana e ressalvas. O sistema não oferece cadastro persistente de decisões; esse registro é externo. Os dados não são atualizados automaticamente e o resultado é apenas apoio didático.

## 8. Registro INPI

Os campos disponíveis e pendentes estão em [formulario_inpi.md](formulario_inpi.md). O arquivo é uma preparação acadêmica; não representa pedido protocolado.

## Instalação e utilização

No diretório do projeto, crie e ative um ambiente virtual, instale `pip install -r requirements.txt "uvicorn[standard]>=0.30"` e execute `python -m uvicorn backend.main:app --port 8000`. Abra `http://localhost:8000/`; os artefatos já gerados devem estar presentes. Para treinamento e desenvolvimento use os requisitos adicionais descritos no [README](../README.md). Em Simular, ajuste os dados e leia a faixa; em Imóveis reais, compare vendas; em Como o modelo funciona, examine dados e métricas. Um ano de construção anterior ao mínimo aceito para reforma não permite representar com precisão um imóvel nunca reformado.
