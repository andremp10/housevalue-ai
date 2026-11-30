# Base de conhecimento e fluxo dos dados

Este projeto usa uma base histórica e um modelo preditivo, conforme a aplicação de scikit-learn descrita no slide da disciplina. Não há banco relacional de produção nem base documentada de regras coletadas de avaliadores. As tabelas abaixo descrevem arquivos e relações lógicas existentes; não são tabelas SQL inventadas.

## Fontes e estruturas

| Estrutura | Conteúdo e tamanho conferidos localmente | Identificador / relação | Papel |
|---|---|---|---|
| `train.csv` | 1.460 linhas, 81 colunas: `Id`, 79 características e `SalePrice` | `Id` único no arquivo | Vendas com preço conhecido para desenvolvimento e avaliação. |
| `test.csv` | 1.459 linhas, 80 colunas; não contém `SalePrice` | `Id` único e sem interseção com os IDs de `train.csv` | Dados da competição sem alvo conhecido; não fornecem erro local. Não confundir com o holdout. |
| `data_description.txt` | Dicionário original de atributos e categorias | Nome de variável, com diferenças de nome documentadas | Descrever significado, unidades e categorias. |
| `artifacts/metrics/split.json` | IDs de 1.168 casos de desenvolvimento e 292 de holdout | Cada ID referencia logicamente uma linha de `train.csv`; conjuntos disjuntos | Reproduzir divisão; não é chave estrangeira imposta por banco. |
| `artifacts/models/form_schema.json` | 14 campos do modelo, limites e opções | Nome da variável original e nome de API | Validar e descrever entradas. |
| `artifacts/models/house_price_pipeline.joblib` | Pipeline ajustado de pré-processamento e regressão | Metadados identificam versão, colunas e hash | Produzir previsões; usar somente arquivo de fonte confiável. |
| `artifacts/reports/holdout_samples.json` | 292 casos históricos com entradas, preço e previsão | `Id` relaciona logicamente com o holdout | Exibir comparações; não inclui a totalidade da base. |
| `artifacts/metrics/holdout_evaluation.json` | Métricas, pontos e análise do modelo | Referências a artefatos e IDs do holdout | Relatórios de desempenho e verificação. |

Os arquivos CSV originais e `data/raw/` são ignorados pelo Git; a execução da interface pode usar os artefatos já incluídos, mas reproduzir auditoria e treinamento requer obter a base e executar os passos do README. O arquivo de teste Kaggle não é a partição reservada do treinamento.

## Entidades, tipos e significado

| Campo | Tipo lógico | Exemplo / significado | Utilização |
|---|---|---|---|
| `Id` | Inteiro identificador | Uma linha/venda; não é característica de entrada | Relaciona registros e partições localmente. |
| `SalePrice` | Numérico contínuo, USD nominal | Preço histórico conhecido no treinamento | Alvo, ausente em `test.csv`. |
| `GrLivArea`, `TotalBsmtSF`, `LotArea` | Numérico, área | Pés quadrados nos arquivos; m² na interface | Entradas convertidas na fronteira da API. |
| `YearBuilt`, `YearRemodAdd` | Inteiro, ano | Construção e reforma | Entradas com restrição de ordem e limites observados. |
| `OverallQual`, `OverallCond` | Inteiro ordinal | Escala de qualidade/conservação | Entradas; a escala é parte da descrição do conjunto. |
| `FullBath`, `BedroomAbvGr`, `GarageCars`, `Fireplaces` | Inteiro discreto | Contagens | Entradas. |
| `Neighborhood`, `KitchenQual`, `CentralAir` | Categórico | Bairro, qualidade da cozinha e ar central | Entradas com categorias aceitas pelo esquema. |

As demais 65 características originais não são entradas do modelo da aplicação, embora exista um modelo de referência com 79. `artifacts/data_dictionary.json`, `docs/data_audit.md` e `ml/features.py` detalham atributos, ausências e justificativas. A seleção das 14 foi realizada na partição de desenvolvimento antes da validação cruzada; a estimativa de CV pode ser otimista.

```mermaid
flowchart LR
    T[train.csv: 1460 vendas com preço] --> D[1168 desenvolvimento]
    T --> H[292 holdout]
    D --> P[Pré-processamento e treinamento offline]
    P --> M[Pipeline e metadados]
    M --> A[API e interface: estimativa]
    M --> E[Avaliação e explicações]
    H --> E
    K[test.csv: 1459 sem preço] --> O[Predições opcionais sem métrica local]
```

As 292 casas não foram utilizadas para ajustar o modelo atual, mas essa mesma partição já foi consultada na versão anterior: não é avaliação inédita de toda a trajetória do projeto. Não há aprendizado automático a cada simulação. Retrain e realimentação exigem atualizar dados, executar o pipeline e avaliar novamente.

## Explicação e limites do conhecimento

O modelo aprende relações estatísticas com exemplos; oito restrições monotônicas orientam a direção de resposta para variáveis selecionadas. Regras de validação impedem valores e combinações fora do contrato. Essas decisões de implementação não são apresentadas como conhecimento extraído de entrevistas com peritos. Sensibilidade, comparação de cenários e importância por permutação descrevem o comportamento do modelo, não provam causalidade.

Na comparação com imóvel típico, o cenário A usa medianas arredondadas e categorias mais frequentes da partição de desenvolvimento. Cada efeito é calculado alterando uma característica por vez em A; o resultado depende dessa referência e não é uma parcela causal do preço. Quando uma alteração isolada viola a ordem dos anos, o efeito é indisponível e o restante não é identificado apenas como interação. Combinações hipotéticas podem ser raras ou pouco realistas, mesmo quando cada campo está dentro de seus limites.
