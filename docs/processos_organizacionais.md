# Processos organizacionais — cenário acadêmico

**Natureza:** a Imobiliária Exemplo Ames, seus cargos, processos e problemas abaixo são fictícios. Não houve observação de uma organização, entrevista com corretores nem levantamento de tempos. O cenário serve para apresentar como o protótipo poderia apoiar uma decisão sobre vendas históricas de Ames, Iowa, em 2006–2010; não representa uma imobiliária atual nem validação em operação.

## Contexto e decisão

Uma equipe recebe pedidos para preparar uma estimativa inicial de preço de venda. O analista reúne a ficha do imóvel e vendas históricas comparáveis; o responsável revisa os dados antes de elaborar uma recomendação. A decisão final e qualquer avaliação profissional permanecem com pessoas qualificadas. O protótipo demonstra o tratamento desses casos históricos em dólares nominais, não produz um laudo e não é adequado para orientar transações atuais.

| Elemento | Definição do cenário |
|---|---|
| Solicitante | Pessoa que pede uma estimativa inicial; fornece informações disponíveis do imóvel. |
| Analista | Organiza as características, consulta dados e prepara comparações. |
| Responsável pela revisão | Confere limites, resultados e evidências; decide se a análise deve ser complementada. |
| Decisão apoiada | Definir se há informação suficiente para elaborar uma referência inicial ou se é necessária análise adicional. O modelo fornece estimativa, não determina o preço de negociação. |
| Entrada | Ficha de características e histórico disponível de vendas comparáveis. |
| Saída | Estimativa em USD, faixa empírica, comparação e ressalvas; eventual registro da decisão é externo ao sistema. |

## As-Is: fluxo manual hipotético

```mermaid
flowchart LR
    A[Solicitante informa imóvel] --> B[Analista confere ficha]
    B --> C{Informações suficientes?}
    C -- Não --> D[Solicitar complementação]
    D --> B
    C -- Sim --> E[Buscar vendas históricas comparáveis]
    E --> F[Comparar características e preços manualmente]
    F --> G[Preparar estimativa e justificativa]
    G --> H[Responsável revisa e decide próximos passos]
```

| Etapa | Responsável | Resultado | Problema hipotético |
|---|---|---|---|
| Receber e conferir ficha | Analista | Características disponíveis ou solicitação de complemento | Omissões podem tornar a comparação inconsistente. |
| Selecionar comparáveis | Analista | Conjunto de vendas históricas | Critérios podem variar e não refletir todas as diferenças. |
| Comparar e estimar | Analista | Faixa ou valor inicial com justificativa | Cálculos manuais dificultam repetir cenários e documentar incerteza. |
| Revisar | Responsável | Decisão de avançar ou buscar dados adicionais | Sem um registro organizado, a revisão pode depender de informação dispersa. |

Essas dificuldades são hipóteses de projeto, não fatos medidos. Não foram inventados duração, custos, volume de trabalho ou melhoria percentual.

## Problemas, necessidades e funcionalidades

| Dimensão | Problema hipotético | Necessidade | Funcionalidade | Sistema / nível | Áreas / processo | Objetivo |
|---|---|---|---|---|---|---|
| Organizacional | Comparações pouco padronizadas | Usar critérios reproduzíveis | Exibir estimativa, limite de uso e vendas semelhantes | SE preditivo / operacional | Análise e revisão / estimativa | Apoiar consistência e revisão |
| Humana | Difícil avaliar várias características simultaneamente | Entender entradas e incerteza | Exibir descrição, faixa empírica e dados de cada imóvel | SE preditivo / operacional | Analista / preparação | Ajudar interpretação |
| Tecnológica | Repetição manual de cenários | Comparar alternativas com os mesmos critérios | Alterar entradas e comparar com imóvel típico ou cenário A | SE preditivo / operacional | Analista e revisão / simulação | Facilitar exploração |
| Humana e tecnológica | Uma previsão isolada pode parecer uma certeza | Ver como o modelo reage e onde falha | Curva de sensibilidade, comparação individual e erros históricos | SE preditivo / operacional e tático | Análise e revisão / validação | Apoiar julgamento informado |
| Organizacional | Decisão e motivo podem não ficar registrados | Registrar decisão e evidências | **Fora do sistema atual:** registro externo pelo responsável | Processo externo / operacional | Revisão / encaminhamento | Rastreabilidade proposta, não implementada |

SE aqui significa o protótipo preditivo da disciplina, conforme o uso de scikit-learn como motor de inferência no slide 29. O professor distingue SE, SPT e SIG no exemplo da página 10; não rotulamos registro externo ou relatórios de gestão como funcionalidades implementadas de outro sistema.

## To-Be: fluxo proposto com o protótipo

```mermaid
flowchart LR
    A[Solicitante informa características] --> B[Analista consulta limites históricos]
    B --> C[Preenche formulário e valida dados]
    C --> D{Entrada válida?}
    D -- Não --> C
    D -- Sim --> E[Modelo estima preço e faixa empírica]
    E --> F[Analista compara vendas, cenários e sensibilidade]
    F --> G{Informação suficiente para análise?}
    G -- Não --> H[Solicitar dados ou análise complementar]
    G -- Sim --> I[Responsável revisa e decide]
    H --> I
    I --> J[Registrar decisão externamente]
```

1. O analista confere se cidade, período e objetivo são compatíveis com os dados históricos do protótipo; se não forem, a estimativa não deve ser usada.
2. A interface valida campos e fornece a previsão do pipeline já treinado; a faixa é uma descrição empírica de erros, não uma garantia individual.
3. O analista consulta casas de teste, limitações e sensibilidade; pode comparar com o imóvel típico ou fixar seu próprio cenário A.
4. O responsável considera a estimativa juntamente com outras evidências, decide se precisa de análise adicional e registra a decisão fora da aplicação.

Não há integração com organização, persistência de decisões, implantação, treinamento de usuários ou atualização automática da base. O To-Be é uma proposta, não um processo implantado.

## Como validar o cenário quando houver acesso a usuários

Entrevistar analistas e um responsável pela revisão; documentar como escolhem comparáveis, quais informações possuem e quais decisões tomam. Observar uma tarefa sem o protótipo e depois com ele, usando casos consentidos ou simulados; registrar conclusão, tempo, erros, dúvidas e entendimento das limitações. Não afirmar ganho de produtividade ou qualidade sem desenho de avaliação e dados observados. Revisar os fluxos e requisitos a partir desse feedback.
