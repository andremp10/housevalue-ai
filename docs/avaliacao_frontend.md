# Avaliação do front-end — HouseValue AI

Data: 29/11/2026. Objetivo: orientar uma próxima etapa de melhorias sem alterar a aplicação nesta avaliação. Público atual, conforme `PRODUCT.md`: estudantes, professor e apresentador que precisam entender e explorar um modelo acadêmico de previsão histórica para Ames (2006–2010, USD). A inspeção combina leitura do código com navegação local em desktop e viewport de 390 × 844. Não foi realizada pesquisa com usuários nem auditoria completa de acessibilidade.

## Experiência atual

1. **Simular:** a aplicação abre diretamente no formulário, já com um imóvel típico e previsão. Acesso imediato é uma força; há muitos campos, controles, números e comparações antes de uma explicação clara da jornada.
2. **Analisar o resultado:** o valor e a faixa aparecem ao lado dos campos no desktop. Comparáveis, comparação completa, sensibilidade, algoritmos e cenários continuam na mesma página, exigindo rolagem considerável. Em celular o resultado e os comparáveis precedem o formulário; pode ser difícil descobrir onde alterar os dados.
3. **Imóveis reais:** resumo, gráfico, tabela, filtros e detalhe conectam erro a casos históricos. No estado sem resultados há inconsistência confirmada entre tabela, gráfico e detalhe (ver P1).
4. **Como o modelo funciona:** os cinco passos e os dados básicos são úteis; conteúdo extenso e linguagem como erro típico, importância e regressão à média pedem apresentação progressiva e ligações para a ação seguinte.
5. **Navegação:** as três abas são acessíveis via clique e teclas de seta, têm URL por hash e aplicação de foco; a mudança de tela é feita por troca de `hidden`, com animação de entrada. Não há orientação contextual entre etapas e cada troca reinicia a posição de rolagem.

## Achados prioritários

| Prioridade | Achado e evidência | Consequência | Direção recomendada |
|---|---|---|---|
| P1 | Campo inválido: inserir `99999` em área, pressionar Enter e aumentar quartos fez o aviso desaparecer; a caixa continuou com `99999`, mas o preço foi recalculado usando o valor anterior. `components.js:96–103`, `simulator.js:180–188`. | Resultado pode parecer corresponder aos dados visíveis quando não corresponde. | Centralizar validade de todos os campos; manter erros até corrigidos; bloquear nova estimativa e comparações ou marcar o resultado anterior como desatualizado; testar fluxo por teclado e modo manual. |
| P1 | Filtro sem resultados: buscar `zzz-nao-existe` mostra `0 de 292` e tabela vazia, enquanto gráfico continua com os dados completos e detalhe mostra uma casa anterior. `realhouses.js:83–101`. | Componentes exibem informações incompatíveis com o filtro ativo. | Exibir estado vazio coerente no gráfico e no detalhe; definir se indicadores globais permanecem globais e identificá-los como tal. |
| P1 | Ao fixar cenário A manualmente, `simulator.js:544–547` combina valores correntes com `S.last.predicted_sale_price` sem a checagem usada pelo botão de referência típica. | No modo manual ou durante atualização, pode associar o preço anterior a novas entradas. É achado de código; falta reprodução dirigida. | Validar que a última previsão corresponde aos valores fixados e cobrir com teste de regressão. |
| P2 | Na falha de uma nova execução de imóveis reais, `real-state` pode continuar oculto após sucesso anterior (`realhouses.js:31–42`). | A falha pode não ficar visível e o usuário pode interpretar dados antigos como novos. Achado de código; falta simulação de falha. | Mostrar mensagem no estado ativo, conservar e identificar dados anteriores e permitir nova tentativa. |
| P2 | `app.js:89–91` espera várias chamadas em `Promise.all`; `evaluation()` é buscada mas seu resultado `ev` não é utilizado. `realHouses()` é solicitado também nesta tela. | Uma dependência indisponível pode bloquear explicações que não precisam dela; há chamadas duplicadas. Impacto de desempenho não foi medido. | Remover dependências desnecessárias, carregar por seção e permitir estados parciais com tentativa específica. |
| P2 | Cada alteração chama previsão, sensibilidade e comparação de algoritmos (`simulator.js:162–165`), mesmo que o usuário ainda não esteja explorando essas análises. | Trabalho de rede e processamento potencialmente desnecessário; concorrência pode provocar espera. Não foram feitas medições de carga. | Priorizar previsão e calcular análises quando visíveis ou solicitadas; cancelar requisições obsoletas e medir antes/depois. |
| P2 | Formulário, estado, requisições, cenários e geração de HTML concentram-se em `simulator.js`, com cerca de 570 linhas. `app.js` também mistura navegação e relatórios; componentes recriam trechos de DOM. | Aumenta o custo de mudar comportamentos e de manter foco/estado coerentes. | Separar por responsabilidade de forma incremental, mantendo HTML/CSS/JS e APIs existentes; evitar migração de framework sem necessidade comprovada. |
| P2 | A tabela de casas renderiza até 292 linhas e o gráfico é redesenhado a cada filtro (`realhouses.js:13, 83–101`). | Possível custo em dispositivos menores; ainda não medido. | Medir interações e, se necessário, aplicar debounce à busca e reduzir redesenhos sem perder acesso às linhas. |
| P2 | Gráficos têm rótulo ARIA, mas várias análises dependem de leitura/interação visual; controles usam 28–34 px e o texto auxiliar costuma ter 12 px (`style.css:38, 104, 129–134`). | Risco de leitura e toque difíceis; sem evidência para afirmar falha de contraste ou conformidade WCAG. | Avaliar fonte, alvos, foco, teclado, leitor de tela, zoom e alternativas textuais dos gráficos. |
| P3 | A troca de abas já possui `view-in` e suporte CSS a movimento reduzido (`style.css:115,527`); `selectTab` alterna a visibilidade imediatamente e retorna a rolagem ao topo. | A transição é discreta, mas a continuidade entre tarefas pode se perder. | Projetar uma transição breve e funcional, preservar estado/posição quando apropriado e respeitar movimento reduzido. |

## Direções para a página inicial

O objetivo não é criar um portal imobiliário: trata-se de uma ferramenta acadêmica. Duas opções são plausíveis:

- **Introdução curta com acesso direto ao simulador — recomendada.** Apresentar em poucas linhas o que o sistema faz, o contexto histórico e três caminhos: simular, explorar imóveis reais e entender o modelo. Manter uma ação visível para começar imediatamente e acesso rápido de retorno. Custo: inserir um passo de entrada que precisa ser leve e não atrapalhar demonstrações.
- **Simulador como entrada, com orientação incorporada.** Manter abertura direta e reorganizar o topo em uma apresentação breve, com passos e acesso às análises. Custo: menos espaço para apresentar o projeto antes da interação.
- **Home separada e mais completa.** Dá mais espaço para narrativa e metodologia, mas adiciona navegação antes da tarefa principal. Só recomendada se a apresentação inicial for prioritária sobre rapidez de uso.

A escolha deve ser feita pelo usuário antes de implementar. Em qualquer opção: deixar claro que o preço é estimativa experimental, o imóvel inicial é sintético e a referência histórica não se aplica ao mercado brasileiro atual.

## Organização proposta para a etapa seguinte

1. **Entrada:** contexto curto, finalidade, limite e ações para começar ou entender o modelo; nunca mostrar métricas fabricadas.
2. **Simulação:** agrupar os campos, tornar explícito o que está sendo editado e preservar resultado e erros coerentes; destacar o resultado junto à faixa e ao próximo passo.
3. **Explicação:** permitir que o usuário entenda a referência e explore uma característica por vez; diferenciar comportamento global, comparação local e causalidade. Comparações de algoritmo devem servir à explicação, não competir com a tarefa principal.
4. **Imóveis reais:** orientar do resumo para gráfico, busca, casa selecionada e retorno à simulação; filtros, gráfico e detalhe devem compartilhar o mesmo estado.
5. **Modelo e dados:** explicar objetivo, origem, partições, métricas e limites em ordem didática; manter detalhes técnicos disponíveis progressivamente.
6. **Transições e acessibilidade:** duração curta, feedback de carregamento, foco adequado, navegação por teclado e respeito a `prefers-reduced-motion`. Evitar atrasar tarefas com animações decorativas.

## Verificação recomendada antes de entregar a implementação

- Reproduzir e corrigir os dois erros P1 confirmados e o risco do cenário A com testes que falhem antes da correção.
- Ampliar E2E: primeira visita e retorno, mudanças de aba, preservação de formulário, campo inválido e recuperação, falha e tentativa, filtro vazio, comparação de cenários e teclado.
- Testar viewport de notebook e celular, zoom de 200%, temas claro e escuro, movimento reduzido, leitores de tela e contraste medido; verificar textos alternativos para os gráficos.
- Medir tempo de primeira interação, quantidade de requisições e resposta das análises em condições definidas, sem prometer ganho antes da medição.
- Validar uma tarefa breve com estudantes ou professor, registrando dúvidas e resultados; sem isso, os benefícios de usabilidade permanecem hipóteses.

## Limites da avaliação

Houve observação local das três abas em desktop, tela inicial em celular e reprodução dos dois primeiros problemas P1. Não foram executadas nesta etapa a suíte completa, simulação de falha de rede, medições de performance, teste com usuários ou auditoria completa de acessibilidade. Não foram feitas alterações no código da aplicação nem na apresentação. As modificações preexistentes do workspace foram preservadas.


## Implementação posterior — jornada desktop

A avaliação acima descreve o estado anterior. Na implementação posterior, foi adicionada uma página inicial com contexto do estudo, acesso às três etapas e orientações de continuidade entre simulação, vendas e modelo. As seções receberam identificação sequencial; ao alternar pelas abas, a posição de leitura é preservada, enquanto os atalhos da jornada abrem a etapa no início. A interface mantém navegação por teclado e respeita a preferência por redução de movimento.

Os dois problemas P1 observados foram tratados: entradas inválidas mantêm o erro visível e identificam a estimativa anterior como desatualizada, impedindo seu uso como cenário atual; uma busca sem imóveis limpa gráfico e detalhe e informa que não houve resultados. A versão dos recursos locais foi atualizada para evitar a combinação de HTML novo com arquivos antigos em cache; alterações futuras nesses recursos exigem atualizar os identificadores de versão dos imports e do HTML.

Verificação: `python -m pytest -q` (47 testes aprovados, com aviso de depreciação de Starlette/httpx); `python tests/e2e_ui.py artifacts/reports/ui_screenshots/home_nova` (aprovado no Edge, incluindo navegação, URL direta, simulação, validação, cenários, imóveis reais, filtro vazio, gráficos e uma verificação básica em 390 × 844). Capturas locais em `artifacts/reports/ui_screenshots/home_nova/`. A home e o acesso ao simulador também foram observados no navegador em desktop. Isso não substitui avaliação com usuários reais, auditoria completa de acessibilidade ou testes abrangentes de falha de rede.


## Refinamento visual e de navegação do simulador

A home ganhou uma composição editorial com resumo do contexto dos dados e um diagrama ilustrativo, que não representa uma série observada. No simulador, as características foram agrupadas com atalhos por seção e foco acessível; estimativa, comparação e exploração passaram a indicar uma sequência de leitura. Os gráficos de sensibilidade e de algoritmos passaram a compartilhar duas colunas no desktop, com cenários em largura integral. A legenda, os limites e as explicações existentes foram preservados.

O fluxo foi revisto em desktop no navegador e validado com `python -m pytest -q` e `python tests/e2e_ui.py`, incluindo uso dos atalhos, formulário, estado inválido, previsões, cenários, gráficos, filtros e uma verificação básica de 390 × 844. O teste automatizado verifica erros de JavaScript no console. Permanecem pendentes a avaliação com usuários reais e uma auditoria completa de acessibilidade. Os princípios de clareza, consistência e contexto da [ONS para visualização de dados](https://service-manual.ons.gov.uk/data-visualisation/guidance/principles) orientaram a apresentação das análises.
