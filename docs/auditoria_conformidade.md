# Auditoria e matriz de conformidade — HouseValue AI

Data: 29/11/2026. Critério: **atendido** exige evidência funcional ou documental; **parcial** indica conteúdo ou implementação existente com limitação relevante; **não atendido** indica ausência de evidência. A classificação final não equivale à aceitação do professor. Escopo: código disponível, artefatos locais, interface e documentação. As colunas iniciais descrevem o estado antes desta auditoria; as finais incluem as alterações desta auditoria.

**Revisão posterior com o slide Tópico V:** páginas 16 e 29 explicitamente contemplam modelos preditivos e scikit-learn como motor de inferência. O modelo está alinhado à abordagem prática da disciplina; não é necessário presumir que um motor de regras simbólicas seja obrigatório. A falta de validação com especialista e usuários continua sendo limitação empírica. O aprofundamento dos processos, base e testes está em [processos organizacionais](processos_organizacionais.md), [base de conhecimento](base_conhecimento.md) e [plano de testes](plano_testes_academico.md).

## Requisitos do arquivo da apresentação

| # | Requisito | Inicial | Final | Evidência, alteração ou pendência |
|---|---|---|---|---|
| A1 | Processo As-Is | Não atendido | Parcial | [Processos organizacionais](processos_organizacionais.md) apresenta fluxo e responsabilidades de imobiliária fictícia; falta observação real. |
| A2 | Problemas organizacionais, humanos e tecnológicos | Não atendido | Parcial | Categorização em base_academica, seção 2; hipóteses não validadas com usuários. |
| A3 | Requisitos, funcionalidades e interfaces | Parcial | Parcial | Tabela com dimensão, sistema, nível, áreas, processo e objetivo no cenário fictício; necessidades reais não foram levantadas com usuários. |
| A4 | Objetivo, entradas, base, processamento, saídas, realimentação e hardware/software | Parcial | Parcial | Seção 4; feedback é alteração de cenários, sem aprendizado automático; requisitos mínimos de hardware não foram medidos. |
| A5 | Algoritmo, dados simulados, documentação, testes e usabilidade no processo real | Parcial | Parcial | Modelo e execução reproduzível na seção 5; testes automatizados passaram. Falta avaliação com usuários e validação no processo real. |
| A6 | Sensibilidade e explicação | Parcial | Atendido | Curvas ICE, importância por permutação e cenários; avisos sobre causalidade e efeito não isolável. Não é uma explicação causal. |
| A7 | Processo To-Be com sistema | Não atendido | Parcial | Fluxo proposto por papel e decisões em processos organizacionais; uso real e registro externo não foram verificados. |
| A8 | Formulário de registro INPI | Não atendido | Parcial | [Formulário preparado](formulario_inpi.md); autores, titularidade, datas, códigos e hash dependem dos responsáveis. |

## Requisitos do sistema

| # | Requisito | Inicial | Final | Evidência, alteração ou pendência |
|---|---|---|---|---|
| S1 | Conjunto de tabelas/base de conhecimento | Parcial | Parcial | CSVs e artefatos descritos em base_conhecimento.md; interface apresenta as fontes e os 292 imóveis do holdout, não todas as 1.460 linhas. Relações são lógicas, não um banco relacional. |
| S2 | Descrição dos dados | Parcial | Atendido | `data_description.txt`, `docs/data_audit.md` e nova tabela das 14 entradas na interface. |
| S3 | Classificação/regressão/agrupamento | Atendido | Atendido | Regressão supervisionada no pipeline salvo; testes comparam API e modelo. Não é motor simbólico clássico. |
| S4 | Análise gráfica | Atendido | Atendido | Gráficos de imóveis, erro e sensibilidade; verificação de renderização pelo teste E2E. |
| S5 | Aba com relatórios de desempenho | Atendido | Atendido | Aba Como o modelo funciona com métricas e gráficos; valores confrontados com os artefatos e testes. |
| S6 | Explicação e sensibilidade | Parcial | Atendido | ICE, importância, comparação com imóvel típico e cenários próprios; efeitos são relativos à referência, não causais ou parcelas aditivas do preço. |
| S7 | Entrega em `.py` | Parcial | Parcial | Projeto Python com HTML/JS e arquivos de modelo; confirmação do professor sobre formato completo ainda pendente. |

## Achados e correções

1. **Alto — avaliação apresentada como inédita.** A mesma partição foi consultada na v1 (`artifacts/history/v1/`); removida a alegação de questões inéditas na interface e corrigido o roteiro e sua fonte. O holdout não foi usado no ajuste do modelo atual, mas também não é avaliação nova do projeto inteiro.
2. **Alto — decomposição incorreta por interpretação.** Ao mudar construção e reforma conjuntamente, uma troca isolada pode violar a regra de datas. Antes, o restante era rotulado apenas como interação; agora `interaction` é nulo quando há efeitos não isoláveis, `remainder` preserva o balanço e a tela explica a limitação. Teste de regressão reproduziu a falha antes da correção.
3. **Médio — imóvel antigo sem reforma.** A faixa de `YearRemodAdd` começa em 1950, enquanto há construções anteriores. A opção antes gerava valor rejeitado. Agora é desabilitada nesse caso, com aviso de que a situação não pode ser representada com precisão; não se afirma que 1950 seja a data real da reforma.
4. **Médio — descrição dos dados dispersa.** Criada tabela expansível das 14 entradas e seus limites/categorias, derivada dos mesmos metadados do formulário. Os dados completos continuam acessíveis nos arquivos, sem fingir que a interface exibe a base inteira.
5. **Médio — confiança e causalidade.** Acrescentadas ressalvas sobre seleção prévia de atributos, falta de avaliação externa e impossibilidade de concluir equivalência estatística a partir do critério exploratório. Explicitação de que importância e sensibilidade não provam causa. O hash ao lado do joblib não autentica origem: não carregar artefatos não confiáveis.
6. **Pendente — evidência humana e acadêmica.** Não há entrevistas, observação do processo, teste de usabilidade com público real, teste externo ou confirmação de que a solução preditiva e a entrega em múltiplos arquivos correspondam ao entendimento do professor.

## Evidências de execução e limites

- Antes das alterações: `python -m pytest -q` → 46 testes aprovados; `python tests/e2e_ui.py` → aprovado em Edge com três abas. Após as alterações: 47 testes aprovados e E2E aprovado, incluindo ano anterior a 1950, descrição das 14 variáveis e navegação em viewport 390 × 844. O pytest reportou aviso de depreciação Starlette/httpx.
- O teste de decomposição com datas 1960 → 2000 falhou antes da correção por apresentar um número como interação e passou depois. O E2E da opção de reforma anterior a 1950 também falhou antes e passou após a correção.
- A inspeção visual em navegador local cobriu as três telas principais; testes automatizados percorreram simulação, erro de entrada, imóveis reais, filtros, abertura de imóvel e gráficos. As capturas de execução ficam em `artifacts/reports/audit_after/`; são evidências locais, não avaliação de usuários.
- Acessibilidade: existem rótulos, estados ARIA e teste parcial de navegação; não foi realizada auditoria completa com leitor de tela ou verificação sistemática de contraste. A visualização móvel automatizada não demonstra compatibilidade em todos os dispositivos.
- Resultados históricos e metodologia são descritos na [base acadêmica](base_academica.md). Não houve retreinamento nem novo estudo externo; o PDF e o deck preexistentes não foram recriados nesta auditoria e podem conter afirmações antigas. Devem ser revisados antes de apresentação.

## Passos pendentes antes da entrega

Confirmar com o professor a entrega do projeto Python completo e a apresentação parcial da base na interface; preencher o formulário com os autores; validar As-Is, To-Be e usabilidade com pessoas representativas; realizar avaliação externa/temporal caso se deseje evidência de generalização. O slide já contempla scikit-learn como motor de inferência, embora não comprove aceitação de cada detalhe do projeto. Revisar o PDF e o deck quando a apresentação for elaborada.
