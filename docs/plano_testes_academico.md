# Plano e registro de testes acadêmicos

O plano distingue verificação do software, avaliação preditiva e validação com usuários. Resultados abaixo se aplicam ao ambiente local e aos comandos indicados; não comprovam desempenho operacional em uma organização real.

| Cenário | Resultado esperado | Evidência / resultado observado | Situação |
|---|---|---|---|
| Dados e partições | 1.460 vendas com preço; desenvolvimento e holdout sem IDs comuns | Leitura local dos CSVs e `split.json`: 1.168 + 292, sem IDs comuns | Aprovado nesta análise |
| Entrada válida | API converte m² e reproduz o pipeline salvo | `tests/test_api.py::test_area_fields_in_m2` | Aprovado na suíte |
| Entrada inválida | Campos inválidos recebem resposta de validação | Testes de API e E2E de área fora da faixa | Aprovado na suíte e no navegador |
| Sensibilidade | Pontos correspondem às previsões do modelo e respeitam restrições | `test_sensitivity_uses_real_model_predictions`, `test_sensitivity_categorical_and_constraints` | Aprovado na suíte |
| Cenários e anos incompatíveis | Efeito não isolável não é chamado apenas de interação | `test_decompose_does_not_call_unisolated_effect_interaction` | Aprovado na suíte |
| Comparação com imóvel típico | Referência é calculada e diferenças aparecem com aviso de não causalidade | `tests/e2e_ui.py`: cenário alterado → comparação → tabela e método | Aprovado no navegador |
| Fontes e variáveis | Interface descreve arquivos e exibe 14 variáveis | `tests/e2e_ui.py`: base de conhecimento | Aprovado no navegador |
| Desempenho do modelo | Medir erros com preços conhecidos e informar limites | `holdout_evaluation.json`: 292 vendas, MAE ≈ US$ 16.298; holdout já consultado na v1 | Resultado histórico documentado; não é teste externo |
| Uso por analistas | Executar tarefa e compreender limites antes de decidir | Nenhuma sessão com usuários reais foi realizada | Pendente |
| Processo real | Avaliar utilidade e impacto na rotina | Nenhuma implantação ou comparação em organização foi realizada | Pendente |

Execução local: `python -m pytest -q`; para E2E, iniciar `python -m uvicorn backend.main:app --port 8000` e executar `python tests/e2e_ui.py` com Playwright e Edge disponíveis. Os responsáveis pela execução automatizada nesta análise são os autores do trabalho com apoio do agente; não foram identificados avaliadores humanos individuais. Repetir os comandos após alterações e registrar data, ambiente, resultado e responsável antes da entrega.
