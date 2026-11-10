# Alterações recentes

- 2026-11-09: inspecionado estado inicial: `AGENTS.md` modificado e
  `src/germination/` não rastreado; arquivos do contador sem mudanças.
- Acrescentados CLI, diagnósticos de ROI/candidatos, testes exclusivos de
  germinação, avaliador de contagens e `docs/germination.md`.
- Saturação máxima padrão da ROI do papel alterada de 45 para 55 após
  inspeção de duas fotos; ainda requer validação quantitativa.
- Testes existentes do contador: 13 passaram antes das alterações.
- Verificação final: 21 testes passaram (13 do contador, 8 novos).
- 2026-11-09: Petri removido do módulo, CLI, avaliador e testes; imagens de
  origem preservadas. `AGENTS.md` registra o escopo vigente apenas germitest.
  Germitest ganhou fallback cromático, máscara mais
  sensível para raízes pálidas, proteção contra manchas e etapas visuais extras.
- Quatro fotos reais executadas pela CLI; `results/*_germination.png`,
  `*_steps.png`, `*_focus.png` e JSON mostram previsões para revisão manual.
- Limiar escuro 32→24 e área máxima da protrusão 5→2,5 vezes a área da
  semente, ajustes exploratórios por inspeção visual; sem ground truth.

- O rastreamento ativo passou para radicle.py (cristas locais, histerese por
  contato, esqueleto e caminho geodésico). Ver docs/germination.md para limiares.
- Auditoria por pontos em dataset/germination/visual_review.csv e
  experiments/review_radicles.py. Resultados em results/radicula_local/.
  De 8 positivas de desenvolvimento, 4→6 detectadas como G. Em uma quinta
  foto reservada, 1 de 2 detectadas. Rótulos visuais aguardam revisão humana.
- 23 testes passaram, incluindo curva, histerese, raio e contato.
