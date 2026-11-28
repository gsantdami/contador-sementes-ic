# Alterações recentes

- Guia de uso (`README.md`) e manual em PDF padronizados como *Contador de Sementes*, com descrição simplificada, links diretos de instalação, explicação dos modos sem e com `--select-roi`, caminhos de saída e indicação da contagem no canto superior esquerdo das imagens.

- Contador, germitest e piloto aceitam `--select-roi` e `--roi X Y LARGURA ALTURA`. O contador exporta o recorte e as dimensões de trabalho; o germitest aplica a máscara na foto; o piloto mantém sua seleção por centro.

- As imagens marcadas do germitest e do piloto exibem as três contagens e o total em uma faixa acima da foto. No piloto, as contagens respeitam a região selecionada.

- 2026-11-28: descrições de arquivos e funções simplificadas em português e comentários de implementação removidos.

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
- 2026-11-26: commit `6e0db72` consolidou as alterações anteriores e endureceu `.gitignore` (credenciais, `.env`, chaves, logs, bancos locais, caches e pastas de imagens brutas).
- 2026-11-26: rotulagem visual preliminar de `plantasComerciais-teste-germinacao/Ensaio piloto/` (`48H` e `72H`): 85 arquivos, 83 fotos únicas (2 duplicatas MD5 em `ensaio_piloto_duplicates.csv`), 681 sementes anotadas (`G=68`, `N=599`, `?=14`; `48H`: 41 fotos, `22G/308N/10?`; `72H`: 42 fotos, `46G/291N/4?`). Scripts em `experiments/labeling/make_pilot_sheets.py` e `compile_pilot_labels.py`; saídas em `dataset/germination/ensaio_piloto_*.csv` e cartões em `results/labeling/ensaio_piloto/review/`. Split `development` (60 fotos) / `test` (23 fotos) agrupado por `plate_label` normalizada (59 `original_id`s). Rótulos aguardam conferência humana/orientador; `src/germination/` e contador protegido não foram alterados.
- 2026-11-26: main local voltou de `6e0db72` ao pai `dbf8007`; contexto e rótulos locais preservados. Experimento isolado do piloto: 48/60 fotos na margem de 10% em desenvolvimento (validação cruzada) e 16/23 no teste, contra 29/60 e 10/23 na base restaurada. Erro absoluto somado no teste 10 para 29 germinadas anotadas; meta por foto pendente. CLI com pasta e região selecionáveis, resultados em `results/ensaio_piloto_avaliacao/`.
- 2026-11-26: três alternativas automáticas chegaram a 50–51/60 no desenvolvimento e 12–13/23 no teste. A calibração anterior permanece padrão (64/83). Revisão assistida em 541 recortes, com decisões do assistente registradas antes da comparação: 58/60 em desenvolvimento, 20/23 em teste, 78/83 no piloto; erro ponderado 8,8% no conjunto e 13,8% no teste. As 22 folhas e as 83 contagens foram reproduzidas. Rótulos continuam preliminares.
- Plantas comerciais (alface e pepino): comparação em 10 fotos com contagens visuais preliminares do manifesto histórico de 6e0db72, entre 778 arquivos de imagem da pasta. Dentro da margem por foto: calibração padrão do piloto 0/10, germitest de dbf8007 1/10; ambos 0/4 no subconjunto de teste. Resultado em results/plantas_comerciais_amostra/por_foto.csv.

- 2026-11-26: contraste nas pontas do piloto reduziu o erro absoluto de 25 para 23 nas 83 fotos; 65 contagens exatas. No germitest comercial, contraste local claro, filtragem de fibras e traçado de radículas elevaram a contagem de 13 para 40 das 55 germinações de referência em dez fotos (erro absoluto somado de 15).
- 2026-11-27: separação explícita radícula-fundo e semente-radícula ($L_{\text{radícula}} > L_{\text{semente}}$) + avaliação nativa por ROI (`--select-roi`/`--roi`) unificando `experiments/pilot_evaluation.py` e `src/germination/`:
  - Plantas comerciais (10 fotos anotadas): desenvolvimento atingiu **WAPE = 6,90%** (`27/29`, erro absoluto 2, `5/6` fotos na margem $\le 10\%$) tanto em `GermitestPipeline` quanto no `pilot_evaluation` unificado (antes `0/29` no piloto e `22/29` no germitest); no total das 10 fotos subiu para `48/55` (`6/10` na margem, erro absoluto reduzido de 15 para 9).
  - Ensaio piloto (83 fotos): validação cruzada em desenvolvimento subiu de `49/60` para **`53/60` fotos na margem** (`30/31` em `48H` com **WAPE = 9,09%**, erro absoluto total reduzido de 13 para 8, F1 = 86,8%, zero falsos alarmes em placas vazias); nas 83 fotos subiu para `67/83` na margem (erro absoluto somado reduzido de 23 para 20). Contador protegido intacto; 39 testes unitários aprovados.
