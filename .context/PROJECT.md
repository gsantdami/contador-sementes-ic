# Estado técnico

- O contador protegido está em `src/pipeline.py` e módulos `src/image/`,
  `src/segmentation/`, `src/detection/`, `src/counting/`, `src/visualization/`.
- O verificador independente está em `src/germination/`; `pipelines/germitest.py`
  processa papel. Petri foi retirado do módulo conforme pedido do usuário.
- O critério registrado no código do verificador é protrusão visível de radícula.
  Limiares de imagem são experimentais e não validados por ground truth.
- `src/germination/main.py` executa uma imagem; `evaluation.py` compara
  contagens com CSV manual, separando ensaio e split.
- Dependências novas: nenhuma; usa OpenCV e NumPy já presentes.
- Modo `auto` tenta semente escura e, se não detectar nenhuma, tenta máscara
  cromática. Estruturas muito maiores que a semente ficam inconclusivas.

- src/germination/radicle.py aplica histerese e rastreamento em esqueleto por
  semente; o JSON inclui root_evidence. A inspeção visual local foi documentada
  em docs/germination.md e a tabela preliminar em dataset/germination/.
- Rotulagem visual preliminar de `Ensaio piloto` (placas de Petri `48H`/`72H`, `species=nao_informada`) registrada em `dataset/germination/ensaio_piloto_manifest_counts.csv` e `ensaio_piloto_seed_labels.csv` (83 fotos únicas, 681 sementes, split 60 `development` / 23 `test` por `original_id`); pipeline de Petri segue suspenso no `src/germination/`.
- Experimento independente do piloto em `experiments/pilot_evaluation.py`, `pilot_vision.py` e `pilot_model.py`. Comandos, método e métricas em `docs/ensaio_piloto.md`. Sem dependências adicionais.
- `experiments/pilot_review.py` prepara recortes sem previsão ou rótulo e aplica decisões G/N/?/X. O modo `preparar-piloto` usa as mesmas partições da avaliação. Resultados em `results/ensaio_piloto_revisao_assistida/`. A alternativa opcional `--photometric` grava em `results/ensaio_piloto_avaliacao_v2/`.

- Piloto e comerciais unificados na CLI: `python -m experiments.pilot_evaluation --input FOTO --select-roi --output PASTA` recorta a área selecionada preservando escala nativa (até 1280 px), diferencia a radícula do fundo por crista bilateral limpa ($R_{\text{clean}}$) / Hessiana e separa semente de radícula usando maior luminosidade da radícula ($L_{\text{radícula}} > L_{\text{semente}}$), roteando automaticamente entre aquênios alongados do piloto e sementes/plântulas comerciais em germitest. Avaliação em lote: `python -m experiments.pilot_evaluation` (`results/ensaio_piloto_contraste/`) e `python -m experiments.evaluate_commercial` (`results/plantas_comerciais_amostra/comparacao_germitest.csv`).
