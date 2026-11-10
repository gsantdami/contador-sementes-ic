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
