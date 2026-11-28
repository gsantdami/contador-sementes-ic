# Próximos passos

- Anotar imagens originais de desenvolvimento e teste com contagens reais;
  executar `python -m src.germination.evaluation <csv>` e analisar erros.
- Anotar cada semente e sua posição para medir precisão, revocação e F1.
- Conferir manualmente as quatro simulações documentadas em
  `docs/germination.md`; separar fotos independentes para teste.
- Só avaliar YOLO com transfer learning depois de obter anotações individuais
  e comparação quantitativa com o pipeline PDI.
- Revisar falsos positivos de estruturas próximas e sementes claras perdidas;
  ajustar parâmetros apenas a partir do conjunto de desenvolvimento.
- Revisar e validar com o orientador os rótulos preliminares de `Ensaio piloto` (`results/labeling/ensaio_piloto/review/`) e confirmar a identificação da espécie (`species=nao_informada` no CSV) antes de reavaliar eventual suporte a placas de Petri.
- Petri permanece fora do escopo atual do `src/germination/` por instrução do usuário.
- Executar testes: `.\.venv\Scripts\python.exe -m unittest discover tests`.
- Piloto: conferir os 14 recortes de `results/ensaio_piloto_avaliacao/revisao_teste.jpg` com o responsável e reservar novas placas identificadas para validar futuras mudanças após a abertura do teste. Testes do experimento: `python -m unittest experiments.test_pilot_evaluation`.
- Após a revisão assistida, cinco fotos permanecem fora da margem individual. Conferir com o responsável os recortes inconclusivos e as sementes ausentes da fila, mantendo a comparação registrada. Comando de reprodução: `python -m experiments.pilot_review avaliar-piloto results/ensaio_piloto_revisao_assistida`.

- Validar o avaliador unificado com `--select-roi` em novas fotos de placas e papel germitest, especialmente em alface 21 dias com raízes translúcidas muito tênues (`photo_4911627752948044131_y.jpg` no subconjunto de teste comercial) e nas placas de 72 h do teste do piloto onde múltiplas sementes germinam próximas à borda da placa.
