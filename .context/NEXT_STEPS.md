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
- Petri permanece fora do escopo atual por instrução do usuário.
- Executar testes: `.\.venv\Scripts\python.exe -m unittest discover tests`.
