# Verificador de germinação (protótipo experimental)

O módulo `src/germination/` é independente do contador em `src/pipeline.py`.
O critério registrado no módulo é protrusão visível de radícula. A classificação
automática usa limiares de detecção experimentais, ainda sem validação por
anotações manuais. O percentual principal considera apenas sementes conclusivas;
o JSON também fornece uma faixa que inclui os possíveis estados das inconclusivas.

## Executar uma imagem de papel germitest

```powershell
.\.venv\Scripts\python.exe -m src.germination.main --input "caminho\imagem.jpg" --output results
```

`--seed-mode auto` é o padrão: começa com corpos escuros e tenta a máscara
cromática somente quando não encontra nenhum. Para comparação visual, execute
também com `--seed-mode dark` e `--seed-mode chromatic`. A máscara cromática usa
um limiar mais sensível para raízes pálidas. Os parâmetros usados e o modo
efetivo ficam no JSON.

O comando salva `*_germination.json` (contagens, estados, parâmetros e
diagnósticos), `*_germination.png` (foto anotada), `*_steps.png` (máscaras e
etapas de segmentação) e `*_focus.png` (recortes original/anotado por semente).
As coordenadas estão na resolução de trabalho; `scale` informa o
fator aplicado à imagem original. `warnings` destaca alguns resultados que
merecem revisão manual. Um `total=0` não prova ausência de sementes: a máscara
ou a detecção pode ter falhado.

Os ensaios de placa de Petri foram retirados do módulo por solicitação do
usuário enquanto não houver casos de teste. As imagens originais não foram
removidas.

## Avaliação quantitativa

Crie um CSV de anotações manuais com colunas
`image,original_id,split,germinated,not_germinated`. O caminho `image`
é relativo ao CSV ou absoluto. `split` deve ser `development`, `validation`
ou `test`. Use o mesmo `original_id` para
fotos do mesmo ensaio; o avaliador rejeita um ensaio presente em splits
diferentes. Não trate versões aumentadas da mesma foto como amostras distintas.

```powershell
.\.venv\Scripts\python.exe -m src.germination.evaluation anotacoes.csv --output results\germination_evaluation.json
```

O relatório separa erro absoluto por imagem e erro absoluto médio de contagem
por split. Precisão, revocação e F1 por semente exigem
anotações individuais e pareamento espacial; não podem ser calculados de forma
correta apenas a partir de contagens totais.

## Limitações observadas

- Em uma foto de braquiária inspecionada, a saturação máxima do papel em 45
  deixou parte do papel fora da ROI e levou a zero sementes detectadas.
  Ajustá-la para 55 recuperou duas regiões; isto não é validação de acerto.
- Nessa foto, a associação de uma região de cor à semente central parece
  duvidosa na visualização. A nova regra marca estruturas desproporcionais
  como inconclusivas, em vez de contá-las como germinadas.
- Em uma foto de plantas comerciais inspecionada, o protótipo detectou apenas
  duas sementes após o ajuste da ROI, embora outras estruturas sejam visíveis.
- Sobreposição de raízes, sementes claras, sombras e bordas do papel exigem
  anotações manuais e avaliação por tipo de ensaio antes de uso confiável.
- O modo automático faz fallback cromático somente quando não acha nenhum
  núcleo escuro; imagens com mistura de sementes escuras e claras ainda podem
  perder as claras.

Nenhuma imagem foi rotulada como ground truth nesta etapa.

## Simulação visual em fotos reais

As quatro fotos abaixo foram processadas com a configuração padrão em
2026-11-09. São **previsões**, não medidas de acurácia. `G/N/?` indica
germinada/não germinada/inconclusiva entre os núcleos detectados.

| Foto | G/N/? | Saídas |
| --- | --- | --- |
| Braquiária, 21 dias (`photo_5140929330962698048_y.jpg`) | 0/2/0 | [anotada](../results/photo_5140929330962698048_y_germination.png), [recortes](../results/photo_5140929330962698048_y_focus.png), [etapas](../results/photo_5140929330962698048_y_steps.png) |
| Braquiária, 7 dias (`photo_5075761727755980152_y.jpg`) | 1/0/0 | [anotada](../results/photo_5075761727755980152_y_germination.png), [recortes](../results/photo_5075761727755980152_y_focus.png), [etapas](../results/photo_5075761727755980152_y_steps.png) |
| Alface (`photo_4900017743382383763_y.jpg`) | 0/3/1 | [anotada](../results/photo_4900017743382383763_y_germination.png), [recortes](../results/photo_4900017743382383763_y_focus.png), [etapas](../results/photo_4900017743382383763_y_steps.png) |
| Pepino (`photo_4900017743382383722_y.jpg`) | 3/0/3 | [anotada](../results/photo_4900017743382383722_y_germination.png), [recortes](../results/photo_4900017743382383722_y_focus.png), [etapas](../results/photo_4900017743382383722_y_steps.png) |

A inspeção visual sugere pelo menos uma semente de alface não detectada e
raízes pálidas de pepino ainda incompletas na máscara. Uma mancha junto da
braquiária de 21 dias exige revisão manual. O limiar escuro foi reduzido de
32 para 24 porque recuperou duas sementes de alface nesta foto sem aumentar
o número de núcleos nas duas fotos de braquiária inspecionadas. O limite de
área de protrusão foi reduzido de 5 para 2,5 vezes a área do núcleo depois
que uma faixa do papel do pepino foi atribuída à semente. Esses ajustes são
exploratórios e precisam de teste em fotos independentes.

YOLO com transfer learning permanece fora desta versão: as pastas de fotos
inspecionadas contêm imagens, mas não anotações individuais de sementes e
radículas para treinar e medir uma alternativa supervisionada. Primeiro é
necessário anotar um conjunto de desenvolvimento e outro de teste por ensaio
original, comparar o erro da PDI e só então justificar o modelo adicional.

## Rastreamento local de radículas

A versão atual mantém a mediana local de 61 px em Lab. Sobre o resíduo de
luminosidade e a diferença cromática calcula cristas por derivadas gaussianas.
As escalas são 1,2, 2,5 e 4 px na resolução de trabalho. A diferença entre as
curvaturas transversal e longitudinal favorece linhas. Um pixel forte
(resposta ≥ 3,2) precisa estar próximo do contorno. O crescimento por histerese
admite os pixels fracos conectados (≥ 1,8) dentro de 1,6 comprimentos de semente.
O contato usa vizinhança de oito pixels e a guarda vale 5% do comprimento
(mínimo de um pixel). As escalas e os limiares são parâmetros de desenvolvimento.

O afinamento de Zhang–Suen gera o esqueleto. Dijkstra mede o caminho mínimo
até cada ponto do esqueleto com passos de 1 ou √2 px. O ramo mais longo
alcançável é reconstruído com a largura local aproximada e aparece em ciano.
O JSON registra alcance euclidiano, comprimento geodésico, largura média,
tortuosidade, resposta média e fração do núcleo fora da elipse ajustada.
A classificação usa o comprimento geodésico relativo à semente, contato,
largura, área e ambiguidade. A discrepância com a elipse funciona como sinal
de dúvida quando falta uma protrusão convincente. O caminho é limitado pela
janela de busca e pela visibilidade da raiz, portanto mede a parte rastreada.
Os antigos limiares de máscara global de estruturas são parâmetros legados.

### Revisão por semente

Os pontos em `dataset/germination/visual_review.csv` são anotações visuais
preliminares do assistente nas fotos originais, pendentes de confirmação pelo
responsável pelo experimento. Cada ponto tem coordenadas (x,y), estado visual
e conjunto. O pareamento usa o centro detectado disponível mais próximo até
12 px da imagem original. A revisão cobre os pontos selecionados e não mede
a precisão global do detector. O histograma exploratório usa três janelas
de 3×3 px por grupo no pepino. As coordenadas estão no script.

| Conjunto e estado visual | Anotadas | Previstas G | Previstas N | Previstas ? | Sem detecção |
|---|---:|---:|---:|---:|---:|
| Desenvolvimento, G | 8 | 6 | 1 | 1 | 0 |
| Desenvolvimento, N | 2 | 0 | 2 | 0 | 0 |
| Desenvolvimento, ? | 4 | 1 | 2 | 0 | 1 |
| Foto reservada de braquiária, G | 2 | 1 | 0 | 0 | 1 |

A versão anterior reconheceu 4 das 8 positivas de desenvolvimento. A nova
recuperou a curva da semente 3 de pepino, mas acompanhou um trecho da trama
junto à semente 2 e manteve a 6 inconclusiva. Na foto reservada, o núcleo da
segunda semente foi perdido antes do rastreamento. Os exemplos da tabela da
seção anterior são saídas da versão anterior. A execução desta revisão está
em `results/radicula_local/`. Para reproduzir a comparação após gerar os JSON:

```powershell
.\.venv\Scripts\python.exe -m experiments.review_radicles results/radicula_local
```

A subtração temporal requer pares identificados da mesma semente no dia zero
e no dia observado. Não foi identificado um pareamento verificável nas pastas
dos ensaios inspecionados.

## Sementes claras em papel germitest

No modo automático, o detector compara a luminosidade L* com a mediana do papel vizinho. Para corpos quase brancos, usa diferença acima de 5 unidades L*, abertura com disco de raio 3 px, área mínima de 40 px, razão entre eixos até 3,5 e solidez mínima de 0,86. Esses parâmetros são experimentais e se aplicam à resolução de trabalho. O traçado da radícula usa cristas locais e admite pequenas interrupções junto a núcleos claros. O painel de etapas inclui o contraste de luminosidade quando encontra um núcleo claro.

Na amostra comercial com referências preliminares (10 fotos), a soma dos erros absolutos passou de 42 para 15 em 55 germinações. As contagens foram exatas em 3/10 fotos. Nas quatro fotos de teste o erro somado foi 8 para 26 germinações. Para reproduzir as contagens por foto, execute `python -m experiments.evaluate_commercial`. A tabela fica em `results/plantas_comerciais_amostra/comparacao_germitest.csv`.
