# Contagem de germinadas no ensaio piloto

## Separação radícula-fundo e semente-radícula + inferência unificada por ROI

O avaliador padrão (`experiments.pilot_evaluation`) combina as três vistas fotométricas com o operador local de crista limpa ($R_{\text{clean}}$ em `pilot_vision.py`), que:

1. **Diferencia a radícula do fundo** exigindo contraste transversal positivo simultâneo nos canais cinza e azul contra flancos livres de aristas escuras (`awn_halo`) e penalizando reflexos de gotículas no eixo da semente.
2. **Separa a semente da radícula** preenchendo o corpo escuro com a estimativa do halo local antes da suavização (evitando sangramento escuro sobre radículas curtas de 48 h) e exigindo $I_{\text{radícula}} > I_{\text{semente}} + 30$ com protrusão radial mínima de $4{,}2\text{ px}$.
3. **Integra ROI e plantas comerciais** em `--input ... --select-roi` / `--roi`: recorta a região de avaliação com margem de contexto sem ampliar artificialmente recortes menores que 1280 px, destaca as radículas separadas em ciano em `*_piloto.jpg` e delega automaticamente sementes claras/cromáticas e plântulas desenvolvidas ao `GermitestPipeline` (que aplica $L_{\text{radícula}} > L_{\text{semente}}$ para impedir que radículas brancas sejam contadas como segundas sementes claras).

No conjunto de desenvolvimento do piloto (60 fotos, validação cruzada em 5 partições), as fotos dentro da margem de 10% subiram para **53/60** (`30/31` em 48 h, com **WAPE = 9,09%** e F1 de 95,7%; zero falsos alarmes em placas sem germinação e erro absoluto somado reduzido para 8). No conjunto total de 83 fotos, **67/83** ficaram na margem (erro absoluto somado reduzido de 23 para 20). Na amostra anotada de plantas comerciais, o conjunto de desenvolvimento atingiu **WAPE = 6,90%** (`27/29`, `5/6` fotos na margem) e o total das 10 fotos subiu de `0/55` (piloto anterior) e `40/55` (germitest anterior) para **`48/55`** (`6/10` na margem).

## Resultado da rodada anterior

A contagem automática padrão ficou dentro da margem de 10% em 64 das 83 fotos. Uma segunda leitura visual feita pelo assistente em 541 recortes elevou o resultado para **78/83**. Nessa modalidade o erro absoluto somado foi de seis germinações para 68 anotadas (erro ponderado de **8,8%**). Cinco fotos ultrapassaram a margem individual. No subconjunto de teste, o erro ponderado da revisão foi **13,8%** (4/29).

| Método | Desenvolvimento na margem | Teste na margem | Pasta inteira na margem | Erro absoluto somado |
| --- | ---: | ---: | ---: | ---: |
| Automático padrão | 48/60 | 16/23 | 64/83 | 25 |
| Original e duas resoluções adicionais | 50/60 | 13/23 | 63/83 | 27 |
| Original e nitidez reforçada | 50/60 | 13/23 | 63/83 | 29 |
| Original, nitidez e contraste local | 51/60 | 12/23 | 63/83 | 25 |
| Padrão com revisão visual assistida | **58/60** | **20/23** | **78/83** | **6** |

A variante de escalas usou lados maiores de 960, 1280 e 1600 px, centros convertidos para a escala de 1280 px e decisão pela média dos escores de ponta a partir de 0,45. A variante de nitidez combinou apenas a imagem original e a imagem com nitidez reforçada, com o classificador de pontas pareadas e limiar de 0,35 descritos abaixo. Em ambas as comparações, cada candidato aceitou no máximo uma detecção por versão.

A avaliação usa as mesmas 83 fotos únicas, os mesmos rótulos preliminares e o mesmo agrupamento por ensaio da rodada anterior. As três alternativas automáticas perderam acertos no teste. A primeira calibração pode ser reproduzida com `--legacy`. O teste já foi examinado anteriormente e os rótulos aguardam confirmação humana.

### Como foi feita a revisão

O detector busca candidatos na imagem original e em uma cópia com nitidez reforçada. A fila inclui germinações previstas no original e candidatos que, em pelo menos uma das duas versões, alcançam escore de corpo de 0,12 e escore de radícula de 0,001. Esses limiares favorecem a sensibilidade da triagem. Nas fotos de desenvolvimento a fila incluiu as 39 germinações anotadas. Um candidato encontrado apenas na segunda versão pode ser aceito durante a revisão. Sementes ausentes das duas detecções ficam fora da fila.

As folhas mostram recortes centrados no candidato em ordem embaralhada, identificados por número. A previsão, o nome da imagem e o rótulo de referência ficam ocultos na folha. O assistente registrou 64 leituras G (germinada), 408 N (não germinada), dez ? (inconclusiva) e 59 X (artefato). A comparação com as referências ocorreu após salvar as decisões. Esta é uma leitura visual do assistente em fotos já conhecidas do projeto. A reprodução das decisões arquivadas verifica a contagem, mas a concordância de um revisor humano ainda precisa ser medida.

A regeneração desde as fotos originais reproduziu os 541 IDs, as 22 folhas (idênticas byte a byte) e as contagens das 83 imagens. No pareamento espacial com os rótulos preliminares, três germinações anotadas receberam leitura inconclusiva, duas ficaram sem candidato na lista e uma permaneceu com decisão automática negativa. Duas leituras positivas ficaram sem anotação pareada a menos de 16 px. As decisões arquivadas foram preservadas após a comparação.

Para conferir os resultados registrados e abrir o pacote de revisão, use os links abaixo.

[Comparação por foto](../results/ensaio_piloto_revisao_assistida/comparacao_por_foto.csv) · [Primeira folha de recortes](../results/ensaio_piloto_revisao_assistida/folha_01.jpg) · [Decisões arquivadas](../results/ensaio_piloto_revisao_assistida/decisoes.csv)

Na raiz do projeto, o primeiro comando recalcula o resultado das decisões arquivadas. Para uma segunda leitura independente do piloto, o segundo cria folhas e um CSV de decisões em uma pasta vazia. Preencha a coluna `decisao` com G, N, ? ou X para cada ID e execute o terceiro comando.

```powershell
.\.venv\Scripts\python.exe -m experiments.pilot_review avaliar-piloto results/ensaio_piloto_revisao_assistida
.\.venv\Scripts\python.exe -m experiments.pilot_review preparar-piloto results/minha_revisao
.\.venv\Scripts\python.exe -m experiments.pilot_review avaliar-piloto results/minha_revisao
```

Para fotos novas, use `preparar "caminho/da/foto_ou_pasta" results/revisao_nova` e depois `aplicar results/revisao_nova`. O arquivo `contagens.csv` traz a previsão automática inicial e a contagem após revisão.

## Primeira avaliação

Na primeira avaliação de 26/11/2026, 16 das 23 fotos reservadas para teste ficaram dentro da margem de 10% por foto. A versão restaurada (`dbf8007`) acertou a contagem em 10 dessas fotos com o verificador de germitest. Cada foto de teste tinha de zero a três germinações anotadas, portanto a margem exigia acertar a quantidade exata.

| Conjunto | Fotos na margem | Germinadas anotadas | Germinadas previstas | Soma dos erros absolutos |
| --- | ---: | ---: | ---: | ---: |
| Desenvolvimento, validação cruzada | 48/60 | 39 | 26 | 15 |
| Teste 48 h | 6/10 | 11 | 6 | 5 |
| Teste 72 h | 10/13 | 18 | 13 | 5 |
| Teste completo | 16/23 | 29 | 19 | 10 |

Nos sete erros de contagem do teste, o experimento subestimou a quantidade. O pior caso foi de três germinadas anotadas e zero previstas em uma foto de 72 h. O erro percentual ponderado no teste foi 34,5% (10/29). Para uma foto com referência zero, o percentual individual fica vazio e a foto passa somente quando a previsão também é zero.

## Método e limites da comparação

O manifesto preliminar contém 83 imagens únicas de placas de Petri e exclui duas cópias idênticas. O critério visual existente é a protrusão visível da radícula. Os rótulos aguardam confirmação pelo responsável pelo ensaio. A validação cruzada tem cinco partições agrupadas por `original_id`. As 23 fotos de teste seguem a divisão original do manifesto. Algumas fotos estão sem identificação legível da placa, o que limita a verificação de independência entre fotos do mesmo ensaio.

O experimento usa OpenCV e NumPy. Extrai os corpos escuros na região do papel e mede, nas duas pontas de cada corpo, a extensão de cristas claras, o contraste com os flancos, a cor e a textura local. O lado maior de trabalho é 1280 px. A procura por cristas vai até 30 px de cada ponta. Um anel de 13 a 32 px estima o aspecto do papel ao redor.

Com a versão restaurada, 29/60 fotos de desenvolvimento passaram. Uma calibração combinando características das duas pontas chegou a 44/60 em validação cruzada. A versão selecionada calibra duas regressões logísticas com regularização L2 unitária, uma para o corpo e outra para cada ponta. As notas direcionais de desenvolvimento permitem associar radículas às pontas durante o ajuste. A predição usa somente os pixels. O limiar do corpo é 0,45. O maior escore de ponta define a germinação a partir de 0,50. Escores de 0,10 a menos de 0,50 e corpos a até um pixel da borda ficam inconclusivos. Esses parâmetros são experimentais.

O pareamento espacial usa centros a menos de 16 px e cada centro só participa de um par. Entre as 19 germinações previstas no teste, 17 coincidiram com a semente anotada. Das 12 positivas perdidas, oito foram classificadas como não germinadas, duas ficaram inconclusivas e duas ficaram sem detecção. A precisão foi 89,5%, a revocação 58,6% e o F1 70,8%.

## Alternativa automática experimental com contraste local

A alternativa experimental processa a imagem original, uma cópia com nitidez reforçada (desfoque gaussiano de 2,2 px, ganho de 0,8) e outra com CLAHE no canal de luminosidade de Lab (grade 8 × 8, limite 2 e mistura de 70% com 30% da luminosidade original). As três versões conservam a posição das sementes. Cada centro pode receber uma detecção por versão a menos de 12 px da posição inicial, em ordem de distância. O grupo contribui com uma única semente para a contagem.

Para cada versão, a calibração combina o escore anterior de ponta com o de uma regressão que compara as duas extremidades da semente. Esta usa diferenças de contraste entre as pontas e 17 quantis estimados somente com os dados de treinamento de cada partição. As médias dos escores entre as versões disponíveis definem a decisão. O limiar de germinação passou a 0,35 na nova escala de escores. O limiar de corpo permanece em 0,45. A regra para sementes na borda e o intervalo inferior de inconclusão foram mantidos.

A seleção comparou alternativas nas mesmas cinco partições de desenvolvimento. O método anterior acertou 48/60 fotos, a combinação de três resoluções acertou 50/60 e a combinação escolhida de nitidez, contraste local e comparação entre pontas acertou 51/60. As versões de uma foto acompanharam o mesmo ensaio em cada partição. As 23 fotos de teste já haviam sido examinadas na primeira avaliação. Sua reutilização mede a mudança nas mesmas fotos e ainda requer confirmação em placas inéditas.

## Reproduzir e inspecionar

Na raiz do projeto, o primeiro comando refaz a calibração e a avaliação. A coluna `baseline_germinated` registra a saída do verificador de germitest instalado na hora da execução. O segundo comando usa a calibração salva e permite arrastar um retângulo sobre uma foto e confirmar com Enter.

```powershell
.\.venv\Scripts\python.exe -m experiments.pilot_evaluation --folder "plantasComerciais-teste-germinacao/Ensaio piloto"
.\.venv\Scripts\python.exe -m experiments.pilot_evaluation --input "plantasComerciais-teste-germinacao/Ensaio piloto/48H/photo_5176971304941325641_y.jpg" --select-roi
```

Também é possível passar `--roi X Y LARGURA ALTURA` em pixels da imagem original. A região limita quais centros entram no resultado e mantém o papel ao redor disponível para estimar o contraste. Todas as métricas da tabela usam a imagem inteira.

O avaliador padrão salva em `results/ensaio_piloto_contraste/`. Acrescente `--legacy` para reproduzir a primeira calibração em `results/ensaio_piloto_avaliacao/` ou `--photometric` para reproduzir a alternativa de três versões em `results/ensaio_piloto_avaliacao_v2/`.

A prancha da primeira avaliação mostra as 14 divergências por semente do teste, na ordem do CSV de divergências filtrado por `split=test`. Os recortes vêm da imagem original e omitem tanto a previsão quanto o rótulo para permitir uma segunda leitura.

[Resultados por foto](../results/ensaio_piloto_avaliacao/por_foto.csv) · [Divergências por semente](../results/ensaio_piloto_avaliacao/divergencias_por_semente.csv) · [Prancha de revisão](../results/ensaio_piloto_avaliacao/revisao_teste.jpg)
