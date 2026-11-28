# Seed Counter

O Seed Counter analisa fotografias de sementes com Python, OpenCV e NumPy. O contador geral mede quantas sementes aparecem sobre uma folha clara. O verificador de germinação procura estruturas visíveis ligadas às sementes e informa quantas germinaram.

## Instalação

No Windows, instale o Git e o Python 3.14 de 64 bits. Abra o PowerShell e execute:

```powershell
git clone https://github.com/gsantdami/contador-sementes-ic.git
cd contador-sementes-ic
py -3.14 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
```

Execute os exemplos na pasta que contém `requirements.txt`. Em uma nova sessão do PowerShell, defina novamente a variável `$py`. No Linux ou macOS, crie o ambiente com `python3.14 -m venv .venv`, ative-o com `source .venv/bin/activate` e use `python` no lugar de `& $py`.

## Contar todas as sementes

Use uma foto JPG, JPEG ou PNG de sementes escuras sobre papel claro. Substitua o caminho entre aspas pelo da sua imagem.

```powershell
$foto = "C:\Fotos do ensaio\sementes.jpg"
& $py -m src.main --input $foto --output results/contagem
```

Abra a imagem `*_detected.png` para conferir os objetos numerados. O campo `seed_count` em `*_metrics.json` informa a quantidade. Para processar várias fotos, passe o caminho de uma pasta em `--input`. Se as sementes estiverem encostadas, acrescente `--watershed` e use outra pasta de saída para comparar os resultados.

As fotos dos ensaios ficam no computador de quem executa o programa. Para experimentar logo após clonar o projeto, gere e processe uma amostra sintética:

```powershell
& $py -m src.main --generate-sample --output results/demonstracao
```

## Contar sementes germinadas

Para uma foto de sementes sobre papel germitest, execute:

```powershell
$foto = "C:\Fotos do ensaio\germinacao.jpg"
& $py -m src.germination.main --input $foto --output results/germinacao
```

O relatório `*_germination.json` contém as contagens de germinadas (`germinated`), não germinadas (`not_germinated`) e inconclusivas (`inconclusive`). A soma aparece em `total`. O percentual de germinação considera as classificações conclusivas. Use a imagem marcada `*_germination.png` e os recortes ampliados `*_focus.png` para conferir raízes claras e casos inconclusivos.

### Selecionar uma região da foto

Todos os comandos de análise de imagem aceitam `--select-roi`. Arraste o retângulo, confirme com Enter ou cancele com C. Para repetir a área sem abrir uma janela, use `--roi X Y LARGURA ALTURA`, em pixels da foto original, com origem no canto superior esquerdo.

```powershell
& $py -m src.main --input $foto --select-roi --output results/contagem_regiao
& $py -m src.germination.main --input $foto --select-roi --output results/germ_regiao
& $py -m experiments.pilot_evaluation --input $foto --select-roi --output results/regiao
```

O contador geral analisa e salva o recorte. Deixe uma margem em torno de cada semente, pois o filtro padrão descarta objetos que tocam a borda. Ao usar uma pasta, o seletor abre para cada foto. O germitest mantém a imagem inteira e restringe a detecção à área selecionada. O piloto salva a foto marcada em `*_piloto.jpg` e as contagens em `*_piloto.json`. Nos três modos, o JSON registra a região em `roi`. Omita as opções de área para analisar a foto inteira.

## Testes e documentação

```powershell
& $py -m unittest discover -s tests
& $py -m unittest experiments.test_pilot_evaluation
```

Consulte a [metodologia do contador](docs/methodology.md), o [guia de germinação](docs/germination.md) e a [avaliação do ensaio piloto](docs/ensaio_piloto.md) para conhecer os métodos, os resultados e as limitações observadas.
