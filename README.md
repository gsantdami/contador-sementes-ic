# Contador de Sementes

Programa para contar sementes sobre papel claro e verificar quantas sementes germinaram em fotografias de ensaios.

## Instalação

No Windows, instale o Git (https://git-scm.com/install/windows) e o Python 3.14 de 64 bits (https://www.python.org/downloads/windows/). Abra o PowerShell e execute:

```powershell
git clone https://github.com/gsantdami/contador-sementes-ic.git
cd contador-sementes-ic
py -3.14 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
```

Execute os comandos na pasta `contador-sementes-ic` (onde está `requirements.txt`). Em cada nova sessão do PowerShell, defina novamente a variável `$py`. No Linux ou macOS, crie o ambiente com `python3.14 -m venv .venv`, ative-o com `source .venv/bin/activate` e use `python` no lugar de `& $py`.

Todos os comandos funcionam em dois modos: **sem `--select-roi`** (modo padrão, que analisa toda a imagem automaticamente) e **com `--select-roi`** (seleção manual da área com o mouse, recomendada quando sombras, iluminação irregular, réguas ou objetos externos impedirem o programa de detectar bem as áreas sozinho).

## Contar todas as sementes

Use uma foto JPG, JPEG ou PNG de sementes escuras sobre folha clara. Substitua `C:\caminho\para\imagem.jpg` pelo caminho da sua foto:

```powershell
$foto = "C:\caminho\para\imagem.jpg"
# Modo padrão (sem --select-roi): analisa toda a imagem
& $py -m src.main --input $foto --output results/contagem
# Com --select-roi: usar quando fundo externo ou sombras atrapalharem
& $py -m src.main --input $foto --select-roi --output results/contagem_regiao
```

Se `--output` for omitido, os arquivos saem em `results\`. Com `--output results/contagem`, para `imagem.jpg`, os arquivos ficam em `results\contagem\`:

- `imagem_detected.png`: foto marcada com **a contagem total no canto superior esquerdo** (`Total Seeds`), contornos e numeração de cada semente;
- `imagem_metrics.json`: total em `seed_count`, estatísticas de área e `roi` (quando usada);
- `imagem_mask.png` e `imagem_steps_grid.png`: máscara binária final e painel de etapas.

Para processar várias fotos, passe uma pasta em `--input`. Se houver sementes encostadas, acrescente `--watershed` e outra pasta em `--output` para comparar.

## Contar sementes germinadas

Para uma foto de sementes sobre papel germitest, execute:

```powershell
$foto = "C:\caminho\para\imagem.jpg"
# Modo padrão (sem --select-roi): analisa toda a foto automaticamente
& $py -m src.germination.main --input $foto --output results/germinacao
# Com --select-roi: usar quando a detecção automática da área falhar
& $py -m src.germination.main --input $foto --select-roi --output results/germ_regiao
```

Se `--output` for omitido, os arquivos saem em `results\`. Com `--output results/germinacao`, para `imagem.jpg`, saem em `results\germinacao\`:

- `imagem_germination.png`: foto anotada com **as contagens no canto superior esquerdo** (`Germinadas`, `Não germinadas`, `Inconclusivas` e `Total`) e radículas em ciano;
- `imagem_germination.json`: quantidades (`germinated`, `not_germinated`, `inconclusive`, `total`), percentual sobre as sementes conclusivas (`germination_percent_conclusive`) e `roi`;
- `imagem_focus.png` e `imagem_steps.png`: recortes ampliados por semente e painel de etapas.

No avaliador unificado do ensaio piloto e comerciais (`& $py -m experiments.pilot_evaluation --input $foto`), omitir `--output` grava em `results\ensaio_piloto_contraste\`; com `--output results/piloto`, saem `results/piloto/imagem_piloto.jpg` (também com a contagem no canto superior esquerdo) e `results/piloto/imagem_piloto.json`.

### Delimitar uma região da foto

Arraste o retângulo com o mouse, confirme com `Enter` ou cancele com `C`. Para repetir a mesma área sem abrir janela, use `--roi X Y LARGURA ALTURA`, em pixels da foto original (origem no canto superior esquerdo):

```powershell
$foto = "C:\caminho\para\imagem.jpg"
& $py -m src.main --input $foto --select-roi --output results/contagem_regiao
& $py -m src.germination.main --input $foto --select-roi --output results/germ_regiao
& $py -m experiments.pilot_evaluation --input $foto --select-roi --output results/piloto
```

No contador geral (`src.main`), deixe uma pequena margem em torno de cada semente, pois o filtro padrão descarta objetos cortados pela borda. Nos três modos, o JSON registra a região em `roi`.

## Testes e documentação

```powershell
& $py -m unittest discover -s tests
& $py -m unittest experiments.test_pilot_evaluation
```

Consulte a [metodologia do contador](docs/methodology.md), o [guia de germinação](docs/germination.md) e a [avaliação do ensaio piloto](docs/ensaio_piloto.md) para detalhes técnicos e resultados experimentais.
