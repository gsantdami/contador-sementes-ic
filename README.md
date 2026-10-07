# Seed Counter (Contador de Sementes)

Sistema acadêmico de Processamento Digital de Imagens (PDI) e Visão Computacional para **detecção, separação e contagem automática de sementes** em fotografias sobre folhas claras (papel sulfite).

O projeto é baseado estritamente em **técnicas clássicas explicáveis** com OpenCV e NumPy, seguindo as diretrizes e princípios descritos em [AGENTS.md](AGENTS.md).

---

## Estrutura do Repositório

```text
contador-sementes-ic/
│
├── src/
│   ├── main.py                     # Ponto de entrada CLI principal
│   ├── pipeline.py                 # Orquestrador do pipeline de processamento
│   │
│   ├── image/
│   │   ├── loader.py               # Carregamento e salvamento seguro de imagens
│   │   ├── preprocessing.py        # Conversão para cinza, suavização e normalização
│   │   └── synthetic.py            # Gerador de dados de teste sintéticos com Ground Truth
│   │
│   ├── segmentation/
│   │   ├── threshold.py            # Binarização (Otsu, Adaptativa, Fixa)
│   │   └── morphology.py           # Operações morfológicas (Abertura, Fechamento, Preenchimento)
│   │
│   ├── detection/
│   │   ├── components.py           # Componentes conexos, contornos e métricas geométricas
│   │   └── watershed.py            # Transformada de distância e Watershed para sementes agrupadas
│   │
│   ├── counting/
│   │   └── counter.py              # Filtragem por área e contagem estatística
│   │
│   └── visualization/
│       └── draw.py                 # Renderização das detecções e painel multipainel explicativo
│
├── tests/
│   ├── test_segmentation.py        # Testes de limiarização e morfologia
│   ├── test_detection.py           # Testes de contornos e watershed
│   └── test_counter.py             # Testes de filtragem e estatísticas
│
├── dataset/
│   ├── raw/                        # Imagens originais (suporta PNG, JPG, JPEG)
│   ├── processed/                  # Máscaras intermediárias
│   └── ground_truth/               # Metadados e contagens reais para validação
│
├── results/                        # Resultados visuais, máscaras e relatórios JSON
├── docs/
│   ├── methodology.md              # Fundamentação teórica do pipeline
│   └── experiments.md              # Protocolo e resultados experimentais
│
├── requirements.txt                # Dependências do projeto
├── README.md
└── AGENTS.md
```

---

## Instalação e Requisitos

Requer **Python 3.10+**.

1. Crie e ative o ambiente virtual:
```bash
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# Linux / macOS:
source .venv/bin/activate
```

2. Instale as dependências:
```bash
pip install -r requirements.txt
```

---

## Como Usar

### 1. Teste Rápido com Imagem de Demonstração (Sintética)
Se você ainda não tiver fotografias reais preparadas, gere e processe uma amostra com ground truth conhecido:
```bash
python -m src.main --generate-sample
```

### 2. Processamento com Limiarização de Otsu e Morfologia (V2)
```bash
python -m src.main --input dataset/raw/sample_seeds.png
```

### 3. Separação de Sementes Agrupadas com Watershed (V3)
Para imagens em que as sementes estão encostadas ou formando pequenos agrupamentos:
```bash
python -m src.main --input dataset/raw/sample_seeds.png --watershed --watershed-ratio 0.55
```

### 4. Processar Todas as Imagens de uma Pasta
```bash
python -m src.main --input dataset/raw/ --output results/
```

### 5. Parâmetros Principais do CLI

| Argumento | Padrão | Descrição |
|-----------|:------:|-----------|
| `--input`, `-i` | `dataset/raw/sample_seeds.png` | Caminho do arquivo ou diretório de imagens. |
| `--output`, `-o` | `results` | Diretório onde os resultados serão salvos. |
| `--method`, `-m` | `otsu` | Método de limiarização (`otsu`, `adaptive`, `fixed`). |
| `--watershed`, `-w` | `False` | Habilita Transformada de Distância + Watershed para separar sementes encostadas. |
| `--watershed-ratio` | `0.4` | Razão de corte (0.1 a 0.9) dos picos da transformada de distância. |
| `--min-area` | `25.0` | Área mínima em pixels para descartar ruídos e poeira do papel. |
| `--no-morphology` | `False` | Desativa a limpeza morfológica. |
| `--save-steps` | `True` | Salva o painel multipainel com todos os passos intermediários do pipeline. |

---

## Arquivos Gerados em `results/`

Para cada imagem processada, o pipeline exporta:
1. `<nome>_detected.png`: Imagem original com contornos verdes, centroides vermelhos, caixas delimitadoras e números de identificação das sementes.
2. `<nome>_steps_grid.png`: Painel comparativo com as etapas: Original, Cinza, Binarização, Limpeza Morfológica, Transformada de Distância/Marcadores e Detecção Final.
3. `<nome>_mask.png`: Máscara binária limpa final.
4. `<nome>_metrics.json`: Contagem total, quantidade de ruídos filtrados, média, desvio padrão e lista de coordenadas/área de cada semente.

---

## Executando os Testes Unitários

Para verificar a integridade determinística de todos os módulos:
```bash
python -m unittest discover tests
```
