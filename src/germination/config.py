"""Parâmetros do verificador de germinação.

IMPORTANTE: todos os valores numéricos abaixo são pontos de partida
EXPERIMENTAIS, escolhidos por inspeção visual de algumas imagens de
desenvolvimento (brachiaria e plantas comerciais, papel germitest, ~1280 px).
Eles NÃO são critérios biológicos e NÃO foram validados contra ground truth.
Devem ser ajustados/validados com o script de avaliação.

Unidades:
* valores ``*_px`` / ``*_area`` são em pixels na resolução de trabalho
  (lado maior = ``working_max_dimension``);
* limiares de ``darkness``/``chroma``/``lightness`` usam CIELAB float do
  OpenCV (L* em 0..100), relativos ao fundo local (ver ``color.py``).
"""

from dataclasses import dataclass, asdict
from typing import Any, Dict


@dataclass
class GermitestConfig:
    """Configuração do pipeline para papel germitest."""

    # --- Resolução de trabalho -------------------------------------------
    # Fixar a resolução torna os parâmetros em pixels comparáveis entre imagens.
    working_max_dimension: int = 1280

    # --- Estimativa do fundo (papel) --------------------------------------
    # Mediana com janela grande: muito maior que uma semente, de modo que a
    # semente/radícula não influencia o valor estimado do papel.
    background_kernel: int = 61

    # --- ROI do papel -------------------------------------------------------
    # Papel = claro e pouco saturado. Mãos (pele) e mesa bege são mais
    # saturadas; régua/fundo escuro são menos claros.
    # 55 incluiu o papel sombreado em duas fotos inspecionadas (45 o recortava).
    # Ainda requer avaliação quantitativa em outras condições.
    paper_max_saturation: int = 55
    paper_min_value: int = 110
    paper_close_px: int = 25
    paper_margin_px: int = 12          # erosão da borda do papel (sombras/dobras)

    # --- Objetos estranhos sobre o papel -----------------------------------
    # Cartão/etiqueta branca: região bem mais clara que o papel e grande.
    bright_object_lightness: float = 22.0
    bright_object_min_area: int = 1500
    # Régua/adesivo escuro: componente escuro grande demais para ser semente.
    exclusion_dilate_px: int = 9

    # --- Núcleo das sementes ----------------------------------------------
    # 'auto' tenta dark e usa chromatic apenas se nenhum núcleo for encontrado.
    # 'dark' -> sementes escuras; 'chromatic' -> claras/amareladas (experimental).
    seed_mode: str = "auto"
    # 24 recuperou duas sementes pequenas em uma foto de alface sem criar
    # candidatos extras nas duas fotos de braquiária inspecionadas.
    seed_dark_threshold: float = 24.0
    seed_chroma_threshold: float = 16.0
    seed_chroma_open_px: int = 5       # remove partes finas (radículas) no modo 'chromatic'
    min_seed_area: int = 20
    max_seed_area: int = 1500
    max_seed_aspect: float = 4.5
    min_seed_solidity: float = 0.55
    # Área > cluster_area_ratio * mediana -> possível agrupamento (inconclusivo)
    cluster_area_ratio: float = 2.2

    # --- Estruturas (radícula / plântula) ----------------------------------
    # Pixels "fracos" que diferem do papel por cor ou por escurecimento leve.
    structure_chroma_threshold: float = 9.0
    structure_dark_threshold: float = 18.0
    # Raízes pálidas de sementes claras exigem limiar menor; pode captar textura.
    structure_dark_threshold_chromatic: float = 5.0
    structure_min_area: int = 8
    # Anel ao redor da semente ignorado (sombra / borda de compressão JPEG).
    seed_guard_px: int = 2

    # --- Decisão (sensibilidade de detecção, NÃO critério biológico) -------
    # extent = distância máxima entre a estrutura anexada e o contorno da
    # semente; normalizada pelo comprimento (eixo maior) da semente.
    germinated_min_ratio: float = 0.45
    not_germinated_max_ratio: float = 0.20
    germinated_min_extent_px: float = 5.0
    # Mancha/sombra muito maior que o núcleo torna a atribuição inconclusiva.
    # 2.5 sinaliza a região larga da marca circular observada na foto de pepino.
    max_protrusion_area_ratio: float = 2.5
    # Distância à borda da ROI/exclusões que torna a semente inconclusiva.
    border_guard_px: int = 4

    # --- Estruturas sem semente --------------------------------------------
    orphan_min_area: int = 120

    # Escalas e contrastes na resolução de trabalho. Valores exploratórios.
    root_scales: tuple = (1.2, 2.5, 4.0)
    root_weak: float = 1.8
    root_strong: float = 3.2
    root_radius_ratio: float = 1.6
    root_guard_ratio: float = 0.05
    root_width_ratio: float = 0.65
    ellipse_excess_limit: float = 0.12

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
