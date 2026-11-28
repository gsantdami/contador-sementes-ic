"""Regra de decisão germinada / não germinada / inconclusiva.

Critério experimental (informado pelo usuário): "protrusão visível de
radícula (qualquer estrutura saindo da semente)".

Como "visível" depende da resolução e do ruído da imagem, a decisão usa uma
faixa de sensibilidade (parâmetros de DETECÇÃO, não biológicos):

* ratio = extent / comprimento da semente
* ratio >= germinated_min_ratio e extent >= germinated_min_extent_px -> germinada
* ratio <= not_germinated_max_ratio                                   -> não germinada
* entre os dois                                                        -> inconclusiva

Situações em que a associação estrutura→semente não é segura também viram
inconclusivas (não se força decisão):

* possível agrupamento de sementes (área muito acima da mediana);
* estrutura compartilhada por mais de uma semente, quando ela é o que faria a
  semente ser classificada como germinada;
* semente encostada na borda da ROI ou em objeto excluído, sem protrusão
  visível (a radícula pode estar escondida/cortada).
"""

from src.germination.config import GermitestConfig
from src.germination.result import SeedStatus
from src.germination.seeds import SeedCandidate
from src.germination.structures import Protrusion


def classify_seed(seed: SeedCandidate, prot: Protrusion, near_border: bool, cfg: GermitestConfig, evidence=None):
    """Retorna (status, motivo, ratio)."""
    if getattr(seed, "is_seedling", False):
        ratio = (evidence["geodesic_px"] if evidence else prot.extent_px) / max(seed.length_px, 1.)
        if near_border and seed.area < 400:
            return SeedStatus.INCONCLUSIVE, "near_roi_border_or_excluded_object", ratio
        return SeedStatus.GERMINATED, "developed_seedling", ratio

    length = evidence["geodesic_px"] if evidence is not None else prot.extent_px
    if evidence is not None and prot.extent_px < cfg.germinated_min_extent_px:
        length = min(length, prot.extent_px)
    ratio = length / max(seed.length_px, 1.0)

    if seed.possible_cluster:
        return SeedStatus.INCONCLUSIVE, "possible_seed_cluster", ratio
    if prot.area > cfg.max_protrusion_area_ratio * seed.area:
        return SeedStatus.INCONCLUSIVE, "structure_too_large_for_seed", ratio

    visible = ratio >= cfg.germinated_min_ratio and length >= cfg.germinated_min_extent_px
    absent = ratio <= cfg.not_germinated_max_ratio

    if visible:
        if prot.shared:
            return SeedStatus.INCONCLUSIVE, "structure_shared_with_other_seed", ratio
        return SeedStatus.GERMINATED, "visible_protrusion", ratio
    if near_border:
        return SeedStatus.INCONCLUSIVE, "near_roi_border_or_excluded_object", ratio
    if evidence and (evidence["broad_component"] or evidence["ellipse_excess"] > cfg.ellipse_excess_limit):
        return SeedStatus.INCONCLUSIVE, "uncertain_shape_or_contact", ratio
    if absent:
        return SeedStatus.NOT_GERMINATED, "no_visible_protrusion", ratio
    return SeedStatus.INCONCLUSIVE, "ambiguous_protrusion_length", ratio
