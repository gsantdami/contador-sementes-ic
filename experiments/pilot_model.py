"""Calibração dos dois classificadores logísticos usados no ensaio piloto."""

import numpy as np

from experiments.pilot_vision import RING_NAMES


BODY = ("area", "length", "width", "aspect", "dark", "brown", "solidity",
        "bilateral", "asymmetry", "core_gray", "red_green")
TIP = ("root4", "root8", "root14", "ridge3", "ridge6", "light4", "light7",
       "light10", "yellow4", "yellow7", "yellow10", "ridge_tip", "contrast_tip",
       "blue_tip", "green_tip", "red_tip", "contrast_shaft", "ridge_shaft",
       "solidity", "bilateral", "asymmetry", "edge", "texture", "tip_dark") + RING_NAMES
PAIRED = ("root8", "ridge_tip", "contrast_shaft", "red_tip", "green_tip",
          "ridge6", "light7", "red_contrast_9", "red_fraction_5", "yellow_contrast_9")
PAIRED_TIP = TIP + tuple(f"pair_{key}" for key in PAIRED)


def matrix(rows, fields):
    values = np.array([[float(row[key]) for key in fields] for row in rows])
    return np.sign(values) * np.log1p(abs(values))


def design_matrix(values, center, scale, quadratic=True):
    scaled = ((values - center) / scale).clip(-5, 5)
    if not quadratic:
        return np.column_stack((np.ones(len(scaled)), scaled))
    return np.column_stack((np.ones(len(scaled)), scaled, scaled**2))


def logistic(value):
    return 1 / (1 + np.exp(-value.clip(-35, 35)))


def quantile_ranks(values, knots):
    levels = np.linspace(0, 1, len(knots))
    return np.column_stack([np.interp(column, quantiles, levels)
                            for column, quantiles in zip(values.T, np.asarray(knots).T)])


def train(rows, fields, positive, ranked=False):
    """Regressão logística regularizada. Os quantis são calculados só no treino."""
    target = np.array([row["ref"] in positive for row in rows], dtype=float)
    if len(np.unique(target)) != 2:
        raise ValueError("Calibração requer exemplos positivos e negativos.")
    values = matrix(rows, fields)
    metadata = {}
    if ranked:
        knots = np.quantile(values, np.linspace(0, 1, 17), axis=0)
        values = quantile_ranks(values, knots)
        metadata["knots"] = knots.tolist()
    center = values.mean(axis=0)
    scale = values.std(axis=0).clip(.01)
    design = design_matrix(values, center, scale, quadratic=not ranked)
    weights = np.zeros(design.shape[1])
    penalty = np.eye(len(weights)) * (2 if ranked else 1)
    penalty[0, 0] = 0
    for _ in range(40):
        probability = logistic(design @ weights)
        variance = probability * (1 - probability)
        curvature = design.T @ (variance[:, None] * design) + penalty
        gradient = design.T @ (probability - target) + penalty @ weights
        step = np.linalg.solve(curvature, gradient)
        weights -= step
        if abs(step).max() < 1e-7:
            break
    return dict(center=center.tolist(), scale=scale.tolist(), weights=weights.tolist(), **metadata)


def annotated_end(note, candidate):
    # O texto depois de “radicle” identifica a radícula quando a nota menciona
    # também a direção das aristas. Apenas o ajuste usa as notas direcionais.
    note = note.lower().split("radicle")[-1].replace("_ne_", "_top_right_")
    dx = int("right" in note) - int("left" in note)
    dy = int("bottom" in note) - int("top" in note)
    projection = dx * candidate["axis_x"] + dy * candidate["axis_y"]
    return int(projection > 0) if abs(projection) >= .25 else None


def paired_ends(row):
    first, second = row["ends"]
    differences = {f"pair_{key}": np.log1p(max(0, first[key])) - np.log1p(max(0, second[key]))
                   for key in PAIRED}
    return ({**row, **first, **differences},
            {**row, **second, **{key: -v for key, v in differences.items()}})


def fit(rows, *, photometric=False):
    seeds = {"germinated", "not_germinated", "inconclusive"}
    tips = []
    for row in rows:
        if row["ref"] not in {"germinated", "not_germinated"}:
            continue
        positive_end = None
        if row["ref"] == "germinated":
            positive_end = annotated_end(row["note"], row)
            if positive_end is None:
                continue
        ends = paired_ends(row) if photometric else [{**row, **end} for end in row["ends"]]
        for index, end in enumerate(ends):
            label = "germinated" if index == positive_end else "not_germinated"
            tips.append({**end, "ref": label})
    model = dict(body=train(rows, BODY, seeds), tip=train(tips, TIP, {"germinated"}))
    if photometric:
        model.update(version=2, paired_tip=train(tips, PAIRED_TIP, {"germinated"}, ranked=True),
                     germinated_threshold=.35)
    return model


def probabilities(model, rows, fields):
    if not rows:
        return np.empty(0)
    values = matrix(rows, fields)
    if "knots" in model:
        values = quantile_ranks(values, model["knots"])
    design = design_matrix(values, model["center"], model["scale"], quadratic="knots" not in model)
    return logistic(design @ model["weights"])


def predict_scores(models, rows):
    if "paired_tip" in models:
        ends = [end for row in rows for end in paired_ends(row)]
    else:
        ends = [{**row, **end} for row in rows for end in row["ends"]]
    tip_scores = probabilities(models["tip"], ends, TIP).reshape(-1, 2)
    root = tip_scores.max(axis=1)
    if "paired_tip" in models:
        paired = probabilities(models["paired_tip"], ends, PAIRED_TIP).reshape(-1, 2)
        root = (root + paired.max(axis=1)) / 2
    if "contrast_rules" in models:
        from experiments.pilot_contrast import contrast_score
        weight = models["contrast_weight"]
        root = (1 - weight) * root + weight * contrast_score(models["contrast_rules"], rows)
    return probabilities(models["body"], rows, BODY), root
