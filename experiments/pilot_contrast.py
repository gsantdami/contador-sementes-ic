"""Calibração da evidência de radícula usando as duas pontas da semente."""
import numpy as np

FEATURES = ("ridge_tip", "contrast_tip", "red_tip", "green_tip", "ridge_shaft",
            "contrast_shaft", "light7", "light10", "red_contrast_5", "red_contrast_9",
            "yellow_contrast_9", "root8", "ridge6")


def descriptors(rows):
    return np.array([[max(end[key] for end in row["ends"]) for key in FEATURES]
                     for row in rows], dtype=float).reshape(-1, len(FEATURES))


def fit_contrast(rows):
    rows = [r for r in rows if r["ref"] in {"germinated", "not_germinated"}]
    x = descriptors(rows)
    y = np.array([r["ref"] == "germinated" for r in rows])
    if not y.any() or y.all():
        raise ValueError("Calibração requer as duas classes.")
    thresholds = np.quantile(x, np.linspace(.1, .99, 16), axis=0)
    masks = (x[:, None, :] > thresholds).reshape(len(rows), -1).T.astype(float)
    weights = np.where(y, .5 / y.sum(), .5 / (~y).sum())
    rules = []
    for _ in range(32):
        # Peso de exemplos mal classificados cresce na próxima iteração.
        errors = masks @ (weights * (1 - 2*y)) + weights[y].sum()
        idx = int(np.minimum(errors, 1-errors).argmin())
        sign = 1 if errors[idx] <= .5 else -1
        error = np.clip(min(errors[idx], 1-errors[idx]), 1e-6, .5)
        alpha = .25 * np.log((1-error)/error) * sign
        if abs(alpha) < 1e-8:
            break
        q, feature = divmod(idx, len(FEATURES))
        rules.append([feature, float(thresholds[q, feature]), float(alpha)])
        weights *= np.exp(-alpha * (2*masks[idx]-1) * (2*y.astype(float)-1))
        weights /= weights.sum()
    return rules


def contrast_score(rules, rows):
    x = descriptors(rows)
    score = np.zeros(len(rows))
    for feature, threshold, alpha in rules:
        score += alpha * np.where(x[:, feature] > threshold, 1., -1.)
    return 1/(1+np.exp(-2*score))
