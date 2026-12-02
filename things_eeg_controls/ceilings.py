"""Split-half rating reliability and image-based target recoverability."""
import numpy as np
from scipy.stats import spearmanr


def spearman_brown(r):
    """Step-up a half-sample correlation to the full-sample estimate."""
    r = np.asarray(r, float)
    return np.divide(2 * r, 1 + r, out=np.full_like(r, np.nan), where=r > -0.99)


def reliability_ceiling(trials, group_ids, n_draw=20, residualize_on=None, seed=0,
                        *, legacy_overlapping_halves=True):
    """Split-half reliability of a per-group mean rating, and of its residual.

    `trials` is a 1-D array of ratings; `group_ids` the concept each belongs to.
    Raters within each group are split in half, each half averaged, and the two
    halves correlated across groups. `residualize_on` (n_groups, k) optionally
    projects out nuisance regressors from each half before correlating, which is
    the reliability of what is left after that control.

    The compatibility default uses the original independent permutations for
    the two halves and allows overlap. Pass legacy_overlapping_halves=False
    for a disjoint split within each group (the public CAGEval default).
    Returns (raw_reliability, residual_reliability_or_nan).
    """
    trials = np.asarray(trials, float)
    gid = np.asarray(group_ids)
    groups = sorted(set(gid.tolist()))
    by = {g: trials[gid == g] for g in groups}
    if any(len(values) < 2 for values in by.values()):
        raise ValueError("Each group needs at least two trials for a split-half estimate.")
    rng = np.random.default_rng(seed)
    raw, res = [], []
    for _ in range(n_draw):
        permutations = {g: rng.permutation(len(by[g])) for g in groups}
        h1 = np.array([by[g][permutations[g][:len(by[g]) // 2]].mean() for g in groups])
        if legacy_overlapping_halves:
            permutations = {g: rng.permutation(len(by[g])) for g in groups}
        h2 = np.array([by[g][permutations[g][len(by[g]) // 2:]].mean() for g in groups])
        raw.append(spearmanr(h1, h2).correlation)
        if residualize_on is not None:
            C = np.asarray(residualize_on, float)
            a1, a2 = h1 - h1.mean(), h2 - h2.mean()
            B1, *_ = np.linalg.lstsq(C, a1, rcond=None)
            B2, *_ = np.linalg.lstsq(C, a2, rcond=None)
            res.append(spearmanr(a1 - C @ B1, a2 - C @ B2).correlation)
    return (float(np.nanmean(spearman_brown(raw))),
            float(np.nanmean(spearman_brown(res))) if res else float("nan"))


def model_ceiling(features, target, groups, cv=None, alpha_grid=(1e2, 1e3, 1e4)):
    """Compute cross-validated Spearman scores for a given representation.

    This historical helper standardises features across concepts and fits a
    ridge decoder using the supplied scikit-learn splitter (default: GroupKFold).
    The resulting score measures recoverability with this representation.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    features = np.asarray(features, float)
    target = np.asarray(target, float)
    F = (features - features.mean(0)) / (features.std(0) + 1e-6)
    splitter = cv if cv is not None else GroupKFold(5)
    pred = np.zeros_like(target)
    for tr, te in splitter.split(F, target, groups):
        pred[te] = RidgeCV(alphas=alpha_grid).fit(F[tr], target[tr]).predict(F[te])
    return [spearmanr(pred[:, k], target[:, k]).correlation
            for k in range(target.shape[1])]
