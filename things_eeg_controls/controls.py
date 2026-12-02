"""Category adjustment, nuisance feature removal and deterministic grouped folds."""
import numpy as np


def oof_residualize(y, categories):
    """Compute leave-one-concept-out category residuals and per-target predictive R².

    Inputs are aligned by concept. The historical protocol excludes concepts
    with zero memberships, centres the retained category design and targets
    globally, fits the slopes leaving each concept out, and standardises the
    resulting residuals. Returns residuals for retained rows, a mask over the
    original rows and a score for each target.
    """
    y = np.asarray(y, dtype=float)
    C = np.asarray(categories, dtype=float)
    valid = C.sum(1) > 0
    Cv = C[valid] - C[valid].mean(0)
    yv = y[valid] - y[valid].mean(0)
    n = len(yv)
    R = np.zeros_like(yv)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        B, *_ = np.linalg.lstsq(Cv[m], yv[m], rcond=None)
        R[i] = yv[i] - Cv[i] @ B
    tss = (yv ** 2).sum(0)
    oof_r2 = 1 - (R ** 2).sum(0) / (tss + 1e-12)
    R = (R - R.mean(0)) / (R.std(0) + 1e-12)
    return R, valid, oof_r2


def in_sample_residualize(y, categories):
    """Fit the category model on all rows with at least one membership.

    Return standardised residuals for those rows, their mask and in-sample R².
    """
    y = np.asarray(y, dtype=float); C = np.asarray(categories, dtype=float)
    valid = C.sum(1) > 0
    Cv = C[valid] - C[valid].mean(0); yv = y[valid] - y[valid].mean(0)
    B, *_ = np.linalg.lstsq(Cv, yv, rcond=None)
    R = yv - Cv @ B
    r2 = 1 - (R ** 2).sum(0) / ((yv ** 2).sum(0) + 1e-12)
    R = (R - R.mean(0)) / (R.std(0) + 1e-12)
    return R, valid, r2


def project_out_categories(X, categories, fit_idx=None, apply_idx=None):
    """Subtract the fitted category component on the requested rows.

    Estimate the slope from centred features and categories on `fit_idx`.
    Subtract that slope applied to the centred categories on `apply_idx`.
    Other rows keep their input values. Returns the resulting full feature
    matrix and the fraction of training feature energy explained by the fit.
    """
    X = np.asarray(X, dtype=float)
    C = np.asarray(categories, dtype=float)
    fit_idx = np.arange(len(X)) if fit_idx is None else np.asarray(fit_idx)
    apply_idx = np.arange(len(X)) if apply_idx is None else np.asarray(apply_idx)
    Cf = C[fit_idx] - C[fit_idx].mean(0)
    Xf = X[fit_idx] - X[fit_idx].mean(0)
    B, *_ = np.linalg.lstsq(Cf, Xf, rcond=None)
    removed = (Cf @ B) ** 2
    frac = float(removed.sum() / ((Xf ** 2).sum() + 1e-12))
    Xp = X.copy()
    Xp[apply_idx] = X[apply_idx] - (C[apply_idx] - C[fit_idx].mean(0)) @ B
    return Xp, frac


def chance_removed_fraction(categories, n_rows):
    """Historical rank/n reference for the supplied design in sample space.

    Pass a centred category matrix for the centred design's effective rank.
    This in-sample quantity does not measure the change in held-out prediction.
    """
    k = np.linalg.matrix_rank(np.asarray(categories, dtype=float))
    return k / float(n_rows)


def groupify(categories, *, legacy_label_offset=True):
    """Assign each concept the index of its first active category.

    The historical splitter began assigning unlabelled IDs at the number of
    observed primary categories. That offset can overlap existing category
    indices. Set legacy_label_offset=False for disjoint singleton IDs above
    the entire category index range.
    """
    C = np.asarray(categories, dtype=float)
    g = C.argmax(1).astype(int)
    none = C.sum(1) == 0
    if none.any():
        offset = len(np.unique(g[~none])) if legacy_label_offset else C.shape[1]
        g[none] = offset + np.arange(int(none.sum()))
    return g


def partition(groups, n_folds=5, seed=0):
    """Split unique group labels into seeded, balanced-count folds.

    All rows of a group stay together. Fold assignments do not depend on the
    scikit-learn version. Returns a list of (train indices, test indices).
    """
    groups = np.asarray(groups)
    if groups.ndim != 1:
        raise ValueError("groups must be one-dimensional")
    uniq = np.unique(groups)
    if not 2 <= n_folds <= len(uniq):
        raise ValueError("n_folds must be between 2 and the number of distinct groups")
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {g: int(order[i]) % n_folds for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(n_folds)]
