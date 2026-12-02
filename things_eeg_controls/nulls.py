"""Label-shuffle and sign-flip references for concept-level decoding."""
import numpy as np
from scipy.stats import ttest_1samp


def shuffled_null(decode, y, n_shuffle=40, seed=0, **kw):
    """Distribution of the decoding statistic under permuted labels.

    `decode(y) -> array` must run the full pipeline (including any max over
    windows) on the permuted labels. Returns an array of shape
    (n_shuffle, ...) matching the statistic's shape.
    """
    rng = np.random.default_rng(seed)
    return np.array([decode(y[rng.permutation(len(y))], **kw)
                     for _ in range(n_shuffle)])


def permutation_p(observed, null, tail="upper"):
    """Empirical p with the +1 correction. tail in {upper, lower, two}."""
    null = np.asarray(null, float)
    if tail == "upper":
        return (1 + int((null >= observed).sum())) / (1 + len(null))
    if tail == "lower":
        return (1 + int((null <= observed).sum())) / (1 + len(null))
    return (1 + int((np.abs(null) >= abs(observed)).sum())) / (1 + len(null))


def _cluster_lengths(t, thr=2.262, sign=+1):
    hit = (t > thr) if sign > 0 else (-t > thr)
    out, cur = [], 0
    for v in hit:
        if v: cur += 1
        elif cur: out.append(cur); cur = 0
    if cur: out.append(cur)
    return out


def cluster_mass_test(curves, null_curves=None, n_perm=4096, seed=0, thr_pct=95):
    """Compare the group curve to a cluster reference.

    With supplied group-level shuffled curves, use the maximum positive
    cluster mass above window-wise null percentiles. Without those curves,
    use subject sign flips and return positive and negative cluster lengths
    separately. The historical length analysis uses |t| > 2.262, the two-sided
    5% threshold for ten participants, and its Monte Carlo exceedance fraction.
    """
    curves = np.asarray(curves, float)
    n_sub, n_win = curves.shape
    obs = curves.mean(0)
    rng = np.random.default_rng(seed)
    if null_curves is not None:
        null_curves = np.asarray(null_curves, float)
        thr = np.percentile(null_curves, thr_pct, axis=0)
    else:
        thr = np.full(n_win, np.nan)

    def mass(c):
        cur = best = 0.0
        for i, v in enumerate(c):
            cur = cur + v - thr[i] if v > thr[i] else 0.0
            best = max(best, cur)
        return best

    if null_curves is not None:
        obs_mass = mass(obs)
        null_mass = np.array([mass(null_curves[j]) for j in range(len(null_curves))])
        p = (1 + int((null_mass >= obs_mass).sum())) / (1 + len(null_mass))
        return {"mass": obs_mass, "p": float(p), "direction": "positive",
                "thr": thr, "null_mass": null_mass}

    t_true = ttest_1samp(curves, 0, axis=0).statistic
    out = {}
    for sign, name in [(+1, "positive"), (-1, "negative")]:
        obs_len = max(_cluster_lengths(t_true, sign=sign), default=0)
        if obs_len == 0:
            out[name] = {"cluster_len": 0, "p": 1.0}
            continue
        nm = [max(_cluster_lengths(
            ttest_1samp(curves * rng.choice([-1, 1], (n_sub, 1)), 0, axis=0).statistic,
            sign=sign), default=0) for _ in range(n_perm)]
        out[name] = {"cluster_len": int(obs_len),
                     "p": float((np.array(nm) >= obs_len).mean())}
    return out
