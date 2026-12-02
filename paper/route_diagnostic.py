"""Compute plug-in and fold-fitted route energies on archived EEG2 data (Fig. S1)."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

from archived_inputs import REPLICATION, folds_for, load_inputs, z
from run_fusion import atomic_json


def energies(x_train, y_train, q_train, x_eval, y_eval, q_eval):
    """Use training moments and category coefficients to evaluate the two routes."""
    x = z(x_train)
    regularized = (x.T @ x + 1000 * np.eye(x.shape[1])) / len(x)
    metric = np.linalg.cholesky(np.linalg.inv(regularized)).T
    beta = np.linalg.lstsq(q_train, y_train, rcond=None)[0]
    category = q_eval @ beta
    residual = y_eval - category
    c = metric @ (category @ x_eval / len(x_eval))
    u = metric @ (residual @ x_eval / len(x_eval))
    dc, du = c @ c, u @ u
    cosine = c @ u / np.sqrt(dc * du) if min(dc, du) > 1e-12 else 0.0
    return np.array([dc, du, cosine, np.var(residual)])


def diagnostic(x, y, q, folds):
    full = energies(x, y, q, z(x), y, q)
    held = []
    prediction = np.empty_like(y)
    for tr, te in folds:
        test = (x[te] - x[tr].mean(0)) / x[tr].std(0)
        held.append(energies(x[tr], y[tr], q[tr], test, y[te], q[te]))
        prediction[te] = Ridge(alpha=1000).fit(z(x[tr]), y[tr]).predict(test)
    dc, du, cosine, var_u = full
    dc_cf, du_cf, cosine_cf, _ = np.mean(held, axis=0)
    return {"D_c": dc, "D_u": du, "lambda": cosine, "D_c_cf": dc_cf,
            "D_u_cf": du_cf, "lambda_cf": cosine_cf, "var_u": var_u,
            "predicted": dc+du+2*cosine*np.sqrt(dc*du),
            "predicted_cf": dc_cf+du_cf+2*cosine_cf*np.sqrt(dc_cf*du_cf),
            "cv": pearsonr(prediction, y).statistic**2}


def run(root, subjects):
    categories, _, _, _, eeg = load_inputs(root, subjects)
    q = categories - categories.mean(0)
    _, folds = folds_for(len(q))
    rng = np.random.default_rng(1000)
    category = q @ rng.normal(size=q.shape[1])
    category = (category - category.mean()) / (category.std() + 1e-12)
    noise = rng.normal(size=len(q))
    noise = (noise - noise.mean()) / (noise.std() + 1e-12)
    u = noise - q @ np.linalg.lstsq(q, noise, rcond=None)[0]
    u = (u - u.mean()) / (u.std() + 1e-12)
    direction = np.random.default_rng(77).normal(size=315)
    direction /= np.linalg.norm(direction) + 1e-12
    rows = []
    for a in (0.0, 0.3, 0.6, 1.0):
        for b in (0.5, 1.0):
            y = a * category + b * u
            for gamma in (0.0, 0.5):
                for subject, block in eeg.items():
                    x = block[:, 1] + gamma * np.outer(u, direction)
                    rows.append(dict(a=a, b=b, gamma=gamma, subject=subject,
                                     **diagnostic(x, y, q, folds)))
    columns = {k: np.array([row[k] for row in rows]) for k in rows[0] if k != "subject"}
    zero = columns["gamma"] == 0
    summary = {}
    for original, label in [("D_u", "D_u_plugin"), ("D_u_cf", "D_u_cf"),
                            ("cv", "cv"), ("predicted", "predicted"), ("predicted_cf", "predicted_cf")]:
        summary[f"gamma0_{label}_mean"] = float(columns[original][zero].mean())
    for angle, estimate, label in [("lambda", "predicted", "plugin"),
                                   ("lambda_cf", "predicted_cf", "cf")]:
        summary[f"lambda_{label}_abs_mean"] = float(np.abs(columns[angle]).mean())
        summary[f"corr_cv_{label}"] = float(np.corrcoef(columns["cv"], columns[estimate])[0, 1])
    summary["n_rows"] = len(rows)
    return {"rows": rows, "summary": summary, "n_sub": subjects, "window": 210}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPLICATION)
    parser.add_argument("--subjects", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.subjects)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
