"""Model-based gait selection. The planner only receives tried gaits and scores."""

import os
import numpy as np
from catbot import LOW, HIGH, NOMINAL


def load_model():
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from huggingface_hub import hf_hub_download

    checkpoint = os.getenv("TABPFN_MODEL") or hf_hub_download(
        "Prior-Labs/tabpfn_3_5", "tabpfn-v3.5-fast-20260909.safetensors"
    )
    torch.set_num_threads(4)
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V3_5_FAST,
        model_path=checkpoint,
        device="cpu",
        n_estimators=1,
        fit_mode="fit_with_cache",
        random_state=0,
    )


def candidates(seed, structured=False):
    rng = np.random.default_rng(seed)
    values = rng.uniform(LOW, HIGH, (128, len(NOMINAL)))
    values[:, [0, 3, 4]] = NOMINAL[[0, 3, 4]]
    values[:, 2] *= 0.55
    values[:, -1] *= 0.75
    grid = np.tile(NOMINAL, (8, 1))
    grid[:, -1] = np.arange(-4, 5)[np.arange(-4, 5) != 0] * 0.15
    if structured:
        # Three small compensations before optimizing all three controls.
        values[:3] = grid[[3, 2, 1]]
    return np.vstack((NOMINAL, values, grid))


def choose(method, pool, used, scores, model=None):
    if method == "grid" and used:
        return 128 + len(used)
    if method == "random" or len(used) < 4:
        return len(used)
    unseen = np.setdiff1d(np.arange(129), used)
    features = ((pool - LOW) / (HIGH - LOW))[:, [1, 2, 5]]
    x, query = features[used], features[unseen]
    if method == "gp":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern

        gp = GaussianProcessRegressor(
            kernel=Matern(0.4, nu=2.5), alpha=0.03, optimizer=None, normalize_y=True
        )
        mean, std = gp.fit(x, scores).predict(query, return_std=True)
        prediction = mean + 0.5 * std
    elif method == "tabpfn":
        prediction = model.fit(x, np.asarray(scores)).predict(query)
    else:
        raise ValueError(method)
    return int(unseen[np.argmax(prediction)])
