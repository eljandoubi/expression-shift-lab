"""Small one-hidden-layer network on cis dosages, tuned by inner cross-validation."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from expression_shift.linear import Fit, mean_fit

HIDDEN = 16
WEIGHT_DECAYS = (0.1, 1.0)
EPOCHS = 100
LEARNING_RATE = 1e-2
INNER_USED = 3


def _train(x_train, z_train, x_eval, weight_decay: float, epochs: int, seed: int):
    """Full-batch AdamW on standardised targets; predictions on x_eval per epoch."""
    torch.manual_seed(seed)
    width = x_train.shape[1]
    net = nn.Sequential(nn.Linear(width, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
    optimiser = torch.optim.AdamW(
        net.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay
    )
    x, z, held = (torch.from_numpy(a) for a in (x_train, z_train, x_eval))
    curve = np.empty((epochs, len(x_eval)))
    for epoch in range(epochs):
        optimiser.zero_grad()
        loss = ((net(x)[:, 0] - z) ** 2).mean()
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            curve[epoch] = net(held)[:, 0].numpy()
    return curve


def mlp_fit(x_train, y_train, x_test, pairs, seed: int) -> Fit:
    """Fit the network with weight decay and epoch count chosen on inner folds."""
    torch.set_num_threads(1)
    if x_train.shape[1] == 0 or np.ptp(y_train) == 0:
        return mean_fit(y_train, len(x_test))
    ybar, sd = float(np.mean(y_train)), float(np.std(y_train))
    z = ((np.asarray(y_train) - ybar) / sd).astype(np.float32)
    inner = pairs[:INNER_USED]
    sse = np.zeros((len(WEIGHT_DECAYS), EPOCHS))
    for w, decay in enumerate(WEIGHT_DECAYS):
        for k, (train, val) in enumerate(inner):
            curve = _train(
                x_train[train], z[train], x_train[val], decay, EPOCHS, seed + k
            )
            sse[w] += ((z[val][None, :] - curve) ** 2).sum(axis=1)
    w, epoch = np.unravel_index(np.argmin(sse), sse.shape)
    baseline = sum(((z[val] - z[train].mean()) ** 2).sum() for train, val in inner)
    final = _train(x_train, z, x_test, WEIGHT_DECAYS[w], int(epoch) + 1, seed)[-1]
    return Fit(ybar + sd * final, float(1 - sse[w, epoch] / baseline), x_train.shape[1])
