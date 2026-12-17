"""Pure-numpy streaming TCN heads for the RK3588 board runtime."""
import math

import numpy as np


def gelu(x):
    erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


class NumpyHead:
    def __init__(self, weights):
        self.w0 = weights["0.weight"][:, :, 0].astype(np.float32)
        self.b0 = weights["0.bias"].astype(np.float32)
        self.layers = []
        for key, dilation in ((2, 1), (6, 2), (10, 4), (14, 8)):
            self.layers.append((
                weights[f"{key}.weight"].astype(np.float32),
                weights[f"{key}.bias"].astype(np.float32),
                dilation,
            ))
        self.w_out = weights["17.weight"][:, :, 0].astype(np.float32)
        self.b_out = weights["17.bias"].astype(np.float32)
        self.histories = [np.zeros((256, 2 * dilation), np.float32) for _, _, dilation in self.layers]

    def step(self, feature):
        x = np.asarray(feature, dtype=np.float32)
        h = self.w0 @ x + self.b0
        for index, (weight, bias, dilation) in enumerate(self.layers):
            history = self.histories[index]
            out = weight[:, :, 0] @ history[:, 0] + weight[:, :, 1] @ history[:, dilation] + weight[:, :, 2] @ h + bias
            self.histories[index] = np.concatenate([history[:, 1:], h[:, None]], axis=1)
            h = gelu(out).astype(np.float32)
        logit = float((self.w_out @ h + self.b_out).reshape(-1)[0])
        return float(1.0 / (1.0 + math.exp(-logit)))
