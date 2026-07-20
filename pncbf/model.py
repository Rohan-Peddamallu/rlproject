"""Value network V(x) for the PNCBF (PNCBF_SPEC.md §5).

V lives on the 3-dim physical state x=(px,py,theta) — NOT the 8-dim policy obs.
Sign convention: POSITIVE = UNSAFE, so {V <= 0} is the safe set.

Architecture matches the paper exactly: 3 layers of 256 neurons, tanh activations,
linear scalar output (V is signed). Input is encoded as (px, py, sin(theta),
cos(theta)) rather than raw theta — raw theta has a +/-pi discontinuity that would
put a fake cliff in V and a garbage spike in grad V. tanh (not ReLU) so grad V is
smooth for the QP.
"""

import torch
import torch.nn as nn


class VNet(nn.Module):
    def __init__(self, hidden=256, n_hidden=3):
        super().__init__()
        layers = [nn.Linear(4, hidden), nn.Tanh()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, 1)]  # linear output, V is signed
        self.net = nn.Sequential(*layers)

    @staticmethod
    def encode(x):
        """(..., 3)=(px,py,theta) -> (..., 4)=(px,py,sin th,cos th)."""
        px, py, th = x[..., 0], x[..., 1], x[..., 2]
        return torch.stack([px, py, torch.sin(th), torch.cos(th)], dim=-1)

    def forward(self, x):
        """x: (..., 3). Returns V: (...,) scalar per state."""
        return self.net(self.encode(x)).squeeze(-1)

    def grad_x(self, x):
        """dV/d(px, py, theta) via autograd, chain-ruled through the sin/cos encoding.

        x: (..., 3). Returns (..., 3). Used by the CBF-QP (step 5).
        """
        x = x.detach().clone().requires_grad_(True)
        v = self.forward(x)
        (grad,) = torch.autograd.grad(v.sum(), x, create_graph=False)
        return grad
