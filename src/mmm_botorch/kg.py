"""The value of learning: knowledge gradient (KG) on the MMM's own posterior draws.

KG asks: if I spend x, see the sales and update my beliefs, how much better is my next
decision? Updating here means reweighting the draws by how well each one predicted the
imagined sales. That is Bayes' rule on the draws, so it needs no Gaussian process.
"""

import torch
from torch import Tensor

from mmm_botorch.model import ProfitDraws


def learning_value(
    draws: ProfitDraws, tests: Tensor, decisions: Tensor, num_fantasies: int = 256
) -> Tensor:
    """Expected gain in weekly profit from seeing one week of sales, for each test.

    Afterwards the best plan is picked from `decisions`. Gains are measured against
    today's best decision, which leaves KG unchanged on average but removes the noise
    from sales moving the whole curve up or down.
    """
    # Imagined worlds: a draw that is true, and that week's noise. All tests get the
    # same ones, so they compare fairly.
    engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=0)
    u = engine.draw(num_fantasies, dtype=torch.float64).clamp(1e-9, 1 - 1e-9)
    true_draw = (u[:, 0] * draws.n_draws).long()
    noise = torch.special.ndtri(u[:, 1]) * draws.noise_sd[true_draw]

    profit = draws.profit(decisions)  # decisions x draws
    today = profit.mean(-1).argmax()
    gains = []
    for test in tests:
        expected = draws.sales(test)
        sales = expected[true_draw] + noise
        z = (sales[:, None] - expected) / draws.noise_sd
        weights = (-0.5 * z**2 - draws.noise_sd.log()).softmax(-1)
        updated = weights @ profit.T  # fantasies x decisions
        gains.append((updated.amax(-1) - updated[:, today]).mean())
    return torch.stack(gains)
