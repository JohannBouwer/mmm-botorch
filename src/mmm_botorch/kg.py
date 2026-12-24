"""Knowledge gradient (KG) on the MMM's own posterior draws, without a GP.

KG asks: if I spend x, see the sales and update, how much better is my next decision?
That needs two different quantities at any budget split:

    observed   sales in the window, baseline included, carryover tail excluded
    objective  media sales in the window plus the carryover tail

Model inputs are `[free shares..., kind]`. The last channel gets the remaining share.
`kind` says which quantity is meant, in the way multi-fidelity KG uses a fidelity.
"""

import numpy as np
import torch
import xarray as xr
from botorch.models.model import Model
from botorch.posteriors.ensemble import EnsemblePosterior
from botorch.sampling.base import MCSampler
from torch import Tensor

OBSERVED, OBJECTIVE = 0.0, 1.0


def with_kind(shares: np.ndarray, kind: float) -> Tensor:
    """Turn `... x d` shares into model inputs of the given kind."""
    free = torch.from_numpy(np.array(shares[..., :-1], dtype=np.float64))
    return torch.cat([free, torch.full_like(free[..., :1], kind)], dim=-1)


class DrawResponse:
    """Both quantities for every posterior draw, in pure torch.

    Same maths as `ResponseBridge`, which does not give the observed sales. Only valid
    for geometric adstock, logistic saturation, a constant baseline and spend scaled by
    the weekly budget.
    """

    def __init__(
        self,
        posterior: xr.Dataset,
        past_spend: np.ndarray,
        weeks: int,
        weekly_budget: float,
        l_max: int,
    ):
        stacked = posterior.stack(sample=("chain", "draw"))

        def draws(name):
            values = stacked[name].transpose("sample", ...).values
            return torch.tensor(np.array(values), dtype=torch.float64)

        self.lam = draws("saturation_lam")
        self.beta = draws("saturation_beta")
        self.intercept = draws("intercept_contribution")
        self.noise_sd = draws("y_sigma") * weeks**0.5  # of sales summed over the window
        self.weeks = weeks
        self.n_draws, d = self.lam.shape
        lags = l_max - 1
        weights = draws("adstock_alpha")[:, None, :] ** torch.arange(l_max)[:, None]
        weights = weights / weights.sum(dim=1, keepdim=True)
        past = torch.tensor(past_spend[-lags:] / weekly_budget, dtype=torch.float64)
        # carried[draw, week, channel] = fixed + slope * share
        self.fixed = torch.zeros(self.n_draws, weeks + lags, d, dtype=torch.float64)
        self.slope = torch.zeros_like(self.fixed)
        for week in range(weeks + lags):
            for lag in range(l_max):
                source = week - lag
                if source < 0:
                    self.fixed[:, week] += weights[:, lag] * past[lags + source]
                elif source < weeks:
                    self.slope[:, week] += weights[:, lag]

    def __call__(self, X: Tensor) -> Tensor:
        """`... x d` model inputs to `... x n_draws`, in units of sales_scale."""
        free, kind = X[..., :-1], X[..., -1:]
        shares = torch.cat([free, 1 - free.sum(-1, keepdim=True)], dim=-1)
        carried = self.fixed + self.slope * shares[..., None, None, :]
        media = self.beta[:, None] * torch.tanh(self.lam[:, None] * carried / 2)
        weekly = media.sum(-1)
        observed = weekly[..., : self.weeks].sum(-1) + self.weeks * self.intercept
        return torch.where(kind == OBJECTIVE, weekly.sum(-1), observed)


class ReweightedDraws(Model):
    """A fantasy reweights the MMM's draws by the likelihood of the imagined sales.

    This is Bayes' rule on the draws, so it needs no Gaussian assumption. It is rough
    when few draws keep any weight, see `effective_draws`.
    """

    num_outputs = 1

    def __init__(self, response: DrawResponse, log_weights: Tensor | None = None):
        super().__init__()
        self.response = response
        self.log_weights = log_weights

    @property
    def batch_shape(self):
        return torch.Size() if self.log_weights is None else self.log_weights.shape[:-1]

    @property
    def effective_draws(self) -> Tensor:
        return 1 / self.log_weights.softmax(-1).square().sum(-1)

    def posterior(self, X, output_indices=None, observation_noise=False, **kwargs):
        values = self.response(X).transpose(-1, -2).unsqueeze(-1)
        if self.log_weights is None:
            return EnsemblePosterior(values)
        batch = torch.broadcast_shapes(values.shape[:-3], self.batch_shape)
        values = values.expand(*batch, *values.shape[-3:])
        return EnsemblePosterior(values, weights=self.log_weights.softmax(-1))

    def condition_on_sales(self, X: Tensor, sales: Tensor) -> "ReweightedDraws":
        """`X`: `b x q x d`; `sales`: `n x b x q` observed window sales."""
        sd = self.response.noise_sd
        z = (sales[..., None] - self.response(X)) / sd
        return ReweightedDraws(self.response, (-0.5 * z**2 - sd.log()).sum(-2))

    def fantasize(self, X, sampler, observation_noise=None, **kwargs):
        # The same uniforms and normals for every X, so candidates compare fairly.
        n, q = sampler.sample_shape[0], X.shape[-2]
        engine = torch.quasirandom.SobolEngine(1 + q, scramble=True, seed=0)
        u = engine.draw(n, dtype=torch.float64).clamp(1e-9, 1 - 1e-9)
        picks = (u[:, 0] * self.response.n_draws).long()
        noise = torch.special.ndtri(u[:, 1:]) * self.response.noise_sd[picks][:, None]
        sales = self.response(X)[..., picks].movedim(-1, 0)
        noise = noise.reshape(n, *[1] * (X.dim() - 2), q)
        return self.condition_on_sales(X, sales + noise)


def kg_on_grid(
    model: ReweightedDraws, tests: Tensor, decisions: Tensor, sampler: MCSampler
) -> Tensor:
    """KG of each test, with the best next decision taken from `decisions`.

    `tests` are OBSERVED inputs and `decisions` OBJECTIVE inputs. Gains are measured
    against today's best decision, which leaves KG unchanged on average but removes the
    noise from sales moving the whole curve up or down.
    """
    with torch.no_grad():
        values = model.response(decisions)
        today = values.mean(-1).argmax()
        gains = []
        for x in tests:
            weights = model.fantasize(x[None, None], sampler).log_weights[:, 0]
            means = weights.softmax(-1) @ values.T
            gains.append((means.amax(-1) - means[:, today]).mean())
        return torch.stack(gains)
