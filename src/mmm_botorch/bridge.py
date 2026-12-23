import numpy as np
import pytensor
import pytensor.tensor as pt
import torch
import xarray as xr
from pymc_marketing.pytensor_utils import (
    SharedPosterior,
    extract_response_distribution,
)
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.utils import rewrite_graph
from pytensor.xtensor import as_xtensor
from torch.autograd.function import once_differentiable


class ResponseBridge:
    """Total media sales per posterior draw as a differentiable torch function.

    Maps weekly spend per channel in raw currency (`... x d`) to sales summed over
    the decision window and its carryover tail (`... x s`). `past_spend` holds the
    weeks before the window (`weeks x d`), in the model's channel order.

    Compiled once: `update` swaps in new draws and past spend. This is only valid
    while the model's channel and target scales stay the same.
    """

    def __init__(
        self,
        mmm,
        posterior: xr.Dataset,
        past_spend: np.ndarray,
        weeks: int,
    ):
        self.lags = mmm.adstock.l_max - 1
        self.n_channels = len(mmm.model.coords["channel"])
        self._draws = SharedPosterior()

        budget, past = pt.dvector("budget"), pt.dmatrix("past")
        window = pt.repeat(budget[None, :], weeks, axis=0)
        tail = pt.zeros((self.lags, self.n_channels), dtype="float64")
        spend = pt.concatenate([past, window, tail], axis=0)

        channel_data = mmm.model["channel_data"]
        contribution = extract_response_distribution(
            mmm.model,
            posterior,
            "channel_contribution",
            shared_posterior=self._draws,
        )
        contribution = graph_replace(
            contribution, {channel_data: as_xtensor(spend, dims=channel_data.dims)}
        )
        response = contribution.isel(date=slice(self.lags, None))
        response = response.sum(dim=("date", "channel")).transpose("sample").values
        response = response * float(mmm.model["target_scale"].get_value())
        response = rewrite_graph(response, include=("lower_xtensor", "canonicalize"))

        cotangent = pt.dvector("cotangent")
        gradient = pt.grad((response * cotangent).sum(), budget)
        self.forward_numpy = pytensor.function([budget, past], response)
        self.vjp_numpy = pytensor.function([budget, past, cotangent], gradient)
        self.update(posterior, past_spend)

    def update(self, posterior: xr.Dataset, past_spend: np.ndarray) -> None:
        past = np.ascontiguousarray(past_spend, dtype=np.float64)
        if past.ndim != 2 or past.shape[1] != self.n_channels or len(past) < self.lags:
            raise ValueError(
                f"past_spend needs {self.lags}+ weeks of {self.n_channels} channels"
            )
        self._draws.set_posterior(posterior)
        self.past = past[len(past) - self.lags :]
        self.n_draws = posterior.sizes["chain"] * posterior.sizes["draw"]

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return _Response.apply(X, self)


class _Response(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, bridge):
        if X.dtype != torch.float64:
            raise TypeError("the bridge requires float64 input")
        ctx.save_for_backward(X)
        ctx.bridge = bridge
        rows = X.detach().cpu().numpy().reshape(-1, bridge.n_channels)
        out = np.stack([bridge.forward_numpy(row, bridge.past) for row in rows])
        return torch.from_numpy(out).reshape(*X.shape[:-1], bridge.n_draws)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (X,) = ctx.saved_tensors
        bridge = ctx.bridge
        rows = X.detach().cpu().numpy().reshape(-1, bridge.n_channels)
        cotangents = grad_output.cpu().numpy().reshape(-1, bridge.n_draws)
        pairs = zip(rows, cotangents, strict=True)
        grad = np.stack([bridge.vjp_numpy(x, bridge.past, v) for x, v in pairs])
        return torch.from_numpy(grad).reshape(X.shape), None
