import numpy as np
import pytensor
import pytensor.tensor as pt
import torch
import xarray as xr
from pymc_marketing.pytensor_utils import extract_response_distribution
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.utils import rewrite_graph
from pytensor.xtensor import as_xtensor
from torch.autograd.function import once_differentiable


class ResponseBridge:
    """Total media sales per posterior draw as a differentiable torch function.

    Maps weekly spend per channel in raw currency (`... x d`) to sales summed over
    the decision window and its carryover tail (`... x s`). `past_spend` holds the
    weeks before the window (`weeks x d`), in the model's channel order.
    """

    def __init__(
        self,
        mmm,
        posterior: xr.Dataset,
        past_spend: np.ndarray,
        weeks: int,
    ):
        l_max = mmm.adstock.l_max
        past = np.asarray(past_spend, dtype=np.float64)
        if past.ndim != 2 or len(past) < l_max - 1:
            raise ValueError(f"past_spend needs at least {l_max - 1} weeks")
        past = past[len(past) - (l_max - 1) :]
        self.n_channels = past.shape[1]
        if self.n_channels != len(mmm.model.coords["channel"]):
            raise ValueError("past_spend does not match the model's channels")

        budget = pt.dvector("budget")
        window = pt.repeat(budget[None, :], weeks, axis=0)
        tail = pt.zeros((l_max - 1, self.n_channels), dtype="float64")
        spend = pt.concatenate([pt.as_tensor(past), window, tail], axis=0)

        channel_data = mmm.model["channel_data"]
        contribution = extract_response_distribution(
            mmm.model, posterior, "channel_contribution"
        )
        contribution = graph_replace(
            contribution, {channel_data: as_xtensor(spend, dims=channel_data.dims)}
        )
        response = contribution.isel(date=slice(len(past), None))
        response = response.sum(dim=("date", "channel")).transpose("sample").values
        response = response * float(mmm.model["target_scale"].get_value())
        response = rewrite_graph(response, include=("lower_xtensor", "canonicalize"))

        cotangent = pt.dvector("cotangent")
        gradient = pt.grad((response * cotangent).sum(), budget)
        self.forward_numpy = pytensor.function([budget], response)
        self.vjp_numpy = pytensor.function([budget, cotangent], gradient)
        self.n_draws = len(self.forward_numpy(np.ones(self.n_channels)))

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
        out = np.stack([bridge.forward_numpy(row) for row in rows])
        return torch.from_numpy(out).reshape(*X.shape[:-1], bridge.n_draws)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (X,) = ctx.saved_tensors
        bridge = ctx.bridge
        rows = X.detach().cpu().numpy().reshape(-1, bridge.n_channels)
        cotangents = grad_output.cpu().numpy().reshape(-1, bridge.n_draws)
        pairs = zip(rows, cotangents, strict=True)
        grad = np.stack([bridge.vjp_numpy(x, v) for x, v in pairs])
        return torch.from_numpy(grad).reshape(X.shape), None
