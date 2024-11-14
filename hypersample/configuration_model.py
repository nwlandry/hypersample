import numpy as np
import xgi

from .shuffle import sample
from .stub_matching import smart_stub_matching

__all__ = ["hypergraph_configuration_model"]


def hypergraph_configuration_model(
    k, s=None, nsamples=1, burnin_steps=None, gap=None, shuffle_all=False
):
    if isinstance(k, xgi.Hypergraph):
        H = k.copy()
    elif (
        isinstance(k, (list, dict, np.ndarray))
        and s is not None
        and isinstance(s, (list, dict, np.array))
    ):
        H = smart_stub_matching(k, s)
        argtype = "sequences"
    else:
        raise TypeError("Invalid input arguments!")

    return sample(
        H,
        nsamples=nsamples,
        burnin_steps=burnin_steps,
        gap=gap,
        shuffle_all=shuffle_all,
    )
