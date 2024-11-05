import numpy as np
import xgi

from .shuffle import sample
from .stub_matching import smart_stub_matching
from .utilities import gale_ryser, to_array

__all__ = ["hypergraph_configuration_model"]


def hypergraph_configuration_model(k, s=None, nsamples=1, burnin_steps=None, gap=None):
    if isinstance(k, xgi.Hypergraph):
        H = k.copy()
    elif (
        isinstance(k, (list, dict, np.ndarray))
        and s is not None
        and isinstance(s, (list, dict, np.array))
    ):
        k = to_array(k)
        s = to_array(s)

        if not np.allclose(k.sum(), s.sum()):
            raise Exception("The sum of degrees and the sum of sizes must be equal!")
        if not gale_ryser(k, s):
            raise Exception(
                "Input degree and size sequences must satisfy the Gale-Ryser criterion!"
            )
        H = smart_stub_matching(k, s)
        argtype = "sequences"
    else:
        raise TypeError("Invalid input arguments!")

    return sample(H, nsamples=nsamples, burnin_steps=burnin_steps, gap=gap)
