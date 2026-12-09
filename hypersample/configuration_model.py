import numpy as np
import xgi

from .shuffle import sample
from .stub_matching import bipartite_havel_hakimi

__all__ = ["hypergraph_configuration_model"]


def hypergraph_configuration_model(
    d: dict | list | np.ndarray | xgi.Hypergraph,
    s: dict | list | np.ndarray = None,
    nsamples: int = 1,
    burnin_steps: int = None,
    gap: int = None,
) -> xgi.Hypergraph | list[xgi.Hypergraph]:
    """Generate a configuration model from an empirical
    hypergraph or a degree, edge size sequence pair

    Parameters
    ----------
    d : dict | list | np.ndarray | xgi.Hypergraph
        The degree sequence OR an empirical hypergraph
    s : dict | list | np.ndarray, optional
        The edge size sequence. If a hypergraph is in
        arg 1, this should be None. By default None
    nsamples : int, optional
        Number of samples to return, by default 1
    burnin_steps : int, optional
        The number of burn-in steps. Defaults to the heuristic
        of 100*|E| with the default value of None
    gap : int, optional
        The number of sampling gap steps. Defaults
        to the heuristic value of 30*|E| with the
        default value of None

    Returns
    -------
    xgi.Hypergraph | list[xgi.Hypergraph]
        The hypergraph configuration model samples.

    Raises
    ------
    TypeError
        If invalid input args.
    """
    if isinstance(d, xgi.Hypergraph):
        H = d.copy()
    elif (
        isinstance(d, (list, dict, np.ndarray))
        and s is not None
        and isinstance(s, (list, dict, np.ndarray))
    ):
        H = bipartite_havel_hakimi(d, s)
    else:
        raise TypeError("Invalid input arguments!")

    return sample(H, nsamples=nsamples, burnin_steps=burnin_steps, gap=gap)
