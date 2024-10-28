import xgi

from .stub_matching import fixed_stub_matching
from .shuffle import sample


def configuration_model(k, s=None, nsamples=1, burn_in_steps=None, sampling_gap=None):

    if isinstance(k, xgi.Hypergraph):
        H = k.copy()
        return sample(
            H, nsamples=nsamples, burn_in_steps=burn_in_steps, sampling_gap=sampling_gap
        )
    elif isinstance(k, (list, dict)) and s is not None and isinstance(s, (list, dict)):
        H = fixed_stub_matching(k, s)  # maybe a better way to do this
        argtype = "sequences"
    else:
        raise TypeError("Invalid input arguments!")

    # samples = shuffle_hypergraph()
