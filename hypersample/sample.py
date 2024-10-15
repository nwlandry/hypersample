import xgi

from .stub_matching import fixed_stub_matching

def configuration_model(k, s=None, samples=1):
    if isinstance(k, xgi.Hypergraph):
        H = k.copy()
        argtype = "hypergraph"
    elif isinstance(k, (list, dict)) and s is not None and isinstance(s, (list, dict)):
        H = fixed_stub_matching(k, s) # maybe a better way to do this
        argtype = "sequences"
    else:
        raise TypeError("Invalid input arguments!")
    
    # samples = shuffle_hypergraph()