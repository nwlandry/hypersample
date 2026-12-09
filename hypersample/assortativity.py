from itertools import combinations

import numpy as np
import xgi


class Assortativity:
    """Class for calculating and tracking degree assortativity in a hypergraph.

    This class computes the degree assortativity coefficient for hypergraphs,
    defined as the Pearson correlation coefficient of the degrees at either ends
    of edges. It efficiently tracks the assortativity and provides methods to
    update it during edge shuffling operations.

    Attributes
    ----------
    _degree : dict[int, int]
        Dictionary mapping node IDs to their degrees.
    _mean_degree : float
        Mean degree across all node-edge connections.
    _numerator : float
        Numerator of the degree assortativity formula.
    _denominator : float
        Denominator of the degree assortativity formula.
    _num_pairs : int
        Number of node pairs considered in assortativity calculation.
    """

    def __init__(self, H: xgi.Hypergraph | None = None) -> None:
        """Initialize assortativity metrics for a hypergraph.

        Parameters
        ----------
        H : xgi.Hypergraph, optional
            Hypergraph for which to calculate assortativity metrics. If not provided,
            internal variables will be initialized to a default value of 0.
        """
        if H:
            self._degree = k = H.degree()
            edges = H.edges.members(dtype=dict)

            edge_degrees = [
                k[n]
                for e in H.edges
                for ids in combinations(edges[e], 2)
                if ids[0] != ids[1]
                for n in ids
            ]
            self._mean_degree = d = np.mean(edge_degrees)

            k1k2 = [
                (k[n1] - d) * (k[n2] - d)
                for e in H.edges
                for n1, n2 in combinations(edges[e], 2)
                if n1 != n2
            ]
            self._numerator = np.mean(k1k2).item()
            self._denominator = np.var(edge_degrees).item()
            self._num_pairs = len(k1k2)
        else:
            self._degree = {}
            self._mean_degree = 0
            self._numerator = 0
            self._denominator = 0
            self._num_pairs = 0

    def get(self) -> float:
        """Get the assortativity coefficient.

        Returns
        -------
        float
            The assortativity coefficient, computed as the ratio of the numerator
            to the denominator.
        """
        return self._numerator / self._denominator

    def update(
        self,
        e1new: list[int],
        e2new: list[int | str],
        e1: list[int | str],
        e2: list[int | str],
    ) -> None:
        """Update assortativity metrics after edge shuffle.

        Parameters
        ----------
        e1new : list[int]
            First new edge after shuffling.
        e2new : list[int]
            Second new edge after shuffling.
        e1 : list[int]
            First edge before shuffling.
        e2 : list[int]
            Second edge before shuffling.
        """
        d = self._mean_degree
        k = self._degree

        k1k2_e1 = np.sum(
            [(k[n1] - d) * (k[n2] - d) for n1, n2 in combinations(e1, 2)]
        ).item()
        k1k2_e2 = np.sum(
            [(k[n1] - d) * (k[n2] - d) for n1, n2 in combinations(e2, 2)]
        ).item()
        k1k2_e1new = np.sum(
            [(k[n1] - d) * (k[n2] - d) for n1, n2 in combinations(e1new, 2)]
        ).item()
        k1k2_e2new = np.sum(
            [(k[n1] - d) * (k[n2] - d) for n1, n2 in combinations(e2new, 2)]
        ).item()

        self._numerator += (
            (k1k2_e1new + k1k2_e2new) - (k1k2_e1 + k1k2_e2)
        ) / self._num_pairs

    def copy(self) -> "Assortativity":
        """Create a copy of this Assortativity object.

        Returns
        -------
        Assortativity
            A new Assortativity object with the same attributes as this one.
        """
        cp = self.__class__()
        cp._degree = dict(self._degree)
        cp._mean_degree = self._mean_degree
        cp._numerator = self._numerator
        cp._denominator = self._denominator
        cp._num_pairs = self._num_pairs
        return cp
