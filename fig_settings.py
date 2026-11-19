# -*- coding: utf-8 -*-
"""
Created on Thu Mar  4 10:11:05 2021

@author: John Meluso
"""

import matplotlib as mpl
import matplotlib.pylab as pylab


def set_fonts(extra_params={}):
    params = {
        "font.family": "Serif",
        # "font.sans-serif": ["Tahoma", "DejaVu Sans", "Lucida Grande", "Verdana"],
        "mathtext.fontset": "cm",
        "legend.fontsize": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "figure.titlesize": 12,
        "font.size": 14,
    }
    for key, value in extra_params.items():
        params[key] = value
    pylab.rcParams.update(params)


dark_grey = "#333333"

palette = [
    "#3e505b",
    "#edad94",
    "#E5DADA",
    "#9BC1C6",
    "mediumseagreen",
    "mediumpurple",
    "indianred",
]

shapes = ["o", "s", "^", "D", "P", "X", "*"]
