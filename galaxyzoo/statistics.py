"""Numerical summaries shared by Galaxy Zoo experiments and benchmarks."""
import numpy as np


def mean_se(x):
    x = np.asarray(x)
    return x.mean(0), x.std(0, ddof=1)/np.sqrt(len(x)) if len(x) > 1 else np.zeros(x.shape[1:])
