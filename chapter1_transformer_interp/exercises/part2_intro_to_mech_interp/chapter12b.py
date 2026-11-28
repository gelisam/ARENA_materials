# %%

import arena_lib

exercises_dir, section_dir = arena_lib.setup("1.2")

# %%

import functools
from typing import Callable

import circuitsvis as cv
import einops
import numpy as np
import torch as t
import torch.nn as nn
from eindex import eindex
from IPython.display import display
from jaxtyping import Float, Int
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import (
    ActivationCache,
    FactoredMatrix,
    HookedTransformer,
    HookedTransformerConfig,
    utils,
)
from transformer_lens.hook_points import HookPoint

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

import part2_intro_to_mech_interp.tests as tests
from arena_lib.plot import hist, imshow
from arena_lib.circuits_vis import attention_patterns
from plotly_utils import plot_comp_scores, plot_logit_attribution, plot_loss_difference

# Saves computation time, since we don't need it for the contents of this notebook
t.set_grad_enabled(False)

MAIN = __name__ == "__main__"

# %%

A = t.randn(5, 2)
B = t.randn(2, 5)
AB = A @ B
AB_factor = FactoredMatrix(A, B)
print("Norms:")
print(AB.norm())
print(AB_factor.norm())

print(f"Right dim: {AB_factor.rdim}, Left dim: {AB_factor.ldim}, Hidden dim: {AB_factor.mdim}")

# %%

print("Eigenvalues:")
eigenvalues = t.linalg.eig(AB).eigenvalues
print(eigenvalues)
print(eigenvalues[eigenvalues.abs() > 0.01])
print(AB_factor.eigenvalues)

print("\nSingular Values:")
svd = t.linalg.svd(AB).S
print(svd)
print(svd[svd.abs() > 0.01])
print(AB_factor.S)

print("\nFull SVD:")
U, S, V = AB_factor.svd()
print(U)
print(S)
print(V)

# %%

# AB = U @ S @ V^T
print(AB)
squareS = S * t.eye(S.shape[0])
print(squareS)
print(U @ squareS @ V.t())

# %%

C = t.randn(5, 300)
ABC = AB @ C
ABC_factor = AB_factor @ C

print(f"Unfactored: shape={ABC.shape}, norm={ABC.norm()}")
print(f"Factored: shape={ABC_factor.shape}, norm={ABC_factor.norm()}")
print(f"\nRight dim: {ABC_factor.rdim}, Left dim: {ABC_factor.ldim}, Hidden dim: {ABC_factor.mdim}")

# %%

AB_unfactored = AB_factor.AB
t.testing.assert_close(AB_unfactored, AB)
print("passed")