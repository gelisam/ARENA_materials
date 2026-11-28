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

# %% Skipping everything which isn't needed for section 4

cfg = HookedTransformerConfig(
    d_model=768,
    d_head=64,
    n_heads=12,
    n_layers=2,
    n_ctx=2048,
    d_vocab=50278,
    attention_dir="causal",
    attn_only=True,  # defaults to False
    tokenizer_name="EleutherAI/gpt-neox-20b",
    seed=398,
    use_attn_result=True,
    normalization_type=None,  # defaults to "LN", i.e. layernorm with weights & biases
    positional_embedding_type="shortformer",
    device=device,
)

# %%

from huggingface_hub import hf_hub_download

REPO_ID = "arena-education/attn_only_2L_half"
FILENAME = "attn_only_2L_half.pth"

weights_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)

# %%

model = HookedTransformer(cfg)
pretrained_weights = t.load(weights_path, map_location=device, weights_only=True)
model.load_state_dict(pretrained_weights)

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

# %%

# Q: Why do we expect $W_{E}W^{1.4}_{OV}W_U$ to have high values in the diagonal
#    and low values everywhere else?
# A: Because the head is looking at the V from the attended position and
#    returning it as-is, so we expect an identity transformation.

# %%

head_index = 4
layer = 1

# YOUR CODE HERE - complete the `full_OV_circuit` object
wE = model.embed.W_E  # d_vocab d_model
wV = model.blocks[1].attn.W_V[4]  # d_model d_head
wO = model.blocks[1].attn.W_O[4]  # d_head d_model
wU = model.unembed.W_U  # d_model d_vocab

wOV = FactoredMatrix(wV, wO)  # d_model d_model
full_OV_circuit  = wE @ wOV @ wU  # d_vocab d_vocab

tests.test_full_OV_circuit(full_OV_circuit, model, layer, head_index)

# %%

indices = t.randint(0, model.cfg.d_vocab, (200,))
full_OV_circuit_sample = full_OV_circuit[indices, indices].AB

imshow(
    full_OV_circuit_sample,
    labels={"x": "Logits on output token", "y": "Input token"},
    title="Full OV circuit for copying head",
    width=700,
    height=600,
)

# %%

def top_1_acc(full_OV_circuit: FactoredMatrix, batch_size: int = 1000) -> float:
    """
    Return the fraction of the time that the maximum value is on the circuit diagonal.
    """
    d_vocab, _ = full_OV_circuit.shape
    numer = 0.0
    denom = 0.0
    for i in range(0, d_vocab, batch_size):
        next_i = min(i + batch_size, d_vocab)
        ix = t.arange(i,next_i)
        numer += (full_OV_circuit[i:next_i].AB.argmax(dim=1) == ix).sum().item()
        denom += next_i - i
    return (numer / denom)


tests.test_top_1_acc(top_1_acc)

print(f"Fraction of time that the best logit is on diagonal: {top_1_acc(full_OV_circuit):.4f}")

# %%

# Q: Question - why might the model want to split the circuit across two heads?
# A: Because dropout will drop one of the two heads sometimes, so it's good to
#    have a backup.

# %%

wE = model.embed.W_E  # d_vocab d_model
wV4 = model.blocks[1].attn.W_V[4]  # d_model d_head
wO4 = model.blocks[1].attn.W_O[4]  # d_head d_model
wV10 = model.blocks[1].attn.W_V[10]  # d_model d_head
wO10 = model.blocks[1].attn.W_O[10]  # d_head d_model
wU = model.unembed.W_U  # d_model d_vocab

wOV4 = FactoredMatrix(wV4, wO4)  # d_model d_model
wOV10 = FactoredMatrix(wV10, wO10)  # d_model d_model
#double_full_OV_circuit  = wE @ (wOV4 + wOV10) @ wU  # d_vocab d_vocab
#double_full_OV_circuit  = wE @ wOV4 @ wU + wE @ wOV10 @ wU  # d_vocab d_vocab
full_OV_circuit4 = wE @ wOV4 @ wU  # d_vocab d_vocab
full_OV_circuit10 = wE @ wOV10 @ wU  # d_vocab d_vocab

def double_top_1_acc(full_OV_circuit4: FactoredMatrix, full_OV_circuit10: FactoredMatrix, batch_size: int = 1000) -> float:
    """
    Return the fraction of the time that the maximum value is on the circuit diagonal.
    """
    d_vocab, _ = full_OV_circuit.shape
    numer = 0.0
    denom = 0.0
    for i in range(0, d_vocab, batch_size):
        next_i = min(i + batch_size, d_vocab)
        ix = t.arange(i,next_i)
        full_OV_circuit_slice = full_OV_circuit4[i:next_i].AB + full_OV_circuit10[i:next_i].AB
        numer += (full_OV_circuit_slice.argmax(dim=1) == ix).sum().item()
        denom += next_i - i
    return (numer / denom)

# YOUR CODE HERE - compute the effective OV circuit, and run `top_1_acc` on it
print(f"Fraction of time that the best logit is on diagonal: {double_top_1_acc(full_OV_circuit4, full_OV_circuit10):.4f}")