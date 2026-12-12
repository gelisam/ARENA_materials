# %%

import arena_lib

exercises_dir, section_dir = arena_lib.setup("1.3.3")

# %%

import matplotlib.pyplot as plt
import gc
import itertools
import os
import random
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypeAlias

import circuitsvis as cv
import einops
import pandas as pd
import plotly.express as px
import requests
import torch as t
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from IPython.display import HTML, IFrame, display
from jaxtyping import Float, Int, Real
from openai import OpenAI
from rich import print as rprint
from rich.table import Table
from sae_lens import (
    SAE,
    ActivationsStore,
    GatedTrainingSAEConfig,
    HookedSAETransformer,
    LanguageModelSAERunnerConfig,
    LoggingConfig,
    LanguageModelSAETrainingRunner,
    upload_saes_to_huggingface,
)
from sae_lens.loading.pretrained_saes_directory import get_pretrained_saes_directory
from sae_vis import SaeVisConfig, SaeVisData, SaeVisLayoutConfig
from tabulate import tabulate
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import ActivationCache
from transformer_lens.hook_points import HookPoint
from transformer_lens.utils import get_act_name, test_prompt

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")


def _get_hook_layer(sae: SAE) -> int:
    """Extract the layer number from an SAE's hook name (e.g. 'blocks.7.hook_resid_pre' → 7)."""
    return int(sae.cfg.metadata.hook_name.split(".")[1])

import part33_interp_with_saes.tests as tests
import part33_interp_with_saes.utils as utils

MAIN = __name__ == "__main__"

# LOW_GPU_MEM fires automatically on GPUs with less than 28 GiB (e.g. Colab's 16GB T4), or with no CUDA GPU at all.
LOW_GPU_MEM = not t.cuda.is_available() or t.cuda.get_device_properties(0).total_memory / (1024**3) < 28
print(f"{LOW_GPU_MEM=}" + (": gemma-2b-it in bfloat16, smaller sae_vis batches" if LOW_GPU_MEM else ""))

# %%

release = get_pretrained_saes_directory()["gpt2-small-res-jb"]

t.set_grad_enabled(False)

gpt2: HookedSAETransformer = HookedSAETransformer.from_pretrained("gpt2-small", device=device)

gpt2_sae = SAE.from_pretrained(
    release="gpt2-small-res-jb",
    sae_id="blocks.7.hook_resid_pre",
    device=str(device)
)

# %%

d_in = gpt2_sae.cfg.d_in
d_sae = gpt2_sae.cfg.d_sae

# %%

gpt2_act_store = ActivationsStore.from_sae(
    model=gpt2,
    sae=gpt2_sae,
    dataset="NeelNanda/pile-10k",
    streaming=True,
    store_batch_size_prompts=16,
    n_batches_in_buffer=32,
    device=str(device),
)

# %%

def show_top_logits(
    model: HookedSAETransformer,
    sae: SAE,
    latent_idx: int,
    k: int = 10,
) -> list[str]:
    """
    Displays the top & bottom logits for a particular latent.
    """
    decoder = sae.W_dec  # d_sae d_model
    unembed = model.W_U  # d_model d_vocab

    logits = einops.einsum(
        decoder[latent_idx],
        unembed,
        'd_model, d_model d_vocab -> d_vocab'
    )

    most_positive_tokens = t.topk(logits, k, largest=True).indices  # k
    most_positive_str_tokens = gpt2.to_str_tokens(most_positive_tokens)

    most_negative_tokens = t.topk(logits, k, largest=False).indices  # k
    most_negative_str_tokens = gpt2.to_str_tokens(most_negative_tokens)

    result = most_positive_str_tokens + ['...'] + most_negative_str_tokens
    print(result)
    return result


print(show_top_logits(gpt2, gpt2_sae, latent_idx=9))
tests.test_show_top_logits(show_top_logits, gpt2, gpt2_sae)