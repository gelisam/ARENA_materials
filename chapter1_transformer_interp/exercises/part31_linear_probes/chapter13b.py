# %%
LOAD_DATASETS=True
import arena_lib

exercises_dir, section_dir = arena_lib.setup("1.3.1")

# %%

import gc
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import circuitsvis as cv
import einops
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch as t
from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from IPython.display import HTML, display
from jaxtyping import Bool, Float, Int
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from torch import Tensor
from tqdm.auto import tqdm
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LlamaForCausalLM, LlamaTokenizer

# Grow GPU memory blocks instead of caching many fixed-size ones: less fragmentation, so the day fits a 16GB GPU
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
device = t.device("cuda" if t.cuda.is_available() else "cpu")
dtype = t.bfloat16
# LOW_GPU_MEM fires automatically on GPUs with less than 30 GiB (e.g. Colab's 16GB T4), or with no CUDA GPU at all.
LOW_GPU_MEM = not t.cuda.is_available() or t.cuda.get_device_properties(0).total_memory / (1024**3) < 30

import part31_linear_probes.tests as tests
import part31_linear_probes.utils as utils

MAIN = __name__ == "__main__"

# %%

gpu_tensors = []

def delete_gpu_tensors(silently = True):
    global gpu_tensors
    while len(gpu_tensors) > 0:
        del gpu_tensors[0]
        gpu_tensors = gpu_tensors[1:]
    t.cuda.empty_cache()

    if not silently:
        print(f"Allocated: {t.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"Cached: {t.cuda.memory_reserved() / 1e9:.2f} GB")
        print(f"Free: {t.cuda.get_device_properties(0).total_memory / 1e9 - t.cuda.memory_allocated() / 1e9:.2f} GB")

# %%

delete_gpu_tensors()

# %%

import pickle

# load activations, labels_dict, and statements_dict from files,
# or None if the files are not there

try:
    with open("activations.pkl", "rb") as f:
        activations = pickle.load(f)
except FileNotFoundError:
    activations = None

try:
    with open("labels_dict.pkl", "rb") as f:
        labels_dict = pickle.load(f)
except FileNotFoundError:
    labels_dict = None

try:
    with open("statements_dict.pkl", "rb") as f:
        statements_dict = pickle.load(f)
except FileNotFoundError:
    statements_dict = None

# %%

if LOAD_DATASETS:
    # HF mirrors of the files we use from each repo (same paths as the originals)
    GOT_ROOT = Path(snapshot_download("arena-education/geometry-of-truth", repo_type="dataset"))
    DD_ROOT = Path(snapshot_download("arena-education/deception-detection", repo_type="dataset"))

    GOT_DATASETS = GOT_ROOT / "datasets"
    DD_DATA = DD_ROOT / "data"

# %%

DATASET_NAMES = ["cities", "sp_en_trans", "larger_than"]
if LOAD_DATASETS:
    datasets = {}
    for name in DATASET_NAMES:
        df = pd.read_csv(GOT_DATASETS / f"{name}.csv")
        datasets[name] = df
        print(f"\n{name}: {len(df)} statements ({df['label'].sum()} true, {(1 - df['label']).sum():.0f} false)")
        display(df.head(4))

# %%

# Create train/test splits for all datasets
t.manual_seed(42)
train_acts, test_acts = {}, {}
train_labels, test_labels = {}, {}

for name in DATASET_NAMES:
    acts = activations[name]
    labs = labels_dict[name]
    n = len(acts)
    perm = t.randperm(n)
    n_train = int(0.8 * n)

    train_acts[name] = acts[perm[:n_train]]
    test_acts[name] = acts[perm[n_train:]]
    train_labels[name] = labs[perm[:n_train]]
    test_labels[name] = labs[perm[n_train:]]

    print(f"{name}: train={n_train}, test={n - n_train}")

# %%