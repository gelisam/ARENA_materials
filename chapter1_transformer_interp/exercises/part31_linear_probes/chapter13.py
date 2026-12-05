# %%
LOAD_MODEL=True
LOAD_DATASETS=True
USE_SMALL_MODEL=False
RECOMPUTE_ACTIVATIONS=False
RECOMPUTE_PCA=False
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

if LOAD_MODEL:
    load_dotenv(dotenv_path=str(exercises_dir / ".env"))
    HF_TOKEN = os.getenv("HF_TOKEN")
    assert HF_TOKEN, "Please set HF_TOKEN in your chapter1_transformer_interp/exercises/.env file"

# %%

if LOAD_MODEL:
    MODEL_NAME = "meta-llama/Llama-2-13b-hf"

    if USE_SMALL_MODEL:
        MODEL_NAME = "meta-llama/Llama-2-7b-hf"

    print(f"{LOW_GPU_MEM=}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
        device_map="cuda" if LOW_GPU_MEM else "auto",  # on 16GB, "auto" would offload some of the 8-bit model to the CPU
        # 26GB in bf16; threshold 2 (default 6) keeps more outliers in 16-bit, so results stay closer to bf16
        quantization_config=BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=2.0) if LOW_GPU_MEM else None,
    )
    model.eval()
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    NUM_LAYERS = len(model.model.layers)
    D_MODEL = model.config.hidden_size
    # Layer choices from the geometry-of-truth repo config for llama-2-13b. The paper
    # found truth representations are concentrated in early-to-mid layers, and identified
    # these specific layers via patching experiments (Section 3, "group (b)").
    PROBE_LAYER = 14
    INTERVENE_LAYER = 8

    print(f"Model: {MODEL_NAME}")
    print(f"Layers: {NUM_LAYERS}, Hidden dim: {D_MODEL}")
    print(f"Probe layer: {PROBE_LAYER}, Intervene layer: {INTERVENE_LAYER}")
else:
    D_MODEL = 5120
    NUM_LAYERS = 32


# %%

delete_gpu_tensors()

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

delete_gpu_tensors()

def extract_activations(
    statements: list[str],
    model: LlamaForCausalLM,
    tokenizer: LlamaTokenizer,
    layers: list[int],
    batch_size: int = 25,
) -> dict[int, Float[Tensor, "n_statements d_model"]]:
    """
    Extract last-token hidden state activations from specified layers for a list of statements.

    Args:
        statements: List of text statements to process.
        model: A HuggingFace causal language model.
        tokenizer: The corresponding tokenizer.
        layers: List of layer indices (0-indexed) to extract activations from.
        batch_size: Number of statements to process at once.

    Returns:
        Dictionary mapping layer index to tensor of activations (on CPU, float32), shape [n_statements, d_model].
    """
    # {layer_number: list([batch d_model])}
    r = {}
    for i in layers:
        r[i] = []

    with t.inference_mode():
        for i in tqdm(range(0, len(statements), batch_size), desc="Extracting activations"):
            next_i = min(i + batch_size, len(statements))
            tokens = tokenizer(
                statements[i:next_i],
                padding=True,
                return_tensors="pt"
            ).to(device)
            gpu_tensors.append(tokens)

            output = model(**tokens, output_hidden_states=True)
            gpu_tensors.append(output)


            # [1+n_layers] [batch seq d_model]
            # (tuple of tensors)
            hidden_states = output.hidden_states

            n_layers = len(hidden_states) - 1
            output_ix = n_layers
            batch, seq, d_model = hidden_states[0].shape

            # batch seq
            # [[1,1,1,0,0,0]
            # ,[1,1,1,1,0,0]
            # ]
            attention_mask = tokens.attention_mask

            # batch
            # [3,4]
            last_token_ix = attention_mask.sum(dim=1)
            gpu_tensors.append(last_token_ix)

            for i in layers:
                # batch d_model
                activations = hidden_states[i+1][range(batch), last_token_ix-1].cpu().float()

                r[i].append(activations)

            del tokens
            del output
            del last_token_ix
            delete_gpu_tensors(silently=True)

    # {layer_number: [batch d_model]}
    for i in layers:
        r[i] = t.cat(r[i], dim=0)
    delete_gpu_tensors()
    return r


if RECOMPUTE_ACTIVATIONS:
    tests.test_extract_activations(extract_activations, model, tokenizer, PROBE_LAYER, D_MODEL)

# %%

if RECOMPUTE_ACTIVATIONS:
    # Extract activations at the probe layer for all datasets
    activations = {}
    labels_dict = {}
    statements_dict = {}

    for name in DATASET_NAMES:
        df = datasets[name]
        statements = df["statement"].tolist()
        labs = t.tensor(df["label"].values, dtype=t.float32)
        statements_dict[name] = statements

        acts = extract_activations(statements, model, tokenizer, [PROBE_LAYER])
        activations[name] = acts[PROBE_LAYER]
        labels_dict[name] = labs

    # Show summary table
    summary = pd.DataFrame(
        {
            "Dataset": DATASET_NAMES,
            "N statements": [len(datasets[n]) for n in DATASET_NAMES],
            "N true": [int(datasets[n]["label"].sum()) for n in DATASET_NAMES],
            "N false": [int((1 - datasets[n]["label"]).sum()) for n in DATASET_NAMES],
            "Act shape": [str(tuple(activations[n].shape)) for n in DATASET_NAMES],
            "Mean norm": [f"{activations[n].norm(dim=-1).mean():.1f}" for n in DATASET_NAMES],
        }
    )
    display(summary)

    # save activations, labels_dict, and statements_dict

    with open("activations.pkl", "wb") as f:
        pickle.dump(activations, f)

    with open("labels_dict.pkl", "wb") as f:
        pickle.dump(labels_dict, f)

    with open("statements_dict.pkl", "wb") as f:
        pickle.dump(statements_dict, f)

# %%

print(activations)
print(labels_dict)
print(statements_dict)

# %%

import torch.linalg as linalg

def get_pca_components(
    activations: Float[Tensor, "n d_model"],
    k: int = 2,
) -> Float[Tensor, "d_model k"]:
    """
    Compute the top-k principal components of the activation matrix.

    Args:
        activations: Activation matrix, shape [n_samples, d_model].
        k: Number of principal components to return.

    Returns:
        Matrix of top-k eigenvectors as columns, shape [d_model, k].
    """
    batch, d_model = activations.shape
    mean = t.mean(activations, dim=0)  # d_model
    mean_centered = activations - mean  # batch d_model
    covariance_matrix = t.cov(mean_centered.T)  # d_model d_model
    eigvalues, eigvectors = linalg.eigh(covariance_matrix)  # d_model, d_model d_model
    top_k_vectors = eigvectors[:, range(-1,-k-1,-1)]  # d_model k
    return top_k_vectors

if RECOMPUTE_PCA:
    tests.test_get_pca_components(get_pca_components, activations["cities"], D_MODEL)

# %%

if RECOMPUTE_PCA:
    fig = make_subplots(rows=1, cols=3, subplot_titles=DATASET_NAMES)

    for i, name in enumerate(DATASET_NAMES):
        acts = activations[name]
        label_text = labels_dict[name]
        prompts = statements_dict[name]
        pcs = get_pca_components(acts, k=2)
        X_centered = acts - acts.mean(dim=0)
        projected = (X_centered @ pcs).numpy()

        # Compute variance explained
        total_var = X_centered.var(dim=0).sum().item()
        pc_var = t.tensor(projected).var(dim=0)
        pct_explained = (pc_var / total_var * 100).tolist()

        colors = ["blue" if l == 1 else "red" for l in label_text.tolist()]
        fig.add_trace(
            go.Scatter(
                x=projected[:, 0],
                y=projected[:, 1],
                mode="markers",
                marker=dict(color=colors, size=3, opacity=0.5),
                name=name,
                showlegend=False,
                hovertext=prompts,
                customdata=list(zip(prompts, label_text)),
                hovertemplate=(
                    "<b>%{customdata[1]}</b><br>"
                    "%{customdata[0]}<br>"
                    "PC1: %{x:.2f}<br>"
                    "PC2: %{y:.2f}"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=i + 1,
        )
        fig.update_xaxes(title_text=f"PC1 ({pct_explained[0]:.1f}%)", row=1, col=i + 1)
        fig.update_yaxes(title_text=f"PC2 ({pct_explained[1]:.1f}%)", row=1, col=i + 1)

    # Add a legend manually
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color="blue", size=8), name="True"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color="red", size=8), name="False"))

    fig.update_layout(
        title="PCA of Truth Representations (Layer 14, Last Token)",
        height=400,
        width=1200,
    )
    fig.show()

# %%

# Q: What do you observe about the separation between true and false statements?
# A: They are cleanly separated, which means that, surprisingly, truth is the
#    most important direction in d_model!
# %%

args = {}

def layer_sweep_accuracy(
    statements: list[str],
    labels: Float[Tensor, " n"],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    layers: list[int],
    train_frac: float = 0.8,
    batch_size: int = 25,
) -> dict[str, list[float]]:
    """
    For each layer, train a difference-of-means classifier and compute train/test accuracy.

    Args:
        statements: List of statements.
        labels: Binary labels (1=true, 0=false).
        model: The language model.
        tokenizer: The tokenizer.
        layers: List of layer indices to sweep over.
        train_frac: Fraction of data for training.
        batch_size: Batch size for activation extraction.

    Returns:
        Dict with keys "train_acc" and "test_acc", each a list of accuracies per layer.
    """
    args['statements'] = statements
    args['labels'] = labels
    args['model'] = model
    args['tokenizer'] = tokenizer
    args['layers'] = layers
    args['train_frac'] = train_frac
    args['batch_size'] = batch_size

    # # reduced sizes for testing
    # statements = statements[:10]
    # labels = labels[:10]
    # layers = [0,3]

    acts = extract_activations(
        statements,
        model,
        tokenizer,
        layers,
        batch_size
    )  # n_train d_model

    batch = len(statements)
    n_train = int(train_frac * batch)
    training_statements = statements[:n_train]
    training_labels = labels[:n_train]

    n_test = batch - n_train
    test_statements = statements[n_train:]
    test_labels = labels[n_train:]

    train_acc = []
    test_acc = []
    for layer in layers:
        training_acts = acts[layer][:n_train]  # n_train d_vocab
        test_acts = acts[layer][n_train:]  # n_test d_vocab

        positive_acts = training_acts[training_labels == 1]  # n_pos d_model
        negative_acts = training_acts[training_labels == 0]  # n_neg d_model

        overall_mean = training_acts.mean(dim=0)  # d_model
        positive_mean = positive_acts.mean(dim=0)  # d_model
        negative_mean = negative_acts.mean(dim=0)  # d_model
        positive_direction = positive_mean - negative_mean

        def measure_accuracy(labels, acts):
            dot_products = einops.einsum(
                acts - overall_mean,
                positive_direction,
                'batch d_model, d_model -> batch'
            )
            classifications = (dot_products >= 0.0) * 1.0  # batch
            correct = t.sum((classifications == labels) * 1.0)
            return correct / len(labels)

        train_acc.append(measure_accuracy(training_labels, training_acts))
        test_acc.append(measure_accuracy(test_labels, test_acts))
    return {'train_acc': train_acc, 'test_acc': test_acc}



t.manual_seed(42)
all_layers = list(range(NUM_LAYERS))
cities_statements = datasets["cities"]["statement"].tolist()
cities_labels = t.tensor(datasets["cities"]["label"].values, dtype=t.float32)

sweep_results = layer_sweep_accuracy(cities_statements, cities_labels, model, tokenizer, all_layers)

# Print results as a table
sweep_df = pd.DataFrame(
    {
        "Layer": all_layers,
        "Train Acc": [f"{a:.3f}" for a in sweep_results["train_acc"]],
        "Test Acc": [f"{a:.3f}" for a in sweep_results["test_acc"]],
    }
)
display(sweep_df)

# Plot
fig = go.Figure()
fig.add_trace(go.Scatter(x=all_layers, y=sweep_results["train_acc"], mode="lines+markers", name="Train"))
fig.add_trace(go.Scatter(x=all_layers, y=sweep_results["test_acc"], mode="lines+markers", name="Test"))
fig.add_vline(x=PROBE_LAYER, line_dash="dash", line_color="gray", annotation_text=f"Probe layer ({PROBE_LAYER})")
fig.update_layout(
    title="Layer Sweep: Difference-of-Means Accuracy on Cities Dataset",
    xaxis_title="Layer",
    yaxis_title="Accuracy",
    yaxis_range=[0.4, 1.05],
    height=400,
    width=800,
)
fig.show()

best_layer = all_layers[int(np.argmax(sweep_results["test_acc"]))]
print(f"\nBest layer by test accuracy: {best_layer} ({max(sweep_results['test_acc']):.3f})")
print(f"Configured probe layer: {PROBE_LAYER} ({sweep_results['test_acc'][PROBE_LAYER]:.3f})")

# %%
