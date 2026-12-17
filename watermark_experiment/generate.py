"""OPT decoding and key/token pivots. Each batch is one prompt × temperature cell."""
import json
import os
import platform

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from settings import cell_path, fingerprint, read_cell, save_npz, seed, write_json


def sample_tokens(logits, temperature, n_marked, key_rng, null_rng):
    """Gumbel-max via an exponential race, with independent detector keys for nulls."""
    # If X_w = -log U_w, maximize log P_w - log X_w. A common
    # log normalizer cancels, so scaled logits suffice.
    race = torch.empty_like(logits, dtype=torch.float64)
    race.exponential_(generator=key_rng)
    chosen = (logits.float() / temperature - race.log()).argmax(dim=1)
    winners = race.gather(1, chosen[:, None]).squeeze(1)
    pivot = torch.exp(-winners)
    # For a null text its decoder randomness is independent of the detector.
    # Drawing just the selected key coordinate has the same law as a fresh vector.
    pivot[n_marked:] = torch.rand(
        len(pivot) - n_marked, device=logits.device, dtype=torch.float64, generator=null_rng
    )
    return chosen, pivot.clamp_max(1.0 - 2.0 ** -53)


@torch.inference_mode()
def decode_cell(model, tokenizer, cfg, pool, cell, device):
    prompt_id, temp_id = divmod(cell, len(cfg["temperatures"]))
    temperature = cfg["temperatures"][temp_id]
    key_rng = torch.Generator(device=device).manual_seed(seed(cfg, 1, pool, cell))
    null_rng = torch.Generator(device=device).manual_seed(seed(cfg, 2, pool, cell))
    batch = cfg["watermarked"] + cfg["unmarked"]
    prompt = tokenizer(cfg["prompts"][prompt_id], return_tensors="pt").input_ids
    if prompt.shape[1] + cfg["max_tokens"] > model.config.max_position_embeddings:
        raise ValueError("Prompt plus maximum continuation exceeds the model context.")
    ids = prompt.to(device).expand(batch, -1).contiguous()
    eos = tokenizer.eos_token_id
    tokens = torch.full((batch, cfg["max_tokens"]), -1, device=device, dtype=torch.long)
    pivots = torch.zeros_like(tokens, dtype=torch.float64)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    finite = torch.tensor(True, device=device)
    past = None
    for step in range(cfg["max_tokens"]):
        output = model(input_ids=ids, past_key_values=past, use_cache=True)
        past = output.past_key_values
        # OPT pads the embedding table to a multiple of 8.
        logits = output.logits[:, -1, :len(tokenizer)].float()
        finite &= torch.isfinite(logits).all()
        if step + 1 < cfg["min_tokens"]:
            logits[:, eos] = -torch.inf
        chosen, pivot = sample_tokens(logits, temperature, cfg["watermarked"], key_rng, null_rng)
        tokens[:, step] = chosen
        pivots[:, step] = pivot
        finished |= chosen == eos
        if (step + 1) % 16 == 0 and finished.all().item():
            break
        ids = chosen[:, None]
    if not finite.item():
        raise FloatingPointError(f"Non-finite decoder logits in pool {pool}, cell {cell}.")
    # Trim after the first EOS. Fixed batch shape makes replay independent of
    # which rows happened to finish earlier than others.
    ids_np = tokens.cpu().numpy().astype(np.int32)
    y = pivots.cpu().numpy()
    is_eos = ids_np == eos
    length = np.where(is_eos.any(1), is_eos.argmax(1) + 1, cfg["max_tokens"])
    padding = np.arange(cfg["max_tokens"]) >= length[:, None]
    ids_np[padding] = -1
    y[padding] = 0
    return y, length, ids_np


def generate(cfg, data, pools, device, offline, pilot):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch cannot see a GPU.")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    dtype = torch.float16 if device == "cuda" else torch.float32
    runtime = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                   numpy=np.__version__, python=platform.python_version(),
                   device=device, dtype=str(dtype), cuda=torch.version.cuda,
                   hardware=torch.cuda.get_device_name(0) if device == "cuda" else platform.machine())
    model = None
    n_cells = len(cfg["prompts"]) * len(cfg["temperatures"])
    for pool in pools:
        metadata = data / f"pool_{pool:02d}" / "generation.json"
        info = dict(config=cfg, runtime=runtime, pool=pool)
        if metadata.exists() and json.loads(metadata.read_text()) != info:
            raise ValueError(f"Runtime or configuration changed for {metadata}. Use a new run directory.")
        for cell in range(1 if pilot else n_cells):
            path = cell_path(data, pool, cell)
            if path.exists():
                read_cell(cfg, path, pool, cell)
                continue
            if model is None:
                print(f"Loading {cfg['model']} on {device}", flush=True)
                kwargs = dict(revision=cfg["revision"], local_files_only=offline)
                tokenizer = AutoTokenizer.from_pretrained(cfg["model"], **kwargs)
                model = AutoModelForCausalLM.from_pretrained(
                    cfg["model"], torch_dtype=dtype, attn_implementation="eager", **kwargs
                ).to(device).eval()
            if not metadata.exists():
                write_json(metadata, info)
            y, length, tokens = decode_cell(model, tokenizer, cfg, pool, cell, device)
            save_npz(path, pivots=y, length=length, tokens=tokens, pool=pool,
                     cell=cell, fingerprint=fingerprint(cfg))
            read_cell(cfg, path, pool, cell)
            print(f"Pool {pool}, cell {cell + 1}/{n_cells}, {length.sum()} tokens", flush=True)
        print(f"Checked pool {pool} ({'pilot' if pilot else 'complete'})", flush=True)
