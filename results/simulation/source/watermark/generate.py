"""Generate resumable OPT pools with exact Gumbel-max selected-token pivots.

An exponential-race representation gives an efficient exact sampler: draw
W ~ Cat(P), independently T ~ Exp(1), and set zeta_W = exp(-P_W*T).
This has precisely the joint law of (W,zeta_W) from the full Gumbel-max vector.
Unobserved vector coordinates are unnecessary for this detector. This is fresh
per-token randomness, not a repeated context hash or a text-recoverable key.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np


def seed_for(seed, *parts):
    return int(np.random.SeedSequence([seed, *parts]).generate_state(1)[0])


def atomic_npz(path, **values):
    temp = path.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temp.replace(path)


def sample_selected(probabilities, nonnull, rngs):
    """Sample token and selected-coordinate pivot without a vocabulary-size PRNG.

    The probability of the winning token and Exp(1) minimum race time are
    independent. Conditional on W=w, zeta_W has CDF y**(1/P_w).
    """
    p = np.asarray(probabilities, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    cumulative = np.cumsum(p, axis=1)
    cumulative[:, -1] = 1.
    tokens, pivots = np.empty(len(p), dtype=np.int64), np.empty(len(p))
    for i, rng in enumerate(rngs):
        tokens[i] = np.searchsorted(cumulative[i], rng.random(), side='right')
        u = np.clip(rng.random(), np.nextafter(0., 1.), np.nextafter(1., 0.))
        pivots[i] = np.exp(p[i, tokens[i]] * np.log(u)) if nonnull[i] else u
    pivots = np.clip(pivots, np.nextafter(0., 1.), np.nextafter(1., 0.))
    return tokens, pivots


def generate_batch(model, tokenizer, prompt, temperature, nonnull, seeds,
                   min_tokens, max_tokens, device):
    import torch
    batch = len(seeds)
    encoded = tokenizer(prompt, return_tensors='pt')['input_ids']
    if encoded.shape[1] + max_tokens > model.config.max_position_embeddings:
        raise ValueError('Prompt plus output exceeds OPT context window')
    inputs = encoded.repeat(batch, 1).to(device)
    cache = None
    rngs = [np.random.default_rng(int(s)) for s in seeds]
    z = np.full((batch, max_tokens), np.nan)
    tokens = np.full((batch, max_tokens), -1, dtype=np.int32)
    chosen_p = np.full((batch, max_tokens), np.nan)
    lengths = np.zeros(batch, dtype=np.int64)
    done = np.zeros(batch, dtype=bool)
    with torch.inference_mode():
        for step in range(max_tokens):
            output = model(input_ids=inputs, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            logits = output.logits[:, -1, :].float() / temperature
            if step + 1 < min_tokens:
                logits[:, tokenizer.eos_token_id] = -float('inf')
            p = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            p /= p.sum(axis=1, keepdims=True)
            sampled, pivot = sample_selected(p, nonnull, rngs)
            live = ~done
            z[live, step] = pivot[live]
            tokens[live, step] = sampled[live]
            chosen_p[live, step] = p[np.arange(batch)[live], sampled[live]]
            lengths[live] += 1
            done |= sampled == tokenizer.eos_token_id
            if done.all():
                break
            # Finished rows are harmless padding in independent batch elements.
            sampled[done] = tokenizer.eos_token_id
            inputs = torch.from_numpy(sampled[:, None]).to(device)
    return dict(pivots=z, token_ids=tokens, selected_probabilities=chosen_p,
                lengths=lengths, nonnull=np.asarray(nonnull, dtype=bool), seeds=seeds)


def run(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    prompts = json.loads(args.prompts.read_text())
    if (not isinstance(prompts, list) or not prompts or
            not all(isinstance(p, str) and p.strip() for p in prompts)):
        raise ValueError('Prompts must be a nonempty JSON list of text strings')
    if (not 2 <= args.min_tokens <= args.max_tokens or args.batch_size < 1
            or args.groups < 1 or not 1 <= args.prompt_count <= len(prompts)
            or not all(0 <= i < 5 for i in args.pools) or len(set(args.pools)) != len(args.pools)):
        raise ValueError('Invalid generation sizes or pool indices')
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Metal was requested but is unavailable')
    torch.set_num_threads(args.cpu_threads)
    snapshot = json.loads((args.model / 'snapshot.json').read_text())
    generation_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (Path(__file__), args.prompts)}
    config = dict(model=snapshot, temperatures=np.linspace(.5, .8, 5).tolist(),
                  seed=args.seed, prompts=prompts[:args.prompt_count], groups=args.groups,
                  streams_per_prompt=10 * args.groups, watermarked_per_prompt=2 * args.groups,
                  min_tokens=args.min_tokens, max_tokens=args.max_tokens, batch_size=args.batch_size,
                  sampling='full temperature-scaled softmax; EOS suppressed before min_tokens; no top-k/top-p',
                  watermark='exact selected-coordinate Gumbel-max joint-law sampler; fresh token randomness',
                  rng='independent NumPy PCG64 per stream; SeedSequence(seed,pool,prompt,stream)',
                  dtype='float32 logits and softmax; float64 categorical sampling and pivots',
                  device=device, torch=torch.__version__, transformers=transformers.__version__,
                  source_sha256=generation_hashes)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'generation_config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Generation configuration differs; use a new output directory')
    path.write_text(json.dumps(config, indent=2) + '\n')
    source = args.output / 'source'
    source.mkdir(exist_ok=True)
    for file in (Path(__file__), args.prompts):
        destination = source / file.name
        if not destination.exists():
            shutil.copy2(file, destination)
    dtype = torch.float32 if device == 'cpu' else torch.float16
    print(f'Loading OPT on {device}, {dtype}; {args.batch_size} streams per batch', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                               dtype=dtype, attn_implementation='sdpa')
    model.to(device).eval()
    start = time.monotonic()
    total = len(args.pools) * args.prompt_count * 10 * args.groups
    completed = 0
    for pool in args.pools:
        parts = []
        for prompt_id, prompt in enumerate(config['prompts']):
            n = 10 * args.groups
            truth = np.tile(np.array([True, True] + [False] * 8), args.groups)
            for first in range(0, n, args.batch_size):
                last = min(first + args.batch_size, n)
                file = args.output / f'pool{pool}_prompt{prompt_id:02d}_batch{first:03d}.npz'
                seeds = np.array([seed_for(args.seed, pool, prompt_id, i) for i in range(first, last)], dtype=np.uint32)
                if file.exists():
                    with np.load(file, allow_pickle=False) as data:
                        batch = {name: data[name] for name in data.files}
                    if not np.array_equal(batch['seeds'], seeds):
                        raise ValueError(f'{file} has incompatible seeds')
                else:
                    batch = generate_batch(model, tokenizer, prompt, config['temperatures'][pool],
                                           truth[first:last], seeds, args.min_tokens, args.max_tokens, device)
                    batch['prompt_ids'] = np.full(last - first, prompt_id, dtype=np.int64)
                    atomic_npz(file, **batch)
                parts.append(batch)
                completed += last - first
                print(f'{completed}/{total} streams saved; pool {pool}, prompt {prompt_id}; '
                      f'{time.monotonic() - start:.1f}s elapsed; '
                      f'last mean length {batch["lengths"].mean():.1f}', flush=True)
        combined = {key: np.concatenate([b[key] for b in parts]) for key in parts[0]}
        atomic_npz(args.output / f'pool{pool}.npz', **combined)
    (args.output / 'generation_runtime.json').write_text(json.dumps(
        dict(elapsed_seconds=time.monotonic() - start, device=device), indent=2) + '\n')


def parse_args():
    root = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=root / 'model_cache')
    parser.add_argument('--prompts', type=Path, default=root / 'prompts.json')
    parser.add_argument('--output', type=Path, default=root / 'data' / 'opt')
    parser.add_argument('--device', choices=('mps', 'cuda', 'cpu'), required=True)
    parser.add_argument('--batch-size', type=int, default=20)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--groups', type=int, default=5)
    parser.add_argument('--prompt-count', type=int, default=20)
    parser.add_argument('--pools', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--min-tokens', type=int, default=200)
    parser.add_argument('--max-tokens', type=int, default=1200)
    parser.add_argument('--seed', type=int, default=2026)
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
