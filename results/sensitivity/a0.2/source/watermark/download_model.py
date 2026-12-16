"""Download a pinned OPT-1.3B snapshot into watermark/model_cache/."""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'model_cache')
    parser.add_argument('--revision', default='3f5c25d0bc631cb57ac65913f76e22c2dfb61d62')
    args = parser.parse_args()
    info = HfApi().model_info('facebook/opt-1.3b', revision=args.revision)
    print(f'Downloading facebook/opt-1.3b at {info.sha}', flush=True)
    snapshot_download('facebook/opt-1.3b', revision=info.sha, local_dir=args.output,
                      allow_patterns=['config.json', 'generation_config.json', 'tokenizer*',
                                      'special_tokens_map.json', 'vocab.json', 'merges.txt',
                                      'pytorch_model.bin', 'model.safetensors'], max_workers=4)
    (args.output / 'snapshot.json').write_text(json.dumps(
        {'model': 'facebook/opt-1.3b', 'revision': info.sha}, indent=2) + '\n')


if __name__ == '__main__':
    main()
