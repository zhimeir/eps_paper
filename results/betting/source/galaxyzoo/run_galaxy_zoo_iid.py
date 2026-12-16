"""Run a GZ2-calibrated sampling-with-replacement Bernoulli experiment."""

import argparse
import json
from pathlib import Path
from galaxyzoo.galaxy_zoo_iid_experiment import GalaxyIIDConfig, run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).parent/'configs/galaxy_zoo_iid_main.json')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trials', type=int, help='Override the configured replication count')
    parser.add_argument('--workers', type=int, default=1, help='Concurrent independent replications')
    args = parser.parse_args()
    config = GalaxyIIDConfig(**json.loads(args.config.read_text()))
    if args.trials is not None:
        config.n_replications = args.trials
    config.dataset_path = str(args.data.resolve(strict=True))
    run(config, args.output, workers=args.workers)
