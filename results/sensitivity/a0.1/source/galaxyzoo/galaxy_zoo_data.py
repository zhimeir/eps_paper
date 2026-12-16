"""Outcome-independent catalog filtering for GZ2-calibrated IID experiments."""
import hashlib
from pathlib import Path
import numpy as np
import csv
import gzip

PREFIX = 't01_smooth_or_features_'
ANSWERS = ['a01_smooth', 'a02_features_or_disk', 'a03_star_or_artifact']
COUNTS = [PREFIX+a+'_count' for a in ANSWERS]


def load_catalog(path, min_votes=30, threshold=.8):
    if not isinstance(min_votes, (int, np.integer)) or isinstance(min_votes, bool) or min_votes < 1:
        raise ValueError('min_votes must be a positive integer')
    if not 0 <= threshold < 1:
        raise ValueError('vote_threshold must be in [0, 1)')
    with gzip.open(path, 'rt', newline='') if str(path).endswith('.gz') else open(path, newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames
        missing = sorted(set(['dr7objid']+COUNTS)-set(header or []))
        if missing:
            raise ValueError('Missing required Galaxy Zoo raw-count columns: '+', '.join(missing))
        extras = [PREFIX+a+suffix for a in ANSWERS for suffix in
                  ['_fraction', '_weighted_fraction', '_debiased'] if PREFIX+a+suffix in header]
        totals = [c for c in [PREFIX+'total_count', PREFIX+'count', 'total_classifications'] if c in header]
        columns = ['dr7objid']+COUNTS+extras+totals
        data = {c: [] for c in columns}
        for row in reader:
            for c in columns: data[c].append(row.get(c))
    def number(x):
        try: return float(x)
        except (TypeError, ValueError): return np.nan
    ids = np.array(data['dr7objid'], dtype=str)
    raw = np.array([[number(x) for x in data[c]] for c in COUNTS]).T
    valid = np.isfinite(raw).all(1) & (raw >= 0).all(1) & (raw == np.floor(raw)).all(1)
    valid &= (ids != '') & (ids != 'None')
    _, inverse, frequencies = np.unique(ids, return_inverse=True, return_counts=True)
    duplicates = frequencies[inverse] > 1
    valid &= ~duplicates  # discard all copies, without inspecting outcomes
    total = raw.sum(1)
    mismatches = {}
    for c in totals:
        reported = np.array([number(x) for x in data[c]])
        bad = ~np.isfinite(reported) | (reported != total)
        mismatches[c] = int((valid & bad).sum())
        valid &= ~bad
    valid &= total > 0
    N = total[valid].astype(np.int64); S = raw[valid, 1].astype(np.int64)
    fractions = S/N
    def distribution(x):
        return {str(p): float(np.quantile(x, p)) if len(x) else None
                for p in [0, .01, .1, .25, .5, .75, .9, .99, 1]}
    agreement = {}
    for a, col in enumerate(COUNTS):
        expected = raw[valid, a]/total[valid]
        for suffix in ['_fraction', '_weighted_fraction', '_debiased']:
            c = PREFIX+ANSWERS[a]+suffix
            if c in data and valid.any():
                diff = abs(np.array([number(x) for x in data[c]])[valid]-expected)
                agreement[c] = {'max_absolute_difference': float(np.nanmax(diff)),
                                'fraction_within_rounding_0.00051': float(np.mean(diff <= .00051))}
    keep = N >= min_votes
    summary = dict(total_rows=len(ids), malformed_or_duplicate_or_zero_rows=int((~valid).sum()),
                   duplicate_rows=int(duplicates.sum()), valid_galaxies=len(N),
                   retained_at_min_votes={str(t): int((N >= t).sum()) for t in [20, 30, 40]},
                   min_votes=min_votes, eligible_galaxies=int(keep.sum()),
                   usable_vote_distribution=distribution(N), eligible_vote_distribution=distribution(N[keep]),
                   full_data_fraction_distribution=distribution(fractions[keep]),
                   alternative_fraction=float(np.mean(fractions[keep] > threshold)) if keep.any() else None,
                   fraction_above_0_8=float(np.mean(fractions[keep] > .8)) if keep.any() else None,
                   vote_threshold=threshold, raw_count_columns=COUNTS, identifier_column='dr7objid',
                   total_count_mismatches=mismatches, fraction_checks=agreement,
                   include_star_as_failure=True,
                   dataset_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    return ids[valid][keep], N[keep], S[keep], summary
