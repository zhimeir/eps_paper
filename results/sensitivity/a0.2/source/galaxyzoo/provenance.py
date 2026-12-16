"""Verify source digests against the run's own archived source."""
import hashlib
import json
from pathlib import Path


def verified_sources(directory):
    directory = Path(directory)
    sources = json.loads((directory / 'source_sha256.json').read_text())
    for name, digest in sources.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid source path: ' + name)
        saved = directory / 'source' / relative
        if hashlib.sha256(saved.read_bytes()).hexdigest() != digest:
            raise ValueError('Source digest mismatch: ' + name)
    return sources, dict(snapshot=len(sources))
