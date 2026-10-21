"""Small reproducibility helpers."""

import hashlib


def compute_file_hash(path, algo="sha256", n_chars=16):
    digest = hashlib.new(algo)
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:n_chars]
