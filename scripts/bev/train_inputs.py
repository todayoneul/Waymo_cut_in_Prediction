"""Read only the Train or Validation rows of the team's combined feature archive (never the Test rows)."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np


def prefix(archive, name, n):
    with archive.open(name + ".npy") as stream:
        fmt = np.lib.format
        version = fmt.read_magic(stream)
        if version not in ((1, 0), (2, 0)):
            raise ValueError(version)
        header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, fortran, dtype = header(stream)
        if fortran or shape[0] < n or dtype.hasobject:
            raise ValueError("Expected C-order numeric/string array")
        count = int(np.prod((n, *shape[1:])))
        buf = stream.read(count * dtype.itemsize)
        return np.frombuffer(buf, dtype=dtype, count=count).reshape(n, *shape[1:])


# inputs.npz stores Train rows first, then Validation, then Test. Only the leading rows are read.
SPLITS = {"train": (0, 117502), "validation": (117502, 29274)}


def aligned(ids, field, split="train", directory=Path("data/dataset")):
    start, n = SPLITS[split]
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError(f"Expected the complete unique {split} manifest")
    with ZipFile(directory / "inputs.npz") as z:
        stored = prefix(z, "sample_id", start + n)[start:]
        index = {str(k): i for i, k in enumerate(stored)}
        if set(ids) != index.keys():
            raise ValueError(f"{split} rows of inputs.npz do not match the BEV manifest, refusing to load features")
        values = prefix(z, field, start + n)[start:]
        return values[[index[k] for k in ids]]
