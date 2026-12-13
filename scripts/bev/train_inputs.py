"""Read only the verified Train prefix of the team's combined feature archive."""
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


def aligned(train_ids, field, directory=Path("data/dataset")):
    n = len(train_ids)
    if n != 117502 or len(set(train_ids)) != n:
        raise ValueError("Expected the complete unique Train manifest")
    with ZipFile(directory / "inputs.npz") as z:
        ids = prefix(z, "sample_id", n)
        index = {str(k): i for i, k in enumerate(ids)}
        if set(train_ids) != index.keys():
            raise ValueError("Train prefix ID mismatch, refusing to load features")
        values = prefix(z, field, n)
        return values[[index[k] for k in train_ids]]
