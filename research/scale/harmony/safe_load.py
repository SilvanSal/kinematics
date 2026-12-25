"""Load Harmony4D .npy files without running any code hidden in them: only plain numpy arrays and Python containers."""
import io
import pickle
import numpy as np

OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
      ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
      ("collections", "OrderedDict")}


class _Plain(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in OK:
            raise pickle.UnpicklingError(f"refused: {module}.{name}")
        return super().find_class(module, name)


def load(path):
    b = open(path, "rb").read()
    f = io.BytesIO(b)
    if b[:6] != b"\x93NUMPY":
        return _Plain(f).load()
    version = np.lib.format.read_magic(f)
    head = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, _, dtype = head(f)
    if not dtype.hasobject:
        return np.load(io.BytesIO(b), allow_pickle=False)
    a = _Plain(f).load()
    return a.item() if a.shape == () else a
