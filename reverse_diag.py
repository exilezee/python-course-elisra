import numpy as np
import time


def reverse_diag(arr: np.ndarray, k_param: int = 0) -> np.ndarray:
    """Return the reverse (anti-) diagonal of a 2D array.

    Uses a view (arr[:, ::-1]) so no unnecessary copy is made.
    Matches np.fliplr(arr).diagonal(k_param).
    """
    start = time.perf_counter()
    result = arr[:, ::-1].diagonal(k_param)
    elapsed = time.perf_counter() - start
    print(f"reverse_diag elapsed: {elapsed:.6f} seconds")
    return result


def reverse_diag_loop(arr: np.ndarray, k_param: int = 0) -> np.ndarray:
    """Vectorized replacement for the previous Python loop implementation.

    Produces the same output as reverse_diag but avoids Python-level loops by
    computing the row and column indices with NumPy and performing a single
    advanced-indexing operation.
    """
    start = time.perf_counter()
    m, n = arr.shape

    # Determine start/end indices for the diagonal on the flipped view.
    if k_param >= 0:
        i_start = 0
        i_end = min(m, n - k_param)
    else:
        i_start = -k_param
        i_end = min(m, n)

    if i_end <= i_start:
        result = np.array([], dtype=arr.dtype)
    else:
        i = np.arange(i_start, i_end)
        # Column index for anti-diagonal: n-1-(i+k)
        j = n - 1 - (i + k_param)
        result = arr[i, j]

    elapsed = time.perf_counter() - start
    print(f"reverse_diag_loop elapsed: {elapsed:.6f} seconds")
    return result


if __name__ == '__main__':
    arr = np.random.randn(100, 100)
    print("no k")
    print(reverse_diag(arr))
    print("k = 1")
    print(reverse_diag(arr, k_param=1))
    print("with loop")
    print(reverse_diag_loop(arr, 0))
