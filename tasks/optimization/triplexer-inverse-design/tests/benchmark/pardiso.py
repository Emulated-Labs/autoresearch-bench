"""A sparse direct solver for complex matrices: Intel MKL PARDISO (matrix type 13, complex and
nonsymmetric) through ctypes, with SciPy's SuperLU when MKL cannot be loaded.

    factor = Factor(A)        # A: a square scipy.sparse matrix of complex128
    x = factor.solve(b)       # as often as needed, b of shape (n,) or (n, k)
    y = factor.solve(c, transposed=True)   # A^T y = c, from the same factorisation
    factor.close()            # frees MKL's memory (also done when the object is collected)
"""
from __future__ import annotations

import ctypes
import glob
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

MTYPE = 13  # complex and nonsymmetric


def _library():
    """MKL's single dynamic library, from this Python's prefix (the pip package mkl puts it in
    <prefix>/lib) or from the loader's own search path."""
    names = sorted(glob.glob(os.path.join(sys.prefix, "lib", "libmkl_rt.so*")), reverse=True)
    for name in names + ["libmkl_rt.so.2", "libmkl_rt.so.3", "libmkl_rt.so"]:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


MKL = _library()
if MKL is not None:
    MKL.pardiso.restype = None
    MKL.pardisoinit.restype = None


def set_threads(count: int) -> None:
    """The number of threads MKL uses in this process."""
    if MKL is not None:
        MKL.MKL_Set_Num_Threads(ctypes.c_int(count))


class Factor:
    """One LU factorisation of A, solved for any number of right-hand sides."""

    def __init__(self, A: sp.spmatrix):
        A = sp.csr_matrix(A, dtype=np.complex128)
        A.sort_indices()
        self.n = A.shape[0]
        self._lu = None
        self._handle = None
        if MKL is None:
            self._lu = spl.splu(A.tocsc())
            return
        self._a = np.ascontiguousarray(A.data)
        self._ia = np.ascontiguousarray(A.indptr, dtype=np.int32)
        self._ja = np.ascontiguousarray(A.indices, dtype=np.int32)
        self._handle = np.zeros(64, dtype=np.int64)
        self._iparm = np.zeros(64, dtype=np.int32)
        mtype = ctypes.c_int32(MTYPE)
        MKL.pardisoinit(self._handle.ctypes.data_as(ctypes.c_void_p), ctypes.byref(mtype),
                        self._iparm.ctypes.data_as(ctypes.c_void_p))
        self._iparm[34] = 1  # zero-based indices
        self._call(12, None, None, 0)

    def _call(self, phase: int, b, x, nrhs: int) -> None:
        error = ctypes.c_int32(0)
        one = ctypes.c_int32(1)
        null = ctypes.c_void_p()
        MKL.pardiso(
            self._handle.ctypes.data_as(ctypes.c_void_p), ctypes.byref(one), ctypes.byref(one),
            ctypes.byref(ctypes.c_int32(MTYPE)), ctypes.byref(ctypes.c_int32(phase)),
            ctypes.byref(ctypes.c_int32(self.n)), self._a.ctypes.data_as(ctypes.c_void_p),
            self._ia.ctypes.data_as(ctypes.c_void_p), self._ja.ctypes.data_as(ctypes.c_void_p),
            null, ctypes.byref(ctypes.c_int32(max(nrhs, 1))),
            self._iparm.ctypes.data_as(ctypes.c_void_p), ctypes.byref(ctypes.c_int32(0)),
            null if b is None else b.ctypes.data_as(ctypes.c_void_p),
            null if x is None else x.ctypes.data_as(ctypes.c_void_p), ctypes.byref(error))
        if error.value != 0:
            raise RuntimeError(f"PARDISO phase {phase} failed with error {error.value}")

    def solve(self, b: np.ndarray, transposed: bool = False) -> np.ndarray:
        """x with A x = b, or with A^T x = b (the transpose, not the conjugate transpose)."""
        b = np.asarray(b, dtype=np.complex128)
        if self._lu is not None:
            return self._lu.solve(b, trans="T" if transposed else "N")
        shape = b.shape
        # PARDISO reads several right-hand sides one after another (column-major).
        rhs = np.asfortranarray(b.reshape(self.n, -1))
        x = np.zeros_like(rhs, order="F")
        self._iparm[11] = 2 if transposed else 0
        self._call(33, rhs, x, rhs.shape[1])
        return x.reshape(shape)

    def close(self) -> None:
        if self._handle is not None:
            self._call(-1, None, None, 0)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
