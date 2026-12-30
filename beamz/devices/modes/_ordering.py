"""Sparse shift-invert factorization on a transverse Yee plane."""

import numpy as np

# On tiny planes the default ARPACK factorization costs less than reordering.
MIN_REORDER_SIZE = 512


def _separator_order(shapes):
    """Eliminate the interior of each grid partition before its separator."""
    nz = max(rows for rows, _ in shapes)
    ny = max(columns for _, columns in shapes)
    sites = np.full((nz, ny, len(shapes)), -1, dtype=np.intp)
    start = 0
    for component, (rows, columns) in enumerate(shapes):
        stop = start + rows * columns
        sites[:rows, :columns, component] = np.arange(start, stop).reshape(
            rows, columns
        )
        start = stop

    def split(tile):
        height, width, _ = tile.shape
        if width * height <= 8:
            yield tile.ravel()
        else:
            if width > height:
                tile = tile.swapaxes(0, 1)
            middle = tile.shape[0] // 2
            yield from split(tile[:middle])
            yield from split(tile[middle + 1 :])
            yield tile[middle].ravel()

    order = np.concatenate(tuple(split(sites)))
    return order[order >= 0]


def shift_inverse(spla, operator, target, shapes, mass=None):
    """Supply ARPACK a lower-fill solve for real transverse stencils."""
    if (
        not shapes
        or operator.shape[0] < MIN_REORDER_SIZE
        or np.iscomplexobj(operator.data)
    ):
        return {}
    if mass is None:
        shifted = operator.tocsc(copy=True)
        shifted.setdiag(shifted.diagonal() - target)
    else:
        shifted = (operator - target * mass).tocsc()
    try:
        # Minimum degree on the symmetric sparsity pattern is inexpensive
        # on small planes, including the staggered transverse reduction.
        if operator.shape[0] < 16384:
            solve = spla.splu(
                shifted, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}
            ).solve
        else:
            order = _separator_order(shapes)
            unpermute = np.argsort(order)
            factor = spla.splu(shifted[order, :][:, order], permc_spec="NATURAL")

            def solve(x):
                return factor.solve(x[order])[unpermute]

    except RuntimeError:
        return {}
    return {
        "OPinv": spla.LinearOperator(operator.shape, matvec=solve, dtype=shifted.dtype)
    }
