# Licensed under a 3-clause BSD style license - see LICENSE.rst
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: initializedcheck=False, freethreading_compatible=True
"""
Median filtering of 2D images with a square window.
"""

from libc.stdlib cimport free, malloc
from libc.string cimport memcpy

__all__ = ['median_filter']

ctypedef fused real:
    float
    double

cdef enum:
    # The number of pixels along a row that are filtered together. Each
    # compare-exchange is a loop over these pixels, which the compiler
    # vectorizes. The working arrays of a block fit in the CPU cache.
    BLOCK_SIZE = 256
    # The number of values in the largest window
    MAX_VALUES = 49


cdef inline void compare_exchange(real *low, real *high,
                                  Py_ssize_t length) noexcept nogil:
    """
    Sort each pair of values in two arrays.

    The smaller value of each pair is put in ``low`` and the larger
    value in ``high``.
    """
    cdef:
        Py_ssize_t i
        real a, b

    for i in range(length):
        a = low[i]
        b = high[i]
        low[i] = a if a < b else b
        high[i] = b if a < b else a


def median_filter(real[:, ::1] padded, real[:, ::1] output, int size):
    """
    Median filter a padded 2D image with a square window.

    The median of the ``n = size * size`` values in a window is found
    with a selection network. The minimum and maximum of ``n // 2 + 2``
    values cannot be the median of ``n`` values. They are found with
    compare-exchange operations and discarded, one of the remaining
    values is added, and the steps are repeated until three values are
    left. The median is the middle one.

    The operations of the network do not depend on the data, so they
    are applied to a block of pixels along a row at a time. Each
    operation is then a loop over two arrays that the compiler
    vectorizes. The result is identical to sorting the values of each
    window, but NaN values give undefined results.

    The global interpreter lock (GIL) is released during the
    calculation.

    Parameters
    ----------
    padded : 2D float32 or float64 `~numpy.ndarray`
        The C-contiguous image, padded by ``size // 2`` pixels on each
        side.

    output : 2D float32 or float64 `~numpy.ndarray`
        The C-contiguous array where the filtered image is written. It
        must have the same dtype as ``padded`` and be ``size - 1``
        pixels smaller along each axis.

    size : {3, 5, 7}
        The size of the window along each axis.
    """
    cdef:
        Py_ssize_t ny = output.shape[0]
        Py_ssize_t nx = output.shape[1]
        Py_ssize_t n_blocks = (nx + BLOCK_SIZE - 1) // BLOCK_SIZE
        Py_ssize_t y, block, x0, length
        int n_values = size * size
        int i, dy, dx, n_active, next_unused
        real *work
        real *values[MAX_VALUES]

    if size not in (3, 5, 7):
        msg = 'size must be 3, 5, or 7'
        raise ValueError(msg)
    if (padded.shape[0] != ny + size - 1
            or padded.shape[1] != nx + size - 1):
        msg = 'padded must be size - 1 larger than output along each axis'
        raise ValueError(msg)

    work = <real *> malloc(n_values * BLOCK_SIZE * sizeof(real))
    if work == NULL:
        raise MemoryError

    with nogil:
        for y in range(ny):
            for block in range(n_blocks):
                x0 = block * BLOCK_SIZE
                length = nx - x0
                if length > BLOCK_SIZE:
                    length = BLOCK_SIZE

                # Copy the values of each window position for the block
                # of pixels, because the network sorts them in place
                i = 0
                for dy in range(size):
                    for dx in range(size):
                        values[i] = work + i * BLOCK_SIZE
                        memcpy(values[i], &padded[y + dy, x0 + dx],
                               length * sizeof(real))
                        i += 1

                n_active = n_values // 2 + 2
                next_unused = n_active
                while True:
                    # Move the minimum of the active values to the
                    # first position and the maximum to the last
                    for i in range(n_active // 2):
                        compare_exchange(values[i], values[n_active - 1 - i],
                                         length)
                    for i in range(1, (n_active + 1) // 2):
                        compare_exchange(values[0], values[i], length)
                    for i in range(n_active // 2, n_active - 1):
                        compare_exchange(values[i], values[n_active - 1],
                                         length)
                    if n_active == 3:
                        break

                    # Discard the minimum and maximum and add one of
                    # the unused values
                    values[0] = values[next_unused]
                    next_unused += 1
                    n_active -= 1

                memcpy(&output[y, x0], values[1], length * sizeof(real))

    free(work)
