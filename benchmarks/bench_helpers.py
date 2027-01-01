# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Shared helper functions for the lacosmic benchmark scripts.
"""

import gc
import os
import platform
import time
import tracemalloc

import astropy
import numpy as np
import scipy
from astropy import log

import lacosmic

# Whether time_best also reports the memory of each call (see
# set_memory_mode)
_options = {'memory': False}


def add_memory_argument(parser):
    """
    Add the ``--memory`` option to a benchmark argument parser.

    Pass the parsed value to `set_memory_mode`.

    Parameters
    ----------
    parser : `argparse.ArgumentParser`
        The argument parser of the benchmark script.
    """
    parser.add_argument('--memory', action='store_true',
                        help='also report the peak and retained memory '
                             'of each timed call, measured with '
                             'tracemalloc in one untimed call before '
                             'the timed repeats (the memory line is '
                             'printed before the timing row)')


def set_memory_mode(enabled):
    """
    Enable or disable the memory report of `time_best`.

    Parameters
    ----------
    enabled : bool
        Whether `time_best` reports the peak and retained memory of
        each call.
    """
    _options['memory'] = bool(enabled)


def print_memory(func):
    """
    Call ``func`` once under `tracemalloc` and print its peak and
    retained memory.

    The peak is the largest traced memory above the level at the start
    of the call. The retained memory is what remains allocated after
    the call returns and unreachable objects are collected. Only
    allocations made through the Python allocator are traced, which
    includes NumPy arrays but not memory that extension code obtains
    from ``malloc`` directly.

    Parameters
    ----------
    func : callable
        The zero-argument callable to measure.
    """
    gc.collect()
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        func()
        peak = tracemalloc.get_traced_memory()[1]
        gc.collect()
        current = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    print(f'    memory: peak {(peak - start) / 1e6:.1f} MB, '
          f'retained {(current - start) / 1e6:.1f} MB')


def time_best(func, *, repeats=3):
    """
    Return the best wall-clock time of ``repeats`` calls to ``func``.

    When the memory mode is enabled (see `set_memory_mode`), ``func``
    is first called once more under `tracemalloc` and its peak and
    retained memory are printed (see `print_memory`). The timed
    repeats run without tracing, so the times are unaffected.

    Parameters
    ----------
    func : callable
        The zero-argument callable to time.

    repeats : int, optional
        The number of times to call ``func``.

    Returns
    -------
    result : float
        The best (minimum) wall-clock time in seconds.
    """
    if _options['memory']:
        print_memory(func)
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        func()
        best = min(best, time.perf_counter() - t0)
    return best


def print_environment():
    """
    Print information about the runtime environment.

    The astropy log level is also set to hide the messages that
    `~lacosmic.remove_cosmics` logs for each iteration.
    """
    log.setLevel('WARNING')
    print(f'python {platform.python_version()}, {os.cpu_count()} CPUs')
    print(f'lacosmic {lacosmic.__version__}, numpy {np.__version__}, '
          f'scipy {scipy.__version__}, astropy {astropy.__version__}')
    print(f'lacosmic path: {os.path.dirname(lacosmic.__file__)}')


def parse_int_list(text):
    """
    Parse a comma-separated list of nonnegative integers.

    Parameters
    ----------
    text : str
        The comma-separated integers (e.g., ``'512,1024,2048'``).

    Returns
    -------
    result : list of int
        The parsed integers.
    """
    values = [int(item) for item in text.split(',')]
    if any(value < 0 for value in values):
        msg = 'values must be nonnegative integers'
        raise ValueError(msg)
    return values


def make_scene(size, n_cosmics, *, seed=0):
    """
    Return a simulated image with stars and cosmic rays.

    The image is in electrons. It has a sky level of 100 electrons,
    Gaussian stars, Poisson-like noise with a read noise of 5 electrons,
    and straight cosmic-ray trails. It is made with NumPy only, so
    that it is identical for every version of lacosmic.

    Parameters
    ----------
    size : int
        The image size. The image is ``(size, size)``.

    n_cosmics : int
        The number of cosmic-ray trails.

    seed : int, optional
        The random number generator seed.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The image, including the sky level.

    error : 2D `~numpy.ndarray`
        The 1-sigma errors of the image, excluding the cosmic rays.
    """
    rng = np.random.default_rng(seed)
    sky = 100.0
    readnoise = 5.0

    # Gaussian stars rendered on small stamps
    stars = np.zeros((size, size))
    half = 12
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    rr2 = xx**2 + yy**2
    n_stars = max(1, size * size // 10000)
    for _ in range(n_stars):
        y0, x0 = rng.integers(half, size - half, 2)
        stamp = rng.uniform(50, 2000) * np.exp(-rr2 / rng.uniform(4.5, 18.0))
        stars[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1] += stamp

    error = np.sqrt(sky + stars + readnoise**2)
    data = sky + stars + rng.standard_normal((size, size)) * error

    for _ in range(n_cosmics):
        length = rng.uniform(4, 30)
        angle = rng.uniform(0, 2 * np.pi)
        steps = np.linspace(0, length, int(2 * length) + 2)
        rows = np.floor(rng.uniform(0, size) + steps * np.sin(angle))
        cols = np.floor(rng.uniform(0, size) + steps * np.cos(angle))
        keep = (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)
        # Each pixel of the trail is increased once
        data[rows[keep].astype(int), cols[keep].astype(int)] += rng.uniform(
            200, 1000)

    return data, error
