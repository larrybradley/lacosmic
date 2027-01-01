#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Benchmarks for lacosmic.remove_cosmics.

The benchmarks cover the scaling of remove_cosmics with the image size,
the number of cosmic rays, and the number of threads, and its cost for
a set of input configurations.

Run ``python benchmarks/bench_remove_cosmics.py --help`` to see the
available options.
"""

import argparse

import astropy.units as u
import bench_helpers
import numpy as np

from lacosmic import remove_cosmics

# The contrast, cr_threshold, and neighbor_threshold values
THRESHOLDS = (2.0, 5.0, 3.0)

# The sky level and read noise of the simulated image (see make_scene)
SKY = 100.0
READNOISE = 5.0


def _time_remove_cosmics(data, *, repeats, **kwargs):
    """
    Time remove_cosmics on an image.

    Returns the best time in seconds and the number of pixels that were
    identified as cosmic rays. A call that raises a `TypeError` or a
    `ValueError` (e.g., an input type that this version of lacosmic
    does not support) returns the name of the exception instead.
    """
    counts = {}

    def func():
        crmask = remove_cosmics(data, *THRESHOLDS, **kwargs)[1]
        counts['crpix'] = np.count_nonzero(crmask)

    try:
        t_best = bench_helpers.time_best(func, repeats=repeats)
    except (TypeError, ValueError) as exc:
        return None, type(exc).__name__
    return t_best, counts['crpix']


def bench_sizes(sizes, *, density=500, repeats=3, seed=0):
    """
    Benchmark remove_cosmics versus the image size.

    The number of cosmic rays scales with the image area, so the time
    per megapixel shows how the cost deviates from linear scaling.

    Parameters
    ----------
    sizes : list of int
        The image sizes. Each image is ``(size, size)``.

    density : int, optional
        The number of cosmic rays per megapixel.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).

    seed : int, optional
        The random number generator seed.
    """
    print(f'\n== Image size ({density} cosmic rays per megapixel) ==')
    print(f'{"image":>12}{"cosmic rays":>13}{"CR pixels":>11}{"time":>10}'
          f'{"time/Mpix":>11}')
    for size in sizes:
        mpix = size * size / 1.0e6
        n_cosmics = round(density * mpix)
        data, error = bench_helpers.make_scene(size, n_cosmics, seed=seed)
        t_best, crpix = _time_remove_cosmics(data, repeats=repeats,
                                             error=error)
        print(f'{f"{size}x{size}":>12}{n_cosmics:>13}{crpix:>11}'
              f'{f"{t_best:.3f}s":>10}{f"{t_best / mpix:.3f}s":>11}')


def bench_cosmics(n_cosmics_list, *, size=1024, repeats=3, seed=0):
    """
    Benchmark remove_cosmics versus the number of cosmic rays.

    The image size is fixed, so the increase in time is the cost of
    identifying and cleaning the additional cosmic-ray pixels.

    Parameters
    ----------
    n_cosmics_list : list of int
        The numbers of cosmic rays.

    size : int, optional
        The image size. The image is ``(size, size)``.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).

    seed : int, optional
        The random number generator seed.
    """
    print(f'\n== Number of cosmic rays ({size}x{size} image) ==')
    print(f'{"cosmic rays":>13}{"CR pixels":>11}{"time":>10}')
    for n_cosmics in n_cosmics_list:
        data, error = bench_helpers.make_scene(size, n_cosmics, seed=seed)
        t_best, crpix = _time_remove_cosmics(data, repeats=repeats,
                                             error=error)
        print(f'{n_cosmics:>13}{crpix:>11}{f"{t_best:.3f}s":>10}')


def bench_threads(sizes, n_threads_list, *, density=500, repeats=3, seed=0):
    """
    Benchmark remove_cosmics versus the number of threads.

    Speedups are reported relative to the first value in
    ``n_threads_list``. The ``n_threads`` keyword is not passed for a
    value of 1, so that a version of lacosmic without the keyword gives
    the single-threaded time. The other values are then reported as
    failed.

    Parameters
    ----------
    sizes : list of int
        The image sizes. Each image is ``(size, size)``.

    n_threads_list : list of int
        The ``n_threads`` values to benchmark.

    density : int, optional
        The number of cosmic rays per megapixel.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).

    seed : int, optional
        The random number generator seed.
    """
    print(f'\n== Number of threads ({density} cosmic rays per megapixel) ==')
    header = f'{"image":>12}'
    for n_threads in n_threads_list:
        header += f'{f"n_threads={n_threads}":>20}'
    print(header)

    for size in sizes:
        n_cosmics = round(density * size * size / 1.0e6)
        data, error = bench_helpers.make_scene(size, n_cosmics, seed=seed)
        row = f'{f"{size}x{size}":>12}'
        t_ref = None
        for n_threads in n_threads_list:
            kwargs = {} if n_threads == 1 else {'n_threads': n_threads}
            t_best, crpix = _time_remove_cosmics(data, repeats=repeats,
                                                 error=error, **kwargs)
            if t_best is None:
                cell = f'failed ({crpix})'
            elif t_ref is None:
                t_ref = t_best
                cell = f'{t_best:.3f}s'
            else:
                cell = f'{t_best:.3f}s ({t_ref / t_best:.2f}x)'
            row += f'{cell:>20}'
        print(row)


def bench_inputs(*, size=1024, density=500, repeats=3, seed=0):
    """
    Benchmark remove_cosmics for a set of input configurations.

    The configurations are an error array, the noise model
    (``effective_gain`` and ``readnoise``) with and without a
    ``background``, float32 arrays, a bad-pixel mask, a region of NaN
    pixels, a masked data array, and `~astropy.units.Quantity` inputs.
    A configuration that this version of lacosmic does not support is
    reported as failed.

    Parameters
    ----------
    size : int, optional
        The image size. The image is ``(size, size)``.

    density : int, optional
        The number of cosmic rays per megapixel.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).

    seed : int, optional
        The random number generator seed.
    """
    n_cosmics = round(density * size * size / 1.0e6)
    data, error = bench_helpers.make_scene(size, n_cosmics, seed=seed)
    rng = np.random.default_rng(seed)

    # Dead pixels and bad columns, which have a value of zero
    dead_fraction = 0.01
    mask = rng.random(data.shape) < dead_fraction
    mask[:, size // 3:size // 3 + 3] = True
    masked_data = np.where(mask, 0.0, data)

    # An unexposed region along two image edges
    nan_data = data.copy()
    nan_data[:size // 8] = np.nan
    nan_data[:, :size // 8] = np.nan

    noise_model = {'effective_gain': 1.0, 'readnoise': READNOISE}
    configs = [
        ('error array', data, {'error': error}),
        ('noise model', data, noise_model),
        ('noise model, background', data - SKY,
         {'background': SKY, **noise_model}),
        ('float32', data.astype(np.float32),
         {'error': error.astype(np.float32)}),
        ('mask', masked_data, {'error': error, 'mask': mask}),
        ('NaN region', nan_data, {'error': error}),
        ('masked array', np.ma.MaskedArray(masked_data, mask=mask),
         {'error': error}),
        ('Quantity', data << u.electron, {'error': error << u.electron}),
    ]

    print(f'\n== Input configurations ({size}x{size} image, {n_cosmics} '
          'cosmic rays) ==')
    print(f'{"configuration":>25}{"CR pixels":>11}{"time":>10}')
    for name, image, kwargs in configs:
        t_best, crpix = _time_remove_cosmics(image, repeats=repeats, **kwargs)
        if t_best is None:
            print(f'{name:>25}  failed ({crpix})')
        else:
            print(f'{name:>25}{crpix:>11}{f"{t_best:.3f}s":>10}')


def main():
    """
    Run the remove_cosmics benchmarks.
    """
    parser = argparse.ArgumentParser(
        description='Benchmarks for lacosmic.remove_cosmics.')
    parser.add_argument('--sizes', default='512,1024,2048',
                        help='comma-separated image sizes for the image '
                             'size and thread benchmarks '
                             '(default: %(default)s)')
    parser.add_argument('--size', type=int, default=1024,
                        help='image size for the other benchmarks '
                             '(default: %(default)s)')
    parser.add_argument('--n-cosmics', default='0,500,2000,8000',
                        help='comma-separated numbers of cosmic rays for '
                             'the cosmic-ray benchmark '
                             '(default: %(default)s)')
    parser.add_argument('--n-threads', default='1,2,4,8',
                        help='comma-separated n_threads values for the '
                             'thread benchmark (default: %(default)s)')
    parser.add_argument('--density', type=int, default=500,
                        help='number of cosmic rays per megapixel for the '
                             'image size, thread, and input benchmarks '
                             '(default: %(default)s)')
    parser.add_argument('--repeats', type=int, default=3,
                        help='number of repeats per timing; the best '
                             'time is reported (default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'sizes', 'cosmics', 'threads',
                                 'inputs'],
                        help='which benchmark to run '
                             '(default: %(default)s)')
    bench_helpers.add_memory_argument(parser)
    args = parser.parse_args()
    bench_helpers.set_memory_mode(args.memory)

    sizes = bench_helpers.parse_int_list(args.sizes)
    n_cosmics_list = bench_helpers.parse_int_list(args.n_cosmics)
    n_threads_list = bench_helpers.parse_int_list(args.n_threads)

    bench_helpers.print_environment()

    if args.which in ('all', 'sizes'):
        bench_sizes(sizes, density=args.density, repeats=args.repeats,
                    seed=args.seed)
    if args.which in ('all', 'cosmics'):
        bench_cosmics(n_cosmics_list, size=args.size, repeats=args.repeats,
                      seed=args.seed)
    if args.which in ('all', 'threads'):
        bench_threads(sizes, n_threads_list, density=args.density,
                      repeats=args.repeats, seed=args.seed)
    if args.which in ('all', 'inputs'):
        bench_inputs(size=args.size, density=args.density,
                     repeats=args.repeats, seed=args.seed)


if __name__ == '__main__':
    main()
