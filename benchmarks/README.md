# lacosmic Benchmarks

This directory contains standalone benchmark scripts for lacosmic.
They are not part of the installed package or the test suite. Helper
functions shared by the scripts live in `bench_helpers.py`.

Every timing script accepts `--memory`, which also reports the peak and
retained memory of each timed call. The call is made once more under
`tracemalloc` before the timed repeats, so the times are unaffected,
and the memory line is printed just before the timing row it belongs
to. The peak is the largest traced memory above the level at the start
of the call. The retained memory is what remains allocated after the
call returns and unreachable objects are collected. Only allocations
made through the Python allocator are traced, which includes NumPy
arrays but not memory that extension code obtains from `malloc`
directly.

```bash
python benchmarks/bench_remove_cosmics.py --which sizes --memory
```

The scripts print the version and the path of the lacosmic package
that they import. The simulated images are made with NumPy only, so
they are identical for every version of lacosmic. To benchmark another
version, put its source tree first on `PYTHONPATH`:

```bash
PYTHONPATH=/path/to/another/lacosmic python benchmarks/bench_remove_cosmics.py
```

## remove_cosmics (`bench_remove_cosmics.py`)

Benchmarks for `remove_cosmics`, using a simulated image with a sky
background, Gaussian stars, and straight cosmic-ray trails:

- the scaling with the image size, with a number of cosmic rays that is
  proportional to the image area
- the scaling with the number of cosmic rays for a fixed image size,
  which shows the cost of identifying and cleaning the cosmic-ray
  pixels
- the scaling with the number of threads (`n_threads`) for each image
  size, with speedups relative to the first thread count (a version of
  lacosmic without the `n_threads` keyword gives the single-threaded
  time and reports the other thread counts as failed)
- a set of input configurations: an error array, the noise model
  (`effective_gain` and `readnoise`) with and without a `background`,
  float32 arrays, a bad-pixel mask, a region of NaN pixels, a masked
  data array, and `Quantity` inputs (a configuration that the imported
  version of lacosmic does not support is reported as failed)

Each row also reports the number of pixels that were identified as
cosmic rays.

```bash
python benchmarks/bench_remove_cosmics.py
python benchmarks/bench_remove_cosmics.py --which sizes --sizes 1024,4096
python benchmarks/bench_remove_cosmics.py --which cosmics --n-cosmics 0,20000
python benchmarks/bench_remove_cosmics.py --which threads --n-threads 1,4,16
python benchmarks/bench_remove_cosmics.py --which inputs --size 2048 --memory
```
