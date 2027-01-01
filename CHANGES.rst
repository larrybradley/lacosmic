1.5.0 (unreleased)
------------------

General
^^^^^^^

- The minimum required Python is now 3.13. [#90, #99]

- The minimum required NumPy is now 2.3. [#99]

- The minimum required SciPy is now 1.15. [#94]

- The minimum required Astropy is now 7.1. [#94, #99]

- Cleaning the cosmic-ray pixels in ``remove_cosmics`` is now
  significantly faster for images with many cosmic rays.

- ``lacosmic`` now includes a compiled extension, which is written in
  Cython. Building it from source requires a C compiler.

- The median filtering in ``remove_cosmics``, which takes most of the
  run time, now uses a compiled selection network. It is about 5 to 15
  times faster for float64 images and 10 to 30 times faster for float32
  images, with identical results.

- The peak memory used by ``remove_cosmics`` is reduced by about 40%.
  The Laplacian image is now computed without making a subsampled
  image.

New Features
^^^^^^^^^^^^

- ``remove_cosmics`` now accepts ``Quantity`` objects for the ``data``,
  ``error``, ``background``, ``effective_gain``, and ``readnoise``
  inputs. The cleaned image then has the units of ``data``.

- The ``remove_cosmics`` ``data`` input can now be a
  ``numpy.ma.MaskedArray`` or an ``astropy.utils.masked.Masked`` array.
  Its masked values are combined with the ``mask`` input. The cleaned
  image is not a masked array.

- Added an ``n_threads`` keyword to ``remove_cosmics`` to perform the
  median filtering, which dominates the run time, with multiple
  threads.

Bug Fixes
^^^^^^^^^

- The deprecated ``lacosmic`` function can again be imported from the
  package with ``from lacosmic import lacosmic``. [#96]

- Fixed a bug in ``remove_cosmics`` where masked pixels next to a cosmic
  ray could be identified as cosmic rays and cleaned.

- Fixed a bug in ``remove_cosmics`` where the pixels next to masked
  pixels with low values (e.g., dead pixels or bad columns) could be
  identified as cosmic rays.

- Fixed a bug in ``remove_cosmics`` where a ``mask`` that did not have a
  boolean dtype was silently ignored. Such a mask now raises a
  ``TypeError``.

- Fixed a bug in ``remove_cosmics`` where inputting ``background``
  changed the values of pixels that were not identified as cosmic rays
  because of round-off errors.

- Fixed a bug in ``remove_cosmics`` where a cosmic ray next to a NaN
  pixel was not identified.

- Fixed a ``RecursionError`` in ``remove_cosmics`` when there were no
  unmasked pixels to clean a cosmic ray with.

API Changes
^^^^^^^^^^^

- Passing the optional ``remove_cosmics`` arguments (``error``,
  ``mask``, ``background``, ``effective_gain``, ``readnoise``,
  ``maxiter``, and ``border_mode``) positionally is deprecated. They
  will be keyword-only in a future version.

- The ``remove_cosmics`` array inputs must now be ``numpy.ndarray`` or
  ``Quantity`` objects. Lists raise a ``TypeError``, as do masked arrays
  for all inputs except ``data``. The ``error``, ``mask``,
  ``background``, and ``effective_gain`` arrays must have the same shape
  as ``data``, which must be a 2D array.

- If any of the ``remove_cosmics`` ``data``, ``error``, ``background``,
  ``effective_gain``, or ``readnoise`` inputs is a ``Quantity``, then
  they must all be ``Quantity`` objects with compatible units. The
  ``effective_gain`` and ``readnoise`` inputs are checked only if
  ``error`` is not input.

- The ``remove_cosmics`` ``data`` array must now have a floating-point
  dtype. Integer images, which previously raised an unclear error or
  gave incorrect results, now raise a ``TypeError``.

- ``remove_cosmics`` now raises a ``ValueError`` if ``error`` or
  ``effective_gain`` has values that are not positive.

- ``remove_cosmics`` now raises a ``ValueError`` instead of a
  ``RuntimeError`` for an invalid ``border_mode``.

- Non-finite values (NaN or inf) in the ``remove_cosmics`` ``data``
  array are now treated as masked.

- ``remove_cosmics`` now logs its iteration messages at the debug level
  instead of the info level.


1.4.0 (2026-01-20)
------------------

General
^^^^^^^

- The minimum required NumPy is now 2.0. [#59]

- The minimum required SciPy is now 1.13. [#59]

- The minimum required Astropy is now 6.1. [#59]

API Changes
^^^^^^^^^^^

- The ``lacosmic`` function has been renamed to ``remove_cosmics``.
  The ``lacosmic`` function is still available as an alias for backward
  compatibility, but it is deprecated and will be removed in a future
  release. [#72]


1.3.0 (2025-07-07)
------------------

General
^^^^^^^

- The ``lacosmic.test`` function has been removed. Instead, use the
  ``pytest --pyarg lacosmic`` command. [#25]

- The minimum required Python is now 3.11. [#26, #47]

- The minimum required NumPy is now 1.26. [#26, #47]

- The minimum required SciPy is now 1.12. [#26, #47]

- The minimum required Astropy is now 6.0. [#26, #47, #49]


1.2.0 (2025-07-07)
------------------

General
^^^^^^^

- Version 1.2.0 was yanked from PyPI due to a packaging error.


1.1.0 (2023-11-16)
------------------

General
^^^^^^^

- The minimum required Python is now 3.9. [#19]

- The minimum required NumPy is now 1.22. [#19]

- The minimum required SciPy is now 1.7.2. [#19]

- The minimum required Astropy is now 5.0. [#19]

- The project metadata is now stored in ``pyproject.toml`` (PEP 621).
  [#19]


1.0.0 (2022-04-19)
------------------

General
^^^^^^^

- The minimum required Python is now 3.8. [#11]

- The minimum required NumPy is now 1.18. [#11]

- The minimum required SciPy is now 1.6.0. [#11]

- The minimum required Astropy is now 4.1. [#11]


0.1.1 (2016-08-16)
------------------

- Initial release.
