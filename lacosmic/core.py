# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Module to remove cosmic rays from an astronomical image using the
L.A.Cosmic algorithm (van Dokkum 2001; PASP 113, 1420).
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy import log
from astropy.units import Quantity
from astropy.utils.decorators import deprecated, future_keyword_only
from astropy.utils.masked import Masked
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage

__all__ = ['remove_cosmics']

_OPTIONAL_ARGS = ['error', 'mask', 'background', 'effective_gain',
                  'readnoise', 'maxiter', 'border_mode']

# The number of pixels that are cleaned at a time
_CLEAN_CHUNK_SIZE = 4096

# The numpy.pad mode that gives the neighbors of the edge pixels in the
# Laplacian for each border mode
_LAPLACIAN_PAD_MODES = {'reflect': 'edge', 'constant': 'constant',
                        'nearest': 'edge', 'mirror': 'edge', 'wrap': 'wrap'}


@deprecated(since='1.4', message=('The lacosmic function is deprecated and '
                                  'will be removed in a future version. Use '
                                  'remove_cosmics instead.'),
            alternative='remove_cosmics')
def lacosmic(data, contrast, cr_threshold, neighbor_threshold,
             error=None, mask=None, background=None, effective_gain=None,
             readnoise=None, maxiter=4, border_mode='mirror'):
    # numpydoc ignore: PR01
    """
    Remove cosmic rays from an astronomical image using the L.A.Cosmic
    algorithm.

    This function is a deprecated alias of `remove_cosmics`. See that
    function for a description of the parameters and return values.
    """
    return remove_cosmics(data, contrast, cr_threshold,
                          neighbor_threshold, error=error, mask=mask,
                          background=background,
                          effective_gain=effective_gain,
                          readnoise=readnoise, maxiter=maxiter,
                          border_mode=border_mode)


@future_keyword_only(_OPTIONAL_ARGS, since=['1.5'] * len(_OPTIONAL_ARGS))
def remove_cosmics(data, contrast, cr_threshold, neighbor_threshold,
                   error=None, mask=None, background=None, effective_gain=None,
                   readnoise=None, maxiter=4, border_mode='mirror', *,
                   n_threads=1):
    r"""
    Remove cosmic rays from an astronomical image using the L.A.Cosmic
    algorithm.

    The `L.A.Cosmic <http://www.astro.yale.edu/dokkum/lacosmic/>`_
    algorithm is based on Laplacian edge detection and
    is described in `van Dokkum 2001 (PASP 113, 1420)
    <https://ui.adsabs.harvard.edu/abs/2001PASP..113.1420V/abstract>`_.

    Parameters
    ----------
    data : 2D `~numpy.ndarray` or `~astropy.units.Quantity`
        The 2D array of the image. It must have a floating-point dtype.
        Non-finite values (NaN or inf) are treated as masked. If
        ``data`` is a `~astropy.units.Quantity`, then ``error``,
        ``background``, ``effective_gain``, and ``readnoise`` must
        also be `~astropy.units.Quantity` objects if they are used.
        ``data`` can also be a `~numpy.ma.MaskedArray` or a
        `~astropy.utils.masked.Masked` array, whose masked values are
        combined with ``mask``.

    contrast : float
        Contrast threshold between the Laplacian image and the
        fine-structure image.  If your image is critically sampled, use
        a value around 2.  If your image is undersampled (e.g., HST
        data), a value of 4 or 5 (or more) is more appropriate.  If your
        image is oversampled, use a value between 1 and 2.  For details,
        please see `PASP 113, 1420 (2001)
        <https://ui.adsabs.harvard.edu/abs/2001PASP..113.1420V/abstract>`_,
        which calls this parameter :math:`f_{\mbox{lim}}`.  In
        particular, Figure 4 shows the approximate relationship between
        the ``contrast`` parameter and the full-width half-maximum (in
        pixels) of stars in your image.

    cr_threshold : float
        The Laplacian signal-to-noise ratio threshold for cosmic-ray
        detection.

    neighbor_threshold : float
        The Laplacian signal-to-noise ratio threshold for detection of
        cosmic rays in pixels neighboring the initially-identified
        cosmic rays. This threshold is typically lower than
        ``cr_threshold``.

    error : 2D `~numpy.ndarray` or `~astropy.units.Quantity`, optional
        The 1-sigma errors of the input ``data``.  If ``error`` is not
        input, then ``effective_gain`` and ``readnoise`` will be used to
        construct an approximate model of the ``error``.  If ``error``
        is input, it will override the ``effective_gain`` and
        ``readnoise`` parameters.  ``error`` must have the same shape as
        ``data`` and its values must be positive.  If ``error`` is a
        `~astropy.units.Quantity`, then its units must be convertible to
        the units of ``data``.

    mask : 2D bool `~numpy.ndarray`, optional
        A boolean mask, with the same shape as ``data``, where a `True`
        value indicates the corresponding element of ``data`` is masked.
        Masked pixels are never identified as cosmic rays and are
        returned unchanged. They are also excluded when cleaning the
        neighboring cosmic rays. Cosmic rays next to bright masked
        pixels are less likely to be identified. It is highly
        recommended that saturated stars be included in ``mask``.

    background : float, 2D array, or `~astropy.units.Quantity`, optional
        The background level previously subtracted from the input
        ``data``.  ``background`` may either be a scalar value or a 2D
        image with the same shape as the input ``data``.  If the input
        ``data`` has not been background subtracted, then set
        ``background=None`` (default).  If ``background`` is a
        `~astropy.units.Quantity`, then its units must be convertible to
        the units of ``data``.

    effective_gain : float, 2D array, or `~astropy.units.Quantity`, optional
        Ratio of counts (e.g., electrons or photons) to the units of
        ``data``.  For example, if your input ``data`` are in units of
        ADU, then ``effective_gain`` should represent electrons/ADU.  If
        your input ``data`` are in units of electrons/s then
        ``effective_gain`` should be the exposure time (or an exposure
        time map).  ``effective_gain`` must be positive.
        ``effective_gain`` and ``readnoise`` must be specified if
        ``error`` is not input.  If ``effective_gain`` is a
        `~astropy.units.Quantity`, then its units must be convertible to
        the units of ``readnoise`` divided by the units of ``data``
        (e.g., electron/adu).

    readnoise : float or `~astropy.units.Quantity`, optional
        The read noise (in electrons) in the input ``data``.
        ``effective_gain`` and ``readnoise`` must be specified if
        ``error`` is not input.

    maxiter : int, optional
        The maximum number of iterations. The default is 4. The routine
        will automatically exit if no additional cosmic rays are
        identified in an iteration. If the routine is still identifying
        cosmic rays after four iterations, then you are likely digging
        into sources (e.g., saturated stars) and/or the noise. In
        that case, try inputting a ``mask`` or increasing the value of
        ``cr_threshold``.

    border_mode : str, optional
        The mode in which the array borders are handled during
        convolution and median filtering. The options are 'reflect',
        'constant', 'nearest', 'mirror', or 'wrap'. For 'constant', the
        fill value is 0. The default is 'mirror', which matches the
        original L.A.Cosmic algorithm.

    n_threads : int, optional
        The number of threads to use for the median filtering, which
        dominates the run time. The default is 1 (no multithreading).
        When ``n_threads`` > 1, the image is divided into chunks along
        the y-axis that are filtered concurrently. The results are
        identical to the single-threaded computation.

    Returns
    -------
    cleaned_image : `~numpy.ndarray` or `~astropy.units.Quantity`
        The cosmic-ray cleaned image. Only the pixels identified as
        cosmic rays differ from the input ``data``. It is a
        `~astropy.units.Quantity` with the units of ``data`` if the
        inputs have units. It is never a masked array.

    crmask : `~numpy.ndarray` (bool)
        A mask image of the identified cosmic rays.  Cosmic-ray pixels
        have a value of `True`.
    """
    data, data_mask = _split_masked_data(data)
    (data, error, background, effective_gain, readnoise,
     unit) = _strip_units(data, error, background, effective_gain, readnoise)
    _validate_inputs(data, mask, background)
    _validate_noise_inputs(error, effective_gain, readnoise, data.shape)
    _validate_options(border_mode, n_threads)

    block_size = 2
    selem = np.ones((3, 3), dtype=bool)

    nonfinite = ~np.isfinite(data)
    mask = nonfinite if mask is None else (mask | nonfinite)
    if data_mask is not None:
        mask = mask | data_mask
    unmasked = ~mask
    final_crmask = np.zeros(data.shape, dtype=bool)
    clean_data = np.array(data)
    if not unmasked.any():
        # No cosmic rays can be identified
        maxiter = 0
    elif mask.any():
        clean_data = _fill_masked_pixels(clean_data, mask, nonfinite)
    if background is not None:
        clean_data += background

    ncosmics_tot = 0
    for iteration in range(maxiter):
        laplacian_img = _laplacian(clean_data, border_mode)

        if error is None:
            med5_img = _median_filter(clean_data, 5, border_mode,
                                      n_threads).clip(min=1.e-5)
            error_image = (np.sqrt(effective_gain * med5_img + readnoise ** 2)
                           / effective_gain)
        else:
            error_image = error

        snr_img = laplacian_img / (block_size * error_image)
        # this is used to remove extended structures (larger than ~5x5)
        snr_img -= _median_filter(snr_img, 5, border_mode, n_threads)

        # used to remove compact bright objects
        med3_img = _median_filter(clean_data, 3, border_mode, n_threads)
        med7_img = _median_filter(med3_img, 7, border_mode, n_threads)
        finestruct_img = ((med3_img - med7_img) / error_image).clip(min=0.01)

        cr_mask1 = (snr_img > cr_threshold) & unmasked
        # NOTE: to follow the paper exactly, this condition should be
        # "> contrast * block_size".  "lacos_im.cl" uses simply "> contrast"
        cr_mask2 = (snr_img / finestruct_img) > contrast
        cr_mask = cr_mask1 & cr_mask2

        # grow cosmic rays by one pixel and check in snr_img
        neigh_mask = ndimage.binary_dilation(cr_mask, selem)
        cr_mask = cr_mask1 & neigh_mask
        # now grow one more pixel and lower the detection threshold
        neigh_mask = ndimage.binary_dilation(cr_mask, selem)
        cr_mask = (snr_img > neighbor_threshold) & unmasked & neigh_mask

        # previously unknown cosmic rays found in this iteration
        ncosmics = np.count_nonzero(cr_mask & ~final_crmask)
        final_crmask |= cr_mask
        ncosmics_tot += ncosmics
        log.debug(f'Iteration {iteration + 1}: Found {ncosmics} cosmic-ray '
                  f'pixels, Total: {ncosmics_tot}')
        if ncosmics == 0:
            break
        clean_data = _clean_masked_pixels(clean_data, final_crmask,
                                          final_crmask | mask)

    if background is not None:
        clean_data -= background

    # Only the cosmic-ray pixels are taken from the working image, so
    # that all other pixels are returned exactly as they were input
    clean_data = np.where(final_crmask, clean_data, data)
    if unit is not None:
        clean_data = clean_data << unit
    return clean_data, final_crmask


def _split_masked_data(data):
    """
    Split a masked array into its plain data array and its mask.

    Both `~numpy.ma.MaskedArray` and `~astropy.utils.masked.Masked`
    arrays are split. Any other input is returned unchanged with a mask
    of `None`.
    """
    if isinstance(data, Masked):
        return data.unmasked, data.mask
    if isinstance(data, np.ma.MaskedArray):
        return np.ma.getdata(data), np.ma.getmaskarray(data)
    return data, None


def _strip_units(data, error, background, effective_gain, readnoise):
    """
    Remove the units from the inputs to `remove_cosmics`.

    The inputs that define the image and its noise must either all be
    `~astropy.units.Quantity` objects or all be without units. The
    ``error`` and ``background`` are converted to the units of ``data``.
    The ``effective_gain`` is converted to the units of ``readnoise``
    divided by the units of ``data``.

    Returns the inputs without units, followed by the units of ``data``
    (`None` if the inputs do not have units).
    """
    inputs = {'data': data, 'error': error, 'background': background}
    if error is None:
        inputs |= {'effective_gain': effective_gain, 'readnoise': readnoise}
    inputs = {name: value for name, value in inputs.items()
              if value is not None}
    has_units = [isinstance(value, Quantity) for value in inputs.values()]
    if not any(has_units):
        return data, error, background, effective_gain, readnoise, None
    if not all(has_units):
        msg = (f'If any of {", ".join(inputs)} is a Quantity, then they '
               'must all be Quantity objects')
        raise ValueError(msg)

    unit = data.unit
    if error is not None:
        error = error.to_value(unit)
    elif effective_gain is not None and readnoise is not None:
        effective_gain = effective_gain.to_value(readnoise.unit / unit)
        readnoise = readnoise.value
    if background is not None:
        background = background.to_value(unit)
    return data.value, error, background, effective_gain, readnoise, unit


def _validate_array(value, name, shape=None):
    """
    Validate that an input is a plain `~numpy.ndarray`, optionally with
    a given shape.
    """
    if isinstance(value, (np.ma.MaskedArray, Masked)):
        msg = f'{name} must not be a masked array'
        raise TypeError(msg)
    if not isinstance(value, np.ndarray) or isinstance(value, Quantity):
        msg = f'{name} must be a numpy.ndarray'
        raise TypeError(msg)

    if shape is not None and value.shape != shape:
        msg = f'{name} must have the same shape as data'
        raise ValueError(msg)


def _validate_inputs(data, mask, background):
    """
    Validate the data, mask, and background inputs to `remove_cosmics`.
    """
    _validate_array(data, 'data')
    if data.ndim != 2:  # noqa: PLR2004
        msg = 'data must be a 2D array'
        raise ValueError(msg)
    if data.dtype.kind != 'f':
        msg = 'data must have a floating-point dtype'
        raise TypeError(msg)

    if mask is not None:
        _validate_array(mask, 'mask', data.shape)
        if mask.dtype != bool:
            msg = 'mask must have a boolean dtype'
            raise TypeError(msg)

    if background is not None and not np.isscalar(background):
        _validate_array(background, 'background', data.shape)


def _validate_noise_inputs(error, effective_gain, readnoise, shape):
    """
    Validate the inputs to `remove_cosmics` that define the noise.
    """
    if error is not None:
        _validate_array(error, 'error', shape)
        if np.any(error <= 0):
            msg = 'error must be positive'
            raise ValueError(msg)
        return

    if effective_gain is None or readnoise is None:
        msg = ('effective_gain and readnoise must be input if error '
               'is not input')
        raise ValueError(msg)
    if not np.isscalar(effective_gain):
        _validate_array(effective_gain, 'effective_gain', shape)
    if np.any(effective_gain <= 0):
        msg = 'effective_gain must be positive'
        raise ValueError(msg)


def _validate_options(border_mode, n_threads):
    """
    Validate the border mode and the number of threads.
    """
    if border_mode not in _LAPLACIAN_PAD_MODES:
        msg = ('border_mode must be one of '
               f'{", ".join(map(repr, _LAPLACIAN_PAD_MODES))}')
        raise ValueError(msg)

    if (isinstance(n_threads, bool)
            or not isinstance(n_threads, (int, np.integer))):
        msg = 'n_threads must be an integer'
        raise TypeError(msg)
    if n_threads < 1:
        msg = 'n_threads must be a positive integer'
        raise ValueError(msg)


def _laplacian(data, border_mode):
    """
    Compute the Laplacian of an image with its negative values set to
    zero.

    "lacos_im.cl" subsamples the image by a factor of two, convolves it
    with a Laplacian kernel, sets the negative values to zero, and
    block averages the result back to the original size. In the
    subsampled image, two of the four neighbors of a subpixel are in
    the same pixel. Its convolved value is therefore twice the pixel
    value minus the values of one vertical and one horizontal
    neighboring pixel. The same result is computed here from the four
    neighbors of each pixel, without making the subsampled image.
    """
    padded = np.pad(data, 1, mode=_LAPLACIAN_PAD_MODES[border_mode])
    twice = 2.0 * data
    upper = twice - padded[:-2, 1:-1]
    lower = twice - padded[2:, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]

    laplacian = np.maximum(upper - left, 0.0)
    laplacian += np.maximum(upper - right, 0.0)
    laplacian += np.maximum(lower - left, 0.0)
    laplacian += np.maximum(lower - right, 0.0)
    laplacian *= 0.25
    return laplacian


def _median_filter(data, size, border_mode, n_threads):
    """
    Median filter an image with a square window, using multiple threads.

    The image is divided into strips along the y-axis that are filtered
    concurrently. `scipy.ndimage.median_filter` releases the global
    interpreter lock (GIL). Each strip is filtered together with the
    rows next to it that its windows overlap, so the result is
    identical to filtering the whole image.
    """
    ny = data.shape[0]
    n_strips = min(n_threads, ny)
    if n_strips == 1:
        return ndimage.median_filter(data, size=size, mode=border_mode)

    half = size // 2
    edges = np.linspace(0, ny, n_strips + 1).astype(int)
    result = np.empty_like(data)

    def filter_strip(index):
        start, stop = edges[index], edges[index + 1]
        if border_mode == 'wrap':
            # The rows beyond the top and bottom image edges come from
            # the opposite edge of the image
            n_above = half
            strip = data[np.arange(start - half, stop + half) % ny]
        else:
            # The border mode is applied by the filter to the strips at
            # the top and bottom image edges
            n_above = min(start, half)
            strip = data[start - n_above:stop + half]
        filtered = ndimage.median_filter(strip, size=size, mode=border_mode)
        result[start:stop] = filtered[n_above:n_above + stop - start]

    with ThreadPoolExecutor(n_strips) as executor:
        list(executor.map(filter_strip, range(n_strips)))
    return result


def _fill_masked_pixels(data, mask, nonfinite):
    """
    Fill masked pixels in an image used to identify cosmic rays.

    The values of the masked pixels are used when identifying cosmic
    rays in their neighbors. A masked pixel that is lower than its
    surroundings (e.g., a dead pixel) makes its neighbors look like
    cosmic rays. To prevent that, each masked pixel that is non-finite
    or lower than the median of the unmasked pixels in a 5x5 window
    centered on it is replaced, in place, by that median. The median of
    all the unmasked pixels is used for masked pixels that have no
    unmasked pixels in their window.

    Masked pixels that are higher than the median (e.g., saturated
    stars) are not changed. Lowering them would make their neighbors
    look like cosmic rays.

    ``mask`` must include ``nonfinite`` and the image must have unmasked
    pixels.
    """
    unmasked = ~mask
    filled = np.where(mask, np.median(data[unmasked]), data)
    window = np.ones((5, 5), dtype=bool)
    has_neighbors = mask & ndimage.binary_dilation(unmasked, window)
    filled = _clean_masked_pixels(filled, has_neighbors, mask)

    low = nonfinite | (data < filled)
    data[low] = filled[low]
    return data


def _clean_masked_pixels(data, mask, bad_mask, *, size=5):
    """
    Clean masked pixels in an image.

    Each pixel in ``mask`` is replaced, in place, by the median of the
    good pixels in a 2D window of ``size`` centered on it. The good
    pixels are those that are not in ``bad_mask``, which must include
    ``mask``. If all pixels in the window are bad, then the window is
    increased in size until good pixels are found.

    If the image has no good pixels, then it is returned unchanged.
    """
    data_nanmask = np.where(bad_mask, np.nan, data)
    if np.isnan(data_nanmask).all():
        return data

    padded = np.pad(data_nanmask, size // 2, constant_values=np.nan)
    all_windows = sliding_window_view(padded, (size, size))
    yidx, xidx = mask.nonzero()

    # The windows of the masked pixels are copied in chunks to limit the
    # memory use
    nexpanded = 0
    for start in range(0, len(yidx), _CLEAN_CHUNK_SIZE):
        ychunk = yidx[start:start + _CLEAN_CHUNK_SIZE]
        xchunk = xidx[start:start + _CLEAN_CHUNK_SIZE]
        windows = all_windows[ychunk, xchunk].reshape(len(ychunk), -1)
        expand = np.isnan(windows).all(axis=1)
        data[ychunk[~expand], xchunk[~expand]] = np.nanmedian(
            windows[~expand], axis=1)

        for y, x in zip(ychunk[expand], xchunk[expand], strict=True):
            data[y, x] = _expanded_median(data_nanmask, y, x, size)
        nexpanded += np.count_nonzero(expand)

    if nexpanded > 0:
        log.debug(f'    Found {nexpanded} {size}x{size} masked regions while '
                  'cleaning.')
    return data


def _expanded_median(data_nanmask, y, x, size):
    """
    Compute the median of the smallest 2D window, larger than ``size``
    and centered on a pixel, that has pixels that are not NaN.

    The image must have at least one pixel that is not NaN.
    """
    half = size // 2
    goodpixels = np.array([])
    while len(goodpixels) == 0:
        half += 1  # keep the window size odd
        region = data_nanmask[max(y - half, 0):y + half + 1,
                              max(x - half, 0):x + half + 1]
        goodpixels = region[~np.isnan(region)]
    return np.median(goodpixels)
