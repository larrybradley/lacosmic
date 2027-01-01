# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Module to remove cosmic rays from an astronomical image using the
L.A.Cosmic algorithm (van Dokkum 2001; PASP 113, 1420).
"""

import numpy as np
from astropy import log
from astropy.nddata import block_reduce, block_replicate
from astropy.units import Quantity
from astropy.utils.decorators import deprecated
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage

__all__ = ['remove_cosmics']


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


def remove_cosmics(data, contrast, cr_threshold, neighbor_threshold,
                   error=None, mask=None, background=None, effective_gain=None,
                   readnoise=None, maxiter=4, border_mode='mirror'):
    r"""
    Remove cosmic rays from an astronomical image using the L.A.Cosmic
    algorithm.

    The `L.A.Cosmic <http://www.astro.yale.edu/dokkum/lacosmic/>`_
    algorithm is based on Laplacian edge detection and
    is described in `van Dokkum 2001 (PASP 113, 1420)
    <https://ui.adsabs.harvard.edu/abs/2001PASP..113.1420V/abstract>`_.

    Parameters
    ----------
    data : 2D `~numpy.ndarray`
        The 2D array of the image. It must have a floating-point dtype.
        Non-finite values (NaN or inf) are treated as masked.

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

    error : 2D `~numpy.ndarray`, optional
        The 1-sigma errors of the input ``data``.  If ``error`` is not
        input, then ``effective_gain`` and ``readnoise`` will be used to
        construct an approximate model of the ``error``.  If ``error``
        is input, it will override the ``effective_gain`` and
        ``readnoise`` parameters.  ``error`` must have the same shape as
        ``data`` and its values must be positive.

    mask : 2D bool `~numpy.ndarray`, optional
        A boolean mask, with the same shape as ``data``, where a `True`
        value indicates the corresponding element of ``data`` is masked.
        Masked pixels are never identified as cosmic rays and are
        returned unchanged. They are also excluded when cleaning the
        neighboring cosmic rays. Cosmic rays next to bright masked
        pixels are less likely to be identified. It is highly
        recommended that saturated stars be included in ``mask``.

    background : float or 2D `~numpy.ndarray`, optional
        The background level previously subtracted from the input
        ``data``.  ``background`` may either be a scalar value or a 2D
        image with the same shape as the input ``data``.  If the input
        ``data`` has not been background subtracted, then set
        ``background=None`` (default).

    effective_gain : float or 2D `~numpy.ndarray`, optional
        Ratio of counts (e.g., electrons or photons) to the units of
        ``data``.  For example, if your input ``data`` are in units of
        ADU, then ``effective_gain`` should represent electrons/ADU.  If
        your input ``data`` are in units of electrons/s then
        ``effective_gain`` should be the exposure time (or an exposure
        time map).  ``effective_gain`` must be positive.
        ``effective_gain`` and ``readnoise`` must be specified if
        ``error`` is not input.

    readnoise : float, optional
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

    Returns
    -------
    cleaned_image : `~numpy.ndarray`
        The cosmic-ray cleaned image. Only the pixels identified as
        cosmic rays differ from the input ``data``.

    crmask : `~numpy.ndarray` (bool)
        A mask image of the identified cosmic rays.  Cosmic-ray pixels
        have a value of `True`.
    """
    _validate_inputs(data, mask, background)
    _validate_noise_inputs(error, effective_gain, readnoise, data.shape)

    block_size = 2
    kernel = np.array([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]])
    selem = np.ones((3, 3), dtype=bool)

    nonfinite = ~np.isfinite(data)
    mask = nonfinite if mask is None else (mask | nonfinite)
    unmasked = ~mask
    final_crmask = np.zeros(data.shape, dtype=bool)
    if not unmasked.any():
        return np.array(data), final_crmask

    clean_data = np.array(data)
    if mask.any():
        clean_data = _fill_masked_pixels(clean_data, mask, nonfinite)
    if background is not None:
        clean_data += background

    ncosmics_tot = 0
    for iteration in range(maxiter):
        # The subsampled image is convolved, clipped, and then averaged
        # back to the original size, as in "lacos_im.cl"
        sampled_img = block_replicate(clean_data, block_size,
                                      conserve_sum=False)
        convolved_img = ndimage.convolve(sampled_img, kernel,
                                         mode=border_mode).clip(min=0.0)
        laplacian_img = block_reduce(convolved_img, block_size, func=np.mean)

        if error is None:
            med5_img = ndimage.median_filter(clean_data, size=5,
                                             mode=border_mode).clip(min=1.e-5)
            error_image = (np.sqrt(effective_gain * med5_img + readnoise ** 2)
                           / effective_gain)
        else:
            error_image = error

        snr_img = laplacian_img / (block_size * error_image)
        # this is used to remove extended structures (larger than ~5x5)
        snr_img -= ndimage.median_filter(snr_img, size=5, mode=border_mode)

        # used to remove compact bright objects
        med3_img = ndimage.median_filter(clean_data, size=3, mode=border_mode)
        med7_img = ndimage.median_filter(med3_img, size=7, mode=border_mode)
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
    return np.where(final_crmask, clean_data, data), final_crmask


def _validate_array(value, name, shape=None):
    """
    Validate that an input is a plain `~numpy.ndarray`, optionally with
    a given shape.
    """
    if (not isinstance(value, np.ndarray)
            or isinstance(value, (np.ma.MaskedArray, Quantity))):
        msg = (f'{name} must be a numpy.ndarray that is not a masked array '
               'or a Quantity')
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


def _clean_masked_pixels(data, mask, bad_mask, size=5):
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
    yidx, xidx = mask.nonzero()
    windows = sliding_window_view(padded, (size, size))[yidx, xidx]
    windows = windows.reshape(len(yidx), -1)
    expand = np.isnan(windows).all(axis=1)
    data[yidx[~expand], xidx[~expand]] = np.nanmedian(windows[~expand], axis=1)

    for y, x in zip(yidx[expand], xidx[expand], strict=True):
        data[y, x] = _expanded_median(data_nanmask, y, x, size)
    if (nexpanded := np.count_nonzero(expand)) > 0:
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
