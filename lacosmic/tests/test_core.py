# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the core module.
"""

import tracemalloc

import astropy.units as u
import numpy as np
import pytest
from astropy import log
from astropy.utils.exceptions import AstropyDeprecationWarning
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_array_equal, assert_equal

import lacosmic as lacosmic_package
from lacosmic import lacosmic, remove_cosmics


@pytest.fixture
def scene():
    """
    Make a noise image with single-pixel cosmic rays.

    Returns the image, its error array, and the true cosmic-ray mask.
    """
    size = 25
    npts = 20
    rng = np.random.default_rng(12345)
    img = rng.standard_normal((size, size))
    xpos = rng.integers(0, size - 1, npts)
    ypos = rng.integers(0, size - 1, npts)
    crmask = np.zeros(img.shape, dtype=bool)
    crmask[ypos, xpos] = True
    data = img + 10.0 * crmask
    error = np.full(img.shape, 0.1)
    return data, error, crmask


def peak_memory(func):
    """
    Return the peak memory, in bytes, that is allocated while calling a
    function.
    """
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        func()
        return tracemalloc.get_traced_memory()[1] - start
    finally:
        tracemalloc.stop()


def assert_cleaned(clean, data, crmask):
    """
    Assert that only the cosmic-ray pixels were replaced, and that they
    were replaced by values consistent with the unit-variance noise.
    """
    assert_array_equal(clean[~crmask], data[~crmask])
    assert_allclose(clean[crmask], 0.0, atol=1.0)


class TestRemoveCosmics:
    """
    Tests for the remove_cosmics results.
    """

    def test_remove_cosmics(self, scene):
        """
        Test basic remove_cosmics.
        """
        data, error, crmask_ref = scene
        data_orig = data.copy()
        clean, crmask = remove_cosmics(data, 1, 40, 50, error=error)
        assert_array_equal(crmask, crmask_ref)
        assert_cleaned(clean, data, crmask_ref)
        assert_array_equal(data, data_orig)

    @pytest.mark.parametrize('maxiter', [1, 4])
    def test_background_scalar(self, scene, maxiter):
        """
        Test remove_cosmics with a scalar background.
        """
        data, error, crmask_ref = scene
        clean, crmask = remove_cosmics(data, 1, 40, 50, error=error,
                                       background=10, maxiter=maxiter)
        assert_array_equal(crmask, crmask_ref)
        assert_cleaned(clean, data, crmask_ref)

    def test_background_image(self, scene):
        """
        Test remove_cosmics with a 2D background image.
        """
        data, error, crmask_ref = scene
        background = np.full(data.shape, 10.0)
        clean, crmask = remove_cosmics(data, 1, 40, 50, error=error,
                                       background=background)
        assert_array_equal(crmask, crmask_ref)
        assert_cleaned(clean, data, crmask_ref)

    def test_background_float32(self):
        """
        Test that a large background does not change the unflagged
        pixels of a float32 image.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(0, 0.01, (32, 32)).astype(np.float32)
        error = np.full(data.shape, 0.01, dtype=np.float32)
        clean, crmask = remove_cosmics(data, 2, 5, 3, error=error,
                                       background=1000.0)
        assert_equal(np.count_nonzero(crmask), 0)
        assert_equal(clean.dtype, np.float32)
        assert_array_equal(clean, data)

    def test_noise_model(self, scene):
        """
        Test remove_cosmics with a scalar and a 2D effective gain.
        """
        data, _, crmask_ref = scene
        gain = np.full(data.shape, 4.0)
        result1 = remove_cosmics(data, 1, 5, 5, background=5,
                                 effective_gain=4.0, readnoise=0.5)
        result2 = remove_cosmics(data, 1, 5, 5, background=5,
                                 effective_gain=gain, readnoise=0.5)
        assert_array_equal(result1[1], crmask_ref)
        assert_array_equal(result1[0], result2[0])
        assert_array_equal(result1[1], result2[1])

    @pytest.mark.parametrize('border_mode', ['reflect', 'constant',
                                             'nearest', 'mirror', 'wrap'])
    def test_border_mode(self, scene, border_mode):
        """
        Test remove_cosmics with each border mode.
        """
        data, error, crmask_ref = scene
        _, crmask = remove_cosmics(data, 1, 40, 50, error=error,
                                   border_mode=border_mode)
        assert_array_equal(crmask, crmask_ref)

    def test_large_cosmics(self):
        """
        Test remove_cosmics cleaning with large cosmic rays.
        """
        data = np.ones((7, 7))
        data[1:6, 1:6] = 100.0
        crmask_ref = np.zeros((7, 7), dtype=bool)
        crmask_ref[1:6, 1:6] = True
        clean, crmask = remove_cosmics(data, 3, 2, 2, effective_gain=1,
                                       readnoise=0)
        assert_array_equal(crmask, crmask_ref)
        assert_array_equal(clean, np.ones((7, 7)))

    def test_many_cosmics(self):
        """
        Test an image where a large fraction of the pixels are cosmic
        rays, which must not need much more memory than an image with a
        single cosmic ray.
        """
        rng = np.random.default_rng(0)
        shape = (384, 384)
        cr_fraction = 0.3
        crmask_ref = rng.random(shape) < cr_fraction
        data = np.where(crmask_ref, 1000.0, 1.0)
        error = np.ones(shape)
        clean, crmask = remove_cosmics(data, 2, 5, 3, error=error)
        assert_array_equal(crmask, crmask_ref)
        assert_array_equal(clean, np.ones(shape))

        single = np.ones(shape)
        single[100, 100] = 1000.0
        peak_single = peak_memory(
            lambda: remove_cosmics(single, 2, 5, 3, error=error))
        peak_many = peak_memory(
            lambda: remove_cosmics(data, 2, 5, 3, error=error))
        assert_allclose(peak_many / peak_single, 1.0, atol=0.5)

    @pytest.mark.parametrize('dtype', ['>f4', '>f8', np.float16])
    def test_dtype(self, scene, dtype):
        """
        Test data that is not a native float32 or float64 array, such as
        the big-endian arrays read from FITS files.
        """
        data, error, crmask_ref = scene
        data = data.astype(dtype)
        native = data.astype(data.dtype.newbyteorder('='))
        expected = remove_cosmics(native, 1, 40, 50, error=error)
        clean, crmask = remove_cosmics(data, 1, 40, 50,
                                       error=error.astype(dtype))
        assert_array_equal(crmask, crmask_ref)
        assert_array_equal(crmask, expected[1])
        assert_array_equal(clean, expected[0])

    def test_peak_memory(self):
        """
        Test that the peak memory is a modest multiple of the image
        size.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(100, 5, (256, 256))
        data[128, 128] = 1000.0
        error = np.full(data.shape, 5.0)
        peak = peak_memory(
            lambda: remove_cosmics(data, 2, 5, 3, error=error))
        max_ratio = 16
        assert_array_equal(peak < max_ratio * data.nbytes, [True])

    def test_no_log_output(self, scene):
        """
        Test that remove_cosmics does not emit log messages at the
        default log level.
        """
        data, error, _ = scene
        with log.log_to_list() as log_list:
            remove_cosmics(data, 1, 40, 50, error=error)
        assert_equal(len(log_list), 0)


class TestThreads:
    """
    Tests for the remove_cosmics n_threads keyword.
    """

    @pytest.mark.parametrize('border_mode', ['reflect', 'constant',
                                             'nearest', 'mirror', 'wrap'])
    @pytest.mark.parametrize('n_threads', [2, 3, 100])
    def test_n_threads(self, scene, border_mode, n_threads):
        """
        Test that the results do not depend on the number of threads,
        including when it is larger than the number of image rows.
        """
        data, error, _ = scene
        # Bright cosmic rays on the image edges and corners
        data[[0, 0, 12, 24, 24], [0, 12, 24, 5, 24]] += 30.0
        expected = remove_cosmics(data, 1, 40, 50, error=error,
                                  border_mode=border_mode)
        result = remove_cosmics(data, 1, 40, 50, error=error,
                                border_mode=border_mode, n_threads=n_threads)
        assert_array_equal(result[0], expected[0])
        assert_array_equal(result[1], expected[1])
        assert_equal(np.count_nonzero(result[1][[0, 24, 24], [0, 5, 24]]), 3)

    def test_n_threads_noise_model(self, scene):
        """
        Test n_threads with the noise model and float32 data.
        """
        data, _, crmask_ref = scene
        data = data.astype(np.float32)
        kwargs = {'background': 5, 'effective_gain': 4.0, 'readnoise': 0.5}
        expected = remove_cosmics(data, 1, 5, 5, **kwargs)
        result = remove_cosmics(data, 1, 5, 5, n_threads=4, **kwargs)
        assert_equal(result[0].dtype, np.float32)
        assert_array_equal(result[0], expected[0])
        assert_array_equal(result[1], expected[1])
        assert_array_equal(result[1], crmask_ref)

    @pytest.mark.parametrize('n_threads', [0, -1])
    def test_n_threads_not_positive(self, scene, n_threads):
        """
        Test that n_threads must be positive.
        """
        data, error, _ = scene
        match = 'n_threads must be a positive integer'
        with pytest.raises(ValueError, match=match):
            remove_cosmics(data, 1, 40, 50, error=error, n_threads=n_threads)

    @pytest.mark.parametrize('n_threads', [2.0, '2', None, True])
    def test_n_threads_not_integer(self, scene, n_threads):
        """
        Test that n_threads must be an integer.
        """
        data, error, _ = scene
        match = 'n_threads must be an integer'
        with pytest.raises(TypeError, match=match):
            remove_cosmics(data, 1, 40, 50, error=error, n_threads=n_threads)


class TestMask:
    """
    Tests for the remove_cosmics mask handling.
    """

    def test_mask(self, scene):
        """
        Test that masked cosmic rays are neither flagged nor cleaned.
        """
        data, error, crmask_ref = scene
        mask = crmask_ref.copy()
        mask[0:10, 0:10] = False
        expected = crmask_ref & ~mask
        clean, crmask = remove_cosmics(data, 1, 40, 50, error=error,
                                       mask=mask)
        assert_array_equal(crmask, expected)
        assert_cleaned(clean, data, expected)

    def test_masked_neighbor(self):
        """
        Test that a masked pixel next to a cosmic ray is neither flagged
        nor cleaned.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(100, 3, (21, 21))
        data[10, 10] = 2000.0  # cosmic ray
        data[10, 11] = 5000.0  # masked pixel
        mask = np.zeros(data.shape, dtype=bool)
        mask[10, 11] = True
        error = np.full(data.shape, 3.0)
        clean, crmask = remove_cosmics(data, 2, 5, 3, error=error, mask=mask)
        assert_array_equal(crmask[10, 10:12], [True, False])
        assert_equal(clean[10, 11], data[10, 11])
        assert_allclose(clean[10, 10], 100.0, atol=10.0)

    @pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
    def test_nonfinite_data(self, value):
        """
        Test that a non-finite pixel is treated as masked and does not
        hide a neighboring cosmic ray.
        """
        rng = np.random.default_rng(1)
        data = rng.normal(100, 3, (40, 40))
        data[20, 20] = value
        data[20, 21] = 900.0  # cosmic ray next to the non-finite pixel
        data[30, 30] = 900.0
        error = np.full(data.shape, 3.0)
        clean, crmask = remove_cosmics(data, 2, 5, 3, error=error)
        assert_array_equal(crmask[20, 20:22], [False, True])
        assert_array_equal(crmask[30, 30], [True])
        assert_array_equal(clean[~crmask], data[~crmask])
        assert_equal(np.count_nonzero(~np.isfinite(clean[crmask])), 0)

    def test_masked_low_pixels(self):
        """
        Test that masked pixels with low values (e.g., a bad column) do
        not make their neighbors look like cosmic rays.
        """
        rng = np.random.default_rng(3)
        data = rng.normal(100, 3, (64, 64))
        data[:, 30] = 0.0
        data[10, 50] = -1000.0
        mask = np.zeros(data.shape, dtype=bool)
        mask[:, 30] = True
        mask[10, 50] = True
        error = np.full(data.shape, 3.0)
        clean, crmask = remove_cosmics(data, 2, 5, 3, error=error, mask=mask)
        assert_equal(np.count_nonzero(crmask), 0)
        assert_array_equal(clean, data)

    def test_masked_saturated_star(self):
        """
        Test that the unmasked wings of a star with a masked saturated
        core are not identified as cosmic rays.
        """
        rng = np.random.default_rng(3)
        yy, xx = np.mgrid[:61, :61]
        star = 2.0e6 * np.exp(-((xx - 30)**2 + (yy - 30)**2) / 8.0)
        saturation = 60000.0
        data = np.minimum(rng.normal(100, 5, star.shape) + star, saturation)
        mask = data >= saturation
        error = np.sqrt(data + 25.0)
        clean, crmask = remove_cosmics(data, 2, 5, 3, error=error, mask=mask)
        assert_equal(np.count_nonzero(crmask), 0)
        assert_array_equal(clean, data)

    def test_nonfinite_region(self):
        """
        Test that a large region of non-finite pixels does not make its
        neighbors look like cosmic rays and does not hide a cosmic ray
        next to it.
        """
        rng = np.random.default_rng(1)
        data = rng.normal(100, 3, (60, 60))
        data[15:45, 15:45] = np.nan
        data[30, 14] = 900.0  # cosmic ray next to the region
        error = np.full(data.shape, 3.0)
        clean, crmask = remove_cosmics(data, 2, 5, 3, error=error)
        assert_equal(np.count_nonzero(crmask), 1)
        assert_array_equal(crmask[30, 14], [True])
        assert_array_equal(clean[~crmask], data[~crmask])

    def test_isolated_unmasked_pixel(self):
        """
        Test that the only unmasked pixel of an image is not identified
        as a cosmic ray.
        """
        data = np.ones((9, 9))
        data[4, 4] = 1.0e4
        mask = np.ones(data.shape, dtype=bool)
        mask[4, 4] = False
        clean, crmask = remove_cosmics(data, 1, 2, 2, error=np.ones((9, 9)),
                                       mask=mask)
        assert_equal(np.count_nonzero(crmask), 0)
        assert_array_equal(clean, data)

    def test_all_pixels_flagged(self):
        """
        Test that the image is returned unchanged if all of its pixels
        are identified as cosmic rays, which leaves no pixels to clean
        them with.
        """
        data = np.ones((9, 9))
        clean, crmask = remove_cosmics(data, -1, -1, -1, error=np.ones((9, 9)))
        assert_equal(np.count_nonzero(~crmask), 0)
        assert_array_equal(clean, data)

    @pytest.mark.parametrize('value', [1.0, np.nan, np.inf])
    def test_all_masked(self, value):
        """
        Test that an image is returned unchanged if all of its pixels
        are masked or non-finite.
        """
        data = np.full((9, 9), value)
        mask = np.isfinite(data)
        clean, crmask = remove_cosmics(data, 1, 2, 2, error=np.ones((9, 9)),
                                       mask=mask)
        assert_equal(np.count_nonzero(crmask), 0)
        assert_array_equal(clean, data)


@pytest.mark.parametrize('masked_class', [np.ma.MaskedArray, Masked])
class TestMaskedData:
    """
    Tests for remove_cosmics with masked data arrays.
    """

    def test_masked_data(self, scene, masked_class):
        """
        Test that the mask of a masked data array is used as the mask
        and that the cleaned image is not a masked array.
        """
        data, error, crmask_ref = scene
        mask = crmask_ref.copy()
        mask[0:10, 0:10] = False
        expected = remove_cosmics(data, 1, 40, 50, error=error, mask=mask)
        clean, crmask = remove_cosmics(masked_class(data, mask=mask), 1, 40,
                                       50, error=error)
        assert_equal(type(clean), np.ndarray)
        assert_array_equal(clean, expected[0])
        assert_array_equal(crmask, expected[1])
        assert_array_equal(crmask, crmask_ref & ~mask)

    def test_mask_union(self, scene, masked_class):
        """
        Test that the mask of a masked data array is combined with the
        input mask.
        """
        data, error, crmask_ref = scene
        mask1 = crmask_ref.copy()
        mask1[0:10] = False
        mask2 = crmask_ref.copy()
        mask2[:, 0:10] = False
        expected = remove_cosmics(data, 1, 40, 50, error=error,
                                  mask=mask1 | mask2)
        clean, crmask = remove_cosmics(masked_class(data, mask=mask1), 1, 40,
                                       50, error=error, mask=mask2)
        assert_array_equal(clean, expected[0])
        assert_array_equal(crmask, expected[1])

    def test_no_masked_values(self, scene, masked_class):
        """
        Test a masked data array that has no masked values.
        """
        data, error, crmask_ref = scene
        clean, crmask = remove_cosmics(masked_class(data), 1, 40, 50,
                                       error=error)
        assert_equal(type(clean), np.ndarray)
        assert_array_equal(crmask, crmask_ref)
        assert_cleaned(clean, data, crmask_ref)


def test_masked_quantity(scene):
    """
    Test that a masked Quantity data array gives a Quantity that is not
    masked.
    """
    data, error, crmask_ref = scene
    mask = crmask_ref.copy()
    mask[0:10, 0:10] = False
    expected = remove_cosmics(data, 1, 40, 50, error=error, mask=mask)
    clean, crmask = remove_cosmics(Masked(data << u.Jy, mask=mask), 1, 40, 50,
                                   error=error << u.Jy)
    assert_equal(type(clean), u.Quantity)
    assert_equal(clean.unit, u.Jy)
    assert_array_equal(clean.value, expected[0])
    assert_array_equal(crmask, expected[1])


class TestInputValidation:
    """
    Tests for the remove_cosmics input validation.
    """

    @pytest.mark.parametrize('dtype', [np.int32, np.uint16, bool])
    def test_data_dtype(self, scene, dtype):
        """
        Test that non-floating-point data raises an error.
        """
        data, error, _ = scene
        match = 'data must have a floating-point dtype'
        with pytest.raises(TypeError, match=match):
            remove_cosmics(data.astype(dtype), 1, 40, 50, error=error)

    @pytest.mark.parametrize('name', ['data', 'error', 'mask', 'background',
                                      'effective_gain'])
    def test_not_ndarray(self, scene, name):
        """
        Test that inputs that are not arrays raise an error.
        """
        data, error, crmask = scene
        kwargs = {'data': data, 'error': error, 'mask': crmask,
                  'background': np.zeros(data.shape),
                  'effective_gain': np.ones(data.shape)}
        kwargs[name] = kwargs[name].tolist()
        if name == 'effective_gain':
            kwargs['error'] = None
            kwargs['readnoise'] = 1.0

        match = f'{name} must be a numpy.ndarray'
        with pytest.raises(TypeError, match=match):
            remove_cosmics(kwargs.pop('data'), 1, 40, 50, **kwargs)

    @pytest.mark.parametrize('name', ['error', 'mask', 'background',
                                      'effective_gain'])
    @pytest.mark.parametrize('masked_class', [np.ma.MaskedArray, Masked])
    def test_masked_not_allowed(self, scene, name, masked_class):
        """
        Test that masked arrays raise an error for all inputs except for
        the data.
        """
        data, error, crmask = scene
        kwargs = {'error': error, 'mask': crmask,
                  'background': np.zeros(data.shape),
                  'effective_gain': np.ones(data.shape)}
        kwargs[name] = masked_class(kwargs[name])
        if name == 'effective_gain':
            kwargs['error'] = None
            kwargs['readnoise'] = 1.0

        match = f'{name} must not be a masked array'
        with pytest.raises(TypeError, match=match):
            remove_cosmics(data, 1, 40, 50, **kwargs)

    def test_error_scalar(self, scene):
        """
        Test that a scalar error raises an error.
        """
        data, _, _ = scene
        match = 'error must be a numpy.ndarray'
        with pytest.raises(TypeError, match=match):
            remove_cosmics(data, 1, 40, 50, error=0.1)

    def test_mask_quantity(self, scene):
        """
        Test that a Quantity mask raises an error.
        """
        data, error, crmask = scene
        match = 'mask must be a numpy.ndarray'
        with pytest.raises(TypeError, match=match):
            remove_cosmics(data, 1, 40, 50, error=error, mask=crmask * u.adu)

    def test_mask_dtype(self, scene):
        """
        Test that a mask that is not boolean raises an error.
        """
        data, error, crmask = scene
        match = 'mask must have a boolean dtype'
        with pytest.raises(TypeError, match=match):
            remove_cosmics(data, 1, 40, 50, error=error,
                           mask=crmask.astype(int))

    @pytest.mark.parametrize('shape', [(25,), (2, 25, 25)])
    def test_data_ndim(self, shape):
        """
        Test that data that is not 2D raises an error.
        """
        match = 'data must be a 2D array'
        with pytest.raises(ValueError, match=match):
            remove_cosmics(np.ones(shape), 1, 40, 50, error=np.ones(shape))

    @pytest.mark.parametrize('name', ['error', 'mask', 'background',
                                      'effective_gain'])
    @pytest.mark.parametrize('shape', [(25,), (7, 7)])
    def test_shape(self, scene, name, shape):
        """
        Test that an array whose shape differs from the data raises an
        error, including a shape that broadcasts to the data shape.
        """
        data, error, _ = scene
        kwargs = {'error': error, 'readnoise': 1.0}
        if name == 'effective_gain':
            kwargs['error'] = None
        kwargs[name] = np.ones(shape, dtype=bool if name == 'mask' else float)
        match = f'{name} must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            remove_cosmics(data, 1, 40, 50, **kwargs)

    def test_border_mode_invalid(self, scene):
        """
        Test that an invalid border mode raises an error.
        """
        data, error, _ = scene
        match = 'border_mode must be one of'
        with pytest.raises(ValueError, match=match):
            remove_cosmics(data, 1, 40, 50, error=error, border_mode='edge')

    @pytest.mark.parametrize('value', [0.0, -1.0])
    def test_error_not_positive(self, scene, value):
        """
        Test that an error array with non-positive values raises an
        error.
        """
        data, error, _ = scene
        error[3, 4] = value
        match = 'error must be positive'
        with pytest.raises(ValueError, match=match):
            remove_cosmics(data, 1, 40, 50, error=error)

    @pytest.mark.parametrize('value', [0.0, -1.0])
    @pytest.mark.parametrize('as_array', [False, True])
    def test_gain_not_positive(self, scene, value, as_array):
        """
        Test that a non-positive effective gain raises an error.
        """
        data, _, _ = scene
        gain = value
        if as_array:
            gain = np.ones(data.shape)
            gain[3, 4] = value
        match = 'effective_gain must be positive'
        with pytest.raises(ValueError, match=match):
            remove_cosmics(data, 1, 40, 50, effective_gain=gain, readnoise=1)

    @pytest.mark.parametrize('kwargs', [{'effective_gain': 1},
                                        {'readnoise': 0}])
    @pytest.mark.parametrize('maxiter', [0, 4])
    def test_missing_noise_inputs(self, scene, kwargs, maxiter):
        """
        Test that an error is raised if the error array and either
        effective_gain or readnoise are not input.
        """
        data, _, _ = scene
        match = 'effective_gain and readnoise must be input if error is not'
        with pytest.raises(ValueError, match=match):
            remove_cosmics(data, 3, 2, 2, maxiter=maxiter, **kwargs)


class TestQuantity:
    """
    Tests for remove_cosmics with Quantity inputs.
    """

    def test_error(self, scene):
        """
        Test that Quantity inputs give the same results as arrays and
        that the cleaned image has the units of the data.
        """
        data, error, _ = scene
        expected = remove_cosmics(data, 1, 40, 50, error=error, background=10)
        clean, crmask = remove_cosmics(data << u.Jy, 1, 40, 50,
                                       error=error << u.Jy,
                                       background=10 << u.Jy)
        assert_equal(clean.unit, u.Jy)
        assert_array_equal(clean.value, expected[0])
        assert_array_equal(crmask, expected[1])

    def test_convertible_units(self, scene):
        """
        Test that the error and background are converted to the units of
        the data.
        """
        data, error, _ = scene
        background = np.full(data.shape, 10.0)
        expected = remove_cosmics(data, 1, 40, 50, error=error,
                                  background=background)
        clean, crmask = remove_cosmics(data << u.Jy, 1, 40, 50,
                                       error=(error * 1000) << u.mJy,
                                       background=(background * 1000) << u.mJy)
        assert_equal(clean.unit, u.Jy)
        assert_allclose(clean.value, expected[0], rtol=1e-12)
        assert_array_equal(crmask, expected[1])

    def test_noise_model(self, scene):
        """
        Test Quantity inputs with an effective gain and a read noise.
        """
        data, _, _ = scene
        gain = np.full(data.shape, 4.0)
        expected = remove_cosmics(data, 1, 5, 5, background=5,
                                  effective_gain=gain, readnoise=0.5)
        unit = u.electron / u.adu
        clean, crmask = remove_cosmics(data << u.adu, 1, 5, 5,
                                       background=5 << u.adu,
                                       effective_gain=gain << unit,
                                       readnoise=0.5 << u.electron)
        assert_equal(clean.unit, u.adu)
        assert_array_equal(clean.value, expected[0])
        assert_array_equal(crmask, expected[1])

    @pytest.mark.parametrize('name', ['data', 'error', 'background',
                                      'effective_gain', 'readnoise'])
    def test_mixed_units(self, scene, name):
        """
        Test that an error is raised if only some of the inputs are
        Quantity objects.
        """
        data, error, _ = scene
        kwargs = {'data': data << u.adu, 'background': 10 << u.adu}
        if name in ('effective_gain', 'readnoise'):
            kwargs['effective_gain'] = 4.0 << (u.electron / u.adu)
            kwargs['readnoise'] = 0.5 << u.electron
        else:
            kwargs['error'] = error << u.adu
        kwargs[name] = kwargs[name].value

        match = 'is a Quantity, then they must all be Quantity objects'
        with pytest.raises(ValueError, match=match):
            remove_cosmics(kwargs.pop('data'), 1, 40, 50, **kwargs)

    def test_incompatible_units(self, scene):
        """
        Test that an error is raised if the units of the inputs are not
        compatible.
        """
        data, error, _ = scene
        match = 'are not convertible'
        with pytest.raises(u.UnitConversionError, match=match):
            remove_cosmics(data << u.adu, 1, 40, 50, error=error << u.s)

        with pytest.raises(u.UnitConversionError, match=match):
            remove_cosmics(data << u.adu, 1, 40, 50,
                           effective_gain=4.0 << u.s,
                           readnoise=0.5 << u.electron)

    def test_missing_noise_inputs(self, scene):
        """
        Test that an error is raised if the data is a Quantity and the
        error array and readnoise are not input.
        """
        data, _, _ = scene
        match = 'effective_gain and readnoise must be input if error is not'
        with pytest.raises(ValueError, match=match):
            remove_cosmics(data << u.adu, 1, 40, 50,
                           effective_gain=4.0 << (u.electron / u.adu))


def test_lacosmic_deprecated(scene):
    """
    Test that the deprecated lacosmic function warns and returns the
    same result as remove_cosmics.
    """
    data, error, _ = scene
    match = 'The lacosmic function is deprecated'
    with pytest.warns(AstropyDeprecationWarning, match=match):
        result = lacosmic(data, 1, 40, 50, error=error)
    expected = remove_cosmics(data, 1, 40, 50, error=error)
    assert_array_equal(result[0], expected[0])
    assert_array_equal(result[1], expected[1])


def test_positional_optional_arguments(scene):
    """
    Test that passing optional arguments positionally is deprecated.
    """
    data, error, _ = scene
    mask = np.zeros(data.shape, dtype=bool)
    match = 'will be disallowed in a future release: error, mask'
    with pytest.warns(AstropyDeprecationWarning, match=match):
        result = remove_cosmics(data, 1, 40, 50, error, mask)
    expected = remove_cosmics(data, 1, 40, 50, error=error, mask=mask)
    assert_array_equal(result[0], expected[0])
    assert_array_equal(result[1], expected[1])


def test_missing_attribute():
    """
    Test that accessing a missing package attribute raises an
    AttributeError.
    """
    match = "module 'lacosmic' has no attribute 'missing'"
    with pytest.raises(AttributeError, match=match):
        _ = lacosmic_package.missing
