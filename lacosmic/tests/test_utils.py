# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the utils module.
"""

import numpy as np
from numpy.testing import assert_allclose, assert_array_less
from scipy.ndimage import gaussian_filter

from lacosmic.utils import make_cosmic_rays, make_gaussian_sources


def test_make_cosmic_rays_width():
    """
    Test that a nonzero width smooths the cosmic ray trails with a
    Gaussian filter.
    """
    shape = (50, 50)
    sharp = make_cosmic_rays(shape, n_cosmics=10, seed=0)
    smooth = make_cosmic_rays(shape, n_cosmics=10, width=1.5, seed=0)
    assert_allclose(smooth, gaussian_filter(sharp, sigma=1.5))


def test_make_cosmic_rays_intensity():
    """
    Test that the total intensity of a cosmic ray is its intensity per
    pixel times the length of its trail.
    """
    image = make_cosmic_rays((400, 400), n_cosmics=1, length_range=(10, 10),
                             intensity_range=(100, 100), seed=3)
    assert_allclose(image.sum(), 1000.0)


def test_make_cosmic_rays_edges():
    """
    Test that the parts of the trails that are outside of the image are
    not added to the pixels at the image edges.
    """
    image = make_cosmic_rays((64, 64), n_cosmics=5000, length_range=(20, 20),
                             seed=1)
    edges = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    inner = np.concatenate((image[1], image[-2], image[:, 1], image[:, -2]))
    assert_array_less(edges.mean(), inner.mean())


def test_make_gaussian_sources():
    """
    Test the image and error array made by make_gaussian_sources.
    """
    shape = (30, 40)
    data, error = make_gaussian_sources(shape, n_sources=5, noise_level=2,
                                        seed=0)
    assert_allclose(data.shape, shape)
    assert_allclose(error, np.full(shape, 2))

    data2, _ = make_gaussian_sources(shape, n_sources=5, noise_level=2,
                                     seed=0)
    assert_allclose(data, data2, rtol=0)

    noise, _ = make_gaussian_sources(shape, n_sources=0, noise_level=2,
                                     seed=0)
    assert_allclose(noise.std(), 2, rtol=0.1)

    sources, _ = make_gaussian_sources(shape, n_sources=5, noise_level=0,
                                       seed=0)
    assert_allclose(np.abs(sources), sources, rtol=0)
    assert_array_less(0, sources.max())
