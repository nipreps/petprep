import h5py
import nibabel as nb
import numpy as np
import pytest

from ...utils.transforms import load_transforms
from ..resampling import resample_image, resample_series


def test_resample_image_uses_target_grid(tmp_path):
    """Sample a rotated target grid through an ITK composite without requiring ANTs."""
    path = tmp_path / 'composite.h5'
    with h5py.File(path, 'w') as h5:
        h5['TransformGroup/0/TransformType'] = [b'CompositeTransform_double_3_3']
        affine = h5.create_group('TransformGroup/1')
        affine['TransformType'] = [b'AffineTransform_double_3_3']
        affine['TransformFixedParameters'] = np.zeros(3)
        affine['TransformParameters'] = np.r_[np.eye(3).ravel(), [0, -1, 0]]  # +1 in RAS y

    data = np.arange(3 * 4 * 7, dtype='float32').reshape((3, 4, 7))
    source = nb.Nifti1Image(data, np.eye(4))
    target_affine = [[0, -1, 0, 2], [1, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]
    target = nb.Nifti1Image(np.zeros((2, 3, 4)), target_affine)

    image = resample_image(source, target, load_transforms([path], [False]), order=0)

    np.testing.assert_array_equal(image.get_fdata(), data[::-1, 1:3, ::2].swapaxes(0, 1))


def test_resample_series_handles_3d_input():
    """3D inputs should be resampled as a single volume."""

    data = np.arange(8, dtype=np.float32).reshape((2, 2, 2))
    coordinates = np.indices(data.shape, dtype=np.float32)

    resampled = resample_series(
        data,
        coordinates,
        [np.eye(4)],
        output_dtype=np.float32,
        order=0,
    )

    assert resampled.shape == data.shape
    assert np.allclose(resampled, data)


def test_resample_series_rejects_mismatched_hmc_transforms():
    """HMC transform mappings must contain one affine per PET volume."""

    data = np.zeros((2, 2, 2, 2), dtype=np.float32)
    coordinates = np.indices(data.shape[:3], dtype=np.float32)

    with pytest.raises(ValueError, match='Head-motion transform count .* PET volumes'):
        resample_series(data, coordinates, [np.eye(4)], output_dtype=np.float32)
