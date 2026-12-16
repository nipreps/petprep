"""Tests for PET registration initialization and candidate selection, independent of ANTs."""

import json
from pathlib import Path

import nibabel as nb
import nitransforms as nt
import numpy as np
import pytest

from petprep.utils.pet_registration import (
    registration_initializations,
    registration_masks,
    select_registration,
)


def _save(path, data, affine=None):
    nb.Nifti1Image(
        np.asarray(data, dtype='float32'), np.eye(4) if affine is None else affine
    ).to_filename(path)
    return path


@pytest.mark.parametrize('radius', [-0.1, np.nan, np.inf])
def test_invalid_mask_dilation(tmp_path, radius):
    mask = _save(tmp_path / 'mask.nii', np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match='finite and nonnegative'):
        registration_masks(mask, radius)


def test_principal_axes_map_fixed_landmarks_to_moving(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = np.zeros((7, 9, 11))
    data[1:4, 2:7, 1:8] = 1  # Different variances along all three axes.
    fixed = _save(tmp_path / 'fixed.nii', data)
    mask = _save(tmp_path / 'mask.nii', data > 0)
    angle = np.deg2rad(25)
    c, s = np.cos(angle), np.sin(angle)
    affine = np.array([[c, -s, 0, 6], [s, c, 0, -5], [0, 0, 1, 3], [0, 0, 0, 1]])
    moving = _save(tmp_path / 'moving.nii', data, affine)

    files, names = registration_initializations(fixed, moving, mask)
    assert names == ['header', 'com', 'principalaxes']
    landmarks = [[1, 2, 1], [3, 6, 7], [2, 4, 4]]
    np.testing.assert_allclose(nt.linear.load(files[0]).map(landmarks), landmarks)
    np.testing.assert_allclose(
        nt.linear.load(files[2]).map(landmarks),
        nb.affines.apply_affine(affine, landmarks),
        atol=1e-6,
    )


@pytest.mark.parametrize('points', [1, 3], ids=['one-voxel', 'isotropic'])
def test_omit_indeterminate_axes(tmp_path, monkeypatch, points):
    monkeypatch.chdir(tmp_path)
    image = _save(tmp_path / 'image.nii', np.ones((points,) * 3))
    _, names = registration_initializations(image, image, image)
    assert names == ['header', 'com']


def test_omit_header_when_only_background_overlaps(tmp_path, monkeypatch):
    """The PET covers a corner of the template but none of its brain mask."""
    monkeypatch.chdir(tmp_path)
    x, y, z = np.indices((11, 11, 11)) - 5
    data = (x / 2) ** 2 + (y / 3) ** 2 + (z / 4) ** 2 <= 1
    fixed = _save(tmp_path / 'fixed.nii', data)
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = [10, 8, -8]
    moving = _save(tmp_path / 'moving.nii', data, affine)
    _, names = registration_initializations(fixed, moving, fixed)
    assert names == ['com', 'principalaxes']
    assert not (tmp_path / 'header.tfm').exists()


@pytest.mark.parametrize(
    ('moving_data', 'message'),
    [
        (np.zeros((3, 3)), 'finite 3D images'),
        (np.full((3, 3, 3), np.nan), 'finite 3D images'),
        (-np.ones((3, 3, 3)), 'positive intensity support'),
    ],
)
def test_invalid_initialization_images(tmp_path, moving_data, message):
    fixed = _save(tmp_path / 'fixed.nii', np.ones((3, 3, 3)))
    moving = _save(tmp_path / 'moving.nii', moving_data)
    with pytest.raises(ValueError, match=message):
        registration_initializations(fixed, moving, fixed)


def test_reject_mismatched_mask_grids(tmp_path):
    data = np.ones((4, 4, 4))
    fixed = _save(tmp_path / 'fixed.nii', data)
    mask = _save(tmp_path / 'mask.nii', data, np.diag([2, 1, 1, 1]))
    with pytest.raises(ValueError, match='share a grid'):
        registration_initializations(fixed, fixed, mask)
    with pytest.raises(ValueError, match='share a grid'):
        select_registration(fixed, mask, [], [], [], [])


def test_select_registration_uses_masked_mutual_information(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x, y, z = np.indices((4, 4, 4))
    fixed = _save(tmp_path / 'fixed.nii', x % 2)
    mask = _save(tmp_path / 'mask.nii', z < 2)
    reversed_contrast = np.where(z < 2, 1 - x % 2, np.nan)
    names = ['independent', 'inverted', 'constant', 'nonfinite', 'tie']
    images = [
        _save(tmp_path / 'independent.nii', y % 2),
        _save(tmp_path / 'inverted.nii', reversed_contrast),
        _save(tmp_path / 'constant.nii', np.ones(x.shape)),
        _save(tmp_path / 'nonfinite.nii', np.where(x == 0, np.nan, x)),
        fixed,
    ]
    forward = [f'{name}_forward.h5' for name in names]
    inverse = [f'{name}_inverse.h5' for name in names]
    selected_fwd, selected_inv, warped, report = select_registration(
        fixed, mask, images, forward, inverse, names
    )
    assert (selected_fwd, selected_inv, warped) == (forward[1], inverse[1], images[1])
    report = json.loads(Path(report).read_text())
    assert report['SelectedInitialization'] == 'inverted'
    assert [row['Initialization'] for row in report['Candidates']] == names
    scores = [row['MutualInformation'] for row in report['Candidates']]
    assert scores == [0, pytest.approx(np.log(2)), None, None, pytest.approx(np.log(2))]


@pytest.mark.parametrize(
    ('fixed_data', 'mask_data'),
    [
        (np.ones((2,) * 3), np.ones((2,) * 3)),
        (np.arange(8).reshape((2,) * 3), np.zeros((2,) * 3)),
        (np.full((2,) * 3, np.nan), np.ones((2,) * 3)),
    ],
    ids=['constant-fixed', 'empty-mask', 'nonfinite-fixed'],
)
def test_invalid_scoring_support(tmp_path, fixed_data, mask_data):
    fixed = _save(tmp_path / 'fixed.nii', fixed_data)
    mask = _save(tmp_path / 'mask.nii', mask_data)
    with pytest.raises(ValueError, match='varying fixed intensities'):
        select_registration(fixed, mask, [], [], [], [])


def test_invalid_registration_candidates(tmp_path):
    data = np.arange(8).reshape((2,) * 3)
    fixed = _save(tmp_path / 'fixed.nii', data)
    mask = _save(tmp_path / 'mask.nii', np.ones(data.shape))
    wrong_grid = _save(tmp_path / 'wrong_grid.nii', data, np.diag([1, 2, 1, 1]))
    with pytest.raises(ValueError, match='same fixed grid'):
        select_registration(fixed, mask, [wrong_grid], ['fwd'], ['inv'], ['header'])
    with pytest.raises(ValueError, match='No registration candidate'):
        select_registration(fixed, mask, [mask], ['fwd'], ['inv'], ['header'])


def test_all_initializations_failed(tmp_path):
    fixed = _save(tmp_path / 'fixed.nii', np.arange(8).reshape((2,) * 3))
    errors = ['All samples map outside moving image buffer', 'Joint PDF summed to zero']
    with pytest.raises(ValueError, match='No registration candidate.*header.*com.*Joint PDF'):
        select_registration(
            fixed, fixed, [None] * 2, [None] * 2, [None] * 2, ['header', 'com'], errors
        )
