import nibabel as nb
import numpy as np
import pytest
from nibabel.processing import smooth_image

from petprep.utils.reference_mask import generate_reference_region


def test_generate_reference_region_target_volume():
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[3:7, 3:7, 3:7] = 1
    img = nb.Nifti1Image(seg, np.eye(4))

    config = {
        'refmask_indices': [1],
        'smooth_fwhm_mm': 2.3548,
        'target_volume_ml': 0.04,
    }

    out_img = generate_reference_region(img, config)
    mask = out_img.get_fdata()
    voxel_vol_ml = np.prod(out_img.header.get_zooms()) / 1000.0
    volume_ml = mask.sum() * voxel_vol_ml
    assert np.isclose(volume_ml, config['target_volume_ml'], atol=0.001)


def test_generate_reference_region_exclude(tmp_path):
    data = np.zeros((5, 5, 5), dtype=np.uint8)
    data[2, 2, 2] = 1
    data[2, 2, 3] = 2
    seg = nb.Nifti1Image(data, np.eye(4))
    config = {'refmask_indices': [1, 2], 'exclude_indices': [2]}
    out = generate_reference_region(seg, config).get_fdata()
    assert out[2, 2, 3] == 0
    assert out[2, 2, 2] == 1
    assert out.sum() == 1


def test_generate_reference_region_exclude_dilate(tmp_path):
    data = np.zeros((5, 5, 5), dtype=np.uint8)
    data[2, 2, 2] = 1
    data[2, 2, 3] = 2
    seg = nb.Nifti1Image(data, np.eye(4))
    config = {
        'refmask_indices': [1, 2],
        'exclude_indices': [2],
        'dilate_by_voxels': 1,
    }
    out = generate_reference_region(seg, config).get_fdata()
    assert out.sum() == 0


def test_generate_reference_region_large_target_volume():
    seg = np.zeros((5, 5, 5), dtype=np.int16)
    seg[1:4, 1:4, 1:4] = 1
    img = nb.Nifti1Image(seg, np.eye(4))

    config = {
        'refmask_indices': [1],
        'smooth_fwhm_mm': 2.3548,
        'target_volume_ml': 10.0,
    }

    out_img = generate_reference_region(img, config)
    mask = out_img.get_fdata()
    assert mask.sum() == seg.sum()


def test_generate_reference_region_gm_threshold():
    seg = np.zeros((5, 5, 5), dtype=np.uint8)
    seg[2, 2, 2] = 1
    seg[3, 3, 3] = 1
    seg_img = nb.Nifti1Image(seg, np.eye(4))

    gm = np.zeros((5, 5, 5), dtype=np.float32)
    gm[2, 2, 2] = 0.4
    gm[3, 3, 3] = 0.8
    gm_img = nb.Nifti1Image(gm, np.eye(4))

    config = {'refmask_indices': [1], 'gm_prob_threshold': 0.5}

    out = generate_reference_region(seg_img, config, gm_probseg_img=gm_img)
    data = out.get_fdata()
    assert data.sum() == 1
    assert data[3, 3, 3] == 1


def test_generate_reference_region_anisotropic_smoothing_matches_nibabel():
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    seg = np.zeros((40, 40, 20), dtype=np.int16)
    # Region A: 12 x 12 x 6 mm (864 mm^3); Region B: 8 x 8 x 12 mm (768 mm^3).
    seg[4:16, 14:26, 8:11] = 1
    seg[24:32, 16:24, 7:13] = 1
    seg_img = nb.Nifti1Image(seg, affine)

    fwhm_mm = 10.0
    target_voxels = 20
    config = {
        'refmask_indices': [1],
        'smooth_fwhm_mm': fwhm_mm,
        'target_volume_ml': target_voxels * 2.0 / 1000.0,
    }

    out = generate_reference_region(seg_img, config).get_fdata()

    ref_smoothed = smooth_image(
        nb.Nifti1Image(seg.astype(np.float32), affine),
        fwhm_mm,
        mode='reflect',
    ).get_fdata()
    mask_indices = np.flatnonzero(seg > 0)
    order = np.argsort(-ref_smoothed.ravel()[mask_indices], kind='stable')
    expected = np.zeros(seg.shape, dtype=np.uint8)
    expected.flat[mask_indices[order[:target_voxels]]] = 1

    np.testing.assert_array_equal(out, expected)
    assert out[:20].sum() == 12
    assert out[20:].sum() == 8


def test_generate_reference_region_axis_permutation_invariance():
    seg = np.zeros((30, 30, 20), dtype=np.int16)
    seg[5:18, 6:19, 6:11] = 1
    seg[10:22, 12:24, 9:13] = 1

    config = {
        'refmask_indices': [1],
        'smooth_fwhm_mm': 10.0,
        'target_volume_ml': 0.2,
    }

    img_xyz = nb.Nifti1Image(seg, np.diag([1.0, 1.0, 2.0, 1.0]))
    img_zyx = nb.Nifti1Image(
        np.ascontiguousarray(np.transpose(seg, (2, 1, 0))),
        np.diag([2.0, 1.0, 1.0, 1.0]),
    )

    out_xyz = generate_reference_region(img_xyz, config).get_fdata()
    out_zyx = np.transpose(generate_reference_region(img_zyx, config).get_fdata(), (2, 1, 0))

    assert out_xyz.sum() == 100
    np.testing.assert_array_equal(out_xyz, out_zyx)


@pytest.mark.parametrize('target_volume_ml', [0.0, 0.001])
def test_generate_reference_region_zero_target_voxels_returns_empty(target_volume_ml):
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[3:7, 3:7, 3:7] = 1
    seg_img = nb.Nifti1Image(seg, np.diag([1.0, 1.0, 2.0, 1.0]))
    config = {
        'refmask_indices': [1],
        'smooth_fwhm_mm': 10.0,
        'target_volume_ml': target_volume_ml,
    }

    out = generate_reference_region(seg_img, config).get_fdata()
    assert out.sum() == 0


def test_generate_reference_region_zero_fwhm_respects_target_volume():
    seg = np.zeros((10, 10, 10), dtype=np.int16)
    seg[3:7, 3:7, 3:7] = 1
    seg_img = nb.Nifti1Image(seg, np.eye(4))
    config = {
        'refmask_indices': [1],
        'smooth_fwhm_mm': 0.0,
        'target_volume_ml': 0.04,
    }

    out = generate_reference_region(seg_img, config).get_fdata()
    assert out.sum() == 40
    assert np.all(seg[out > 0] == 1)


@pytest.mark.parametrize(
    ('field', 'bad_value'),
    [
        ('smooth_fwhm_mm', -1.0),
        ('smooth_fwhm_mm', np.nan),
        ('smooth_fwhm_mm', np.inf),
        ('target_volume_ml', -0.01),
        ('target_volume_ml', np.nan),
        ('target_volume_ml', np.inf),
    ],
)
def test_generate_reference_region_rejects_invalid_smoothing_and_volume(field, bad_value):
    seg = np.zeros((6, 6, 6), dtype=np.int16)
    seg[2:4, 2:4, 2:4] = 1
    seg_img = nb.Nifti1Image(seg, np.eye(4))
    config = {
        'refmask_indices': [1],
        'smooth_fwhm_mm': 5.0,
        'target_volume_ml': 0.004,
        field: bad_value,
    }

    with pytest.raises(ValueError, match=field):
        generate_reference_region(seg_img, config)
