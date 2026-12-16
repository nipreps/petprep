import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
from nipype.pipeline import engine as pe

from ...data import load as load_data
from ..reference_mask import ExtractRefRegion


def _create_seg(tmp_path: Path) -> Path:
    data = np.zeros((5, 5, 5), dtype=np.uint8)
    data[1, 1, 1] = 1
    data[2, 2, 2] = 2
    img = nb.Nifti1Image(data, np.eye(4))
    seg_file = tmp_path / 'seg.nii.gz'
    img.to_filename(seg_file)
    return seg_file


def _create_config(tmp_path: Path, indices, extra=None):
    cfg = {'testseg': {'region': {'refmask_indices': indices}}}
    if extra:
        cfg['testseg']['region'].update(extra)
    cfg_file = tmp_path / 'config.json'
    cfg_file.write_text(json.dumps(cfg))
    return cfg_file


def test_extract_refregion(tmp_path):
    seg = _create_seg(tmp_path)
    cfg = _create_config(tmp_path, [1])

    node = pe.Node(
        ExtractRefRegion(
            seg_file=str(seg),
            config_file=str(cfg),
            segmentation_type='testseg',
            region_name='region',
        ),
        name='er',
        base_dir=str(tmp_path),
    )
    res = node.run()
    out = nb.load(res.outputs.refmask_file).get_fdata()
    assert out[1, 1, 1] == 1
    assert out.sum() == 1


def test_extract_refregion_override(tmp_path):
    seg = _create_seg(tmp_path)
    cfg = _create_config(tmp_path, [1])

    node = pe.Node(
        ExtractRefRegion(
            seg_file=str(seg),
            config_file=str(cfg),
            segmentation_type='testseg',
            region_name='region',
            override_indices=[2],
        ),
        name='er2',
        base_dir=str(tmp_path),
    )
    res = node.run()
    out = nb.load(res.outputs.refmask_file).get_fdata()
    assert out[2, 2, 2] == 1
    assert out.sum() == 1


def test_extract_refregion_override_ignores_config(tmp_path):
    seg = _create_seg(tmp_path)
    cfg = _create_config(
        tmp_path,
        [1],
        {
            'exclude_indices': [2],
            'erode_by_voxels': 1,
        },
    )

    node = pe.Node(
        ExtractRefRegion(
            seg_file=str(seg),
            config_file=str(cfg),
            segmentation_type='testseg',
            region_name='region',
            override_indices=[2],
        ),
        name='er3',
        base_dir=str(tmp_path),
    )
    res = node.run()
    out = nb.load(res.outputs.refmask_file).get_fdata()
    assert out[2, 2, 2] == 1
    assert out.sum() == 1


def test_extract_refregion_override_missing_config(tmp_path):
    seg = _create_seg(tmp_path)
    cfg_file = tmp_path / 'config.json'
    cfg_file.write_text(json.dumps({'testseg': {}}))

    node = pe.Node(
        ExtractRefRegion(
            seg_file=str(seg),
            config_file=str(cfg_file),
            segmentation_type='testseg',
            region_name='missing',
            override_indices=[2],
        ),
        name='er4',
        base_dir=str(tmp_path),
    )
    res = node.run()
    out = nb.load(res.outputs.refmask_file).get_fdata()
    assert out[2, 2, 2] == 1
    assert out.sum() == 1


def test_extract_refregion_gm_threshold(tmp_path):
    data = np.zeros((5, 5, 5), dtype=np.uint8)
    data[1, 1, 1] = 1
    data[2, 2, 2] = 1
    seg = tmp_path / 'seg.nii.gz'
    nb.Nifti1Image(data, np.eye(4)).to_filename(seg)
    gm = np.zeros((5, 5, 5), dtype=np.float32)
    gm[1, 1, 1] = 0.4
    gm[2, 2, 2] = 0.8
    gm_file = tmp_path / 'gm.nii.gz'
    nb.Nifti1Image(gm, np.eye(4)).to_filename(gm_file)

    cfg = _create_config(tmp_path, [1], {'gm_prob_threshold': 0.5})

    node = pe.Node(
        ExtractRefRegion(
            seg_file=str(seg),
            gm_probseg=str(gm_file),
            config_file=str(cfg),
            segmentation_type='testseg',
            region_name='region',
        ),
        name='er5',
        base_dir=str(tmp_path),
    )
    res = node.run()
    out = nb.load(res.outputs.refmask_file).get_fdata()
    assert out.sum() == 1
    assert out[2, 2, 2] == 1


def test_extract_refregion_cc_from_aparcaseg_config(tmp_path):
    data = np.zeros((5, 5, 5), dtype=np.uint8)
    data[1, 1, 1] = 251
    data[1, 1, 2] = 252
    data[1, 1, 3] = 253
    data[1, 2, 1] = 254
    data[1, 2, 2] = 255
    data[2, 2, 2] = 250
    seg_file = tmp_path / 'aparc+aseg.nii.gz'
    nb.Nifti1Image(data, np.eye(4)).to_filename(seg_file)

    node = pe.Node(
        ExtractRefRegion(
            seg_file=str(seg_file),
            config_file=str(load_data('reference_mask/config.json')),
            segmentation_type='aparcaseg',
            region_name='cc',
        ),
        name='er_cc',
        base_dir=str(tmp_path),
    )
    res = node.run()
    out = nb.load(res.outputs.refmask_file).get_fdata()

    assert out.sum() == 5
    assert out[2, 2, 2] == 0


def test_inferior_cerebellum_atlas_partitions():
    config = json.loads(load_data('reference_mask/config.json').read_text())
    region = config['Diedrichsen2009']['inferiorcerebellum']
    assert sorted(region['refmask_indices']) == [6, *range(8, 29), 33, 34]
    assert sorted(region['superior_indices']) == [1, 2, 3, 4, 5, 7]
    assert sorted(region['cerebellar_cortex_indices']) == [8, 47]
    assert region['smooth_fwhm_mm'] == 8


def test_semiovale_with_no_surviving_voxels(tmp_path):
    result = ExtractRefRegion(
        seg_file=str(_create_seg(tmp_path)),
        config_file=str(load_data('reference_mask/config.json')),
        segmentation_type='wm',
        region_name='semiovale',
    ).run(cwd=tmp_path)
    assert not np.any(nb.load(result.outputs.refmask_file).dataobj)


def test_inferior_cerebellum_in_subject_cortex(tmp_path):
    affine = np.diag([2.0, 1.0, 3.0, 1.0])
    labels = np.zeros((40, 80, 10), dtype=np.int16)
    labels[14, 20, 5] = 6  # Vermis VI, inferior partition
    labels[18, 20, 5] = 7  # Right VI, superior partition
    cortex = np.zeros_like(labels)
    cortex[15, 20, 5] = 8  # Left cortex, closer to inferior
    cortex[14, 21, 5] = 47  # Right cortex, closer to inferior
    cortex[16, 20, 5] = 8  # Midpoint, positive tied scores
    cortex[17, 20, 5] = 47  # Closer to superior
    cortex[0, 0, 0] = 8  # Both scores zero
    cortex[14, 20, 5] = 7  # Left cerebellar white matter
    cortex[14, 19, 5] = 46  # Right cerebellar white matter
    cortex[15, 19, 5] = 3  # Cerebral cortex

    # At the inferior seed, two superior seeds 4 and 6 mm away have less
    # combined weight for an 8 mm FWHM. Ignoring the x voxel size flips the result.
    labels[20, 60, 5] = 17
    labels[18, 60, 5] = 1
    labels[23, 60, 5] = 2
    cortex[20, 60, 5] = 47
    seg_file = tmp_path / 'atlas.nii.gz'
    aparc_file = tmp_path / 'aparc+aseg.nii.gz'
    nb.Nifti1Image(labels, affine).to_filename(seg_file)
    nb.Nifti1Image(cortex, affine).to_filename(aparc_file)
    result = ExtractRefRegion(
        seg_file=str(seg_file),
        aparcaseg_file=str(aparc_file),
        config_file=str(load_data('reference_mask/config.json')),
        segmentation_type='Diedrichsen2009',
        region_name='inferiorcerebellum',
    ).run(cwd=tmp_path)

    expected = np.zeros_like(labels)
    expected[15, 20, 5] = 1
    expected[14, 21, 5] = 1
    expected[20, 60, 5] = 1
    image = nb.load(result.outputs.refmask_file)
    np.testing.assert_array_equal(image.get_fdata(), expected)
    np.testing.assert_allclose(image.affine, affine)


@pytest.mark.parametrize('problem', ['missing', 'shape', 'affine'])
def test_inferior_cerebellum_requires_aligned_cortex(tmp_path, problem):
    seg_file = _create_seg(tmp_path)
    interface = ExtractRefRegion(
        seg_file=str(seg_file),
        config_file=str(load_data('reference_mask/config.json')),
        segmentation_type='Diedrichsen2009',
        region_name='inferiorcerebellum',
    )
    if problem != 'missing':
        shape = (5, 5, 6) if problem == 'shape' else (5, 5, 5)
        affine = np.eye(4)
        if problem == 'affine':
            affine[0, 3] = 2
        aparc_file = tmp_path / 'aparc+aseg.nii.gz'
        nb.Nifti1Image(np.full(shape, 8, dtype=np.uint8), affine).to_filename(aparc_file)
        interface.inputs.aparcaseg_file = str(aparc_file)
    message = 'requires a FreeSurfer aparc' if problem == 'missing' else 'same anatomical grid'
    with pytest.raises(ValueError, match=message):
        interface.run(cwd=tmp_path)


def test_inferior_cerebellum_override_uses_atlas_labels(tmp_path):
    seg_file = _create_seg(tmp_path)
    result = ExtractRefRegion(
        seg_file=str(seg_file),
        config_file=str(load_data('reference_mask/config.json')),
        segmentation_type='Diedrichsen2009',
        region_name='inferiorcerebellum',
        override_indices=[2],
    ).run(cwd=tmp_path)

    np.testing.assert_array_equal(
        nb.load(result.outputs.refmask_file).get_fdata(), nb.load(seg_file).get_fdata() == 2
    )
