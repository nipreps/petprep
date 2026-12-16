"""Validate the resources and images used by the PET-only workflow."""

from hashlib import sha256
from shutil import which

import nibabel as nb
import nitransforms as nt
import numpy as np
import pytest

from petprep.utils import pet_only


@pytest.fixture
def template_files(monkeypatch, tmp_path):
    """A TemplateFlow template, mask, and discrete atlas on the same grid."""
    import templateflow.api as tf

    files = {}
    for suffix in ('T1w', 'mask', 'dseg'):
        files[suffix] = tmp_path / f'{suffix}.nii.gz'
        nb.Nifti1Image(np.ones((3, 3, 3), dtype='int16'), np.eye(4)).to_filename(files[suffix])
    files['labels'] = tmp_path / 'dseg.tsv'
    files['labels'].write_text('index\tname\n1\tone\n')
    monkeypatch.setattr(
        tf,
        'get',
        lambda suffix, extension, **kwargs: files['labels' if extension == '.tsv' else suffix],
    )
    return files


@pytest.mark.parametrize(
    ('suffix', 'data', 'affine', 'message'),
    [
        ('T1w', np.ones((2, 2, 2, 2)), np.eye(4), 'finite, nonempty 3D'),
        ('mask', np.zeros((3, 3, 3)), np.eye(4), 'finite, nonempty 3D'),
        ('dseg', np.full((3, 3, 3), np.nan), np.eye(4), 'finite, nonempty 3D'),
        ('dseg', np.full((3, 3, 3), 10000.01), np.eye(4), 'discrete integer labels'),
        ('mask', np.ones((1, 2, 3)), np.eye(4), 'must share a grid'),
        ('mask', np.ones((3, 3, 3)), np.diag([2, 2, 2, 1]), 'must share a grid'),
    ],
    ids=['4d-template', 'empty-mask', 'nonfinite-atlas', 'fractional-atlas', 'shape', 'affine'],
)
def test_invalid_template_images(template_files, suffix, data, affine, message):
    nb.Nifti1Image(data, affine).to_filename(template_files[suffix])
    with pytest.raises(ValueError, match=message):
        pet_only.resolve_resources('MNI152NLin2009cAsym', {}, 'MASSP20')


@pytest.mark.parametrize(
    ('table', 'message'),
    [
        ('index\tlabel\n1\tone', 'index and name columns'),
        ('index\tname\nX\tone', 'indices must be integers'),
        ('index\tname\n1.5\tone', 'indices must be integers'),
        ('index\tname\n1\t', 'names must be present'),
        ('index\tname\n1\tframe_start', 'timing column names'),
        ('index\tname\n1\tone\n1\tother', 'must be unique'),
        ('index\tname\n1\tone\n2\tone', 'must be unique'),
        ('index\tname\n2\ttwo', 'labels missing from its table'),
    ],
)
def test_invalid_template_labels(template_files, table, message):
    template_files['labels'].write_text(table + '\n')
    with pytest.raises(ValueError, match=message):
        pet_only.resolve_resources('MNI152NLin2009cAsym', {}, 'MASSP20')


@pytest.mark.parametrize('strategy', ['template', 'twa'])
def test_single_frame_reference_preserves_header(tmp_path, monkeypatch, strategy):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / 'pet.nii.gz'
    data = np.arange(24, dtype='int16').reshape(2, 3, 4, 1)
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    image = nb.Nifti1Image(data, affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    image.header.set_xyzt_units('mm', 'sec')
    image.to_filename(source)
    ref = nb.load(pet_only.prepare_reference(str(source), str(source), {}, strategy))
    np.testing.assert_array_equal(ref.get_fdata(), data[..., 0])
    np.testing.assert_array_equal(ref.affine, affine)
    assert ref.header.get_xyzt_units() == ('mm', 'sec')
    assert ref.get_data_dtype() == data.dtype
    assert ref.header['qform_code'] == ref.header['sform_code'] == 1


@pytest.mark.parametrize(
    ('strategy', 'expected'), [('template', 5), ('twa', 5), ('sum', 8), ('first5min', 4)]
)
def test_dynamic_pet_reference_without_hmc(tmp_path, monkeypatch, strategy, expected):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / 'pet.nii.gz'
    data = np.ones((3, 3, 3, 2), dtype='float32') * [2, 6]
    nb.Nifti1Image(data, np.eye(4)).to_filename(source)
    metadata = {'FrameTimesStart': [0, 150], 'FrameDuration': [150, 450]}
    ref = nb.load(pet_only.prepare_reference(str(source), str(source), metadata, strategy))
    np.testing.assert_allclose(ref.get_fdata(), expected)
    assert ref.shape == data.shape[:3]


def test_unknown_reference_strategy():
    with pytest.raises(ValueError, match='Unsupported PET-only reference strategy'):
        pet_only.prepare_reference('pet.nii.gz', None, {}, 'unknown')


@pytest.mark.parametrize(('shape', 'nframes'), [((3, 3, 3), 1), ((3, 3, 3, 2), 2)])
def test_identity_motion_and_cached_pair(tmp_path, monkeypatch, shape, nframes):
    monkeypatch.chdir(tmp_path)
    pet, ref = tmp_path / 'pet.nii.gz', tmp_path / 'petref.nii.gz'
    nb.Nifti1Image(np.ones(shape), np.eye(4)).to_filename(pet)
    nb.Nifti1Image(np.ones(shape[:3]), np.eye(4)).to_filename(ref)
    transforms = pet_only.identity_motion(str(pet))
    matrices = nt.linear.load(transforms, fmt='itk').matrix.reshape(-1, 4, 4)
    np.testing.assert_array_equal(matrices, np.repeat(np.eye(4)[None, ...], nframes, axis=0))
    cache = {'hmc_petref': [ref], 'transforms': {'hmc': [transforms]}}
    assert pet_only.select_motion_derivatives(cache, nframes) == (str(ref), transforms)


def test_invalid_motion_references(tmp_path):
    cache = {'hmc_petref': [], 'transforms': {'hmc': []}}
    assert pet_only.select_motion_derivatives(cache, 2) == (None, None)
    cache['hmc_petref'] = ['first.nii.gz', 'second.nii.gz']
    with pytest.raises(ValueError, match='Ambiguous precomputed HMC reference'):
        pet_only.select_motion_derivatives(cache, 2)
    ref = tmp_path / 'petref.nii.gz'
    nb.Nifti1Image(np.ones((2, 2, 2, 2)), np.eye(4)).to_filename(ref)
    with pytest.raises(ValueError, match='reference must be 3D'):
        pet_only.select_motion_derivatives({'hmc_petref': ref, 'transforms': {'hmc': 'xfm'}}, 2)


def test_nonfinite_motion_transform(tmp_path):
    ref = tmp_path / 'petref.nii.gz'
    nb.Nifti1Image(np.ones((2, 2, 2)), np.eye(4)).to_filename(ref)
    transform = tmp_path / 'motion.txt'
    nt.linear.Affine().to_filename(transform, fmt='itk')
    transform.write_text(transform.read_text().replace('Parameters: 1', 'Parameters: nan', 1))
    cache = {'hmc_petref': ref, 'transforms': {'hmc': transform}}
    with pytest.raises(ValueError, match=r'motion\.txt'):
        pet_only.select_motion_derivatives(cache, 1)


def test_sampling_support_preserves_measured_zeros(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pet = tmp_path / 'pet.nii.gz'
    data = np.array([0, np.nan, -3, np.inf], dtype='float32').reshape(2, 1, 1, 2)
    affine = np.diag([1, 2, 3, 1])
    nb.Nifti1Image(data, affine).to_filename(pet)
    support = nb.load(pet_only.sampling_support(str(pet)))
    np.testing.assert_array_equal(support.get_fdata().ravel(), [1, 0, 1, 0])
    np.testing.assert_array_equal(support.affine, affine)
    assert support.shape == data.shape


def test_resource_metadata_roundtrip(template_files, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    *_, provenance = pet_only.resolve_resources('MNI152NLin2009cAsym', {}, 'MASSP20')
    path = pet_only.write_metadata(provenance)
    assert pet_only.read_metadata(path) == provenance
    labels = provenance['Resources']['labels']
    assert labels['Filename'] == template_files['labels'].name
    assert labels['SHA256'] == sha256(template_files['labels'].read_bytes()).hexdigest()


@pytest.mark.skipif(not which('antsApplyTransforms'), reason='ANTs is required')
@pytest.mark.parametrize('target', ['MNI152NLin2009cAsym', 'MNI152NLin6Asym'])
def test_cerebellar_template_transfer(tmp_path, monkeypatch, target):
    """Diedrichsen and aparc+aseg are published in opposite MNI spaces."""
    import h5py
    import templateflow.api as tf

    monkeypatch.chdir(tmp_path)
    atlas_space = 'MNI152NLin6Asym'
    cortex_space = 'MNI152NLin2009cAsym'
    other_space = atlas_space if target == cortex_space else cortex_space
    source = tmp_path / 'labels.nii.gz'
    reference = tmp_path / 'template.nii.gz'
    table = tmp_path / 'labels.tsv'
    dseg = np.zeros((7, 5, 4), dtype='int16')
    dseg[1:3] = 8
    nb.Nifti1Image(dseg, np.eye(4)).to_filename(source)
    nb.Nifti1Image(np.ones_like(dseg), np.eye(4)).to_filename(reference)
    table.write_text('index\tname\n8\tregion\n')
    warp = tmp_path / f'tpl-{target}_from-{other_space}_mode-image_xfm.h5'
    with h5py.File(warp, 'w') as h5:
        group = h5.create_group('TransformGroup/0')
        group.create_dataset(
            'TransformType', data=[b'AffineTransform_double_3_3'], dtype=h5py.string_dtype('ascii')
        )
        group['TransformFixedParameters'] = np.zeros(3)
        group['TransformParameters'] = np.r_[np.eye(3).ravel(), [1.6, 0.0, 0.0]]

    def get(template, suffix, extension, **query):
        if suffix == 'xfm':
            assert (template, query['from'], query['mode'], extension) == (
                target,
                other_space,
                'image',
                '.h5',
            )
            return warp
        if suffix in ('T1w', 'mask'):
            assert template == target
            return reference
        if extension == '.tsv':
            assert template == atlas_space
            return table
        native_space = atlas_space if query.get('atlas') == 'Diedrichsen2009' else cortex_space
        return source if template == native_space else []

    monkeypatch.setattr(tf, 'get', get)
    _, _, atlas, _, record = pet_only.resolve_resources(target, {'res': 1}, 'Diedrichsen2009')
    cortex, auxiliary = pet_only.prepare_refmask_resource(target, {}, 'aparcaseg', atlas)
    records = record['Resources']
    assert records['segmentation']['Query']['template'] == atlas_space
    assert records['labels']['Query']['template'] == atlas_space
    assert auxiliary['Query']['template'] == cortex_space
    if target == cortex_space:
        warped, native = atlas, cortex
        assert records['segmentation_transform']['SHA256'] == sha256(warp.read_bytes()).hexdigest()
        assert 'Transform' not in auxiliary
    else:
        warped, native = cortex, atlas
        assert 'segmentation_transform' not in records
        assert auxiliary['Transform']['SHA256'] == sha256(warp.read_bytes()).hexdigest()
    expected = np.zeros_like(dseg)
    expected[3:5] = 8  # Nearest neighbour and the physical direction of the ITK mapping.
    np.testing.assert_array_equal(nb.load(warped).get_fdata(), expected)
    np.testing.assert_array_equal(nb.load(native).get_fdata(), dseg)


def test_align_gm_probabilities_on_atlas_grid(tmp_path, monkeypatch):
    import templateflow.api as tf

    monkeypatch.chdir(tmp_path)
    gm = tmp_path / 'gm.nii.gz'
    reference = tmp_path / 'atlas.nii.gz'
    data = np.zeros((3, 3, 3), dtype='uint8')
    data[1:] = 1
    nb.Nifti1Image(data, np.eye(4)).to_filename(gm)
    shifted = np.eye(4)
    shifted[0, 3] = 0.5
    nb.Nifti1Image(data, shifted).to_filename(reference)

    def get(template, **query):
        assert template == 'Test' and query['label'] == 'GM'
        assert query['suffix'] == 'probseg' and query['cohort'] == '2'
        return gm

    monkeypatch.setattr(tf, 'get', get)
    aligned, info = pet_only.prepare_refmask_resource(
        'Test', {'cohort': '2'}, 'gm_probseg', str(reference)
    )
    result = nb.load(aligned)
    np.testing.assert_allclose(result.get_fdata()[:, 1, 1], [0.5, 1, 0])
    np.testing.assert_allclose(result.affine, shifted)
    assert info['Interpolation'] == 'Linear'
