from importlib.resources import files
from pathlib import Path
from unittest.mock import Mock, call

import nibabel as nb
import numpy as np
import pytest

from petprep.utils import atlas


def test_load_atlas_config_contains_known_atlas():
    atlas.load_atlas_config.cache_clear()
    config = atlas.load_atlas_config()
    assert 'HOCPA' in config
    assert 'segmentation' in config['HOCPA']


@pytest.mark.parametrize(
    ('autoupdate', 'results'),
    [
        pytest.param(True, ['atlas.tsv'], id='cached'),
        pytest.param(True, [[], 'atlas.tsv'], id='found-after-update'),
        pytest.param(True, [[], []], id='missing-after-update'),
        pytest.param(False, [[]], id='updates-disabled'),
    ],
)
def test_resolve_resource_templateflow(monkeypatch, autoupdate, results):
    import templateflow

    get = Mock(side_effect=results)
    update = Mock()
    monkeypatch.setattr(templateflow.api, 'get', get)
    monkeypatch.setattr(templateflow, 'update', update)
    monkeypatch.setattr(templateflow.conf, 'TF_AUTOUPDATE', autoupdate)

    resource = atlas.load_atlas_config()['Diedrichsen2009']['labels']
    if results[-1]:
        assert atlas._resolve_resource('MNI152NLin6Asym', resource) == results[-1]
    else:
        with pytest.raises(ValueError, match='No files found for atlas resource'):
            atlas._resolve_resource('MNI152NLin6Asym', resource)

    query = call(template='MNI152NLin6Asym', **resource['query'])
    assert get.call_args_list == [query] * len(results)
    if len(results) == 2:
        update.assert_called_once_with(silent=True)
    else:
        update.assert_not_called()


def test_resolve_resource_package_and_file(tmp_path):
    resource_package = {'source': 'package', 'path': 'segmentation/brainstem.txt'}
    resolved_package = atlas._resolve_resource('MNI152NLin6Asym', resource_package)
    assert resolved_package.endswith('petprep/data/segmentation/brainstem.txt')

    file_path = tmp_path / 'atlas_labels.tsv'
    file_path.write_text('index\tname\n1\tone\n')
    resource_file = {'source': 'file', 'path': str(file_path)}
    resolved_file = atlas._resolve_resource('MNI152NLin6Asym', resource_file)
    assert resolved_file == str(file_path)


def test_get_atlas_files_success(monkeypatch, tmp_path):
    seg_file = tmp_path / 'seg.nii.gz'
    labels_file = tmp_path / 'labels.tsv'
    nb.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), affine=np.eye(4)).to_filename(seg_file)
    labels_file.write_text('index\tname\n1\tone\n')

    config = {
        'Demo': {
            'template': 'MNI152NLin6Asym',
            'segmentation': {'source': 'file', 'path': str(seg_file)},
            'labels': {'source': 'file', 'path': str(labels_file)},
        }
    }

    monkeypatch.setattr(atlas, 'load_atlas_config', lambda: config)
    monkeypatch.setattr(atlas, '_materialize_resource', lambda path: path)

    seg, labels = atlas.get_atlas_files('Demo')
    assert seg == str(seg_file)
    assert labels == str(labels_file)


_CEREBELLAR_ATLASES = [
    ('Buckner20117Networks', 'Buckner2011_seg-7n', 7),
    ('Buckner201117Networks', 'Buckner2011_seg-17n', 17),
    ('Diedrichsen2009', 'Diedrichsen2009', 34),
]


@pytest.mark.parametrize(('atlas_name', 'entities', 'index'), _CEREBELLAR_ATLASES)
def test_get_cerebellar_atlas_files(monkeypatch, tmp_path, atlas_name, entities, index):
    """Resolve a unique image and label table for each atlas on the 1 mm grid."""
    import templateflow.api as tf
    from bids import BIDSLayout

    template_dir = tmp_path / 'templateflow' / 'tpl-MNI152NLin6Asym'
    template_dir.mkdir(parents=True)
    for _, atlas_entities, roi in _CEREBELLAR_ATLASES:
        for resolution in (1, 2):
            stem = f'tpl-MNI152NLin6Asym_res-{resolution:02d}_atlas-{atlas_entities}_dseg'
            nb.Nifti1Image(np.full((2, 2, 2), roi, dtype=np.uint8), affine=np.eye(4)).to_filename(
                template_dir / f'{stem}.nii.gz'
            )
            (template_dir / f'{stem}.tsv').write_text(f'index\tname\n{roi}\tROI_{roi}\n')
            (template_dir / f'{stem}.json').write_text('{}')

    layout = BIDSLayout(
        template_dir.parent,
        validate=False,
        config=str(files('templateflow') / 'conf' / 'config.json'),
    )

    def get(**query):
        matches = layout.get(return_type='file', **query)
        assert len(matches) == 1, query
        return matches[0]

    monkeypatch.setattr(tf, 'get', get)
    monkeypatch.chdir(tmp_path)

    seg, labels = atlas.get_atlas_files(atlas_name)

    expected_stem = f'tpl-MNI152NLin6Asym_res-01_atlas-{entities}_dseg'
    assert Path(seg) == tmp_path / f'{expected_stem}.nii.gz'
    assert Path(labels) == tmp_path / f'{expected_stem}.tsv'
    assert np.all(nb.load(seg).get_fdata() == index)
    assert Path(labels).read_text() == f'index\tname\n{index}\tROI_{index}\n'


def test_get_atlas_files_missing_entries(monkeypatch):
    monkeypatch.setattr(atlas, 'load_atlas_config', lambda: {'Empty': {'template': 'MNI'}})
    with pytest.raises(ValueError, match='must define both'):
        atlas.get_atlas_files('Empty')


def test_get_atlas_files_unknown_atlas(monkeypatch):
    monkeypatch.setattr(atlas, 'load_atlas_config', dict)
    with pytest.raises(ValueError, match='is not defined'):
        atlas.get_atlas_files('Missing')
