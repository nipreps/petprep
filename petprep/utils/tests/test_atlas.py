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


def test_templateflow_multiple_matches(monkeypatch, tmp_path):
    """PET-only resources are unique, anatomical atlases retain their first match."""
    import templateflow.api as tf

    monkeypatch.chdir(tmp_path)
    image = tmp_path / 'first.nii.gz'
    nb.Nifti1Image(np.ones((2, 2, 2)), np.eye(4)).to_filename(image)
    labels = tmp_path / 'first.tsv'
    labels.write_text('index\tname\n1\tROI\n')
    resources = atlas.templateflow_atlas_resources('MASSP20', 'MNI152NLin2009cAsym', {})
    monkeypatch.setattr(tf, 'get', Mock(return_value=[image]))
    assert atlas._resolve_resource('MNI152NLin2009cAsym', resources['segmentation']) == str(image)

    def get(extension, **query):
        return (
            [labels, tmp_path / 'second.tsv']
            if extension == '.tsv'
            else [image, tmp_path / 'second.nii.gz']
        )

    monkeypatch.setattr(tf, 'get', get)
    with pytest.raises(ValueError, match=r'Ambiguous atlas resource \(2 matches\)'):
        atlas._resolve_resource('MNI152NLin2009cAsym', resources['segmentation'])
    assert atlas.get_atlas_files('MASSP20') == (str(image), str(labels))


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


@pytest.mark.parametrize('name', atlas.segmentation_choices())
def test_pet_only_templateflow_sources_for_all_segmentations(name):
    """Every CLI segmentation has a TemplateFlow-only route in PET-only mode."""
    template = 'MNI152NLin2009cAsym'
    resources = atlas.templateflow_atlas_resources(name, template, {'res': 'native'})
    assert resources['segmentation']['template'] == template
    for resource in resources.values():
        assert resource['source'] == 'templateflow'
        assert resource['query']['suffix'] == 'dseg'
    assert resources['labels']['query']['extension'] == '.tsv'
    if name in atlas.SUBJECT_SEGMENTATIONS:
        assert name not in atlas.load_atlas_config()
    if name in ('raphe', 'limbic'):
        assert resources['segmentation']['query']['atlas'] == name
        assert resources['labels']['query']['atlas'] == name


def test_segmentation_names_match_anatomical_workflow():
    from petprep.workflows.pet.segmentation import SEGMENTATIONS

    assert set(atlas.segmentation_choices()) == {*SEGMENTATIONS, 'wmparc'}
    for name in atlas.SUBJECT_SEGMENTATIONS:
        assert 'interface' in SEGMENTATIONS[name]
        assert 'template_atlas' not in SEGMENTATIONS[name]


def test_shared_templateflow_label_table(monkeypatch, tmp_path):
    import templateflow.api as tf

    get = Mock(return_value=tmp_path / 'labels.tsv')
    monkeypatch.setattr(tf, 'get', get)
    resources = atlas.templateflow_atlas_resources('HOCPA', 'MNI152NLin2009cAsym', {'res': 2})
    assert resources['segmentation']['template'] == 'MNI152NLin2009cAsym'
    assert resources['segmentation']['query']['desc'] == 'th25'
    assert resources['labels']['template'] == 'MNI152NLin6Asym'
    atlas._resolve_resource('MNI152NLin2009cAsym', resources['labels'])
    get.assert_called_once_with(
        template='MNI152NLin6Asym', atlas='HOCPA', suffix='dseg', extension='.tsv'
    )
    # Query generation must not alter the cached anatomical atlas configuration.
    assert 'space' not in atlas.load_atlas_config()['HOCPA']['segmentation']['query']


@pytest.mark.parametrize('resource_name', ['segmentation', 'labels'])
@pytest.mark.parametrize('source', ['package', 'file'])
def test_pet_only_rejects_non_templateflow_resources(monkeypatch, tmp_path, resource_name, source):
    specification = {
        'segmentation': {'source': 'templateflow', 'query': {'atlas': 'Example'}},
        'labels': {'source': 'templateflow', 'query': {'atlas': 'Example'}},
    }
    specification[resource_name] = {'source': source, 'path': str(tmp_path / 'substitute')}
    monkeypatch.setattr(atlas, 'load_atlas_config', lambda: {'Example': specification})
    with pytest.raises(ValueError, match=f'requires TemplateFlow {resource_name}'):
        atlas.templateflow_atlas_resources('Example', 'MNI152NLin2009cAsym', {})


def test_pet_only_rejects_image_from_another_template(monkeypatch):
    specification = {
        'segmentation': {
            'source': 'templateflow',
            'template': 'MNI152NLin6Asym',
            'query': {'atlas': 'Example'},
        },
        'labels': {'source': 'templateflow', 'query': {'atlas': 'Example'}},
    }
    monkeypatch.setattr(atlas, 'load_atlas_config', lambda: {'Example': specification})
    with pytest.raises(ValueError, match='must use the requested output space'):
        atlas.templateflow_atlas_resources('Example', 'MNI152NLin2009cAsym', {})


def test_unknown_pet_only_segmentation():
    with pytest.raises(ValueError, match='Unknown segmentation: Unpublished'):
        atlas.templateflow_atlas_resources('Unpublished', 'MNI152NLin2009cAsym', {})


def test_pet_only_missing_label_query(monkeypatch):
    config = {'Example': {'segmentation': {'query': {'atlas': 'Example'}}, 'labels': {}}}
    monkeypatch.setattr(atlas, 'load_atlas_config', lambda: config)
    with pytest.raises(TypeError, match='missing a TemplateFlow labels query'):
        atlas.templateflow_atlas_resources('Example', 'MNI152NLin2009cAsym', {})
