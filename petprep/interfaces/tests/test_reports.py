# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#

import pytest

from ..reports import get_world_pedir


@pytest.mark.parametrize(
    ('orientation', 'pe_dir', 'expected'),
    [
        ('RAS', 'j', 'Posterior-Anterior'),
        ('RAS', 'j-', 'Anterior-Posterior'),
        ('RAS', 'i', 'Left-Right'),
        ('RAS', 'i-', 'Right-Left'),
        ('RAS', 'k', 'Inferior-Superior'),
        ('RAS', 'k-', 'Superior-Inferior'),
        ('LAS', 'j', 'Posterior-Anterior'),
        ('LAS', 'i-', 'Left-Right'),
        ('LAS', 'k-', 'Superior-Inferior'),
        ('LPI', 'j', 'Anterior-Posterior'),
        ('LPI', 'i-', 'Left-Right'),
        ('LPI', 'k-', 'Inferior-Superior'),
        ('SLP', 'k-', 'Posterior-Anterior'),
        ('SLP', 'k', 'Anterior-Posterior'),
        ('SLP', 'j-', 'Left-Right'),
        ('SLP', 'j', 'Right-Left'),
        ('SLP', 'i', 'Inferior-Superior'),
        ('SLP', 'i-', 'Superior-Inferior'),
    ],
)
def test_get_world_pedir(tmpdir, orientation, pe_dir, expected):
    assert get_world_pedir(orientation, pe_dir) == expected


def test_subject_summary_handles_missing_task(tmp_path):
    from ..reports import SubjectSummary

    t1w = tmp_path / 'sub-01_T1w.nii.gz'
    t1w.write_text('')
    pet1 = tmp_path / 'sub-01_task-rest_run-01_pet.nii.gz'
    pet1.write_text('')
    pet2 = tmp_path / 'sub-01_run-01_pet.nii.gz'
    pet2.write_text('')

    summary = SubjectSummary(
        t1w=[str(t1w)],
        pet=[str(pet1), str(pet2)],
        std_spaces=[],
        nstd_spaces=[],
    )

    segment = summary._generate_segment()
    assert 'PET series: 2' in segment
    assert 'Task: rest (1 run)' in segment
    assert 'Task: <none> (1 run)' in segment


def test_pet_reference_mask_report_marks_empty_region(tmp_path):
    from pathlib import Path

    import nibabel as nb
    import numpy as np

    from ..reports import PETReferenceMaskReport

    background = tmp_path / 'background.nii.gz'
    mask = tmp_path / 'mask.nii.gz'
    data = np.indices((9, 9, 9)).sum(axis=0).astype('float32')
    nb.Nifti1Image(data, np.eye(4)).to_filename(background)
    nb.Nifti1Image(np.zeros(data.shape, dtype='uint8'), np.eye(4)).to_filename(mask)
    result = PETReferenceMaskReport(
        before=str(background),
        after=str(background),
        wm_seg=str(mask),
        before_label='PET',
        after_label='Template',
        compress_report=False,
    ).run(cwd=tmp_path)
    svg = Path(result.outputs.out_report).read_text()
    assert 'PET (empty mask)' in svg
    assert 'Template (empty mask)' in svg


@pytest.mark.parametrize(
    'registration',
    ['mri_coreg', 'mri_robust_register', 'ants_registration'],
)
def test_functional_summary_with_metadata(registration):
    from ..reports import PETSummary

    summary = PETSummary(
        registration=registration,
        registration_dof=6,
        orientation='RAS',
        anatref_strategy='t1w',
        requested_anatref='auto',
        volume_ratio=1.6,
        petref_strategy='template',
        metadata={
            'TracerName': 'DASB',
            'TracerRadionuclide': '[11C]',
            'InjectedRadioactivity': 100,
            'InjectedRadioactivityUnits': 'MBq',
            'FrameTimesStart': [0, 1],
            'FrameDuration': [1, 1],
        },
    )

    segment = summary._generate_segment()
    assert registration in segment
    assert 'Reference image: Motion correction template' in segment
    assert (
        'Anatomical reference: Preprocessed T1w image '
        "(PET/T1w mask volume ratio: 1.60) (requested 'auto')" in segment
    )
    assert 'Radiotracer: [11C]DASB' in segment
    assert 'Injected dose: 100 MBq' in segment
    assert 'Number of frames: 2' in segment


def test_pet_only_summary_without_timing(minimal_bids):
    from ..reports import PETOnlySummary

    summary = PETOnlySummary(
        source_file=str(minimal_bids / 'sub-01/pet/sub-01_pet.nii.gz'),
        metadata={},
        template_spaces=['MNI152NLin6Asym'],
        petref_strategy='twa',
    )._generate_segment()

    assert 'Number of frames: 1</li>' in summary
    assert 'Scan duration: n/a</li>' in summary
    assert 'Injected dose: n/a</li>' in summary


@pytest.mark.parametrize('winner, expected', [('ants', 'ANTs'), ('freesurfer', 'FreeSurfer')])
def test_functional_summary_auto_select(winner, expected):
    from ..reports import PETSummary

    summary = PETSummary(
        registration='auto_select',
        registration_dof=6,
        orientation='RAS',
        anatref_strategy='t1w',
        petref_strategy='template',
        metadata={},
        registration_winner=winner,
    )

    segment = summary._generate_segment()
    assert f'Automatic selection between FreeSurfer and ANTs (best score: {expected})' in segment


def test_functional_summary_auto_select_reports_similarity_metric():
    from ..reports import PETSummary

    summary = PETSummary(
        registration='auto_select',
        registration_dof=6,
        orientation='RAS',
        anatref_strategy='t1w',
        petref_strategy='template',
        metadata={},
        registration_winner='freesurfer',
        registration_score=-0.1,
    )

    segment = summary._generate_segment()
    assert (
        'Automatic selection between FreeSurfer and ANTs '
        '(best score: FreeSurfer; similarity metric: -0.1)' in segment
    )


def test_functional_summary_identity_registration():
    from ..reports import PETSummary

    summary = PETSummary(
        registration='identity',
        registration_dof=6,
        orientation='RAS',
        anatref_strategy='t1w',
        petref_strategy='template',
        metadata={},
    )

    segment = summary._generate_segment()
    assert 'Header-defined identity transformation (no registration optimization)' in segment


@pytest.mark.parametrize('template_space', [None, 'TestSpace'])
def test_atlas_rois_report(tmp_path, monkeypatch, template_space):
    from pathlib import Path

    import nibabel as nb
    import numpy as np

    from .. import reports

    extract_svg = reports.extract_svg
    rendered_panels = []

    def check_layers(display, **kwargs):
        # Inspect the artists after Nilearn has applied image and colormap opacity.
        for cut in display.axes.values():
            if len(cut.ax.images) < 2:
                continue
            overlay = cut.ax.images[-1]
            if not np.ma.filled(overlay.get_array(), 0).any():
                continue
            alpha = overlay.get_alpha()
            effective_alpha = overlay.cmap(1)[3] * (1.0 if alpha is None else alpha)
            assert 0.45 < effective_alpha < 1.0
            assert any(patch.get_path().vertices.size for patch in cut.ax.patches)
            break
        else:
            pytest.fail('No atlas overlay on this panel')
        rendered_panels.append(display)
        return extract_svg(display, **kwargs)

    monkeypatch.setattr(reports, 'extract_svg', check_layers)

    affine = np.diag([2, 2, 2, 1])
    t1_data = np.zeros((12, 12, 12), dtype=np.float32)
    pet_data = np.zeros((12, 12, 12), dtype=np.float32)
    seg_data = np.zeros((12, 12, 12), dtype=np.uint8)
    seg_data[3:9, 3:9, 3:6] = 1
    seg_data[4:10, 4:10, 6:9] = 2

    t1_file = tmp_path / 't1.nii.gz'
    pet_file = tmp_path / 'pet.nii.gz'
    seg_file = tmp_path / 'seg.nii.gz'
    nb.Nifti1Image(t1_data, affine).to_filename(t1_file)
    nb.Nifti1Image(pet_data, affine).to_filename(pet_file)
    nb.Nifti1Image(seg_data, affine).to_filename(seg_file)

    tsv_file = tmp_path / 'atlas.tsv'
    tsv_file.write_text('index\tname\n1\tRegionA\n2\tRegionB\n')

    report = reports.AtlasROIsReport(
        t1w_image=str(t1_file),
        petref_image=str(pet_file),
        segmentation=str(seg_file),
        dseg_tsv=str(tsv_file),
        atlas_name='TestAtlas',
        **({'template_space': template_space} if template_space else {}),
    )
    result = report.run(cwd=tmp_path)
    svg = Path(result.outputs.out_file).read_text()
    assert '1 - RegionA' in svg
    assert '2 - RegionB' in svg
    assert len(rendered_panels) == 6  # Three orientations on both background images.


@pytest.mark.parametrize(('origin', 'outer_y', 'inside_y'), [('upper', -4, -1), ('lower', 5, 2)])
def test_atlas_slice_boundaries(origin, outer_y, inside_y):
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.path import Path

    from ..reports import _draw_atlas_boundaries

    # Two touching regions, with each label occupying two rows and meeting the image edge.
    labels = np.array([[0, 0, 0, 0], [0, 12, 43, 0], [0, 12, 43, 0]])
    ax = Figure().subplots()
    image = ax.imshow(np.ma.masked_equal(labels, 0), origin=origin, extent=(10, 18, -4, 5))
    _draw_atlas_boundaries(image)
    edges = []
    for patch in ax.patches:
        path = (patch.get_transform() - ax.transData).transform_path(patch.get_path())
        edges.extend(
            Path(curve.control_points) for curve, code in path.iter_bezier() if code == Path.LINETO
        )

    def intersects(start, end):
        probe = Path([start, end])
        return any(edge.intersects_path(probe, filled=False) for edge in edges)

    assert intersects((13.9, 0), (14.1, 0))  # The boundary between labels 12 and 43.
    assert intersects((11.9, 0), (12.1, 0))  # Label 12 against background.
    assert intersects((13, outer_y - 0.1), (13, outer_y + 0.1))  # Label 12 at the image edge.
    assert not intersects((13, inside_y - 0.1), (13, inside_y + 0.1))  # Within label 12.


@pytest.mark.parametrize('empty', [False, True])
def test_template_atlas_report(tmp_path, monkeypatch, empty):
    from pathlib import Path
    from unittest.mock import Mock

    import nibabel as nb
    import numpy as np
    from matplotlib.colors import to_rgba

    from .. import reports

    # Flipped and coarser than the template, with two sparse labels on one PET slice.
    affine = np.diag([-2, 2, 2, 1])
    affine[:3, 3] = [12, 0, 0]
    labels = np.zeros((7, 7, 7), dtype='int16')
    if not empty:
        labels[1, 1, 3], labels[4, 4, 3] = 12, 43
    seg_file = tmp_path / 'dseg.nii.gz'
    nb.Nifti1Image(labels, affine).to_filename(seg_file)
    t1 = tmp_path / 't1.nii.gz'
    nb.Nifti1Image(np.ones((13, 13, 13)), np.eye(4)).to_filename(t1)
    pet = tmp_path / 'pet.nii.gz'
    nb.Nifti1Image(np.ones(labels.shape), affine).to_filename(pet)
    table = tmp_path / 'dseg.tsv'
    table.write_text('name\tcolor\tindex\nLeft\t#ccff00\t12\nRight\tn/a\t43\n')

    plot = Mock(wraps=reports._plot_registration_with_overlays)
    monkeypatch.setattr(reports, '_plot_registration_with_overlays', plot)
    result = reports.AtlasROIsReport(
        t1w_image=str(t1),
        petref_image=str(pet),
        segmentation=str(seg_file),
        dseg_tsv=str(table),
        atlas_name='TestAtlas',
        template_space='TestSpace',
    ).run(cwd=tmp_path)
    svg = Path(result.outputs.out_file).read_text()
    # NiReports draws the foreground group last, visible initially.
    assert svg.index('on TestSpace T1w') < svg.index('on Normalized PET')
    assert svg.count('no atlas labels on PET grid') == (2 if empty else 0)
    assert plot.call_count == 2
    for call in plot.call_args_list:
        assert not call.kwargs['dismiss_affine']
        if empty:
            assert not call.kwargs['overlays']
        else:
            cuts = call.kwargs['cuts']
            assert cuts == {'x': [4, 10], 'y': [2, 8], 'z': [6]}
            (overlay,) = call.kwargs['overlays']
            params = overlay['params']
            assert params['resampling_interpolation'] == params['interpolation'] == 'nearest'
            assert params['cmap'].colors[1][:3] == to_rgba('#ccff00')[:3]
            assert np.unique(overlay['image'].dataobj).tolist() == [0, 1, 2]
    if not empty:
        assert svg.count('12 - Left') == svg.count('43 - Right') == 1
