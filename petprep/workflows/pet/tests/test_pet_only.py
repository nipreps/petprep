"""PET-only modality selection, shared components, and registration contracts."""

import json
import re
import shutil
from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd
import pytest

from petprep import config
from petprep.cli.parser import parse_args
from petprep.interfaces import DerivativesDataSink
from petprep.interfaces.motion import MotionPlot
from petprep.interfaces.pet_only import PETOnlyDataSink
from petprep.interfaces.registration import PETTemplateRegistration
from petprep.interfaces.tacs import ExtractTACs
from petprep.tests.test_config import _reset_config
from petprep.utils import atlas
from petprep.utils.pet_only import prepare_reference, resolve_resources, template_segmentation
from petprep.utils.pet_registration import registration_initializations, registration_masks
from petprep.workflows.base import init_petprep_wf
from petprep.workflows.pet.normalization import init_pet_template_reg_wf


def _write_motion_cache(directory, source, nframes=3, desc=True, translation_step=1):
    """Write the motion derivatives produced by the existing anatomical workflow."""
    import nitransforms as nt

    directory.mkdir(parents=True, exist_ok=True)
    stem = Path(source).name.removesuffix('_pet.nii.gz')
    reference = directory / f'{stem}_desc-hmc_petref.nii.gz'
    image = nb.load(source)
    data = image.get_fdata()
    nb.Nifti1Image(data[..., 0] if image.ndim == 4 else data, image.affine).to_filename(reference)
    # Both historical (no desc) and current (desc-hmc) names must be discoverable.
    transform = directory / (
        f'{stem}_from-orig_to-petref_mode-image' + ('_desc-hmc' if desc else '') + '_xfm.txt'
    )
    matrices = np.tile(np.eye(4), (nframes, 1, 1))
    matrices[:, 0, 3] = np.arange(nframes) * translation_step
    nt.linear.LinearTransformsMapping(matrices).to_filename(transform, fmt='itk')
    return {'hmc_petref': str(reference), 'transforms': {'hmc': str(transform)}}


@pytest.fixture
def pet_only_config(tmp_path, minimal_bids):
    # Start with this dataset's BIDS layout even if an earlier test built a workflow.
    _reset_config()
    (minimal_bids / 'sub-01/anat/sub-01_T1w.nii.gz').unlink()
    try:
        parse_args(
            [
                str(minimal_bids),
                str(tmp_path / 'out'),
                'participant',
                '--pet-only',
                '--output-spaces',
                'MNI152NLin2009cAsym:res-2',
                '--seg',
                'Schaefer2018100Parcels7Networks',
                '--skip-bids-validation',
                '--notrack',
                '-w',
                str(tmp_path / 'work'),
                '--nthreads',
                '1',
            ]
        )
        config.init_spaces()
        yield minimal_bids
    finally:
        _reset_config()


@pytest.mark.parametrize('nframes', [1, 3])
def test_pet_only_graph(pet_only_config, nframes, caplog):
    pet = pet_only_config / 'sub-01/pet/sub-01_pet.nii.gz'
    shape = (12, 12, 12) if nframes == 1 else (12, 12, 12, nframes)
    nb.Nifti1Image(np.ones(shape), np.eye(4)).to_filename(pet)
    pet.with_suffix('').with_suffix('.json').write_text(
        json.dumps(
            {
                'FrameTimesStart': list(range(nframes)),
                'FrameDuration': [1] * nframes,
            }
        )
    )
    assert config.workflow.pet_only
    assert config.workflow.petref == 'twa'
    assert not config.workflow.run_reconall
    assert config.execution.participant_label == ['01']
    assert config.workflow.spaces.get_spaces() == ['MNI152NLin2009cAsym']
    # Native motion QC is shared across the requested output resolutions.
    config.workflow.spaces.add(('MNI152NLin2009cAsym', {'res': '1'}))
    caplog.set_level('INFO', logger='nipype.workflow')
    workflow = init_petprep_wf()
    nodes = workflow.list_node_names()
    assert not any('anat_fit' in node or 'reconall' in node for node in nodes)
    assert sum('pet_template_reg_wf.register' in node for node in nodes) == 2
    assert any('ds_morph' in node for node in nodes)
    assert not any('pet_refmask_wf' in node for node in nodes)
    assert (
        'PET Stage 6: Reference mask generation skipped in MNI152NLin2009cAsym (res-2)'
        in caplog.messages
    )
    assert any('pet_hmc_wf' in node for node in nodes) == (nframes > 1)
    assert any('ds_hmc_wf' in node for node in nodes) == (nframes > 1)
    motion_plots = [
        node for node in workflow._get_all_nodes() if isinstance(node.interface, MotionPlot)
    ]
    assert len(motion_plots) == int(nframes > 1)
    methods = workflow.visit_desc()
    assert 'MNI152NLin2009cAsym' in methods
    assert 'Schaefer2018100Parcels7Networks' in methods
    assert '@schaefer2018' in methods
    assert '@templateflow' in methods
    assert 'SyN' in methods
    assert 'mutual information' in methods.lower()
    assert 'reference mask' not in methods.lower()
    assert ('mri_robust_template' in methods) == (nframes > 1)
    if nframes == 1:
        assert 'identity' in methods.lower()
    else:
        assert 'weighted' in methods.lower()
    workflow._create_flat_graph()

    # All PET intensity-image writers declare skull stripping explicitly.
    sinks = [
        node.interface
        for node in workflow._get_all_nodes()
        if node.name in ('ds_pet', 'ds_warped_ref', 'ds_petref')
    ]
    assert len(sinks) == 5 + int(nframes > 1)
    for index, sink in enumerate(sinks):
        # Exercise the configured writer without running ANTs or FreeSurfer.
        sink.inputs.base_directory = str(pet_only_config / 'sink-test' / str(index))
        sink.inputs.source_file = str(pet)
        sink.inputs.in_file = str(pet)
        sink.inputs.meta_dict = {'Sources': [pet.name], 'Units': 'Bq/mL'}
        outputs = sink.run(cwd=str(pet_only_config)).outputs
        sidecar = json.loads(Path(outputs.out_meta).read_text())
        assert sidecar['SkullStripped'] is False
        assert sidecar['Sources'] == [pet.name]
        assert sidecar['Units'] == 'Bq/mL'
        np.testing.assert_array_equal(nb.load(outputs.out_file).get_fdata(), np.ones(shape))


def test_pet_only_subject_requires_matching_pet(pet_only_config):
    from petprep.workflows.pet.pet_only import init_pet_only_subject_wf

    config.execution.bids_filters = {'pet': {'run': 2}}
    with pytest.raises(ValueError, match='No PET data found for subject 01'):
        init_pet_only_subject_wf(subject_id='01')


def test_pet_only_shared_brain_masks(pet_only_config, monkeypatch):
    """Multiple runs and native spacing must not create concurrent writers."""
    from bids import BIDSLayout

    from petprep.workflows.pet.pet_only import init_pet_only_subject_wf

    template = 'MNI152NLin2009cAsym'
    config.workflow.spaces.add((template, {'res': 'native'}))
    config.workflow.spaces.add((template, {'res': '1'}))
    for session, run in [('test', 1), ('test', 2), ('retest', 1)]:
        pet = pet_only_config / f'sub-02/ses-{session}/pet'
        pet.mkdir(parents=True, exist_ok=True)
        path = pet / f'sub-02_ses-{session}_trc-FDG_run-{run}_pet.nii.gz'
        nb.Nifti1Image(np.ones((5, 5, 5)), np.eye(4)).to_filename(path)
    monkeypatch.setattr(config.execution, 'layout', BIDSLayout(pet_only_config, validate=False))
    wf = init_pet_only_subject_wf(subject_id='02')
    masks = [node.inputs for node in wf._get_all_nodes() if node.name == 'ds_brain_mask']
    assert len(masks) == 4
    assert {(Path(m.source_file[0]).parent.parent.name, str(m.resolution)) for m in masks} == {
        ('ses-test', '1'),
        ('ses-test', '2'),
        ('ses-retest', '1'),
        ('ses-retest', '2'),
    }


@pytest.mark.parametrize(
    ('desc', 'generator'),
    [(False, 'PETPrep'), (True, 'PETPrep'), (True, 'Another pipeline'), (True, None)],
)
def test_pet_only_reuses_discovered_motion(pet_only_config, tmp_path, desc, generator):
    """--derivatives must skip HMC even with first5min and an empty work directory."""
    pet = pet_only_config / 'sub-01/pet/sub-01_pet.nii.gz'
    nb.Nifti1Image(np.ones((12, 12, 12, 3)), np.eye(4)).to_filename(pet)
    derivatives = tmp_path / 'previous'
    cache = _write_motion_cache(derivatives / 'sub-01/pet', pet, desc=desc)
    if generator:
        (derivatives / 'dataset_description.json').write_text(
            json.dumps(
                {
                    'Name': 'Previous PET preprocessing',
                    'BIDSVersion': '1.10.0',
                    'DatasetType': 'derivative',
                    'GeneratedBy': [{'Name': generator}],
                }
            )
        )
    config.execution.derivatives = {'petprep': derivatives}
    config.workflow.petref = 'first5min'
    config.workflow.petref_specified = True
    config.workflow.hmc_fwhm = 17  # The legacy derivatives do not record the original FWHM.
    workflow = init_petprep_wf()
    nodes = workflow._get_all_nodes()
    assert not any('pet_hmc_wf' in name for name in workflow.list_node_names())
    assert not any(
        node.interface.__class__.__module__.startswith('nipype.interfaces.freesurfer')
        for node in nodes
    )
    buffer = next(node for node in nodes if node.name == 'motion_buffer')
    assert buffer.inputs.motion_reference == cache['hmc_petref']
    assert buffer.inputs.motion_xfm == cache['transforms']['hmc']
    assert next(node for node in nodes if node.name == 'reference').inputs.strategy == 'first5min'
    assert any('pet_template_reg_wf.register' in name for name in workflow.list_node_names())
    methods = workflow.visit_desc().lower()
    assert 'reused' in methods
    assert 'first 5 minutes' in methods
    assert methods.count('`mri_robust_template`') == (generator == 'PETPrep')
    assert ('@fs_template' in methods) == (generator == 'PETPrep')
    assert ('@mri_robust_template' in methods) == (generator == 'PETPrep')
    if generator == 'PETPrep':
        assert 'rigid-body' in methods
    assert '17 mm' not in methods
    workflow._create_flat_graph()


@pytest.mark.parametrize('strategy', ['first5min', 'template'])
def test_cached_motion_reference_execution(pet_only_config, tmp_path, monkeypatch, strategy):
    """Apply cached nonidentity transforms, then build the currently requested reference."""
    from petprep.interfaces.resampling import ResampleSeries
    from petprep.utils.pet_only_reuse import find_reference
    from petprep.workflows.pet.pet_only import init_pet_only_prepare_wf

    monkeypatch.chdir(tmp_path)
    pet = pet_only_config / 'sub-01/pet/sub-01_pet.nii.gz'
    data = np.zeros((10, 10, 10, 3), dtype='float32')
    data[2:7, 2:7, 2:7, :] = [2, 6, 20]
    nb.Nifti1Image(data, np.eye(4)).to_filename(pet)
    cache = _write_motion_cache(tmp_path / 'previous/sub-01/pet', pet)
    original = {
        path: Path(path).read_bytes() for path in (cache['hmc_petref'], cache['transforms']['hmc'])
    }
    config.workflow.petref = strategy
    metadata = {'FrameTimesStart': [0, 100, 300], 'FrameDuration': [100, 200, 100]}
    workflow = init_pet_only_prepare_wf(pet_file=str(pet), metadata=metadata, precomputed=cache)
    workflow.base_dir = str(tmp_path / 'fresh-work')
    assert not any('pet_hmc_wf' in name for name in workflow.list_node_names())
    # The reference and report share one native resampling when the strategy needs it.
    assert (
        sum(isinstance(node.interface, ResampleSeries) for node in workflow._get_all_nodes()) == 1
    )
    workflow.run(plugin='Linear')
    saved = next(config.execution.petprep_dir.rglob(f'*desc-{strategy}_petref.nii.gz'))
    if strategy == 'template':
        expected = nb.load(cache['hmc_petref']).get_fdata()
    else:
        corrected = (
            ResampleSeries(
                in_file=str(pet),
                ref_file=cache['hmc_petref'],
                transforms=[cache['transforms']['hmc']],
                mode='constant',
            )
            .run(cwd=str(tmp_path))
            .outputs.out_file
        )
        expected = nb.load(prepare_reference(corrected, cache['hmc_petref'], metadata, strategy))
        expected = expected.get_fdata()
        uncorrected = nb.load(prepare_reference(str(pet), cache['hmc_petref'], metadata, strategy))
        assert not np.allclose(expected, uncorrected.get_fdata())
    np.testing.assert_allclose(nb.load(saved).get_fdata(), expected)
    assert all(Path(path).read_bytes() == data for path, data in original.items())
    assert not list(config.execution.petprep_dir.rglob('*_xfm.txt'))

    recovered = find_reference(
        str(pet), metadata, cache, {'petprep': config.execution.petprep_dir}, strategy, False
    )
    assert recovered == str(saved)
    reused = init_pet_only_prepare_wf(
        pet_file=str(pet), metadata=metadata, precomputed=cache, reference_cache=recovered
    )
    assert not any('pet_hmc_wf' in name for name in reused.list_node_names())
    assert not any(name.endswith('.reference') for name in reused.list_node_names())
    assert sum(isinstance(node.interface, ResampleSeries) for node in reused._get_all_nodes()) == 1
    reference_methods = reused.get_node('pet_reference_wf').visit_desc().lower()
    strategy_text = 'first 5 minutes' if strategy == 'first5min' else 'motion reference'
    assert 'reused' in reference_methods
    assert strategy_text in reference_methods


def test_pet_only_motion_report(pet_only_config, tmp_path):
    """Render a moving phantom with cached motion and show its animation in both reports."""
    from petprep import data
    from petprep.reports.core import run_reports
    from petprep.workflows.pet.pet_only import init_pet_only_prepare_wf

    pet = pet_only_config / 'sub-01/ses-02/pet/sub-01_ses-02_trc-FDG_run-1_pet.nii.gz'
    pet.parent.mkdir(parents=True)
    phantom = np.zeros((12, 12, 12), dtype='float32')
    phantom[3:8, 3:8, 3:8] = 4
    phantom[5, 5, 5] = 8
    frames = np.stack([np.roll(phantom, shift, axis=0) for shift in range(3)], axis=-1)
    nb.Nifti1Image(frames, np.eye(4)).to_filename(pet)
    cache = _write_motion_cache(tmp_path / 'previous', pet)
    config.workflow.petref = 'template'
    workflow = init_pet_only_prepare_wf(
        pet_file=str(pet),
        metadata={'FrameTimesStart': [0, 10, 20], 'FrameDuration': [10, 10, 10]},
        precomputed=cache,
        reference_cache=cache['hmc_petref'],
    )
    workflow.base_dir = str(tmp_path / 'work')
    graph = workflow.run(plugin='Linear')
    plot = next(node for node in graph if isinstance(node.interface, MotionPlot))
    np.testing.assert_array_equal(nb.load(plot.result.inputs['original_pet']).get_fdata(), frames)
    corrected = nb.load(plot.result.inputs['corrected_pet'])
    np.testing.assert_allclose(corrected.get_fdata(), np.stack([phantom] * 3, axis=-1), atol=1e-5)

    output = config.execution.petprep_dir
    (figure,) = output.rglob('*_desc-hmc_pet.svg')
    assert figure.name == 'sub-01_ses-02_trc-FDG_run-1_desc-hmc_pet.svg'
    svg = figure.read_text()
    assert svg.count('<image class="frame ') == 3
    np.testing.assert_allclose(
        [float(value) for value in re.findall(r'data-value="([\d.]+)"', svg)], [0, 1, 1]
    )
    for spec, entities in (
        ('reports-spec.yml', {'subject': '01'}),
        ('reports-spec-pet.yml', {'subject': '01', 'session': '02'}),
    ):
        report_name = f'{Path(spec).stem}.html'
        error = run_reports(
            output,
            '01',
            'test',
            bootstrap_file=data.load(spec),
            out_filename=report_name,
            **entities,
        )
        assert error is None
        html = (output / report_name).read_text()
        assert re.search(rf'<object\b[^>]*\bdata="[^"]*/{re.escape(figure.name)}"', html)


def test_pet_only_acquisition_summaries(pet_only_config, tmp_path, monkeypatch):
    """Keep the subject overview and each run's inherited PET metadata in the reports."""
    from bids import BIDSLayout

    from petprep import data
    from petprep.reports.core import run_reports
    from petprep.workflows.pet.pet_only import init_pet_only_subject_wf

    (pet_only_config / 'pet.json').write_text(
        json.dumps({'InjectedRadioactivityUnits': 'MBq', 'TracerRadionuclide': '[18F]'})
    )
    scans = [
        ('01', 1, 'FDG', 125, '08:00:00', [0, 30], [30, 60]),
        ('01', 2, 'FET', 140, '09:00:00', [0, 90], [60, 120]),
        ('02', 1, None, None, '10:00:00', [0], [240]),
    ]
    for session, run, tracer, dose, time_zero, starts, durations in scans:
        directory = pet_only_config / 'sub-02' / f'ses-{session}' / 'pet'
        directory.mkdir(parents=True, exist_ok=True)
        stem = f'sub-02_ses-{session}_run-{run}_pet'
        image = np.ones((8, 8, 8, len(durations)), dtype='float32')
        nb.Nifti1Image(image, np.diag([-1, -1, 1, 1])).to_filename(directory / f'{stem}.nii.gz')
        metadata = {
            'TimeZero': time_zero,
            'FrameTimesStart': starts,
            'FrameDuration': durations,
        }
        if tracer:
            metadata.update(TracerName=tracer, InjectedRadioactivity=dose)
        (directory / f'{stem}.json').write_text(json.dumps(metadata))

    monkeypatch.setattr(config.execution, 'layout', BIDSLayout(pet_only_config, validate=False))
    config.workflow.spaces.add(('MNI152NLin2009cAsym', {'res': '1'}))
    workflow = init_pet_only_subject_wf(subject_id='02')
    for session, run, *_ in scans:
        acquisition = workflow.get_node(f'petonly_ses_{session}_run_{run}_wf')
        # Render the summaries independently of motion fitting and normalization.
        acquisition.remove_nodes(
            [
                acquisition.get_node(name)
                for name in ('pet_prepare_wf', 'target_0_wf', 'target_1_wf')
            ]
        )
    workflow.base_dir = str(tmp_path / 'work')
    workflow.run(plugin='Linear')

    output = config.execution.petprep_dir
    figures = output / 'sub-02' / 'figures'
    assert len(list(figures.glob('*_desc-summary_pet.html'))) == len(scans)
    for session, run, tracer, dose, time_zero, starts, durations in scans:
        stem = f'sub-02_ses-{session}_run-{run}'
        summary = (figures / f'{stem}_desc-summary_pet.html').read_text()
        assert f'{stem}_pet.nii.gz' in summary
        assert f'Time zero: {time_zero}' in summary
        expected_tracer = f'[18F]{tracer}' if tracer else 'n/a'
        expected_dose = f'{dose} MBq' if dose is not None else 'n/a'
        assert f'Radiotracer: {expected_tracer}' in summary
        assert re.search(rf'<li>Injected dose: {re.escape(expected_dose)}\s*</li>', summary)
        assert f'Scan duration: {(starts[-1] + durations[-1]) / 60:.1f} minutes' in summary
        assert f'Number of frames: {len(durations)}' in summary
        assert f'Frame start times (seconds): {starts}' in summary
        assert f'Frame durations (seconds): {durations}' in summary
        assert 'Original orientation: LPS' in summary
        assert 'Direct PET-to-template' in summary
        assert 'MNI152NLin2009cAsym' in summary

    for spec, entities in (
        ('reports-spec.yml', {'subject': '02'}),
        ('reports-spec-pet.yml', {'subject': '02', 'session': '01'}),
    ):
        report_name = f'{Path(spec).stem}.html'
        error = run_reports(
            output,
            '02',
            'test',
            bootstrap_file=data.load(spec),
            out_filename=report_name,
            **entities,
        )
        assert error is None
        html = (output / report_name).read_text()
        assert html.count('Injected dose: 125 MBq') == html.count('Injected dose: 140 MBq') == 1
        if 'session' in entities:
            assert '10:00:00' not in html
        else:
            assert html.count('PET series: 3') == html.count('Time zero: 10:00:00') == 1


def test_motion_outputs_can_be_rediscovered(pet_only_config, tmp_path, monkeypatch):
    """Reuse a freshly fitted reference only with the HMC pair that produced it."""
    from petprep.utils.pet_only import collect_pet_only_derivatives
    from petprep.utils.pet_only_reuse import find_reference
    from petprep.workflows.pet import pet_only

    pet = pet_only_config / 'sub-01/pet/sub-01_pet.nii.gz'
    nb.Nifti1Image(np.ones((12, 12, 12, 3)), np.eye(4)).to_filename(pet)
    cache = _write_motion_cache(tmp_path / 'estimated', pet)
    config.workflow.hmc_fwhm = 7
    build_hmc = pet_only.init_pet_hmc_wf

    def estimated_hmc(**kwargs):
        # Retain the production HMC provenance while substituting the estimated images.
        hmc = build_hmc(**kwargs)
        hmc.remove_nodes(
            [n for n in hmc._get_all_nodes() if n.name not in ('inputnode', 'outputnode')]
        )
        outputnode = hmc.get_node('outputnode')
        outputnode.inputs.petref = cache['hmc_petref']
        outputnode.inputs.xforms = cache['transforms']['hmc']
        return hmc

    monkeypatch.setattr(pet_only, 'init_pet_hmc_wf', estimated_hmc)
    metadata = {'FrameTimesStart': [0, 60, 120], 'FrameDuration': [60, 60, 60]}
    workflow = pet_only.init_pet_only_prepare_wf(pet_file=str(pet), metadata=metadata)
    assert '7 mm' in workflow.visit_desc()
    workflow.base_dir = str(tmp_path / 'first-work')
    workflow.run(plugin='Linear')
    roots = {'petonly': config.execution.petprep_dir}
    recovered = collect_pet_only_derivatives(str(pet), roots)
    assert recovered['hmc_petref'].endswith('_desc-hmc_petref.nii.gz')
    assert (
        Path(recovered['transforms']['hmc']).read_bytes()
        == Path(cache['transforms']['hmc']).read_bytes()
    )
    saved = config.execution.petprep_dir / 'sub-01/pet/sub-01_desc-twa_petref.nii.gz'
    assert find_reference(pet, metadata, recovered, roots, 'twa', False) == str(saved)

    # A preferred PET+MRI fit uses the same filenames and HMC reference, but
    # its per-frame transforms differ. The TWA from the first fit is stale.
    roots['petmri'] = tmp_path / 'petmri'
    preferred = _write_motion_cache(roots['petmri'] / 'sub-01/pet', pet, translation_step=2)
    shutil.copyfile(recovered['hmc_petref'], preferred['hmc_petref'])
    selected = collect_pet_only_derivatives(str(pet), roots)
    assert selected == preferred
    assert find_reference(pet, metadata, selected, roots, 'twa', False) is None

    config.workflow.hmc_fwhm = 17
    rerun = pet_only.init_pet_only_hmc_wf(pet_file=str(pet), metadata={}, precomputed=recovered)
    assert not any('pet_hmc_wf' in name for name in rerun.list_node_names())
    methods = rerun.visit_desc()
    assert methods.count('`mri_robust_template`') == 1
    assert '7 mm' in methods
    assert '17 mm' not in methods


def test_disabled_motion_preserves_fitted_derivatives(pet_only_config, tmp_path):
    """Identity transforms must never replace fitted motion in the derivative dataset."""
    from petprep.utils.pet_only import collect_pet_only_derivatives
    from petprep.workflows.pet.pet_only import init_pet_only_prepare_wf

    pet = pet_only_config / 'sub-01/pet/sub-01_pet.nii.gz'
    data = np.zeros((8, 8, 8, 3), dtype='float32')
    data[2:6, 2:6, 2:6] = [2, 6, 10]
    nb.Nifti1Image(data, np.eye(4)).to_filename(pet)
    output_dir = config.execution.petprep_dir
    cache = _write_motion_cache(output_dir / 'sub-01/pet', pet)
    fitted = [Path(cache['hmc_petref']), Path(cache['transforms']['hmc'])]
    original = [path.read_bytes() for path in fitted]
    config.workflow.hmc_off = True
    metadata = {'FrameTimesStart': [0, 10, 20], 'FrameDuration': [10, 10, 10]}
    workflow = init_pet_only_prepare_wf(pet_file=str(pet), metadata=metadata, precomputed=cache)
    workflow.base_dir = str(tmp_path / 'disabled-work')
    methods = workflow.visit_desc().lower()
    assert 'identity' in methods
    assert 'mri_robust_template' not in methods
    assert not any(isinstance(node.interface, MotionPlot) for node in workflow._get_all_nodes())
    workflow.run(plugin='Linear')

    reference = next(output_dir.rglob('*desc-twa_petref.nii.gz'))
    np.testing.assert_allclose(nb.load(reference).get_fdata(), data.mean(axis=-1), atol=1e-5)
    assert [path.read_bytes() for path in fitted] == original
    assert collect_pet_only_derivatives(str(pet), {'petprep': output_dir}) == cache


def test_pet_only_hmc_manual_settings(pet_only_config):
    """Forward the user-selected fixed frame to PETPrep's HMC estimator."""
    from petprep.workflows.pet.pet_only import init_pet_only_hmc_wf

    pet = pet_only_config / 'sub-01/pet/sub-01_pet.nii.gz'
    nb.Nifti1Image(np.ones((8, 8, 8, 3)), np.eye(4)).to_filename(pet)
    config.workflow.hmc_memory_policy = 'off'
    config.workflow.hmc_fix_frame = True
    config.workflow.hmc_init_frame = 1
    workflow = init_pet_only_hmc_wf(pet_file=str(pet), metadata={})
    robust = workflow.get_node('pet_hmc_wf.est_robust_hmc')
    assert robust.inputs.fixed_timepoint
    assert robust.inputs.no_iteration
    assert robust.inputs.initial_timepoint == 2  # FreeSurfer counts from one.


@pytest.mark.parametrize('missing', ['hmc_petref', 'transforms'])
def test_incomplete_motion_cache(pet_only_config, tmp_path, missing):
    from petprep.workflows.pet.pet_only import init_pet_only_prepare_wf

    pet = pet_only_config / 'sub-01/pet/sub-01_pet.nii.gz'
    nb.Nifti1Image(np.ones((12, 12, 12, 3)), np.eye(4)).to_filename(pet)
    cache = _write_motion_cache(tmp_path / 'previous', pet)
    cache.pop(missing)
    with pytest.raises(ValueError, match='requires both desc-hmc_petref'):
        init_pet_only_prepare_wf(pet_file=str(pet), metadata={}, precomputed=cache)
    config.workflow.hmc_off = True
    workflow = init_pet_only_prepare_wf(pet_file=str(pet), metadata={}, precomputed=cache)
    assert any('identity_motion' in name for name in workflow.list_node_names())
    assert not any('pet_hmc_wf' in name for name in workflow.list_node_names())


def test_wrong_motion_frame_count(tmp_path):
    from petprep.utils.pet_only import select_motion_derivatives

    pet = tmp_path / 'sub-01_pet.nii.gz'
    nb.Nifti1Image(np.ones((5, 5, 5, 3)), np.eye(4)).to_filename(pet)
    cache = _write_motion_cache(tmp_path / 'previous', pet, nframes=2)
    with pytest.raises(ValueError, match=r'count \(2\).*frames \(3\)'):
        select_motion_derivatives(cache, 3)


def test_motion_cache_matches_acquisition_and_keeps_pair(tmp_path):
    from petprep.utils.pet_only import collect_pet_only_derivatives

    source = tmp_path / 'sub-01_ses-A_trc-FDG_rec-ac_run-1_pet.nii.gz'
    nb.Nifti1Image(np.ones((5, 5, 5, 3)), np.eye(4)).to_filename(source)
    first, second = tmp_path / 'first', tmp_path / 'second'
    cache = _write_motion_cache(first / 'sub-01/ses-A/pet', source)
    other = tmp_path / 'sub-01_ses-A_trc-FDG_rec-ac_run-2_pet.nii.gz'
    shutil.copyfile(source, other)
    _write_motion_cache(first / 'sub-01/ses-A/pet', other)
    partial = _write_motion_cache(second / 'sub-01/ses-A/pet', source)
    Path(partial['hmc_petref']).unlink()
    assert collect_pet_only_derivatives(str(source), {'a': first, 'b': second}) == cache
    no_run = tmp_path / 'sub-01_ses-A_trc-FDG_rec-ac_pet.nii.gz'
    shutil.copyfile(source, no_run)
    assert collect_pet_only_derivatives(str(no_run), {'a': first}) == {}


@pytest.mark.parametrize(
    ('options', 'error'),
    [
        (['--anat-only'], 'cannot be combined with --anat-only'),
        (['--output-spaces'], 'requires volumetric standard --output-spaces'),
        (['--output-spaces', 'T1w'], 'requires volumetric standard --output-spaces'),
        (['--petref', 'auto'], 'requires an explicit --petref strategy'),
        (['--level', 'minimal'], 'requires --level full'),
        (['--cifti-output'], 'does not yet support CIFTI'),
        (['--pvc-tool', 'petpvc'], 'does not yet support CIFTI or PVC'),
    ],
)
def test_pet_only_rejects_unsupported_options(tmp_path, minimal_bids, capsys, options, error):
    _reset_config()
    try:
        with pytest.raises(SystemExit) as exc:
            parse_args(
                [
                    str(minimal_bids),
                    str(tmp_path / 'out'),
                    'participant',
                    '--pet-only',
                    '--skip-bids-validation',
                    '--notrack',
                    *options,
                ]
            )
        assert exc.value.code == 2
        assert error in capsys.readouterr().err
    finally:
        _reset_config()


@pytest.mark.parametrize(
    ('spaces', 'expected', 'resolution'),
    [
        ([], ['MNI152NLin2009cAsym'], '1'),
        (['--output-spaces', 'MNI152NLin6Asym:res-2'], ['MNI152NLin6Asym'], '2'),
        (
            ['--output-spaces', 'MNI152NLin2009cAsym:res-native'],
            ['MNI152NLin2009cAsym'],
            'native',
        ),
    ],
)
def test_pet_only_default_and_explicit_spaces(
    tmp_path, minimal_bids, spaces, expected, resolution
):
    _reset_config()
    try:
        parse_args(
            [
                str(minimal_bids),
                str(tmp_path / 'out'),
                'participant',
                '--pet-only',
                '--skip-bids-validation',
                '--notrack',
                '--seg',
                'Schaefer2018100Parcels7Networks',
                '-w',
                str(tmp_path / 'work'),
                *spaces,
            ]
        )
        config.init_spaces()
        assert config.workflow.spaces.get_spaces() == expected
        reference = config.workflow.spaces.references[0]
        assert str(reference.spec['res']) == resolution
        if not spaces:
            _check_default_extraction_grid(tmp_path, reference)
    finally:
        _reset_config()


def _check_default_extraction_grid(tmp_path, reference):
    """Resample 2 mm PET, then measure atlas volumes and TACs on the default grid."""
    import nitransforms as nt
    from nipype.interfaces.utility import Function

    from petprep.workflows.pet.apply import init_pet_volumetric_resample_wf

    pet = tmp_path / 'coarse_pet.nii.gz'
    fixed = tmp_path / 'template.nii.gz'
    seg = tmp_path / 'atlas.nii.gz'
    table = tmp_path / 'labels.tsv'
    metadata = tmp_path / 'metadata.json'
    identity = tmp_path / 'identity.tfm'
    values = (10 + 2 * np.indices((9, 9, 9))[0]).astype('float32')
    nb.Nifti1Image(values, np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(pet)
    nb.Nifti1Image(np.ones((17, 17, 17), dtype='uint8'), np.eye(4)).to_filename(fixed)
    labels = np.zeros((17, 17, 17), dtype='int16')
    labels[6:11, 6:11, 6:11] = 1
    nb.Nifti1Image(labels, np.eye(4)).to_filename(seg)
    table.write_text('index\tname\n1\tregion\n')
    metadata.write_text(json.dumps({'FrameTimesStart': [0], 'FrameDuration': [300]}))
    nt.Affine().to_filename(identity, fmt='itk')
    sampler = init_pet_volumetric_resample_wf(mem_gb={'resampled': 0.01}, direct=True)
    sampler.base_dir = str(tmp_path / 'sampling')
    sampler.config['execution']['crashdump_dir'] = str(tmp_path)
    sampler.inputs.inputnode.pet_file = str(pet)
    sampler.inputs.inputnode.pet_ref_file = str(pet)
    sampler.inputs.inputnode.target_ref_file = str(fixed)
    sampler.inputs.inputnode.target_mask = str(fixed)
    sampler.inputs.inputnode.motion_xfm = str(identity)
    sampler.inputs.inputnode.petref2target_xfm = str(identity)
    sampler.inputs.inputnode.resolution = reference.spec['res']
    graph = sampler.run(plugin='Linear')
    sampled = next(node for node in graph.nodes if node.name == 'resample').result.outputs.out_file
    image = nb.load(sampled)
    assert image.shape == (17, 17, 17)
    np.testing.assert_array_equal(image.header.get_zooms(), (1, 1, 1))
    np.testing.assert_array_equal(image.affine, np.eye(4))
    sample_atlas = Function(
        function=template_segmentation,
        input_names=['segmentation', 'reference', 'label_table', 'space'],
        output_names=['segmentation', 'morph', 'metadata'],
        imports=['from pathlib import Path', 'import nibabel as nb', 'import numpy as np'],
    )
    sample_atlas.inputs.segmentation = str(seg)
    sample_atlas.inputs.reference = sampled
    sample_atlas.inputs.label_table = str(table)
    sample_atlas.inputs.space = reference.space
    atlas_result = sample_atlas.run(cwd=str(tmp_path)).outputs
    assert pd.read_csv(atlas_result.morph, sep='\t')['volume-mm3'].iloc[0] == 125
    curves = ExtractTACs(
        in_file=sampled,
        segmentation=atlas_result.segmentation,
        dseg_tsv=str(table),
        metadata=str(metadata),
    ).run(cwd=str(tmp_path))
    np.testing.assert_allclose(pd.read_csv(curves.outputs.out_file, sep='\t')['region'], [18])


@pytest.mark.parametrize(
    ('suffix', 'extension'),
    [('dseg', '.tsv'), ('morph', '.tsv'), ('tacs', '.tsv'), ('xfm', '.h5')],
)
def test_derivative_resolutions_do_not_collide(tmp_path, suffix, extension):
    source = tmp_path / 'sub-01_ses-02_task-rest_trc-FDG_rec-ac_run-1_pet.nii.gz'
    nb.Nifti1Image(np.zeros((3, 3, 3)), np.eye(4)).to_filename(source)
    input_file = tmp_path / f'input{extension}'
    input_file.write_text('test')
    paths = []
    for resolution in (1, 2):
        kwargs = (
            {'from': 'petref', 'to': 'Example', 'mode': 'image'}
            if suffix == 'xfm'
            else {'space': 'Example', 'seg': 'Test', 'allowed_entities': ('seg',)}
        )
        result = PETOnlyDataSink(
            source_file=str(source),
            in_file=str(input_file),
            base_directory=str(tmp_path / 'out'),
            suffix=suffix,
            datatype='pet',
            resolution=resolution,
            extension=extension,
            check_hdr=False,
            **kwargs,
        ).run(cwd=str(tmp_path))
        path = Path(result.outputs.out_file)
        assert f'res-{resolution}' in path.name
        assert 'task-rest_trc-FDG_rec-ac_run-1' in path.name
        assert path.parent.name == 'pet'
        assert path.parent.parent.name == 'ses-02'
        paths.append(path)
    assert paths[0] != paths[1]


@pytest.mark.parametrize(
    ('sink', 'datatype', 'desc', 'suffix', 'extension'),
    [
        (PETOnlyDataSink, 'pet', 'preproc', 'tacs', '.tsv'),
        (PETOnlyDataSink, 'figures', 'templateatlas', 'pet', '.svg'),
        (DerivativesDataSink, 'figures', 'atlasrois', 'pet', '.svg'),
    ],
)
def test_atlas_derivatives_do_not_collide(tmp_path, sink, datatype, desc, suffix, extension):
    source = tmp_path / 'sub-01_pet.nii.gz'
    source.touch()
    expected = {}
    for segmentation in ('gtm', 'Diedrichsen2009', None):
        marker = segmentation or 'unsegmented'
        payload = f'<svg><title>{marker}</title></svg>' if datatype == 'figures' else f'{marker}\n'
        input_file = tmp_path / f'{marker}{extension}'
        input_file.write_text(payload)
        result = sink(
            source_file=str(source),
            in_file=str(input_file),
            base_directory=str(tmp_path / 'out'),
            datatype=datatype,
            suffix=suffix,
            desc=desc,
            extension=extension,
            check_hdr=False,
            **({'seg': segmentation, 'allowed_entities': ('seg',)} if segmentation else {}),
        ).run(cwd=str(tmp_path))
        path = Path(result.outputs.out_file)
        seg_entity = f'_seg-{segmentation}' if segmentation else ''
        assert path.name == f'sub-01_desc-{desc}{seg_entity}_{suffix}{extension}'
        expected[path] = payload

    for path, payload in expected.items():
        assert path.read_text() == payload


def test_static_reference_is_3d(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / 'pet.nii.gz'
    nb.Nifti1Image(np.ones((5, 5, 5, 1)), np.eye(4)).to_filename(path)
    reference = prepare_reference(str(path), str(path), {}, 'twa')
    assert nb.load(reference).shape == (5, 5, 5)


@pytest.mark.parametrize(
    ('segmentation', 'region', 'indices', 'auxiliary'),
    [
        ('gtm', 'cerebellum', None, 'gm_probseg'),
        ('Diedrichsen2009', 'inferiorcerebellum', None, 'aparcaseg'),
        ('Diedrichsen2009', 'inferiorcerebellum', (6, 7), None),
        ('Schaefer2018100Parcels7Networks', 'custom', (6, 7), None),
    ],
)
def test_pet_only_reference_region_derivatives(
    pet_only_config, tmp_path, monkeypatch, caplog, segmentation, region, indices, auxiliary
):
    """Extract a reference on a 1 mm atlas and measure it on a reused 2 mm PET grid."""
    from niworkflows.utils.spaces import Reference

    from petprep import data
    from petprep.reports.core import run_reports
    from petprep.workflows.pet.pet_only import init_pet_only_target_wf

    def save(name, values, affine):
        path = tmp_path / name
        nb.Nifti1Image(values, affine).to_filename(path)
        return str(path)

    template = 'MNI152NLin2009cAsym'
    config.workflow.seg = segmentation
    config.workflow.ref_mask_name = region
    config.workflow.ref_mask_index = indices
    atlas_data = np.zeros((21, 21, 21), dtype=np.int16)
    aux_data = np.zeros_like(atlas_data)
    expected = np.zeros_like(atlas_data, dtype=bool)
    if auxiliary == 'gm_probseg':
        atlas_data[3:16, 3:16, 3:16] = 8
        aux_data[:] = 1
        aux_data[8:11] = 0
        # Erode once on the 1 mm grid, then exclude voxels below the GM threshold.
        expected[4:15, 4:15, 4:15] = True
        expected[8:11] = False
    elif auxiliary == 'aparcaseg':
        atlas_data[4, 10, 10] = 6  # inferior seed
        atlas_data[12, 10, 10] = 7  # superior seed
        aux_data[4, 10, 10] = 7  # cerebellar white matter
        aux_data[4, 12, 10] = 8  # left cortex, nearer the inferior seed
        aux_data[6, 10, 10] = 47  # right cortex, nearer the inferior seed
        aux_data[8, 10, 10] = 8  # equal support from both seeds
        aux_data[10, 10, 10] = 47  # nearer the superior seed
        expected[4, 12, 10] = expected[6, 10, 10] = True
    else:
        atlas_data[4, 10, 10], atlas_data[6, 10, 10], atlas_data[8, 10, 10] = 6, 7, 8
        expected = np.isin(atlas_data, indices)
    atlas_file = save('atlas.nii.gz', atlas_data, np.eye(4))
    aux_file = save('aux.nii.gz', aux_data, np.eye(4))
    table = tmp_path / 'labels.tsv'
    table.write_text('index\tname\n6\tSix\n7\tSeven\n8\tEight\n')

    expected = expected[::2, ::2, ::2]
    grid = np.diag([2.0, 2.0, 2.0, 1.0])
    coords = np.indices(expected.shape)
    gradient = (coords[0] + 2 * coords[1] + 3 * coords[2]).astype('float32')
    fixed = save('fixed.nii.gz', gradient, grid)
    warped_petref = save('warped_petref.nii.gz', np.flip(gradient, axis=0), grid)
    brain_data = (gradient > 10).astype('uint8')
    brain = save('brain.nii.gz', brain_data, grid)
    activity = np.stack([gradient, 2 * gradient, gradient], axis=-1)
    activity[..., 0][expected] = 0
    source = save('sub-01_ses-02_trc-FDG_run-1_pet.nii.gz', activity, grid)
    support = np.ones_like(activity)
    support[(*np.argwhere(expected)[0], 2)] = 0
    support_file = save('support.nii.gz', support, grid)
    queried = []

    def resolve(requested_template, resource, *, refresh_if_missing=True):
        assert requested_template == template
        query = resource['query']
        if query['suffix'] == 'probseg':
            assert query['label'] == 'GM'
            queried.append('gm_probseg')
            return aux_file
        if query.get('segmentation') == 'aparcaseg':
            queried.append('aparcaseg')
            return aux_file
        if query['extension'] == '.tsv':
            return str(table)
        return {'T1w': fixed, 'mask': brain, 'dseg': atlas_file}[query['suffix']]

    monkeypatch.setattr(atlas, '_resolve_resource', resolve)
    metadata = {'FrameTimesStart': [0, 10, 40], 'FrameDuration': [10, 30, 60], 'Units': 'Bq/mL'}
    caplog.set_level('INFO', logger='nipype.workflow')
    wf = init_pet_only_target_wf(
        pet_file=source,
        metadata=metadata,
        reference=Reference(template, {'res': 2}),
        name='test_target',
        registration_cache={
            'warped': warped_petref,
            'forward': 'forward.h5',
            'inverse': 'inverse.h5',
        },
        resampling_cache={'pet': source, 'support': support_file},
    )
    assert (
        f'PET Stage 6: Generating {region} reference mask from {segmentation} '
        f'in {template} (res-2)' in caplog.messages
    )
    methods = wf.visit_desc()
    assert segmentation in methods
    assert region in methods
    assert 'reused' in methods.lower()
    assert template in methods
    assert methods.count('@ants') == 1
    assert 'mutual information' in methods.lower()
    assert '5 mm' in methods
    assert 'cubic spline' in methods
    assert 'linear interpolation' in methods
    assert ('@diedrichsen2009' in methods) == (segmentation == 'Diedrichsen2009')
    assert ('@greve2016gtm' in methods) == (segmentation == 'gtm')
    assert ('@schaefer2018' in methods) == segmentation.startswith('Schaefer2018')
    assert ('@baker2017inferior' in methods) == (auxiliary == 'aparcaseg')
    if indices is not None:
        assert '6, 7' in methods
    elif auxiliary == 'gm_probseg':
        assert '0.8' in methods
        assert 'gray matter' in methods.lower()
    else:
        assert 'cerebellar cortex' in methods.lower()
        assert '8 mm' in methods
        # Cached normalization and sampling are independent in the graph.
        assert (
            methods.index('@ants')
            < methods.index('linear interpolation')
            < methods.index('@diedrichsen2009')
            < methods.index('@baker2017inferior')
        )
    wf.base_dir = str(tmp_path / 'work')
    wf.config['execution']['crashdump_dir'] = str(tmp_path)
    graph = wf.run(plugin='Linear')
    assert queried == ([auxiliary] if auxiliary else [])

    out = config.execution.petprep_dir / 'sub-01' / 'ses-02' / 'pet'
    target_prefix = f'sub-01_ses-02_trc-FDG_run-1_space-{template}_res-2'
    brain_stem = f'sub-01_ses-02_space-{template}_res-2_desc-brain_mask'
    anat = out.parent / 'anat'
    brain_mask = nb.load(anat / f'{brain_stem}.nii.gz')
    np.testing.assert_array_equal(brain_mask.get_fdata(), brain_data)
    np.testing.assert_allclose(brain_mask.affine, grid)
    brain_metadata = json.loads((anat / f'{brain_stem}.json').read_text())
    assert brain_metadata['SubjectSpecific'] is False
    assert brain_metadata['Sources'] == [Path(brain).name]
    assert brain_metadata['Resources']['mask']['Source'] == 'TemplateFlow'
    assert brain_metadata['SpatialReference'] == template
    prefix = f'{target_prefix}_label-{region}'
    mask = nb.load(out / f'{prefix}_desc-ref_mask.nii.gz')
    np.testing.assert_array_equal(mask.get_fdata(), expected)
    np.testing.assert_allclose(mask.affine, grid)
    morph = pd.read_csv(out / f'{prefix}_desc-ref_morph.tsv', sep='\t')
    assert morph['volume-mm3'].tolist() == [8 * expected.sum()]
    tac = out / f'{prefix}_desc-preproc_tacs.tsv'
    curves = pd.read_csv(tac, sep='\t')
    assert list(curves.columns) == ['frame_start', 'frame_end', region]
    np.testing.assert_array_equal(curves['frame_start'], [0, 10, 40])
    np.testing.assert_array_equal(curves['frame_end'], [10, 40, 100])
    np.testing.assert_allclose(curves[region], [0, 2 * gradient[expected].mean(), np.nan])
    sidecar = json.loads(tac.with_suffix('.json').read_text())
    assert sidecar['Units'] == 'Bq/mL'
    assert sidecar['ReferenceMaskSubjectSpecific'] is False
    morph_sidecar = out / f'{prefix}_desc-ref_morph.json'
    assert json.loads(morph_sidecar.read_text())['SubjectSpecific'] is False
    assert sidecar['Atlas'] == segmentation
    assert sidecar['ReferenceRegion'] == region
    assert sidecar['MeasurementSpace'] == template
    if auxiliary:
        assert sidecar['Resources'][auxiliary]['Filename'] == Path(aux_file).name
    else:
        assert sidecar['ReferenceMaskDefinition'] == {'refmask_indices': list(indices)}
    # Each TAC must have a matching morph identified by either label or seg.
    assert set(out.glob('*_tacs.tsv')) == {
        tac,
        out / f'{target_prefix}_desc-preproc_seg-{segmentation}_tacs.tsv',
    }
    assert set(out.glob('*_morph.tsv')) == {
        out / f'{prefix}_desc-ref_morph.tsv',
        out / f'{target_prefix}_seg-{segmentation}_morph.tsv',
    }

    figures = config.execution.petprep_dir / 'sub-01' / 'figures'
    overlay = figures / f'{prefix}_desc-templateref_pet.svg'
    (normalization,) = figures.glob('*_desc-petnorm_pet.svg')
    assert overlay.is_file()
    overlay_inputs = next(node for node in graph if node.name == 'refmask_overlay').result.inputs
    assert overlay_inputs['before'] == warped_petref
    assert overlay_inputs['after'] == fixed
    outline = nb.load(overlay_inputs['wm_seg'])
    np.testing.assert_array_equal(outline.get_fdata(), expected)
    np.testing.assert_allclose(outline.affine, grid)

    atlas_overlay = figures / f'{target_prefix}_desc-templateatlas_seg-{segmentation}_pet.svg'
    assert atlas_overlay.is_file()
    atlas_inputs = next(node for node in graph if node.name == 'atlas_overlay').result.inputs
    tac_node = next(node for node in graph if node.fullname.endswith('.pet_tacs_wf.tac'))
    tac_inputs = tac_node.result.inputs
    assert atlas_inputs['petref_image'] == warped_petref
    assert atlas_inputs['t1w_image'] == fixed
    assert atlas_inputs['dseg_tsv'] == tac_inputs['dseg_tsv'] == str(table)
    assert atlas_inputs['segmentation'] == tac_inputs['segmentation']
    assert atlas_inputs['atlas_name'] == segmentation
    pet_grid_atlas = nb.load(atlas_inputs['segmentation'])
    np.testing.assert_array_equal(pet_grid_atlas.get_fdata(), atlas_data[::2, ::2, ::2])
    np.testing.assert_allclose(pet_grid_atlas.affine, grid)
    for spec, entities in (
        ('reports-spec.yml', {'subject': '01'}),
        ('reports-spec-pet.yml', {'subject': '01', 'session': '02'}),
    ):
        report_name = f'{Path(spec).stem}.html'
        error = run_reports(
            config.execution.petprep_dir,
            '01',
            'test',
            bootstrap_file=data.load(spec),
            out_filename=report_name,
            **entities,
        )
        assert error is None
        report = (config.execution.petprep_dir / report_name).read_text()
        assert atlas_overlay.name in report
        assert overlay.name in report
        assert normalization.name in report
        assert f'{region} reference mask' in report


def test_template_labels_morph_and_tacs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    grid = np.diag([2.0, 2.0, 2.0, 1.0])
    seg = np.zeros((6, 6, 6), dtype='int16')
    seg[1:3, 1:5, 1:5] = 1
    seg[3:5, 1:5, 1:5] = 2
    values = np.zeros((*seg.shape, 2), dtype='float32')
    values[seg == 1] = [2, 4]
    values[seg == 2] = [5, 10]
    for name, data in [('seg', seg), ('pet', values)]:
        nb.Nifti1Image(data, grid).to_filename(tmp_path / f'{name}.nii.gz')
    table = tmp_path / 'labels.tsv'
    table.write_text('index\tname\n1\tone\n2\ttwo\n3\tabsent\n')
    aligned, morph, meta = template_segmentation(
        str(tmp_path / 'seg.nii.gz'), str(tmp_path / 'pet.nii.gz'), str(table), 'Example'
    )
    assert meta['SubjectSpecific'] is False
    np.testing.assert_allclose(pd.read_csv(morph, sep='\t')['volume-mm3'], [256, 256, 0])
    support = np.ones(values.shape)
    support[1, 1, 1, 1] = 0  # Partial coverage invalidates this region in frame 2 only.
    nb.Nifti1Image(support, grid).to_filename(tmp_path / 'support.nii.gz')
    metadata = tmp_path / 'metadata.json'
    metadata.write_text(json.dumps({'FrameTimesStart': [0, 10], 'FrameDuration': [10, 20]}))
    result = ExtractTACs(
        in_file=str(tmp_path / 'pet.nii.gz'),
        segmentation=aligned,
        dseg_tsv=str(table),
        metadata=str(metadata),
        support=str(tmp_path / 'support.nii.gz'),
    ).run(cwd=str(tmp_path))
    curves = pd.read_csv(result.outputs.out_file, sep='\t')
    assert curves['one'][0] == 2
    assert np.isnan(curves['one'][1])
    np.testing.assert_allclose(curves['two'], [5, 10])
    assert curves['absent'].isna().all()


@pytest.fixture
def templateflow_home(tmp_path, monkeypatch):
    """Query a local archive populated by the test under tpl-<template>/."""
    import templateflow.api as tf
    from templateflow import TemplateFlowClient

    home = tmp_path / 'templateflow'
    home.mkdir()
    client = TemplateFlowClient(root=home, use_datalad=False, autoupdate=False)
    monkeypatch.setattr(tf, 'get', client.get)
    monkeypatch.setattr('templateflow.conf.TF_AUTOUPDATE', False)
    return home


@pytest.mark.parametrize(
    ('name', 'template', 'entities', 'label_resolution'),
    [
        ('gtm', 'MNI152NLin2009cAsym', 'seg-gtm', ''),
        ('brainstem', 'MNI152NLin2009cAsym', 'seg-brainstem', ''),
        ('thalamicNuclei', 'MNI152NLin2009cAsym', 'seg-thalamicNuclei', ''),
        ('hippocampusAmygdala', 'MNI152NLin2009cAsym', 'seg-hippocampusAmygdala', ''),
        ('aparcaseg', 'MNI152NLin2009cAsym', 'seg-aparcaseg', ''),
        ('wmparc', 'MNI152NLin2009cAsym', 'seg-wmparc', ''),
        ('wm', 'MNI152NLin2009cAsym', 'seg-wmparc', ''),
        ('Buckner20117Networks', 'MNI152NLin6Asym', 'atlas-Buckner2011_seg-7n', 'res-01_'),
        ('Buckner201117Networks', 'MNI152NLin6Asym', 'atlas-Buckner2011_seg-17n', 'res-01_'),
        ('Diedrichsen2009', 'MNI152NLin6Asym', 'atlas-Diedrichsen2009', 'res-01_'),
        ('MASSP20', 'MNI152NLin2009cAsym', 'atlas-MASSP20', 'res-01_'),
    ],
)
def test_templateflow_segmentation_tacs_on_requested_grid(
    tmp_path, monkeypatch, templateflow_home, name, template, entities, label_resolution
):
    """Resolve the image/TSV pair in the requested space and extract TACs on a 2 mm grid."""
    monkeypatch.chdir(tmp_path)
    prefix = f'tpl-{template}'
    template_dir = templateflow_home / prefix
    template_dir.mkdir()
    grid = np.diag([2, 2, 2, 1])
    for suffix in ('T1w', 'desc-brain_mask'):
        nb.Nifti1Image(np.ones((3, 3, 3)), grid).to_filename(
            template_dir / f'{prefix}_res-02_{suffix}.nii.gz'
        )

    assert name in atlas.segmentation_choices()
    dseg = template_dir / f'{prefix}_res-01_{entities}_dseg.nii.gz'
    labels = np.zeros((6, 6, 6), dtype='int16')
    labels[2:4] = 173
    labels[4:] = 8103
    nb.Nifti1Image(labels, np.eye(4)).to_filename(dseg)
    table = template_dir / f'{prefix}_{label_resolution}{entities}_dseg.tsv'
    table.write_text(
        'index\tname\tcolor\n0\tUnknown\t#000000\n173\tOne\t#001122\n8103\tTwo\t#334455\n'
    )

    if entities.startswith('atlas-Buckner2011'):
        other_variant = '17n' if entities.endswith('-7n') else '7n'
        other = f'atlas-Buckner2011_seg-{other_variant}'
    else:
        other = 'seg-other'
    shutil.copyfile(dseg, template_dir / f'{prefix}_res-01_{other}_dseg.nii.gz')
    shutil.copyfile(table, template_dir / f'{prefix}_{label_resolution}{other}_dseg.tsv')
    if name != 'MASSP20':
        shutil.copyfile(table, template_dir / f'{prefix}_res-02_{entities}_dseg.tsv')
    _, _, source, label_file, provenance = resolve_resources(template, {'res': 2}, name)
    assert provenance['Resources']['segmentation']['Filename'] == dseg.name
    assert provenance['Resources']['labels']['Filename'] == table.name
    assert provenance['Resources']['labels']['Query']['template'] == template

    values = np.zeros((3, 3, 3, 2), dtype='float32')
    values[1] = [6, 12]
    values[2] = [5, 15]
    pet = tmp_path / 'pet.nii.gz'
    nb.Nifti1Image(values, grid).to_filename(pet)
    aligned, morph, _ = template_segmentation(source, str(pet), label_file, template)
    volumes = pd.read_csv(morph, sep='\t').set_index('name')['volume-mm3']
    np.testing.assert_allclose(volumes.loc[['One', 'Two']], [72, 72])
    metadata = tmp_path / 'pet.json'
    metadata.write_text(json.dumps({'FrameTimesStart': [0, 10], 'FrameDuration': [10, 20]}))
    result = ExtractTACs(
        in_file=str(pet),
        segmentation=aligned,
        dseg_tsv=label_file,
        metadata=str(metadata),
    ).run(cwd=str(tmp_path))
    curves = pd.read_csv(result.outputs.out_file, sep='\t')
    assert list(curves) == ['frame_start', 'frame_end', 'One', 'Two']
    np.testing.assert_allclose(curves.to_numpy(), [[0, 10, 6, 5], [10, 30, 12, 15]])


def test_pet_only_massp20_requires_requested_template(templateflow_home):
    """An asymmetric atlas in the cache cannot satisfy a request for a symmetric atlas."""
    template = 'MNI152NLin2009cSym'
    template_dir = templateflow_home / f'tpl-{template}'
    template_dir.mkdir()
    image = nb.Nifti1Image(np.ones((3, 3, 3), dtype='uint8'), np.eye(4))
    for suffix in ('T1w', 'desc-brain_mask'):
        image.to_filename(template_dir / f'tpl-{template}_res-01_{suffix}.nii.gz')
    atlas_dir = templateflow_home / 'tpl-MNI152NLin2009cAsym'
    atlas_dir.mkdir()
    prefix = 'tpl-MNI152NLin2009cAsym_res-01_atlas-MASSP20_dseg'
    image.to_filename(atlas_dir / f'{prefix}.nii.gz')
    (atlas_dir / f'{prefix}.tsv').write_text('index\tname\n1\tRegion\n')
    with pytest.raises(
        ValueError, match=f'segmentation unavailable for space {template}, --seg MASSP20'
    ):
        resolve_resources(template, {'res': 1}, 'MASSP20')


def test_hocpa_uses_shared_label_table_from_templateflow(tmp_path, monkeypatch):
    image = tmp_path / 'image.nii.gz'
    nb.Nifti1Image(np.ones((5, 5, 5)), np.eye(4)).to_filename(image)
    table = tmp_path / 'labels.tsv'
    table.write_text('index\tname\n1\tone\n')

    def resolve(template, resource):
        assert resource['source'] == 'templateflow'
        if resource['query']['extension'] == '.tsv':
            # The 2009c image uses the shared label table from the 6Asym template.
            assert template == 'MNI152NLin6Asym'
            return str(table)
        assert template == 'MNI152NLin2009cAsym'
        return str(image)

    monkeypatch.setattr(atlas, '_resolve_resource', resolve)
    result = resolve_resources('MNI152NLin2009cAsym', {'res': 'native'}, 'HOCPA')
    assert result[2:4] == (str(image), str(table))
    provenance = result[-1]
    assert provenance['SegmentationSource'] == 'TemplateFlow'
    assert provenance['Resources']['segmentation']['Query']['template'] == 'MNI152NLin2009cAsym'
    assert provenance['Resources']['labels']['Query']['template'] == 'MNI152NLin6Asym'


@pytest.mark.parametrize('missing', ['segmentation', 'labels'])
def test_missing_templateflow_segmentation_is_actionable(tmp_path, monkeypatch, missing):
    image = tmp_path / 'image.nii.gz'
    nb.Nifti1Image(np.ones((5, 5, 5)), np.eye(4)).to_filename(image)

    def resolve(template, resource):
        query = resource['query']
        if query.get('segmentation') == 'brainstem' and (
            missing == 'segmentation' or query['extension'] == '.tsv'
        ):
            raise ValueError('No files found for atlas resource')
        return str(image)

    monkeypatch.setattr(atlas, '_resolve_resource', resolve)
    with pytest.raises(ValueError, match=f'PET-only {missing} unavailable') as error:
        resolve_resources('MNI152NLin2009cAsym', {}, 'brainstem')
    assert 'TemplateFlow query:' in str(error.value)
    assert '--seg brainstem' in str(error.value)
    assert 'Install or publish' in str(error.value)


@pytest.mark.parametrize(
    'segmentation', [*atlas.SUBJECT_SEGMENTATIONS, 'wmparc', 'HOCPA', 'MASSP20']
)
def test_pet_only_segmentation_never_runs_subject_estimation(pet_only_config, segmentation):
    from petprep import data

    config.workflow.seg = segmentation
    workflow = init_petprep_wf()
    nodes = workflow._get_all_nodes()
    assert (
        next(node for node in nodes if node.name == 'resources').inputs.segmentation
        == segmentation
    )
    assert not any(
        node.interface.__class__.__module__ == 'petprep.interfaces.segmentation' for node in nodes
    )
    assert not any('segmentation_wf' in name for name in workflow.list_node_names())
    assert config.workflow.spaces.get_spaces() == ['MNI152NLin2009cAsym']
    methods = workflow.visit_desc()
    assert segmentation in methods
    citations = set(re.findall(r'@([^;\]\s]+)', methods))
    bibliography = data.load.readable('boilerplate.bib').read_text()
    assert citations
    assert citations <= set(re.findall(r'^@\w+\{([^,]+),', bibliography, re.MULTILINE))


@pytest.mark.parametrize(
    'linear',
    [
        np.eye(3),
        np.diag([1.0, 2.0, 3.0]),
        np.array([[0.0, -2.0, 0.0], [1.0, 0.0, 0.5], [0.0, 0.0, 3.0]]),
    ],
)
def test_registration_mask_physical_radius(tmp_path, monkeypatch, linear):
    """The mask extends 5 mm, including on anisotropic and non-axis-aligned grids."""
    monkeypatch.chdir(tmp_path)
    data = np.zeros((25, 25, 25), dtype='uint8')
    points = np.array([[12, 12, 12], [15, 16, 10]])
    data[tuple(points.T)] = 1
    affine = np.eye(4)
    affine[:3, :3] = linear
    affine[:3, 3] = [-17, 8, 23]
    source = tmp_path / 'brain_mask.nii.gz'
    nb.Nifti1Image(data, affine).to_filename(source)
    original = source.read_bytes()

    masks = registration_masks(str(source), 5.0)
    assert masks[:2] == ['NULL', 'NULL']
    result = nb.load(masks[2])
    np.testing.assert_allclose(result.affine, affine)
    assert result.shape == data.shape
    assert result.get_data_dtype() == np.dtype('uint8')
    world = nb.affines.apply_affine(affine, np.indices(data.shape).reshape(3, -1).T)
    centers = nb.affines.apply_affine(affine, points)
    distance = np.min(np.linalg.norm(world[:, None, :] - centers, axis=-1), axis=1)
    expected = (distance <= 5.0 + 1e-8).reshape(data.shape)
    np.testing.assert_array_equal(result.get_fdata(), expected)
    assert source.read_bytes() == original


def test_registration_mask_rejects_empty_mask(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / 'brain_mask.nii.gz'
    nb.Nifti1Image(np.zeros((5, 5, 5)), np.eye(4)).to_filename(source)
    with pytest.raises(ValueError, match='nonempty 3D'):
        registration_masks(str(source), 5.0)


@pytest.mark.parametrize(
    ('shift', 'expected_names'),
    [
        ([7, -4, 2], ['header', 'com', 'principalaxes']),
        ([330, -330, 2], ['com', 'principalaxes']),
    ],
    ids=['overlapping', 'disjoint'],
)
def test_com_initialization_direction(tmp_path, monkeypatch, shift, expected_names):
    import nitransforms as nt

    monkeypatch.chdir(tmp_path)
    indices = np.indices((15, 17, 19))
    data = np.exp(
        -sum(
            ((indices[d] - c) / s) ** 2
            for d, c, s in zip(range(3), (7, 8, 9), (2, 3, 4), strict=True)
        )
    )
    fixed = tmp_path / 'fixed.nii.gz'
    moving = tmp_path / 'moving.nii.gz'
    mask = tmp_path / 'mask.nii.gz'
    affine = np.eye(4)
    moved_affine = affine.copy()
    moved_affine[:3, 3] = shift
    nb.Nifti1Image(data, affine).to_filename(fixed)
    # Reverse voxel order in X while preserving the translated physical image.
    nb.Nifti1Image(data, moved_affine).as_reoriented([[0, -1], [1, 1], [2, 1]]).to_filename(moving)
    nb.Nifti1Image(np.ones(data.shape), affine).to_filename(mask)
    files, names = registration_initializations(str(fixed), str(moving), str(mask))
    assert names == expected_names
    transform = nt.linear.load(files[names.index('com')])
    np.testing.assert_allclose(transform.map([7, 8, 9])[0], np.array([7, 8, 9]) + shift)


@pytest.fixture
def registration_phantom():
    # The 8x shrink level needs enough samples for the 32-bin MI metric.
    x, y, z = np.indices((64, 64, 64))
    data = np.exp(-(((x - 30) / 13) ** 2 + ((y - 32) / 16) ** 2 + ((z - 28) / 18) ** 2))
    # An off-center feature distinguishes rotations of the ellipsoid.
    data += 0.7 * np.exp(-(((x - 38) / 7) ** 2 + ((y - 23) / 8) ** 2 + ((z - 34) / 9) ** 2))
    return data


def test_registration_recovers_from_failed_header(tmp_path, monkeypatch):
    """Keep the COM outputs aligned when the first MapNode candidate loses overlap."""
    from nipype.interfaces.ants import Registration

    def run_registration(self, runtime):
        runtime.cmdline = self.cmdline
        runtime.success_codes = (0,)
        runtime.stderr = ''
        if Path(self.inputs.initial_moving_transform[0]).stem == 'header':
            prefix = 'Description: ITK ERROR: MattesMutualInformationImageToImageMetricv4(0x1): '
            runtime.stdout = (
                f'{prefix}All samples map outside moving image buffer. '
                'The images do not sufficiently overlap.\n'
                f'{prefix}Joint PDF summed to zero'
            )
            runtime.returncode = 1
        else:
            runtime.stdout = ''
            runtime.returncode = 0
            Path('pet2template_Composite.h5').touch()
            Path('pet2template_InverseComposite.h5').touch()
            shutil.copyfile(self.inputs.fixed_image[0], 'warped.nii.gz')
        return runtime

    monkeypatch.setattr(Registration, '_run_interface', run_registration)
    # Equal Y and Z variances omit the principal-axis candidate.
    data = np.indices((7, 7, 7))[0].astype('float32') + 1
    image = tmp_path / 'image.nii.gz'
    mask = tmp_path / 'mask.nii.gz'
    nb.Nifti1Image(data, np.eye(4)).to_filename(image)
    nb.Nifti1Image(np.ones_like(data), np.eye(4)).to_filename(mask)
    workflow = init_pet_template_reg_wf()
    workflow.base_dir = str(tmp_path)
    workflow.config['execution']['remove_unnecessary_outputs'] = True
    workflow.config['execution']['crashdump_dir'] = str(tmp_path)
    workflow.inputs.inputnode.petref = str(image)
    workflow.inputs.inputnode.template = str(image)
    workflow.inputs.inputnode.template_mask = str(mask)
    graph = workflow.run(plugin='Linear')
    selected = next(node for node in graph.nodes if node.name == 'select').result.outputs
    report = json.loads(Path(selected.report).read_text())
    header, com = report['Candidates']
    assert header['Initialization'] == 'header'
    assert header['MutualInformation'] is None
    assert 'All samples map outside moving image buffer' in header['Error']
    assert report['SelectedInitialization'] == com['Initialization'] == 'com'
    assert com['MutualInformation'] > 0
    for path in (selected.forward, selected.inverse, selected.warped):
        assert Path(path).parent.name == '_register1'
        assert Path(path).is_file()


def test_registration_only_recovers_metric_failures(tmp_path, monkeypatch):
    """Keep normal output validation for unrelated errors and killed processes."""
    from nipype.interfaces.base import Bunch

    monkeypatch.chdir(tmp_path)
    init = tmp_path / 'com.tfm'
    init.touch()
    registration = PETTemplateRegistration(
        initial_moving_transform=[str(init)], write_composite_transform=True
    )
    error = 'ITK ERROR: MattesMutualInformationImageToImageMetricv4: Joint PDF summed to zero'
    runtime = Bunch(stdout='', stderr=error, returncode=0, success_codes=(0,))
    assert registration.aggregate_outputs(runtime).error == 'Joint PDF summed to zero'

    for code, stderr in [(1, ''), (1, error + '\nITK ERROR: Cannot write output'), (137, error)]:
        runtime = Bunch(stdout='', stderr=stderr, returncode=code, success_codes=(0,))
        with pytest.raises(FileNotFoundError, match='composite_transform'):
            registration.aggregate_outputs(runtime)
        assert runtime.success_codes == (0,)


@pytest.mark.skipif(shutil.which('antsRegistration') is None, reason='ANTs is required')
def test_real_ants_normalization(tmp_path, registration_phantom):
    import nitransforms as nt
    from nipype.interfaces.ants import ApplyTransforms
    from scipy.ndimage import map_coordinates

    from petprep.interfaces.resampling import ResampleSeries

    data = registration_phantom
    coords = np.indices(data.shape)
    fixed = tmp_path / 'fixed.nii.gz'
    moving = tmp_path / 'moving.nii.gz'
    mask = tmp_path / 'mask.nii.gz'
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [30, -20, -15]
    deformed = coords.astype(float)
    deformed[0] += 1.5 * np.sin(coords[2] / 6)
    moving_data = map_coordinates(data, deformed, order=1)
    nb.Nifti1Image(data.astype('float32'), affine).to_filename(fixed)
    nb.Nifti1Image(moving_data.astype('float32'), affine).to_filename(moving)
    nb.Nifti1Image((data > 0.05).astype('uint8'), affine).to_filename(mask)
    workflow = init_pet_template_reg_wf(sloppy=True)
    workflow.base_dir = str(tmp_path)
    workflow.config['execution']['remove_unnecessary_outputs'] = False
    workflow.config['execution']['crashdump_dir'] = str(tmp_path)
    workflow.inputs.inputnode.petref = str(moving)
    workflow.inputs.inputnode.template = str(fixed)
    workflow.inputs.inputnode.template_mask = str(mask)
    graph = workflow.run(plugin='Linear')
    masks = next(node for node in graph.nodes if node.name == 'dilate_mask').result.outputs
    register = next(node for node in graph.nodes if node.name == 'register')
    for runtime in register.result.runtime:
        stages = runtime.cmdline.split('--transform ')[1:]
        assert len(stages) == 3
        assert '--masks [ NULL, NULL ]' in stages[0]
        assert '--masks [ NULL, NULL ]' in stages[1]
        assert f'--masks [ {masks.fixed_image_masks[2]}, NULL ]' in stages[2]
    selected = next(node for node in graph.nodes if node.name == 'select').result.outputs
    assert selected.forward.endswith('.h5')
    assert selected.inverse.endswith('.h5')
    record = json.loads(Path(selected.report).read_text())
    assert record['Candidates']
    assert np.isfinite(nb.load(selected.warped).get_fdata()).all()

    # Compare the composed nonlinear + distinct per-frame motion path with ANTs.
    # This exercises a nontrivial NIfTI orientation and real composite HDF5 files.
    matrices = [np.eye(4), np.eye(4)]
    matrices[1][:3, 3] = [1.2, -0.7, 0.4]
    hmc = tmp_path / 'hmc.txt'
    nt.linear.LinearTransformsMapping(matrices).to_filename(hmc, fmt='itk')
    series = tmp_path / 'series.nii.gz'
    nb.Nifti1Image(np.stack([moving_data, 2 * moving_data], axis=-1), affine).to_filename(series)
    resampler = ResampleSeries(
        in_file=str(series),
        ref_file=str(fixed),
        transforms=[str(hmc), selected.forward],
        mode='constant',
        order=1,
    )
    composed = nb.load(resampler.run(cwd=str(tmp_path)).outputs.out_file).get_fdata()
    for index, matrix in enumerate(matrices):
        frame = tmp_path / f'frame{index}.nii.gz'
        transform = tmp_path / f'frame{index}.tfm'
        nt.Affine(matrix).to_filename(transform, fmt='itk')
        nb.Nifti1Image((index + 1) * moving_data, affine).to_filename(frame)
        expected = ApplyTransforms(
            dimension=3,
            input_image=str(frame),
            reference_image=str(fixed),
            transforms=[selected.forward, str(transform)],
            interpolation='Linear',
            output_image=str(tmp_path / f'expected{index}.nii.gz'),
        ).run()
        ants_data = nb.load(expected.outputs.output_image).get_fdata()
        np.testing.assert_allclose(
            composed[4:-4, 4:-4, 4:-4, index], ants_data[4:-4, 4:-4, 4:-4], atol=2e-5
        )

    inverse_result = ResampleSeries(
        in_file=str(fixed),
        ref_file=str(moving),
        transforms=[selected.inverse],
        mode='constant',
        order=1,
    ).run(cwd=str(tmp_path))
    inverse_expected = ApplyTransforms(
        dimension=3,
        input_image=str(fixed),
        reference_image=str(moving),
        transforms=[selected.inverse],
        interpolation='Linear',
        output_image=str(tmp_path / 'inverse.nii.gz'),
    ).run()
    # The inverse affine can move even interior target voxels outside the source.
    # ITK and SciPy differ at that boundary (half-voxel support vs constant fill).
    # Compare where both sample inside the source, without relaxing the tolerance.
    world = nb.affines.apply_affine(affine, coords.reshape(3, -1).T)
    sampled = nb.affines.apply_affine(
        np.linalg.inv(affine), nt.manip.load(selected.inverse, fmt='itk').map(world)
    )
    valid = np.all((sampled >= 1) & (sampled <= np.array(data.shape) - 2), axis=1)
    valid = valid.reshape(data.shape)
    interior = np.zeros(data.shape, dtype=bool)
    interior[4:-4, 4:-4, 4:-4] = True
    valid &= interior
    assert valid.any()
    np.testing.assert_allclose(
        nb.load(inverse_result.outputs.out_file).get_fdata()[valid],
        nb.load(inverse_expected.outputs.output_image).get_fdata()[valid],
        # The inverse affine samples the field off-grid. NiTransforms uses
        # cubic field interpolation, so unlike the forward grid-aligned test
        # above, allow 1% of the input peak for interpolation differences.
        atol=0.01 * data.max(),
    )


@pytest.mark.skipif(shutil.which('antsRegistration') is None, reason='ANTs is required')
def test_pet_only_derivatives(pet_only_config, tmp_path, monkeypatch, registration_phantom):
    """Execute a complete static PET-only workflow with local synthetic resources."""
    from bids import BIDSLayout

    data = registration_phantom
    pet = pet_only_config / 'sub-01/pet/sub-01_pet.nii.gz'
    nb.Nifti1Image(data.astype('float32'), np.eye(4)).to_filename(pet)
    mask = tmp_path / 'mask.nii.gz'
    seg = tmp_path / 'atlas.nii.gz'
    table = tmp_path / 'labels.tsv'
    nb.Nifti1Image((data > 0.05).astype('uint8'), np.eye(4)).to_filename(mask)
    nb.Nifti1Image((data > 0.1).astype('uint8'), np.eye(4)).to_filename(seg)
    table.write_text('index\tname\n1\tregion\n')

    def resolve(template, resource):
        query = resource['query']
        if query['extension'] == '.tsv':
            return str(table)
        return str({'T1w': pet, 'mask': mask, 'dseg': seg}[query['suffix']])

    monkeypatch.setattr(atlas, '_resolve_resource', resolve)
    config.execution.sloppy = True
    workflow = init_petprep_wf()
    workflow.config['execution']['crashdump_dir'] = str(tmp_path)
    workflow.run(plugin='Linear')
    outputs = config.execution.petprep_dir
    assert not list(outputs.rglob('*_desc-templateref_*.svg'))
    (atlas_figure,) = outputs.rglob(f'*_desc-templateatlas_seg-{config.workflow.seg}_pet.svg')
    normalized = list(outputs.rglob('*space-*_desc-preproc_pet.nii.gz'))
    assert len(normalized) == 1
    assert 'space-MNI152NLin2009cAsym' in normalized[0].name
    # PETSurfer-BIDS 0.3.4 requires a template-space mask under anat/ even with --no-surf.
    layout = BIDSLayout(outputs, validate=False, is_derivative=True)
    (brain_mask,) = layout.get(
        subject='01',
        datatype='anat',
        space='MNI152NLin2009cAsym',
        desc='brain',
        suffix='mask',
        extension=['.nii.gz', '.nii'],
        return_type='filename',
    )
    np.testing.assert_array_equal(nb.load(brain_mask).get_fdata(), nb.load(mask).get_fdata())
    curves = pd.read_csv(next(outputs.rglob('*tacs.tsv')), sep='\t')
    image = nb.load(normalized[0]).get_fdata()
    labels = nb.load(next(outputs.rglob('*dseg.nii.gz'))).get_fdata()
    np.testing.assert_allclose(curves['region'], image[labels == 1].mean())
    resources_file = next(outputs.rglob(f'*desc-resources_seg-{config.workflow.seg}_pet.json'))
    assert json.loads(resources_file.read_text())['Resources']
    assert json.loads(next(outputs.rglob('*desc-registration_pet.json')).read_text())['Candidates']
    morph_json = json.loads(next(outputs.rglob('*morph.json')).read_text())
    assert morph_json['SubjectSpecific'] is False
    assert list(outputs.rglob('*from-petref_to-MNI152NLin2009cAsym*xfm.h5'))

    # A different atlas in a fresh work directory must reuse stages 2–4.
    from petprep.interfaces.resampling import ResampleSeries

    assert not list(outputs.rglob('*cache_*.json'))
    assert list(outputs.rglob('*desc-twa_petref.nii.gz'))
    forward = next(outputs.rglob('*from-petref_to-MNI152NLin2009cAsym_mode-image_xfm.h5'))
    transform_metadata = json.loads(forward.with_suffix('.json').read_text())
    assert 'sub-01_desc-twa_petref.nii.gz' in transform_metadata['Sources']
    assert transform_metadata['PETReferenceStrategy'] == 'twa'
    parameters = transform_metadata['RegistrationParameters']
    assert parameters['transforms'] == ['Rigid', 'Affine', 'SyN']
    assert parameters['transform_parameters'][-1] == [0.1, 3.0, 0.5]
    assert parameters['sigma_units'] == ['vox', 'vox', 'mm']
    assert parameters['number_of_iterations'][-1][-1] == 0
    assert transform_metadata['RegistrationMask'] == {
        'Source': mask.name,
        'DilationRadius': 5.0,
        'DilationRadiusUnits': 'mm',
        'DilationMethod': 'Euclidean',
        'Stages': ['SyN'],
    }
    normalized_metadata = json.loads(
        normalized[0].with_suffix('').with_suffix('.json').read_text()
    )
    assert normalized_metadata['RegistrationMask'] == transform_metadata['RegistrationMask']
    original_files = {
        path: path.read_bytes()
        for pattern in (
            resources_file.name,
            atlas_figure.name,
            '*desc-twa_petref.nii.gz',
            '*xfm.h5',
            '*desc-preproc_pet.nii.gz',
        )
        for path in outputs.rglob(pattern)
    }
    config.execution.derivatives = {'petprep': outputs}
    # Simulate derivatives from before the template mask was exported.
    Path(brain_mask).unlink()
    Path(brain_mask).with_suffix('').with_suffix('.json').unlink()
    config.execution.work_dir = tmp_path / 'fresh-reuse-work'
    config.workflow.seg = 'wmparc'
    reused = init_petprep_wf()
    names = reused.list_node_names()
    assert not any('motion_corrected' in name or name.endswith('.reference') for name in names)
    assert not any('pet_template_reg_wf.register' in name for name in names)
    assert not any(isinstance(node.interface, ResampleSeries) for node in reused._get_all_nodes())
    # A reused registration retains the acquisition's reduced iteration schedule.
    assert '20, 10, 5, 0' in reused.visit_desc()
    reused.config['execution']['crashdump_dir'] = str(tmp_path)
    reused.run(plugin='Linear')
    np.testing.assert_array_equal(nb.load(brain_mask).get_fdata(), nb.load(mask).get_fdata())
    assert list(outputs.rglob('*seg-wmparc*tacs.tsv'))
    assert list(outputs.rglob('*_desc-templateatlas_seg-wmparc_pet.svg'))
    wmparc_resources = next(outputs.rglob('*desc-resources_seg-wmparc_pet.json'))
    assert json.loads(wmparc_resources.read_text())['Atlas'] == 'wmparc'
    assert all(path.read_bytes() == data for path, data in original_files.items())

    # Missing resampled support reruns only resampling; fitting remains reusable.
    support = next(outputs.rglob('*desc-support_probseg.nii.gz'))
    support_data = nb.load(support).get_fdata()
    support_json = support.with_suffix('').with_suffix('.json')
    support_json.unlink()
    support.unlink()
    config.execution.work_dir = tmp_path / 'partial-reuse-work'
    partial = init_petprep_wf()
    assert not any('pet_template_reg_wf.register' in name for name in partial.list_node_names())
    assert any(isinstance(node.interface, ResampleSeries) for node in partial._get_all_nodes())
    partial.run(plugin='Linear')
    np.testing.assert_array_equal(nb.load(support).get_fdata(), support_data)
    regenerated_metadata = json.loads(support_json.read_text())
    assert regenerated_metadata['PETReferenceSHA256'] == transform_metadata['PETReferenceSHA256']

    config.workflow.petref = 'first5min'
    changed_reference = init_petprep_wf().list_node_names()
    assert any('motion_corrected' in name for name in changed_reference)
    assert any('pet_template_reg_wf.register' in name for name in changed_reference)

    # Even if the requested reference already exists, transforms fitted with twa
    # cannot be reused for first5min. The labelled reference itself can be reused.
    native = outputs / 'sub-01/pet/sub-01_desc-twa_petref.nii.gz'
    first5min = native.with_name('sub-01_desc-first5min_petref.nii.gz')
    first5min.write_bytes(native.read_bytes())
    reference_settings = json.loads(native.with_name('sub-01_desc-twa_petref.json').read_text())
    reference_settings['PETReferenceStrategy'] = 'first5min'
    first5min.with_name('sub-01_desc-first5min_petref.json').write_text(
        json.dumps(reference_settings)
    )
    changed_reference = init_petprep_wf().list_node_names()
    assert not any('motion_corrected' in name for name in changed_reference)
    assert any('pet_template_reg_wf.register' in name for name in changed_reference)
    config.workflow.petref = 'twa'

    # Pre-mask registrations must be refitted, while the native reference survives.
    old_metadata = dict(transform_metadata)
    old_metadata.pop('RegistrationMask')
    forward.with_suffix('.json').write_text(json.dumps(old_metadata))
    changed_mask = init_petprep_wf().list_node_names()
    assert not any(
        'motion_corrected' in name or name.endswith('.reference') for name in changed_mask
    )
    assert any('pet_template_reg_wf.register' in name for name in changed_mask)
    forward.with_suffix('.json').write_text(json.dumps(transform_metadata))

    config.execution.sloppy = False
    changed_recipe = init_petprep_wf().list_node_names()
    assert not any('motion_corrected' in name for name in changed_recipe)
    assert any('pet_template_reg_wf.register' in name for name in changed_recipe)
    config.execution.sloppy = True

    from niworkflows.utils.spaces import Reference, SpatialReferences

    config.workflow.spaces = SpatialReferences(
        [
            Reference('MNI152NLin2009cAsym', {'res': 2}),
            Reference('MNI152NLin2009cAsym', {'res': 1}),
            Reference('MNI152NLin6Asym', {'res': 2}),
        ]
    )
    changed_space = init_petprep_wf().list_node_names()
    assert not any('target_0_wf.pet_template_reg_wf.register' in name for name in changed_space)
    assert any('target_1_wf.pet_template_reg_wf.register' in name for name in changed_space)
    assert any('target_2_wf.pet_template_reg_wf.register' in name for name in changed_space)
    assert not any('motion_corrected' in name for name in changed_space)
