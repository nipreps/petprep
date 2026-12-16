"""Protect shared PET output filenames when switching preprocessing modes."""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest

from petprep import config
from petprep.cli.parser import parse_args
from petprep.cli.workflow import build_workflow
from petprep.tests.test_config import _reset_config
from petprep.utils.output_mode import ensure_output_mode


@pytest.mark.parametrize(('pet_only', 'layout'), [(False, 'bids'), (True, 'legacy')])
def test_output_mode_cli(tmp_path, minimal_bids, monkeypatch, pet_only, layout):
    from niworkflows.engine.workflows import LiterateWorkflow

    subject_workflow = MagicMock(
        side_effect=lambda subject_id, session_id: LiterateWorkflow(name=f'sub_{subject_id}_wf')
    )
    monkeypatch.setattr('petprep.workflows.base.init_single_subject_wf', subject_workflow)
    monkeypatch.setattr('niworkflows.utils.misc.check_valid_fs_license', lambda: True)
    monkeypatch.setattr('petprep.utils.misc.check_deps', lambda wf: [])
    monkeypatch.setattr('petprep.cli.version.check_latest', lambda: None)
    monkeypatch.setattr('petprep.cli.version.is_flagged', lambda: (False, None))
    report = MagicMock(return_value=[])
    monkeypatch.setattr('petprep.reports.core.generate_reports', report)

    def run(out, mode, *extra):
        _reset_config()
        parse_args(
            [
                str(minimal_bids),
                str(out),
                'participant',
                '--output-layout',
                layout,
                '--skip-bids-validation',
                '--notrack',
                '--fs-no-reconall',
                '-w',
                str(tmp_path / 'work'),
                *(['--pet-only'] if mode else []),
                *extra,
            ]
        )
        config_file = tmp_path / 'config.toml'
        config.to_filename(config_file)
        return build_workflow(config_file, {})['return_code']

    try:
        out = tmp_path / 'out'
        assert run(out, pet_only) == 0
        root = out / 'petprep' if layout == 'legacy' else out
        (root / 'logs/workflow-mode/.DS_Store').touch()
        pet = root / 'sub-01/pet/sub-01_space-MNI152NLin2009cAsym_res-1_desc-preproc_pet.nii.gz'
        pet.parent.mkdir(parents=True)
        pet.write_bytes(b'original')
        assert run(out, pet_only) == 0
        assert run(out, not pet_only) != 0
        assert subject_workflow.call_count == 2  # Rejected before building the subject workflow.
        assert pet.read_bytes() == b'original'
        assert run(out, not pet_only, '--reports-only') == 0
        report.assert_called_once()
        assert run(tmp_path / 'other', not pet_only, '--derivatives', f'previous={root}') == 0
        assert pet.read_bytes() == b'original'
    finally:
        _reset_config()


@pytest.mark.parametrize(
    ('filename', 'content', 'pet_only'),
    [
        ('sub-01/ses-A/log/run1/petprep.toml', '[workflow]\nanat_only = false\n', False),
        ('sub-01/log/run2/petprep.toml', '[workflow]\npet_only = true\n', True),
        ('sub-01/anat/sub-01_desc-preproc_T1w.nii.gz', '', False),
        ('sub-01/ses-A/pet/sub-01_ses-A_desc-support_probseg.nii.gz', '', True),
        ('sub-01/figures/sub-01_desc-petnorm_pet.svg', '', True),
        (
            'sub-01/pet/sub-01_space-MNI_desc-preproc_pet.json',
            json.dumps({'PETReferenceStrategy': 'twa', 'RegistrationSources': []}),
            True,
        ),
        (
            'sub-01/pet/sub-01_space-MNI_desc-preproc_pet.json',
            json.dumps(
                {'Sources': ['bids::sub-01/anat/sub-01_from-T1w_to-MNI_mode-image_xfm.h5']}
            ),
            False,
        ),
    ],
)
def test_legacy_output_modes(tmp_path, filename, content, pet_only):
    file = tmp_path / filename
    file.parent.mkdir(parents=True)
    file.write_text(content)
    with pytest.raises(ValueError, match='separate output directory'):
        ensure_output_mode(tmp_path, pet_only=not pet_only)
    assert file.read_text() == content
    ensure_output_mode(tmp_path, pet_only=pet_only)


@pytest.mark.parametrize('mixed', [False, True])
def test_pet_only_template_mask_without_logs(tmp_path, mixed):
    anat = tmp_path / 'sub-01/ses-A/anat'
    anat.mkdir(parents=True)
    stem = 'sub-01_ses-A_space-MNI_res-1_desc-brain_mask'
    (anat / f'{stem}.nii.gz').touch()
    (anat / f'{stem}.json').write_text(
        json.dumps({'SubjectSpecific': False, 'Resources': {'mask': {'Source': 'TemplateFlow'}}})
    )
    if mixed:
        (anat / 'sub-01_ses-A_desc-preproc_T1w.nii.gz').touch()
        with pytest.raises(ValueError, match=r'PET\+MRI and PET-only'):
            ensure_output_mode(tmp_path, pet_only=True)
    else:
        with pytest.raises(ValueError, match='contains PET-only'):
            ensure_output_mode(tmp_path, pet_only=False)
        ensure_output_mode(tmp_path, pet_only=True)


@pytest.mark.parametrize(
    'metadata',
    [
        None,
        '{',
        '{"SubjectSpecific":false,"Resources":null}',
        '{"SubjectSpecific":true,"Resources":{"mask":{"Source":"TemplateFlow"}}}',
    ],
)
def test_anat_mask_without_template_provenance(tmp_path, metadata):
    mask = tmp_path / 'sub-01/anat/sub-01_space-MNI_res-1_desc-brain_mask.nii.gz'
    mask.parent.mkdir(parents=True)
    mask.touch()
    if metadata is not None:
        mask.with_suffix('').with_suffix('.json').write_text(metadata)
    with pytest.raises(ValueError, match=r'contains PET\+MRI'):
        ensure_output_mode(tmp_path, pet_only=True)
    ensure_output_mode(tmp_path, pet_only=False)


@pytest.mark.parametrize('pet_only', [True, False])
def test_shared_artifact_of_unknown_mode(tmp_path, pet_only):
    pet = tmp_path / 'sub-01/pet/sub-01_space-MNI_desc-preproc_pet.nii.gz'
    pet.parent.mkdir(parents=True)
    pet.touch()
    with pytest.raises(ValueError, match='Could not verify'):
        ensure_output_mode(tmp_path, pet_only=pet_only)
    assert not (tmp_path / 'logs').exists()


@pytest.mark.parametrize('metadata', ['{', '[]', '{"Sources":null}', '{"Sources":[null]}'])
def test_incomplete_legacy_provenance(tmp_path, metadata):
    session = tmp_path / 'sub-01/ses-A'
    config_file = session / 'log/run/petprep.toml'
    config_file.parent.mkdir(parents=True)
    config_file.write_text('[workflow')
    sidecar = session / 'pet/sub-01_ses-A_space-MNI_desc-preproc_pet.json'
    sidecar.parent.mkdir()
    sidecar.write_text(metadata)
    with pytest.raises(ValueError, match='Could not verify'):
        ensure_output_mode(tmp_path, pet_only=False)
    (session / 'anat').mkdir()
    (session / 'anat/sub-01_ses-A_desc-preproc_T1w.nii.gz').touch()
    ensure_output_mode(tmp_path, pet_only=False)


@pytest.mark.parametrize('pet_only', [False, True])
def test_preexisting_mixed_outputs(tmp_path, pet_only):
    anat = tmp_path / 'sub-01/anat/sub-01_desc-preproc_T1w.nii.gz'
    anat.parent.mkdir(parents=True)
    anat.touch()
    pet = tmp_path / 'sub-02/pet/sub-02_space-MNI_desc-support_probseg.nii.gz'
    pet.parent.mkdir(parents=True)
    pet.touch()
    with pytest.raises(ValueError, match='PET\\+MRI and PET-only'):
        ensure_output_mode(tmp_path, pet_only=pet_only)


def test_concurrent_modes(tmp_path):
    def run(pet_only):
        try:
            ensure_output_mode(tmp_path, pet_only=pet_only)
        except ValueError:
            return False
        return True

    modes = [True, False] * 4
    with ThreadPoolExecutor(max_workers=8) as pool:
        accepted = list(pool.map(run, modes))
    assert accepted == modes or accepted == [not mode for mode in modes]


@pytest.mark.parametrize('existing_output', [False, True])
def test_clean_workdir_preserves_existing_derivatives(
    tmp_path, minimal_bids, monkeypatch, existing_output
):
    work = tmp_path / 'work'
    work.mkdir()
    root = work / 'derivatives'
    file = root / 'sub-01/pet/sub-01_space-T1w_desc-preproc_pet.nii.gz'
    if existing_output:
        file.parent.mkdir(parents=True)
        file.write_bytes(b'original')
    monkeypatch.setattr('petprep.cli.version.check_latest', lambda: None)
    monkeypatch.setattr('petprep.cli.version.is_flagged', lambda: (False, None))
    args = [
        str(minimal_bids),
        str(root),
        'participant',
        '--pet-only',
        '--skip-bids-validation',
        '--notrack',
        '--clean-workdir',
        '-w',
        str(work),
    ]
    _reset_config()
    try:
        if existing_output:
            with pytest.raises(SystemExit) as exc:
                parse_args(args)
            assert exc.value.code == 2
            assert file.read_bytes() == b'original'
        else:
            parse_args(args)
            assert root.exists()
    finally:
        _reset_config()
