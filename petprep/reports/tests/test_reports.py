import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from bids.layout import BIDSLayout
from lxml import html

from petprep.cli.workflow import build_boilerplate
from petprep.reports import core
from petprep.reports.core import generate_reports
from petprep.workflows.base import init_single_subject_wf
from petprep.workflows.tests import mock_config

from ... import config, data

data_dir = data.load('tests')
pet_source = data_dir / 'work' / 'reportlets' / 'petprep' / 'sub-01' / 'pet'


@pytest.mark.parametrize('bootstrap_file', ['reports-spec.yml', 'reports-spec-pet.yml'])
def test_pet_normalization_report_ignores_sidecar(tmp_path, bootstrap_file):
    """Render the normalization SVG without treating its JSON sidecar as a figure."""
    figures = tmp_path / 'sub-01' / 'figures'
    figures.mkdir(parents=True)
    stem = 'sub-01_ses-01_space-MNI152NLin2009cAsym_res-1_desc-petnorm_pet'
    (figures / f'{stem}.svg').write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
        '<rect width="10" height="10" /></svg>'
    )
    sidecar = figures / f'{stem}.json'
    metadata = '{"Description": "registration-sidecar"}'
    sidecar.write_text(metadata)

    error = core.run_reports(
        tmp_path,
        '01',
        'fake_uuid',
        bootstrap_file=data.load(bootstrap_file),
        out_filename='test-report.html',
        subject='01',
        session='01',
    )

    assert error is None
    report = (tmp_path / 'test-report.html').read_text()
    assert f'{stem}.svg' in report
    assert 'PET to template normalization' in report
    assert 'registration-sidecar' not in report
    assert sidecar.read_text() == metadata


@pytest.mark.parametrize(
    ('bootstrap_file', 'filters'),
    [
        ('reports-spec.yml', {'subject': '01'}),
        ('reports-spec-pet.yml', {'subject': '01', 'session': '01'}),
    ],
)
def test_pet_only_figure_resolutions(tmp_path, bootstrap_file, filters):
    """Render native and numbered PET atlas and reference-mask figures together."""
    figures = tmp_path / 'sub-01' / 'figures'
    figures.mkdir(parents=True)
    space = 'MNI152NLin2009cAsym'
    expected = []
    for entity in ['', '_res-2']:
        for suffix in ['desc-templateatlas_seg-gtm', 'label-cerebellum_desc-templateref']:
            filename = f'sub-01_ses-01_space-{space}{entity}_{suffix}_pet.svg'
            (figures / filename).write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>')
            expected.append(filename)

    report_file = tmp_path / 'test-report.html'
    error = core.run_reports(
        tmp_path,
        '01',
        'test',
        bootstrap_file=data.load(bootstrap_file),
        out_filename=report_file.name,
        **filters,
    )
    assert error is None

    report = html.fromstring(report_file.read_bytes())
    objects = report.xpath('//object[@type="image/svg+xml"]')
    assert sorted(Path(obj.get('data')).name for obj in objects) == sorted(expected)
    for obj in objects:
        filename = Path(obj.get('data')).name
        caption = obj.xpath('string(../preceding-sibling::p[1])')
        assert space in caption
        if 'templateref' in filename:
            assert 'cerebellum' in caption
        link = obj.xpath('../following-sibling::small[1]/a')[0]
        assert link.get('href') == obj.get('data')
        assert Path(link.text).name == filename


@pytest.mark.skipif(shutil.which('pandoc') is None, reason='HTML citations require pandoc')
def test_report_cites_petprep(minimal_bids, tmp_path):
    with mock_config(bids_dir=minimal_bids):
        config.execution.aggr_ses_reports = 4
        out_dir = config.execution.petprep_dir
        (out_dir / 'logs').mkdir(exist_ok=True)
        config_file = tmp_path / 'petprep.toml'
        config.to_filename(config_file)
        build_boilerplate(config_file, init_single_subject_wf('01'))
        assert not generate_reports(['01'], out_dir, config.execution.run_uuid)
        report = html.fromstring((out_dir / 'sub-01.html').read_bytes())

    methods = report.get_element_by_id('html-tab-pane')
    intro = methods.find('.//p')
    intro_text = ' '.join(intro.text_content().split())
    assert f'PETPrep version {config.environment.version}' in intro_text
    assert 'https://github.com/nipreps/petprep' in intro.xpath('.//a/@href')
    assert intro.xpath('.//span[@data-cites="petprep"]')
    reference = ' '.join(methods.get_element_by_id('ref-petprep').text_content().split())
    assert 'Norgaard' in reference
    assert 'Abstract 98822' in reference


# Test with and without sessions' aggregation
@pytest.mark.parametrize(
    ('aggr_ses_reports', 'expected_files'),
    [
        (
            3,
            [
                'sub-01_anat.html',
                'sub-01_ses-001_pet.html',
                'sub-01_ses-003_pet.html',
                'sub-01_ses-004_pet.html',
                'sub-01_ses-005_pet.html',
            ],
        ),
        (4, ['sub-01.html']),
    ],
)
# Test with and without crash file
@pytest.mark.parametrize('error', [True, False])
# Test with and without boilerplate
@pytest.mark.parametrize('boilerplate', [True, False])
# Test ses- prefix stripping
@pytest.mark.parametrize(
    'session_list', [['001', '003', '004', '005'], ['ses-001', 'ses-003', 'ses-004', 'ses-005']]
)
# Test sub- prefix stripping
@pytest.mark.parametrize('subject_label', ['01', 'sub-01'])
@pytest.mark.skipif(
    not Path.exists(data_dir / 'work'),
    reason='Package installed - large test data directory excluded from wheel',
)
def test_ReportSeparation(
    tmp_path,
    monkeypatch,
    aggr_ses_reports,
    expected_files,
    error,
    boilerplate,
    session_list,
    subject_label,
):
    fake_uuid = 'fake_uuid'

    sub_dir = tmp_path / 'sub-01'
    shutil.copytree(data_dir / 'work/reportlets/petprep/sub-01', sub_dir)

    # Test report generation with and without crash file
    if error:
        crash_file = next(data_dir.glob('crash_files/crash*.txt'))
        run_log_dir = sub_dir / 'log' / fake_uuid
        run_log_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(crash_file, run_log_dir / crash_file.name)

    # Test report generation with and without boilerplate
    if boilerplate:
        log_dir = tmp_path / 'logs'
        log_dir.mkdir()
        shutil.copy2(data_dir / 'logs/CITATION.html', log_dir / 'CITATION.html')

    monkeypatch.setattr(config.execution, 'aggr_ses_reports', aggr_ses_reports)

    def mock_session_list(*args, **kwargs):
        return session_list

    config.execution.layout = BIDSLayout(data_dir / 'ds000005')
    monkeypatch.setattr(config.execution.layout, 'get_sessions', mock_session_list)
    monkeypatch.setattr(
        config.execution, 'bids_filters', {'pet': {'session': ['001', '003', '004', '005']}}
    )

    # Generate report
    failed_reports = generate_reports([subject_label], tmp_path, fake_uuid)

    # Verify that report generation was successful
    assert not failed_reports

    # Check that all expected files were generated
    for expected_file in expected_files:
        file_path = tmp_path / expected_file
        assert file_path.is_file(), f'Expected file {expected_file} is missing'

    # Check if there are no unexpected HTML files
    unexpected_files = {file.name for file in tmp_path.glob('*.html')} - set(expected_files)
    assert not unexpected_files, f'Unexpected HTML files found: {unexpected_files}'

    if not (boilerplate or error):
        return

    html_content = Path.read_text(tmp_path / expected_files[0])
    if boilerplate:
        assert 'The boilerplate text was automatically generated' in html_content, (
            f'The file {expected_files[0]} did not contain the reported error.'
        )

    if error:
        assert 'One or more execution steps failed' in html_content, (
            f'The file {expected_files[0]} did not contain the reported error.'
        )


@pytest.mark.skipif(
    not pet_source.exists(),
    reason='Package installed - large test data directory excluded from wheel',
)
def test_pet_report(tmp_path, monkeypatch):
    fake_uuid = 'fake_uuid'

    sub_dir = tmp_path / 'sub-01' / 'figures'
    sub_dir.mkdir(parents=True)

    if not pet_source.exists():
        pytest.skip('Package installed - large test data directory excluded from wheel')

    for fl in [
        'sub-01_desc-about_T1w.html',
        'sub-01_desc-summary_pet.html',
        'sub-01_desc-validation_pet.html',
        'sub-01_desc-carpetplot_pet.svg',
        'sub-01_desc-confoundcorr_pet.svg',
        'sub-01_desc-coreg_pet.svg',
        'sub-01_desc-atlasrois_seg-HOCPA_pet.svg',
    ]:
        shutil.copy2(pet_source / fl, sub_dir / fl)

    monkeypatch.setattr(config.execution, 'aggr_ses_reports', 4)
    monkeypatch.setattr(config.execution, 'layout', BIDSLayout(data_dir / 'ds000005'))
    monkeypatch.setattr(config.execution, 'bids_filters', {'pet': {'session': ['baseline']}})

    failed_reports = generate_reports(['01'], tmp_path, fake_uuid)

    assert not failed_reports
    html_file = tmp_path / 'sub-01.html'
    assert html_file.is_file()
    html_content = html_file.read_text()
    assert '<div id="PET"' in html_content


def test_reportlets_dir_scoped_to_subject(tmp_path, monkeypatch):
    work_dir = tmp_path / 'work'
    target = work_dir / 'reportlets' / 'petprep' / 'sub-02'
    target.mkdir(parents=True)
    # Add similarly-named subjects to verify exact matches
    (work_dir / 'reportlets' / 'petprep' / 'sub-2').mkdir(parents=True)
    (work_dir / 'reportlets' / 'petprep' / 'sub-002').mkdir(parents=True)
    (work_dir / 'reportlets' / 'petprep' / 'sub-020').mkdir(parents=True)

    recorded_reportlets = []

    def _record_reportlets_dir(*args, reportlets_dir=None, **kwargs):
        recorded_reportlets.append(reportlets_dir)

    monkeypatch.setattr(core, 'run_reports', _record_reportlets_dir)
    monkeypatch.setattr(config.execution, 'aggr_ses_reports', 4)

    class _Layout:
        def get_sessions(self, subject=None):
            return []

    monkeypatch.setattr(config.execution, 'layout', _Layout())

    generate_reports(['02'], tmp_path, 'fake', work_dir=work_dir)

    assert recorded_reportlets == [target]


def test_generate_reports_uses_indexed_session_entities(tmp_path, monkeypatch):
    recorded_sessions = []

    def _record_report(*args, session=None, **kwargs):
        recorded_sessions.append(session)

    class _Layout:
        def get(self, return_type='object', subject=None, session=None, **kwargs):
            assert return_type == 'object'
            labels = ['001', '003']
            if session is not None:
                allowed = session if isinstance(session, list) else [session]
                labels = [label for label in labels if label in allowed]
            return [SimpleNamespace(entities={'session': label}) for label in labels]

    monkeypatch.setattr(core, 'run_reports', _record_report)
    monkeypatch.setattr(config.execution, 'aggr_ses_reports', 1)
    monkeypatch.setattr(config.execution, 'layout', _Layout())
    monkeypatch.setattr(config.execution, 'bids_filters', {'pet': {'session': ['001', '003']}})

    failed_reports = generate_reports(['01'], tmp_path, 'fake')

    assert not failed_reports
    assert recorded_sessions == [None, '001', '003']


def test_generate_reports_sessionwise_includes_anatomical_per_session(tmp_path, monkeypatch):
    recorded_reports = []

    def _record_report(*args, bootstrap_file=None, out_filename=None, session=None, **kwargs):
        recorded_reports.append(
            {
                'bootstrap_file': Path(bootstrap_file).name,
                'out_filename': out_filename,
                'session': session,
            }
        )

    class _Layout:
        def get_sessions(self, subject=None, **kwargs):
            return ['ses-001', 'ses-003']

    monkeypatch.setattr(core, 'run_reports', _record_report)
    monkeypatch.setattr(config.execution, 'aggr_ses_reports', 4)
    monkeypatch.setattr(config.execution, 'layout', _Layout())
    monkeypatch.setattr(config.execution, 'bids_filters', {'pet': {'session': ['001', '003']}})

    failed_reports = generate_reports(['01'], tmp_path, 'fake', sessionwise=True)

    assert not failed_reports
    assert recorded_reports == [
        {
            'bootstrap_file': 'reports-spec.yml',
            'out_filename': 'sub-01_ses-001.html',
            'session': '001',
        },
        {
            'bootstrap_file': 'reports-spec.yml',
            'out_filename': 'sub-01_ses-003.html',
            'session': '003',
        },
    ]
