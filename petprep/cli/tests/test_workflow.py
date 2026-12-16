"""Exercise the FreeSurfer license check on the graph built by the CLI."""

from unittest.mock import Mock

import nibabel as nb
import numpy as np
import pytest

from petprep import config
from petprep.cli.parser import parse_args
from petprep.cli.workflow import build_workflow
from petprep.tests.test_config import _reset_config


@pytest.mark.parametrize('estimate_motion', [False, True])
def test_pet_only_license_check(minimal_bids, tmp_path, monkeypatch, estimate_motion):
    """Only the run that needs FreeSurfer for HMC should fail for a missing license."""
    (minimal_bids / 'sub-01/anat/sub-01_T1w.nii.gz').unlink()
    pet = minimal_bids / 'sub-01/pet/sub-01_pet.nii.gz'
    nb.Nifti1Image(np.zeros((5, 5, 5, 2)), np.eye(4)).to_filename(pet)
    pet.with_suffix('').with_suffix('.json').write_text(
        '{"FrameTimesStart": [0, 1], "FrameDuration": [1, 1]}'
    )
    license_check = Mock(return_value=False)
    monkeypatch.setattr('niworkflows.utils.misc.check_valid_fs_license', license_check)
    monkeypatch.setattr('petprep.utils.misc.check_deps', lambda workflow: [])
    _reset_config()
    try:
        parse_args(
            [
                str(minimal_bids),
                str(tmp_path / 'out'),
                'participant',
                '--pet-only',
                '--petref=first5min',
                '--skip-bids-validation',
                '--notrack',
                '-w',
                str(tmp_path / 'work'),
                *([] if estimate_motion else ['--hmc-off']),
            ]
        )
        assert config.workflow.petref == 'first5min'
        config_file = tmp_path / 'config.toml'
        config.to_filename(config_file)
        result = build_workflow(config_file, {})
    finally:
        _reset_config()

    if estimate_motion:
        license_check.assert_called_once_with()
        assert result['return_code'] == 126
    else:
        license_check.assert_not_called()
        assert result['return_code'] == 0
