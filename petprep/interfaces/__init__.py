# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
from niworkflows.interfaces.bids import DerivativesDataSink as _DDSink

from .cifti import GeneratePetCifti
from .motion import MotionPlot
from .reports import AtlasROIsReport
from .tacs import ExtractRefTAC, ExtractTACs


class DerivativesDataSink(_DDSink):
    out_path_base = ''
    # NiWorkflows < 1.17 inserts unregistered entities before the suffix. Register
    # seg here so the patterns control its position on all supported versions.
    _config_entities = _DDSink._config_entities | {'seg'}
    _file_patterns = tuple(
        pattern if '{seg}' in pattern else pattern.replace('_{suffix', '[_seg-{seg}]_{suffix')
        for pattern in _DDSink._file_patterns
    )


__all__ = (
    'AtlasROIsReport',
    'DerivativesDataSink',
    'ExtractRefTAC',
    'ExtractTACs',
    'GeneratePetCifti',
    'MotionPlot',
)
