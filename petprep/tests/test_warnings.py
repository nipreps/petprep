import subprocess
import sys
from textwrap import dedent


def test_warn_accepts_skip_file_prefixes():
    """Libraries can pass Python 3.12's caller options to the installed warning hook."""
    # Importing the module replaces the process-wide hooks. Keep pytest's own hooks intact.
    script = dedent(
        """\
        import logging
        import warnings

        import petprep._warnings

        logging.basicConfig(format='%(name)s:%(message)s')
        warnings.warn('motion figure limit', RuntimeWarning, stacklevel=2, source=None,
                      skip_file_prefixes=('matplotlib',))
        """
    )
    result = subprocess.run(
        [sys.executable, '-c', script], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert 'py.warnings:WARNING: motion figure limit' in result.stderr
