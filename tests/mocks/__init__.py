"""Mock MMD environment.

MikuMikuDance only runs on Windows, but the automation layer must still be
testable on the CI box that builds this package (Linux).  The win32 layer was
written with an injectable backend precisely so this package can stand in for
pywin32 and a live MMD window.
"""

from .mmd_mock import (  # noqa: F401
    MockMMD,
    MockWin32Backend,
    install_mock_backend,
    mock_pose_backend,
)
