"""The Linux/Colab runner must work on machines without CUDA (CPU-only reviewers)."""
import shutil
import subprocess
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")


# Linux/Colab-only script. On Windows, `bash.exe` may be just the WSL launcher with no
# distribution installed, so the test is skipped there (Windows uses scripts/*_windows.ps1).
@pytest.mark.skipif(BASH is None or sys.platform.startswith("win"), reason="Linux/Colab runner; Windows uses *.ps1")
def test_run_linux_script_parses_and_runs_without_cuda():
    # Regression: under `set -euo pipefail`, a failing `ls /usr/local/cuda*` exited the
    # whole script silently on CPU-only machines.
    script = ROOT / "scripts/run_linux.sh"
    assert subprocess.run([BASH, "-n", str(script)]).returncode == 0
    out = subprocess.run([BASH, str(script), "help"], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0 and "setup cuda" in out.stdout
