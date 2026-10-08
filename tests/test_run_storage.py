import subprocess
import sys
from pathlib import Path

from train.run_storage import reserve_training_run


def test_run_directory_stays_reserved_while_ddp_clears_it(tmp_path):
    requested = tmp_path / "project" / "trial"
    script = """
import sys
from pathlib import Path
from filelock import Timeout
from train.run_storage import reserve_training_run, training_run_lock

requested = Path(sys.argv[1])
try:
    with training_run_lock(requested):
        raise AssertionError('An active run directory was available for resume')
except Timeout:
    pass
with reserve_training_run(requested, exist_ok=True) as output:
    (output / 'checkpoint').write_bytes(b'second')
    print(output)
"""
    with reserve_training_run(requested) as first:
        first.rmdir()
        result = subprocess.run(
            [sys.executable, "-c", script, str(requested)],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
            check=True, timeout=20,
        )
        second = Path(result.stdout.strip())
        assert second != first
        assert not first.exists()
        first.mkdir()
        (first / "checkpoint").write_bytes(b"first")

    with reserve_training_run(requested) as third:
        assert third not in {first, second}
        assert (first / "checkpoint").read_bytes() == b"first"
        assert (second / "checkpoint").read_bytes() == b"second"
