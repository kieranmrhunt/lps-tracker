"""The NFS fallback only permits deferred unlinks in a private job directory."""
import errno
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from lps._scratch import private_scratch


class TestScratch(TestCase):
    def test_worker_failure_preserves_other_paths(self):
        with TemporaryDirectory() as parent:
            target = Path(parent) / "weather.nc"
            target.write_text("input")
            with self.assertRaisesRegex(RuntimeError, "worker"):
                with private_scratch(parent) as job:
                    (job / "staged.nc").symlink_to(target)
                    raise RuntimeError("worker")
            self.assertEqual(list(Path(parent).iterdir()), [target])
            self.assertEqual(target.read_text(), "input")

    def test_only_nfs_placeholders_can_be_left(self):
        def delayed(root, *, onerror):
            e = OSError(errno.EBUSY, "busy")
            onerror(None, root / ".nfs00000002abc", (OSError, e, None))

        with TemporaryDirectory() as parent:
            with patch("lps._scratch.shutil.rmtree", side_effect=delayed), patch("lps._scratch.time.sleep"):
                with self.assertWarnsRegex(RuntimeWarning, "NFS deferred"):
                    with private_scratch(parent) as job:
                        (job / ".nfs00000002abc").touch()
                with self.assertRaisesRegex(OSError, "Unexpected file"):
                    with private_scratch(parent) as job:
                        (job / "worker.csv").touch()
                with self.assertRaisesRegex(OSError, "Unexpected file"):
                    with private_scratch(parent) as job:
                        (job / ".nfs0123").symlink_to(Path(parent) / "input")
