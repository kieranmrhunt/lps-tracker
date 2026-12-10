"""Private job directories, with explicit handling of NFS deferred unlinks."""
from contextlib import contextmanager
import errno
from pathlib import Path
import re
import shutil
from tempfile import mkdtemp
import time
import warnings


def _busy_placeholder(path):
    return bool(re.fullmatch(r"\.nfs[0-9a-fA-F]+", Path(path).name))


def _cleanup(root):
    def deferred(function, path, exc_info):
        error = exc_info[1]
        if error.errno == errno.EBUSY and _busy_placeholder(path):
            return
        if error.errno == errno.ENOTEMPTY and function.__name__ == "rmdir":
            return
        if error.errno == errno.ENOENT and _busy_placeholder(path):
            return
        raise error

    for delay in (0, .1, .4, 1.):
        if not root.exists():
            return
        if delay:
            time.sleep(delay)
        shutil.rmtree(root, onerror=deferred)
    if root.exists():
        # Never treat a real worker file or an input symlink as deferred cleanup.
        for entry in root.rglob("*"):
            if entry.is_symlink() or (not entry.is_dir() and not _busy_placeholder(entry)):
                raise OSError(errno.ENOTEMPTY, "Unexpected file left in scratch", str(entry))
        warnings.warn(f"NFS deferred cleanup of {root}. Only temporary placeholders or empty "
                      "directories remain. Check this path after the filesystem releases them.",
                      RuntimeWarning, stacklevel=2)


@contextmanager
def private_scratch(parent=None, *, prefix=".lps-"):
    root = Path(mkdtemp(dir=parent, prefix=prefix))
    try:
        yield root
    finally:
        _cleanup(root)
