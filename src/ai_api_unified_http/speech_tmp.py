# src/ai_api_unified_http/speech_tmp.py

"""
A speech request's temporary files, removed with the request.

pydub runs ffmpeg through files: it writes the raw clip and the encoding to
`NamedTemporaryFile(delete=False)` and removes them only when ffmpeg exits
cleanly. When the encode fails (ffmpeg killed, a fork that cannot get
memory, an input it rejects), both stay behind. For a text at the limit that
is about 85 MB, and Cloud Run keeps /tmp in the instance's memory for as long
as the instance lives, so each failure would shrink the headroom the speech
budget was sized for.

So the synthesis and the duration measurement each run with pydub's
temporary files in a directory of their own, removed when the call ends
however it ends. The directory is set per thread: the route runs each call on
a worker thread, and the library encodes on the thread that called it. Any
other caller of pydub keeps the system's temporary directory.
"""

import tempfile
import threading
from collections.abc import Callable
from typing import IO, Any, Final, TypeVar

T = TypeVar("T")

_local: Final[threading.local] = threading.local()
_system_named_temporary_file: Final[Callable[..., IO[Any]]] = (
    tempfile.NamedTemporaryFile
)


def _named_temporary_file(*args: Any, **kwargs: Any) -> IO[Any]:
    """NamedTemporaryFile, in this thread's speech directory when it has one."""
    directory: str | None = getattr(_local, "directory", None)
    if directory is not None and kwargs.get("dir") is None:
        kwargs["dir"] = directory
    return _system_named_temporary_file(*args, **kwargs)


def _install() -> bool:
    """Point pydub's temporary files at the per-thread directory."""
    try:
        import pydub.audio_segment
    except ImportError:
        return False
    pydub.audio_segment.NamedTemporaryFile = _named_temporary_file
    return True


INSTALLED: Final[bool] = _install()


def in_own_tmp(call: Callable[[], T]) -> T:
    """Run `call` on this thread with pydub's files in a directory removed after.

    Args:
        call: The synthesis or measurement, with its arguments bound.

    Returns:
        T: What `call` returned.
    """
    with tempfile.TemporaryDirectory(prefix="speech-") as directory:
        _local.directory = directory
        try:
            return call()
        finally:
            _local.directory = None
