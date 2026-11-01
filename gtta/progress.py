"""Human-readable progress without changing requests or cached stage values."""
import sys
import time
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
from pathlib import Path

_run = ContextVar("progress_run", default=None)


class Tee:
    def __init__(self, terminal, logfile):
        self.terminal = terminal
        self.logfile = logfile

    def write(self, text):
        self.terminal.write(text)
        self.logfile.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()

    def __getattr__(self, name):
        return getattr(self.terminal, name)


def event(kind, message):
    if _run.get() is not None:
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        print(f"{stamp} [{kind}] {message}", file=sys.stderr, flush=True)


def artifact_name(path):
    root = _run.get()
    return str(Path(path).resolve().relative_to(root)) if root else str(path)


@contextmanager
def run_logging(run_dir, command):
    """Enter only after identity validation; append across invocations."""
    root = Path(run_dir).resolve()
    with (root / "run.log").open("a", encoding="utf-8", buffering=1) as logfile:
        token = _run.set(root)
        try:
            with redirect_stdout(Tee(sys.stdout, logfile)), redirect_stderr(Tee(sys.stderr, logfile)):
                event("run", f"START {command}; directory={root}")
                try:
                    yield
                except BaseException as exc:
                    event("run", f"FAILED {command}: {type(exc).__name__}: {exc}")
                    traceback.print_exc(file=logfile)
                    raise
                else:
                    event("run", f"DONE {command}")
        finally:
            _run.reset(token)


def stage(method):
    @wraps(method)
    def wrapped(*args, **kwargs):
        started = time.monotonic()
        event("stage", f"START {method.__name__}")
        try:
            result = method(*args, **kwargs)
        except BaseException as exc:
            event("stage", f"FAILED {method.__name__}: {type(exc).__name__}: {exc}")
            raise
        event("stage", f"DONE {method.__name__} ({time.monotonic() - started:.1f}s)")
        return result
    return wrapped
