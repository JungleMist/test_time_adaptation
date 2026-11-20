"""Runtime accounting for a dedicated inference server on the same host."""

from contextlib import contextmanager
import math
import subprocess
import time

from .io import read_json, write_json

STOP_HOURS = 49
RESERVE_SECONDS = 300


class BudgetStop(RuntimeError):
    pass


def verify_allocation(service, pids):
    if not pids or any(type(pid) is not int or pid <= 0 for pid in pids):
        raise ValueError("Supply the local model worker PIDs")
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    workers = set(pids)
    seen_workers, gpus, other_gpus = set(), set(), set()
    for line in output.splitlines():
        if not line.strip():
            continue
        gpu, pid = (value.strip() for value in line.split(",", 1))
        if not pid.isdecimal():
            raise ValueError("nvidia-smi did not return numeric compute PIDs")
        if int(pid) in workers:
            gpus.add(gpu)
            seen_workers.add(int(pid))
        else:
            other_gpus.add(gpu)
    if gpus != set(service["gpu_uuids"]) or seen_workers != workers or gpus & other_gpus:
        raise ValueError("GPU assignment differs from the manifest or includes other compute processes")


class Budget:
    def __init__(self, path, gpu_count, limit=STOP_HOURS, reserve=RESERVE_SECONDS,
                 wall=time.time, clock=time.monotonic):
        self.path = path
        self.gpu_count = gpu_count
        self.limit = limit
        self.reserve = reserve
        self.wall = wall
        self.clock = clock
        self.started = None
        self.prior_seconds = 0
        self.attempts = 0
        if path.exists():
            old = read_json(path)
            self.prior_seconds = old["allocation_seconds"]
            self.attempts = old["dispatches"]
            if old["active_since"] is not None:
                # The previous process died while holding the dedicated service.
                gap = wall() - old["active_since"]
                if not math.isfinite(gap) or gap < 0:
                    raise ValueError("Wall clock moved backwards after an interrupted run")
                self.prior_seconds += gap

    def snapshot(self):
        seconds = self.prior_seconds
        if self.started is not None:
            seconds += self.clock() - self.started
        return {"allocation_seconds": seconds, "gpu_hours": seconds * self.gpu_count / 3600,
                "gpu_count": self.gpu_count, "limit_gpu_hours": self.limit, "dispatches": self.attempts,
                "active_since": self.started_wall if self.started is not None else None}

    @contextmanager
    def session(self):
        self.started = self.clock()
        self.started_wall = self.wall()
        try:
            write_json(self.path, self.snapshot())
            yield
        finally:
            self.prior_seconds += self.clock() - self.started
            self.started = None
            write_json(self.path, self.snapshot())

    def before_attempt(self):
        if self.snapshot()["gpu_hours"] + self.reserve * self.gpu_count / 3600 >= self.limit:
            raise BudgetStop("GPU budget reached its dispatch cutoff")
        self.attempts += 1
        # Record dispatch even if the process dies before a response reaches the ledger.
        state = self.snapshot()
        state["allocation_seconds"] = self.prior_seconds
        write_json(self.path, state)
