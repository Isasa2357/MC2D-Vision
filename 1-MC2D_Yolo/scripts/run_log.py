"""Persistent provenance, console output and GPU samples for one experiment."""

import csv
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import distributions
import json
import logging
from pathlib import Path
import platform
import sys
import threading
import time
import traceback

from experiment import CONFIG, META, ROOT, dataset_key, dataset_yaml, digest, metadata_file, save_json


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def append_row(path, row):
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, message):
        if not self.log.closed:
            self.log.write(message)
        return self.terminal.write(message)

    def flush(self):
        if not self.log.closed:
            self.log.flush()
        self.terminal.flush()

    def __getattr__(self, key):
        return getattr(self.terminal, key)


class RunLog:
    def __init__(self, directory, args):
        self.directory = directory
        self.training = directory / "training"
        self.training.mkdir(parents=True, exist_ok=True)
        self.path = directory / "run_info.json"
        identity = dict(name=directory.name, stage=args.stage, format=args.format, seed=args.seed,
                        dt=getattr(args, "dt", 1), init=getattr(args, "init", "pretrained"))
        self.info = dict(identity, attempts=[])
        if args.resume:
            self.info = json.loads(self.path.read_text(encoding="utf-8"))
            # Legacy runs predate the two CLI switches.
            self.info.setdefault("dt", 1)
            self.info.setdefault("init", "pretrained")
            if any(self.info[k] != v for k, v in identity.items()):
                raise ValueError("Cannot resume a different training condition")
        self.attempt = {"started_utc": now(), "resume": args.resume, "argv": sys.argv,
                        "status": "running"}
        self.info["attempts"].append(self.attempt)
        self.number = len(self.info["attempts"])
        self.save()

    def save(self):
        save_json(self.path, self.info)

    def record_source(self, path):
        self.attempt.update(source=str(path), source_sha256=digest(Path(path)))
        self.save()

    def environment(self, trainer, gpu):
        import torch

        dt = self.info["dt"]
        files = [CONFIG, ROOT.parent / "uv.lock", META / "split.json",
                 metadata_file("manifest", dt), metadata_file("checksums", dt),
                 dataset_yaml(self.info["stage"], dataset_key(self.info["format"], dt)),
                 *ROOT.glob("scripts/*.py"), *ROOT.parent.glob("common/*.py")]
        env = {
            "python": sys.version, "platform": platform.platform(), "cpu": platform.processor(),
            "packages": {d.name: d.version for d in distributions()},
            "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": str(trainer.device), "gpu": gpu, "amp": bool(trainer.amp),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "sha256": {
                (p.relative_to(ROOT.parent) if p.is_relative_to(ROOT.parent) else p).as_posix(): digest(p)
                for p in sorted(files)
            },
        }
        name = "environment.json" if self.number == 1 else f"environment_{self.number}.json"
        save_json(self.directory / name, env)
        self.attempt.update(environment=name, start_epoch=trainer.start_epoch + 1,
                            arguments=json.loads(json.dumps(vars(trainer.args), default=str)))
        self.save()


@contextmanager
def record_run(directory, args):
    directory.mkdir(parents=True, exist_ok=args.resume)
    run = RunLog(directory, args)
    with (directory / "console.log").open("a", encoding="utf-8", buffering=1) as log, \
            redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        started = time.monotonic()
        # A caller may already have imported Ultralytics before stdout was redirected.
        handlers = [h for h in logging.getLogger("ultralytics").handlers
                    if h.name == "ultralytics.utils.set_logging"]
        originals = [(h, h.setStream(sys.stdout)) for h in handlers]
        print(f"\n[{now()}] {directory.name} attempt {run.number}")
        try:
            yield run
        except BaseException as exc:
            traceback.print_exc(file=log)
            run.attempt.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                               error=str(exc))
            raise
        else:
            run.attempt["status"] = "completed"
        finally:
            for handler, stream in originals:
                if stream is not None:
                    handler.setStream(stream)
            run.attempt.update(ended_utc=now(), elapsed_s=time.monotonic() - started)
            run.save()


class GPURecorder:
    """NVML utilization is device-wide. PyTorch peak allocations are recorded separately."""

    def __init__(self, run, device):
        self.path = run.training / "gpu_usage.csv"
        self.attempt = run.number
        self.phase = (0, "setup")
        self.stop = threading.Event()
        self.worker = self.nv = None
        self.info = {"sampling": "unavailable"}
        if device.type != "cuda":
            self.info["sampling"] = f"disabled ({device.type})"
            self.sample()
            return
        import torch

        props = torch.cuda.get_device_properties(device)
        self.info.update(name=props.name, total_mib=props.total_memory / 2**20,
                         uuid=str(props.uuid), capability=[props.major, props.minor])
        try:
            import pynvml as nv
            try:
                nv.nvmlInit()
                self.nv = nv
                self.handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(props.uuid).removeprefix("GPU-"))
                self.info.update(driver=nv.nvmlSystemGetDriverVersion(), sampling="NVML 1s")
            except nv.NVMLError as exc:
                raise RuntimeError(str(exc)) from exc
        except (ImportError, OSError, RuntimeError) as exc:
            self.info["sampling"] = str(exc)
            print(f"GPU sampling unavailable: {exc}")
            self.sample()
            return
        self.worker = threading.Thread(target=self.poll, daemon=True)
        self.worker.start()

    def sample(self):
        epoch, phase = self.phase
        row = dict(utc=now(), attempt=self.attempt, epoch=epoch, phase=phase,
                   gpu_percent=None, vram_used_mib=None, vram_total_mib=None)
        if self.worker:
            mem = self.nv.nvmlDeviceGetMemoryInfo(self.handle)
            row.update(gpu_percent=self.nv.nvmlDeviceGetUtilizationRates(self.handle).gpu,
                       vram_used_mib=mem.used / 2**20, vram_total_mib=mem.total / 2**20)
        append_row(self.path, row)

    def poll(self):
        try:
            while not self.stop.is_set():
                self.sample()
                self.stop.wait(1)
        except (OSError, self.nv.NVMLError) as exc:
            print(f"GPU sampling stopped: {exc}")

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join()
        if self.nv:
            self.nv.nvmlShutdown()
