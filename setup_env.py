# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Create or update the platform-specific MC2D environment with uv."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
WSL = sys.platform == "linux" and "microsoft" in platform.release().lower()


def environment_path(root: Path, wsl: bool) -> Path:
    if not wsl or root.stat().st_dev == Path.home().stat().st_dev:
        return root / ".venv"
    # Keep Linux wheels on ext4, even when the project lives on a Windows drive.
    key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:12]
    return Path.home() / ".local/share/mc2d/venvs" / key


VENV = environment_path(ROOT, WSL)
LINK_WSL_ENV = WSL and VENV != ROOT / ".venv"
TORCH_SETUP = (
    "git+https://github.com/Isasa2357/uv-torch-setup.git"
    "@815101a962415c58840228804881b18ba699533c"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-backend", default="auto", help="auto (default), cpu, cu132, ...")
    parser.add_argument("--upgrade", action="store_true", help="Upgrade packages within project constraints")
    args = parser.parse_args()
    if not shutil.which("uv"):
        parser.error("uv is required. Install uv and add it to PATH.")
    if not (ROOT / "pyproject.toml").is_file():
        parser.error(f"Missing pyproject.toml in {ROOT}")
    if WSL and not shutil.which("g++") and args.torch_backend != "cpu":
        parser.error("WSL torch.compile requires a compiler. Install it with: sudo apt install g++")
    foreign = VENV / ("bin/python" if os.name == "nt" else "Scripts/python.exe")
    if foreign.exists() or foreign.is_symlink():
        parser.error(f"Refusing to overwrite another platform's environment: {VENV}")
    link = ROOT / ".venv-wsl"
    if LINK_WSL_ENV and (link.is_symlink() or link.exists()) and link.resolve() != VENV:
        parser.error(f"{link} already points elsewhere. Expected {VENV}")

    env = os.environ.copy()
    for key in ("VIRTUAL_ENV", "UV_PROJECT", "UV_WORKING_DIR", "UV_NO_SYNC", "UV_PYTHON"):
        env.pop(key, None)
    env["UV_PROJECT_ENVIRONMENT"] = str(VENV)
    env.setdefault("UV_HTTP_TIMEOUT", "600")
    if os.name == "nt":
        # Use Windows' trusted certificates for uv and Git in this process only.
        env.setdefault("UV_SYSTEM_CERTS", "true")
        count = int(env.get("GIT_CONFIG_COUNT", "0"))
        env[f"GIT_CONFIG_KEY_{count}"] = "http.sslBackend"
        env[f"GIT_CONFIG_VALUE_{count}"] = "schannel"
        env["GIT_CONFIG_COUNT"] = str(count + 1)

    def uv(*args: str, **overrides: str) -> None:
        subprocess.run(["uv", *args], cwd=ROOT, env={**env, **overrides}, check=True)

    # uv-torch-setup requires an existing project lock, even on first use.
    if not (ROOT / "uv.lock").is_file():
        uv("lock")
    print(f"Selecting PyTorch and torchvision ({args.torch_backend}) ...", flush=True)
    # The helper calls "uv add --index". Freeze only that step so the subsequent
    # resolution respects explicit=true and keeps non-torch packages on PyPI.
    uv(
        "tool", "run", "--python", "3.12", "--from", TORCH_SETUP,
        "uv-torch-setup", "install", "--with-torchvision",
        "--torch-backend", args.torch_backend,
        UV_FROZEN="true",
    )
    print(f"Synchronizing {VENV} ...", flush=True)
    if args.upgrade:
        uv("sync", "--upgrade")
    else:
        uv("sync")
    python = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    uv("pip", "check", "--python", str(python))
    subprocess.run(
        [str(python), "-B", "-c", "from setup_env import check_environment; check_environment()"],
        cwd=ROOT, env=env, check=True,
    )
    if LINK_WSL_ENV:
        if not link.is_symlink():
            link.symlink_to(VENV, target_is_directory=True)
        print("In each WSL shell, run: source ./wsl_env.sh")


def check_environment() -> None:
    """Exercise a compiled torchvision operator in the synchronized environment."""
    from importlib.metadata import version
    import tomllib

    import torch
    import torchvision

    with (ROOT / "pyproject.toml").open("rb") as f:
        indexes = tomllib.load(f)["tool"]["uv"]["index"]
    url = next(i["url"] for i in indexes if i["name"] == "pytorch")
    backend = url.rstrip("/").split("/")[-1]
    device = "cpu"
    if backend.startswith(("cu", "rocm")):
        if not torch.cuda.is_available():
            raise RuntimeError(f"{backend} installed but no GPU is available to torch")
        device = "cuda"
    elif backend == "xpu":
        device = "xpu"
    boxes = torch.tensor([[0., 0., 1., 1.]], device=device)
    kept = torchvision.ops.nms(boxes, torch.ones(1, device=device), 0.5)
    if kept.tolist() != [0]:
        raise RuntimeError("torchvision NMS check failed")
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, "
          f"ultralytics {version('ultralytics')}")
    print("Backend:", backend, "Device:", torch.cuda.get_device_name() if device == "cuda" else device)
    if WSL and backend.startswith("cu"):
        import cv2
        import ultralytics

        print(f"OpenCV {cv2.__version__}, Ultralytics {ultralytics.__version__}, "
              f"Triton {version('triton')}. Checking torch.compile on CUDA ...", flush=True)
        x = torch.arange(256, device=device, dtype=torch.float32, requires_grad=True)
        fn = torch.compile(lambda value: (value.square() + value).sum(),
                           backend="inductor", fullgraph=True)
        y = fn(x)
        y.backward()
        torch.testing.assert_close(y, (x.square() + x).sum())
        torch.testing.assert_close(x.grad, 2 * x + 1)
        print("CUDA torch.compile forward/backward OK")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
