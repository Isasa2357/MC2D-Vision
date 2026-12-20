"""Training settings shared with checkpoint selection, independent of image conversion."""

from experiment import dataset_key

BATCH = 64
COMPILE = False


def run_name(stage, mode, seed, dt=1, init="pretrained"):
    # Preserve all existing names, including interrupted Pretrained runs.
    key = dataset_key(mode, dt)
    suffix = "" if init == "pretrained" else f"_{init}"
    return f"{stage}_{key}{suffix}_seed{seed}_wsl_b{BATCH}"
