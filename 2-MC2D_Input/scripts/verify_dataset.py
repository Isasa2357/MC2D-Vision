"""Verify source files and output manifests. --deep checks all decoded pixels."""

from prepare_dataset import main


if __name__ == "__main__":
    main(verify=True)
