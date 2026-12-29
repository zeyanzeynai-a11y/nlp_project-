"""
utils.py
--------
Small helper functions shared by the other scripts.
"""

import sys

import pandas as pd


def use_utf8_console():
    """Read and print Urdu text correctly, also when output goes to a file.

    Some editors (e.g. IDLE) replace the normal console with their own object
    that has no reconfigure() method, so we check for it first.
    """
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def read_csv_file(file_path):
    """Read a CSV file and give a clear message if the file is damaged."""
    try:
        return pd.read_csv(file_path, encoding="utf-8")
    except ValueError as error:  # empty file, broken rows or wrong encoding
        raise RuntimeError(
            f"{file_path} is damaged. Delete it and run 'Prepare dataset' again."
        ) from error
