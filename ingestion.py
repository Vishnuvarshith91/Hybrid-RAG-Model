from __future__ import annotations

from pathlib import Path
from typing import Iterable

from config.settings import DATA_DIR


def save_uploaded_files(uploaded_files: Iterable) -> list[str]:
    """
    Save Streamlit uploaded files into the configured raw data directory.
    Returns the list of saved filenames.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []

    for uploaded_file in uploaded_files:
        if uploaded_file is None:
            continue

        file_path = Path(DATA_DIR) / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        saved_files.append(uploaded_file.name)

    return saved_files