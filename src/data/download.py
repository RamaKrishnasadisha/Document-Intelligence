"""
Download CORD dataset from the official GitHub repository.

Only called once — subsequent pipeline steps read from ``data/raw/`` on disk.

The CORD dataset (Park et al., 2019) is released under the AI Hub research license.
When using this data, cite::

    @inproceedings{park2019cord,
      title={CORD: A Consolidated Receipt Dataset for Post-OCR Parsing},
      author={Park, Sungrae and Shin, Seung and Lee, Bora and Lee, Junyeop
              and Surh, Jaeheung and Seo, Minjoon and Lee, Hwalsuk},
      booktitle={Document Intelligence Workshop at NeurIPS},
      year={2019}
    }
"""

import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

CORD_URL: str = "https://github.com/clovaai/cord/archive/refs/heads/main.zip"
"""Official CORD GitHub repository archive URL."""


def download_cord(
    dest_dir: str,
    url: Optional[str] = None,
    force: bool = False,
) -> None:
    """
    Download and extract the CORD dataset into ``{dest_dir}/raw/cord/``.

    Steps
    -----
    1. Download ``cord-main.zip`` from ``url`` (defaults to ``CORD_URL``).
    2. Extract into a temporary directory.
    3. Move the ``data/`` subdirectory (containing ``train/``, ``dev/``,
       ``test/``) to ``{dest_dir}/raw/cord/``.
    4. Verify the expected split directories exist.
    5. Clean up the zip file.

    Parameters
    ----------
    dest_dir : str
        Root of the data directory (``data/`` in the project layout).
        Raw files land in ``{dest_dir}/raw/cord/``.
    url : str, optional
        Override download URL. Defaults to the official CORD GitHub archive.
    force : bool
        If True, re-download even if ``{dest_dir}/raw/cord/`` already exists.

    Raises
    ------
    FileExistsError
        If the target directory already exists and ``force=False``.
    ConnectionError
        If the download fails (HTTP non-200).
    zipfile.BadZipFile
        If the downloaded archive is corrupt.
    """
    dest = Path(dest_dir)
    raw_dir = dest / "raw"
    cord_dir = raw_dir / "cord"

    # --- Guard: don't re-download unless forced ---
    if cord_dir.exists() and not force:
        raise FileExistsError(
            f"Target directory {cord_dir} already exists. "
            "Set force=True to re-download."
        )

    download_url = url if url is not None else CORD_URL
    zip_path = raw_dir / "cord-main.zip"

    # --- Download ---
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading CORD from {download_url} ...")
    try:
        urllib.request.urlretrieve(download_url, zip_path)
    except urllib.error.URLError as e:
        raise ConnectionError(f"Failed to download CORD: {e}") from e
    except urllib.error.HTTPError as e:
        raise ConnectionError(f"HTTP {e.code}: {e.reason}") from e

    file_size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Downloaded {file_size_mb:.1f} MB to {zip_path}")

    # --- Extract ---
    extract_dir = raw_dir / "cord-extract"
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting to {extract_dir} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    except zipfile.BadZipFile as e:
        raise zipfile.BadZipFile(f"Downloaded archive is corrupt: {e}") from e

    # --- Move data/ to final location ---
    # The zip extracts to cord-main/data/{train,dev,test}
    extracted_data = extract_dir / "cord-main" / "data"
    if not extracted_data.exists():
        raise FileNotFoundError(
            f"Expected extracted data directory not found: {extracted_data}. "
            "The CORD archive structure may have changed."
        )

    # Remove old cord_dir if it exists (force=True path)
    if cord_dir.exists():
        import shutil
        shutil.rmtree(cord_dir)

    os.rename(extracted_data, cord_dir)

    # --- Verify splits ---
    expected_splits = ["train", "dev", "test"]
    for split in expected_splits:
        split_dir = cord_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Missing expected split directory: {split_dir}"
            )
        n_files = len(list(split_dir.glob("*.json")))
        print(f"  Split '{split}': {n_files} receipt(s)")

    # --- Clean up ---
    import shutil
    shutil.rmtree(extract_dir)
    zip_path.unlink()
    print(f"CORD ready at {cord_dir}")
