"""Fetch the IERS nutation tables satkit looks for at startup.

satkit has copies compiled in, but warns on every process start that it's
using them ("no copy found in the data directory"); `update_datafiles()`
doesn't fetch these. A copy in its data directory silences that.
"""

from pathlib import Path

import requests
import satkit as sk
from loguru import logger

IERS_TABLES_URL = "https://iers-conventions.obspm.fr/content/chapter5/additional_info/"
IERS_TABLES = ("tab5.2a.txt", "tab5.2b.txt", "tab5.2d.txt")


def ensure_iers_tables(data_dir: Path | None = None) -> None:
    """Download any missing IERS table into satkit's data directory.

    Never raises: satkit's compiled-in copies still work if this fails.
    """
    if data_dir is None:
        if (found := sk.utils.datadir()) is None:
            logger.warning("satkit has no data directory; using its IERS copies.")
            return
        data_dir = Path(found)
    for name in IERS_TABLES:
        path = data_dir / name
        if path.exists():
            continue
        try:
            response = requests.get(IERS_TABLES_URL + name, timeout=30)
            response.raise_for_status()
            data_dir.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")  # So a cut-off file isn't read.
            partial.write_bytes(response.content)
            partial.replace(path)
            logger.info(f"Downloaded {name} to {data_dir} for satkit.")
        except (requests.RequestException, OSError) as exc:
            logger.warning(f"Couldn't fetch {name} for satkit ({exc}); using its copy.")
