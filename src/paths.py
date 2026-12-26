"""Where the app keeps its files."""

import os
from pathlib import Path

# Course material, the search index, scraped posts and the reply queue.
# Git-ignored except for data/sample/.
DATA_DIR = Path(
    os.getenv("TALKER_DATA_DIR") or Path(__file__).resolve().parent.parent / "data"
)
