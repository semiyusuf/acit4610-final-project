from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data" / "orlib"

def load_portfolio(name):
    tokens = (DATA_DIR / f"{name}.txt").read_text().split()

    n = int(tokens[0])

    