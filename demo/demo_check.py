# -*- coding: utf-8 -*-
"""Minimal smoke test for the GitHub demo subset (no external data needed)."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    split = read("Table_1_dataset_split.csv")
    n_total = sum(int(r["total"]) for r in split)
    assert n_total == 12403, n_total
    coefs = read("Table_S5_frozen_fusion_coefficients.csv")
    assert len([r for r in coefs if r["stage"] == "final"]) == 3
    sample = read("34_gnome_fig5c_sample.csv")
    assert len(sample) == 6000, len(sample)
    print(f"Demo OK: {n_total} benchmark structures, "
          f"{len(coefs)} frozen coefficients, {len(sample)} GNoME sample rows.")


if __name__ == "__main__":
    main()
