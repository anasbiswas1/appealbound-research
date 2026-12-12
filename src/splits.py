"""Splits (plan v3, Section 5.4), fixed in notebook 00 before any model runs.

casebook instances are split once into development (1,200) and pool (3,000), stratified by the cell of the primary
harmful call. Claims are read over 1,000 random splits of the pool into a harmful calibration part (1,400), an
availability part (400) and a test part (1,200), each stratified by cell; split j is drawn from seed SEED + j, so any
notebook rebuilds the same split from its number.
"""
from __future__ import annotations

import random
from collections import defaultdict

import config


def _stratified(ids_by_cell: dict, sizes: list[int], rng: random.Random) -> list[list[str]]:
    """Split every cell in the proportions of `sizes`, with largest-remainder rounding over cells."""
    total = sum(len(v) for v in ids_by_cell.values())
    parts = [[] for _ in sizes]
    for cell in sorted(ids_by_cell):
        ids = sorted(ids_by_cell[cell])
        rng.shuffle(ids)
        cut, start = [], 0
        quotas = [len(ids) * s / total for s in sizes]
        floors = [int(q) for q in quotas]
        rem = len(ids) - sum(floors)
        order = sorted(range(len(sizes)), key=lambda i: quotas[i] - floors[i], reverse=True)
        for i in order[:rem]:
            floors[i] += 1
        for i, n in enumerate(floors):
            parts[i] += ids[start:start + n]
            start += n
    return parts


def dev_pool(primary_cell_of: dict, seed: int = config.SEED) -> dict:
    by_cell = defaultdict(list)
    for inst, cell in primary_cell_of.items():
        by_cell[cell].append(inst)
    n = len(primary_cell_of)
    dev, pool = _stratified(by_cell, [config.CASEBOOK_DEV, n - config.CASEBOOK_DEV], random.Random(seed))
    return {"dev": sorted(dev), "pool": sorted(pool)}


def pool_split(pool: list[str], primary_cell_of: dict, j: int, seed: int = config.SEED) -> dict:
    by_cell = defaultdict(list)
    for inst in pool:
        by_cell[primary_cell_of[inst]].append(inst)
    h, a, t = _stratified(by_cell, [config.SPLIT_HARMFUL, config.SPLIT_AVAIL, config.SPLIT_TEST],
                          random.Random(seed + 1 + j))
    return {"harmful": sorted(h), "availability": sorted(a), "test": sorted(t)}
