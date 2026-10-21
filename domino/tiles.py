from itertools import combinations_with_replacement
from numbers import Integral

TILES = tuple(combinations_with_replacement(range(7), 2))
TILE_TO_ID = {tile: i for i, tile in enumerate(TILES)}


def checked_int(value: object, lower: int, upper: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    number = int(value)
    if not lower <= number <= upper:
        raise ValueError(f"{name} must be in [{lower}, {upper}]")
    return number


def tile_id(a: int, b: int) -> int:
    a = checked_int(a, 0, 6, "pip")
    b = checked_int(b, 0, 6, "pip")
    return TILE_TO_ID[min(a, b), max(a, b)]


def tile_pips(tile: int) -> int:
    return sum(TILES[checked_int(tile, 0, 27, "tile")])
