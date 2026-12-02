"""Master contract request/response models (domino-master.md Step 5; domino-nn-player-api.md §2)."""
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

Player = Literal["p0", "p1", "p2", "p3"]


def _check_ids(name: str, tiles: list[int], low: int = 0) -> None:
    if any(tile < low or tile > 27 for tile in tiles):
        raise ValueError(f"{name} entries must be between {low} and 27")


class PlayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    table: list[StrictInt]
    head: StrictInt | None
    tail: StrictInt | None
    p0: list[StrictInt] | None
    p1: list[StrictInt] | None
    p2: list[StrictInt] | None
    p3: list[StrictInt] | None
    to_play: Player
    your_tiles: list[StrictInt] = Field(min_length=1, max_length=7)
    game_id: UUID | None = Field(default=None, strict=False)
    turn: StrictInt | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_shape(self) -> "PlayRequest":
        _check_ids("table", self.table)
        _check_ids("your_tiles", self.your_tiles)
        if len(set(self.table)) != len(self.table) or len(set(self.your_tiles)) != len(self.your_tiles):
            raise ValueError("table and your_tiles must not contain duplicates")
        if set(self.table) & set(self.your_tiles):
            raise ValueError("table and your_tiles must not overlap")
        if self.table:
            if self.head is None or self.tail is None or not (0 <= self.head <= 6 and 0 <= self.tail <= 6):
                raise ValueError("head and tail must be integers from 0 to 6 for a nonempty table")
        elif self.head is not None or self.tail is not None:
            raise ValueError("head and tail must be null for an empty table")
        for name in ("p0", "p1", "p2", "p3"):
            history = getattr(self, name)
            if history is not None:
                _check_ids(name, history, low=-1)
        if getattr(self, self.to_play) is None:
            raise ValueError("to_play history must not be null")
        return self

    @property
    def histories(self) -> list[list[int] | None]:
        return [self.p0, self.p1, self.p2, self.p3]


class MoveResponse(BaseModel):
    tile: int
    position: Literal["head", "tail", ""]


class EndRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    win: StrictBool
    your_tiles: list[StrictInt] | None = Field(default=None, max_length=7)
    game_id: UUID | None = Field(default=None, strict=False)
    turn: StrictInt | None = Field(default=None, ge=1)
    player: Player | None = None
    reason: Literal["domino", "blocked", "forfeit", "no_contest"] | None = None
    winning_team: Literal["Team0", "Team1"] | None = None

    @model_validator(mode="after")
    def validate_final_hand(self) -> "EndRequest":
        if self.your_tiles is not None:
            _check_ids("your_tiles", self.your_tiles)
            if len(set(self.your_tiles)) != len(self.your_tiles):
                raise ValueError("your_tiles must not contain duplicates")
        return self
