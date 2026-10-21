from dataclasses import dataclass


@dataclass(frozen=True)
class ActionRequest:
    match_id: str
    seat: int
    turn_sequence: int
    token: str
    action: int
