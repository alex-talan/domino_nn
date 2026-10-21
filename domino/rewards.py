def terminal_rewards(winner_team: int | None) -> list[float]:
    if winner_team not in (None, 0, 1):
        raise ValueError("Invalid winner")
    return [
        0.0 if winner_team is None else 1.0 if seat % 2 == winner_team else -1.0
        for seat in range(4)
    ]
