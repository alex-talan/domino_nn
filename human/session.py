import secrets
from dataclasses import asdict
from pathlib import Path
from threading import RLock
from uuid import uuid4

from domino.engine import DominoEngine
from domino.rules import IllegalActionError
from domino.tiles import checked_int
from human.logger import HumanLogger, make_record
from human.protocol import ActionRequest


class HumanSession:
    def __init__(
        self, human_seat: int, *, consent: bool, log_dir: str | Path | None = None,
        seed: int | None = None,
    ) -> None:
        self.human_seat = checked_int(human_seat, 0, 3, "human seat")
        if type(consent) is not bool:
            raise ValueError("Consent must be an explicit Boolean")
        if log_dir is not None and not consent:
            raise ValueError("Training capture requires consent")
        self.engine = DominoEngine()
        self.engine.reset(seed)
        self.match_id = uuid4().hex
        self.token = secrets.token_urlsafe(32)
        self._lock = RLock()
        assert self.engine.seed is not None
        self.logger = None if log_dir is None else HumanLogger(
            log_dir, self.match_id, self.engine.seed
        )

    def _authorize(self, seat: int, token: str) -> None:
        if seat != self.human_seat or not secrets.compare_digest(token, self.token):
            raise PermissionError("Invalid seat credential")

    def view(self, seat: int, token: str) -> dict:
        with self._lock:
            self._authorize(seat, token)
            view = self.engine.observe(seat)
            return {
                "match_id": self.match_id, "seat": seat, "team": seat % 2,
                "turn_sequence": len(self.engine.state.history),
                "observation": view["observation"].tolist(),
                "action_mask": view["action_mask"].tolist(),
                "public_history": [asdict(event) for event in self.engine.state.history],
            }

    def submit(self, request: ActionRequest) -> None:
        with self._lock:
            self._authorize(request.seat, request.token)
            if request.match_id != self.match_id or request.turn_sequence != len(self.engine.state.history):
                raise ValueError("Stale match or turn sequence")
            if self.engine.state.current_player != request.seat:
                raise ValueError("Not your turn")
            view = self.engine.observe(request.seat)
            event = self.engine.step(request.action)
            if self.logger is not None:
                self.logger.decision(make_record(
                    view, request.action, self.match_id, request.turn_sequence, request.seat,
                ))
                self.logger.event(event)

    def automated_step(self, action: int) -> None:
        with self._lock:
            if self.engine.state.current_player == self.human_seat:
                raise IllegalActionError("Human seat requires an authenticated request")
            event = self.engine.step(action)
            if self.logger is not None:
                self.logger.event(event)
