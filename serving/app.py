"""FastAPI NN Player API: the Master's `/play` and `/end` callbacks (domino-nn-player-api.md)."""
import json
import logging
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from agents.policy_network import DominoActorCritic
from infra.checkpoints import load_checkpoint
from serving.config import ServingSettings
from serving.master_state import (
    InvalidMasterState, MasterTurn, action_to_move, is_legal_master_move, reconstruct,
)
from serving.models import EndRequest, MoveResponse, PlayRequest

logger = logging.getLogger("domino_nn.serving")


@dataclass(frozen=True)
class Decision:
    """One policy decision with the data PPO needs (observation, mask, log-prob, value)."""

    observation: np.ndarray
    action_mask: np.ndarray
    action: int
    log_prob: float
    value: float
    policy_version: str


class DecisionObserver(Protocol):
    """Optional hook (learner mode, T30) that sees every decision and game result."""

    def record(self, request: PlayRequest, seat: int, decision: Decision) -> None: ...

    def finish(self, endpoint_seat: int | None, result: EndRequest) -> None: ...


class PolicyPlayer:
    """Selects actions with a frozen policy. `swap` replaces the policy atomically."""

    def __init__(self, model: DominoActorCritic, policy_version: str, ruleset: str, *, deterministic: bool) -> None:
        self._lock = threading.Lock()
        self.deterministic = deterministic
        self.swap(model, policy_version, ruleset)

    @classmethod
    def from_checkpoint(cls, settings: ServingSettings) -> "PolicyPlayer":
        payload = load_checkpoint(settings.checkpoint, settings.device, ruleset=settings.expected_ruleset)
        model = DominoActorCritic().to(settings.device)
        model.load_state_dict(payload["model_state_dict"])
        if settings.expected_ruleset is None:
            logger.warning(
                "Serving a checkpoint trained under %s without a ruleset check; the Master uses "
                "double_six_partnership_v2 block rules", payload["ruleset_version"],
            )
        return cls(model, payload["policy_version"], payload["ruleset_version"], deterministic=settings.deterministic)

    def swap(self, model: DominoActorCritic, policy_version: str, ruleset: str) -> None:
        model.eval()
        with self._lock:
            self.model, self.policy_version, self.ruleset = model, policy_version, ruleset
            self.device = next(model.parameters()).device

    def decide(self, observation: np.ndarray, mask: np.ndarray) -> Decision:
        with self._lock:
            model, version = self.model, self.policy_version
        action, log_prob, value = model.act(
            torch.from_numpy(observation).unsqueeze(0).to(self.device),
            torch.from_numpy(mask).unsqueeze(0).to(self.device),
            deterministic=self.deterministic,
        )
        return Decision(
            observation, mask, int(action.item()), float(log_prob.item()), float(value.item()), version,
        )


def create_app(
    settings: ServingSettings | None = None,
    *,
    player_factory: Callable[[], PolicyPlayer] | None = None,
    observer: DecisionObserver | None = None,
    endpoint_seat: int | None = None,
) -> FastAPI:
    """Build the API. `endpoint_seat` names the Master seat this endpoint serves, if fixed."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if player_factory is not None:
            application.state.player = player_factory()
        else:
            runtime = settings or ServingSettings.from_env()
            torch.set_num_threads(runtime.torch_threads)
            application.state.player = PolicyPlayer.from_checkpoint(runtime)
        player: PolicyPlayer = application.state.player
        logger.info("nn_player_ready policy_version=%s ruleset=%s deterministic=%s",
                    player.policy_version, player.ruleset, player.deterministic)
        yield

    application = FastAPI(title="DominoRL NN Player", version="1.0.0", lifespan=lifespan)

    @application.exception_handler(RequestValidationError)
    async def request_validation_error(_request: Request, exc: RequestValidationError) -> Response:
        return _invalid(exc.errors())

    @application.exception_handler(ValidationError)
    async def pydantic_validation_error(_request: Request, exc: ValidationError) -> Response:
        return _invalid(exc.errors())

    @application.exception_handler(InvalidMasterState)
    async def invalid_state(_request: Request, exc: InvalidMasterState) -> Response:
        return _invalid([{"loc": ["body"], "msg": str(exc), "type": "invalid_game_state"}])

    @application.get("/health")
    async def health(request: Request) -> dict:
        player: PolicyPlayer = request.app.state.player
        return {"status": "ok", "policy_version": player.policy_version, "ruleset_version": player.ruleset}

    @application.post("/play", response_model=MoveResponse)
    def play(request: Request, payload: PlayRequest) -> MoveResponse:
        player: PolicyPlayer = request.app.state.player
        turn = MasterTurn.from_payload(
            payload.table, payload.head, payload.tail, payload.histories, payload.to_play, payload.your_tiles,
        )
        visible = reconstruct(turn)
        decision = player.decide(visible.observation, visible.action_mask)
        tile, position = action_to_move(decision.action)
        if not is_legal_master_move(turn, tile, position):
            raise RuntimeError(f"Policy produced a move the Master would reject: {tile} {position}")
        if observer is not None:
            observer.record(payload, turn.seat, decision)
        logger.info(
            "nn_decision game_id=%s turn=%s player=%s action=%d tile=%d position=%s probability=%.4f policy_version=%s",
            payload.game_id or "unavailable", payload.turn or "unavailable", payload.to_play,
            decision.action, tile, position or "pass", float(np.exp(decision.log_prob)), decision.policy_version[:12],
        )
        return MoveResponse(tile=tile, position=position)

    @application.post("/end", status_code=200)
    def end(payload: EndRequest) -> Response:
        if observer is not None:
            observer.finish(endpoint_seat, payload)
        logger.info(
            "nn_game_end win=%s game_id=%s turn=%s player=%s reason=%s winning_team=%s final_tiles=%s",
            payload.win, payload.game_id or "unavailable", payload.turn or "unavailable",
            payload.player or "unavailable", payload.reason or "unavailable",
            payload.winning_team or "unavailable",
            "unavailable" if payload.your_tiles is None else payload.your_tiles,
        )
        return Response(status_code=200)

    return application


def _invalid(errors: list) -> Response:
    details = [
        {"loc": list(error.get("loc", ())), "msg": str(error.get("msg", "Invalid request")),
         "type": error.get("type", "validation_error")}
        for error in errors
    ]
    return Response(
        content=json.dumps({"error": "invalid_request", "details": details}),
        status_code=400, media_type="application/json",
    )
