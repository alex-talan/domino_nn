import numpy as np

from agents.neural_agent import NeuralAgent
from agents.random_agent import RandomLegalAgent
from domino.rules import RULESET_V1, action_side
from domino.tiles import TILES
from human.protocol import ActionRequest
from human.session import HumanSession


def request_action(session: HumanSession) -> ActionRequest:
    payload = session.view(session.human_seat, session.token)
    obs = np.asarray(payload["observation"])
    print(f"\nSeat {payload['seat']}, team {payload['team']}, turn {payload['turn_sequence']}")
    print("Your tiles:", [TILES[t] for t in np.flatnonzero(obs[:28])])
    ends = [int(obs[start:start + 8].argmax()) for start in (56, 64)]
    print("Endpoints:", ["empty" if endpoint == 7 else endpoint for endpoint in ends])
    print("Remaining counts (self, next, partner, previous):", np.rint(obs[72:76] * 7).astype(int).tolist())
    print("Public moves:", [
        (event["player"], event["side"], None if event["tile_id"] is None else TILES[event["tile_id"]])
        for event in payload["public_history"]
    ])
    print("Legal actions:", [
        (int(action), "PASS" if action == 56 else (TILES[action % 28], action_side(int(action))))
        for action in np.flatnonzero(payload["action_mask"])
    ])
    while True:
        try:
            action = int(input("Action ID: ").strip())
            if not 0 <= action < 57 or not payload["action_mask"][action]:
                raise ValueError("Action is not legal")
            return ActionRequest(
                payload["match_id"], payload["seat"], payload["turn_sequence"], session.token, action
            )
        except ValueError as error:
            print(f"Invalid input: {error}")


def play_cli(
    human_seat: int, mode: str, consent: bool, log_dir: str | None,
    checkpoint: str | None = None,
) -> None:
    if mode not in ("human_demonstrations", "human_vs_neural", "mixed_human_partner", "human_tournament_eval"):
        raise ValueError("Unsupported local single-human mode")
    if mode != "human_demonstrations" and checkpoint is None:
        raise ValueError("Neural play requires --checkpoint")
    session = HumanSession(human_seat, consent=consent, log_dir=log_dir if consent else None)
    random_agent = RandomLegalAgent()
    # Human sessions use ruleset v1 (spec §2.5.1); refuse weights trained under another ruleset.
    neural = NeuralAgent.from_checkpoint(checkpoint, ruleset=RULESET_V1) if checkpoint else None
    while not session.engine.state.terminated:
        seat = session.engine.state.current_player
        if seat == human_seat:
            session.submit(request_action(session))
        else:
            view = session.engine.observe(seat)
            agent = random_agent
            if neural is not None:
                if mode in ("human_tournament_eval", "human_vs_neural") and seat % 2 != human_seat % 2:
                    agent = neural
                elif mode == "mixed_human_partner" and seat % 2 == human_seat % 2:
                    agent = neural
            session.automated_step(agent.select_action(**view, deterministic=neural is agent))
    print("Result:", session.engine.result())
