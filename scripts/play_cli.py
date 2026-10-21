import argparse

from human.cli_player import play_cli


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["human_demonstrations", "human_vs_neural", "mixed_human_partner", "human_tournament_eval"], default="human_demonstrations")
    parser.add_argument("--log-dir", default="datasets/human/new_sessions")
    parser.add_argument("--human-seat", type=int, default=0)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    consent = input(
        "Opt in to recording your visible positions and choices for training? "
        "Local logs are retained until deleted; you may play without recording. [yes/no]: "
    ).strip().lower() == "yes"
    play_cli(args.human_seat, args.mode, consent, args.log_dir, args.checkpoint)
