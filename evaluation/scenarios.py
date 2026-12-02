from pathlib import Path

BENCHMARK_VERSION = "benchmark_v1"
# Opponent suites per benchmark version. v2 adds the Players API strategies (spec §11.5).
BENCHMARK_OPPONENTS = {
    "benchmark_v1": ("random", "greedy", "suit", "blocking", "partner"),
    "benchmark_v2": ("random", "greedy", "suit", "blocking", "partner", "master_greedy", "master_random"),
}
BENCHMARK_SEEDS = tuple(range(1_000_000, 1_005_000))


def evaluation_seeds(hands: int, seed_file: str | None = None) -> tuple[int, ...]:
    if hands < 2 or hands % 2:
        raise ValueError("Evaluation requires a positive even hand count")
    seeds = BENCHMARK_SEEDS if seed_file is None else tuple(
        int(line.strip()) for line in Path(seed_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2**63 for seed in seeds):
        raise ValueError("Evaluation seeds must be unique nonnegative int63 values")
    if hands // 2 > len(seeds):
        raise ValueError("Not enough frozen seeds for requested paired evaluation")
    return seeds[:hands // 2]
