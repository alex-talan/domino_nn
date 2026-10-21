def composite(report: dict, weights: dict[str, float]) -> float:
    return sum(
        weight * report["opponents"][name]["score"] for name, weight in weights.items()
    ) / sum(weights.values())


def should_promote(candidate: dict, incumbent: dict, evaluation: dict) -> bool:
    if candidate["benchmark_version"] != incumbent["benchmark_version"] or candidate["seed_hash"] != incumbent["seed_hash"]:
        raise ValueError("Cannot compare different frozen benchmark suites")
    weights = evaluation["weights"]
    if composite(candidate, weights) < composite(incumbent, weights) + evaluation["promotion_margin"]:
        return False
    return all(
        candidate["opponents"][name]["score"] >= incumbent["opponents"][name]["score"] - evaluation["maximum_regression"]
        for name in weights
    )
