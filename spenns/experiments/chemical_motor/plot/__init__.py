"""State labels for chemical-motor trajectory figures."""

STATE_LABELS = ("q", "p", "e", "n_1", "n_2", "n_3")


def state_labels_for_dimension(dimension: int) -> list[str]:
    if int(dimension) == len(STATE_LABELS):
        return list(STATE_LABELS)
    return [f"z{idx}" for idx in range(int(dimension))]
