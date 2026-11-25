"""Action-only partitions. State remains the original two 7-D arm tokens."""

ARM_GROUPS = (tuple(range(7)), tuple(range(7, 14)))
ARMS_GRIPPERS_GROUPS = (tuple(range(6)), tuple(range(7, 13)), (6,), (13,))
INTERLEAVED4_GROUPS = ((0, 2, 6, 8, 10, 12), (1, 3, 5, 7, 9, 13), (4,), (11,))
INTERLEAVED4_STREAMS = (0, 1, 0, 1)
SCALAR14_GROUPS = tuple((i,) for i in range(14))
MODES = {"arms7x7": ARM_GROUPS, "arms6x6_grippers1x1": ARMS_GRIPPERS_GROUPS,
         "scalar14": SCALAR14_GROUPS, "interleaved6x6_1x1": INTERLEAVED4_GROUPS}
STATE_TOKEN_MODE = "arms7x7"
ARCHITECTURE = "flower_duo_action_tokens_v1"


def validate_groups(groups):
    if not isinstance(groups, (list, tuple)) or not 2 <= len(groups) <= 14:
        raise ValueError("Expected 2 to 14 nonempty action groups")
    if any(not isinstance(g, (list, tuple)) or not g for g in groups):
        raise ValueError("Action groups must be nonempty lists or tuples")
    if any(type(i) is not int for g in groups for i in g):
        raise ValueError("Action indices must be integers, excluding booleans")
    result = tuple(tuple(g) for g in groups)
    flat = tuple(i for g in result for i in g)
    if len(flat) != 14 or sorted(flat) != list(range(14)):
        raise ValueError("Action groups must partition original dimensions 0..13 exactly once")
    if any(tuple(sorted(g)) != g for g in result):
        raise ValueError("Preserve original index order within each action group")
    if result != INTERLEAVED4_GROUPS and any(len({i // 7 for i in g}) != 1 for g in result):
        raise ValueError("Each action token must belong to one arm; state tokens stay arm-specific")
    return result


def make_groups(mode, seed=None):
    if seed is not None:
        raise ValueError("These fixed action partitions never use a grouping seed")
    if mode not in MODES:
        raise ValueError(f"Unknown action-token mode: {mode}")
    return MODES[mode]


def validate_spec(mode, seed, groups, state_token_mode=STATE_TOKEN_MODE):
    result = validate_groups(groups)
    if result != make_groups(mode, seed):
        raise ValueError("Stored action indices differ from the named fixed partition")
    if state_token_mode != STATE_TOKEN_MODE:
        raise ValueError("User requires exactly two original left/right 7-D state tokens")
    return result


def restore_order(groups):
    flat = tuple(i for g in validate_groups(groups) for i in g)
    return tuple(flat.index(i) for i in range(14))


def group_stream_ids(groups):
    """Slot identity is separate from raw arm membership for mixed tokens."""
    groups = validate_groups(groups)
    if groups == INTERLEAVED4_GROUPS:
        return INTERLEAVED4_STREAMS
    return tuple(g[0] // 7 for g in groups)


def group_arms(groups):
    # Backward-compatible name; values identify slots, not mixed content.
    return group_stream_ids(groups)


def layout(groups, horizon):
    """Arm-major suffix: sL, each L action group, sR, each R group.

    State positions are zero; EVERY action group repeats time positions 1..H.
    Returns plain lists for inspection without importing a model or torch.
    """
    groups = validate_groups(groups)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Positive integer action horizon required")
    positions, arms, action_slices, state_slots = [], [], [None] * len(groups), []
    membership = group_stream_ids(groups)
    for arm in (0, 1):
        state_slots.append(len(positions))
        positions.append(0)
        arms.append(arm)
        for group_id, group_arm in enumerate(membership):
            if group_arm != arm:
                continue
            start = len(positions)
            positions.extend(range(1, horizon + 1))
            arms.extend([arm] * horizon)
            action_slices[group_id] = (start, start + horizon)
    return {"positions": positions, "arms": arms, "state_slots": state_slots,
            "action_slices": action_slices, "sequence_length": len(positions)}
