"""Fixed raw-dimension routing; no model imports or global RNG mutation."""
import random

ARM_GROUPS = (tuple(range(7)), tuple(range(7, 14)))
JOINT_GRIPPER_GROUPS = (tuple(i for i in range(14) if i not in (6, 13)), (6, 13))


def validate_groups(groups):
    if not isinstance(groups, (list, tuple)) or len(groups) != 2:
        raise ValueError("Exactly two groups are required")
    if any(not isinstance(g, (list, tuple)) or not g for g in groups):
        raise ValueError("Both groups must be nonempty")
    if any(type(i) is not int for g in groups for i in g):
        raise ValueError("Indices must be integers")
    result = tuple(tuple(g) for g in groups)
    flat = result[0] + result[1]
    if len(flat) != 14 or sorted(flat) != list(range(14)):
        raise ValueError("Groups must partition all 14 dimensions exactly once")
    if any(tuple(sorted(g)) != g for g in result):
        raise ValueError("Preserve original order inside each group")
    return result


def make_groups(mode, seed=None):
    """Config authoring only; never called by the model or training loop."""
    if mode == "random7x7":
        if type(seed) is not int:
            raise ValueError("An independent integer grouping seed is required")
        first = tuple(sorted(random.Random(seed).sample(range(14), 7)))
        return validate_groups((first, tuple(i for i in range(14) if i not in first)))
    if mode == "joint12_gripper2":
        if seed is not None:
            raise ValueError("Deterministic grouping does not use a seed")
        return JOINT_GRIPPER_GROUPS
    raise ValueError(f"Unknown grouping mode: {mode}")


def validate_spec(mode, seed, groups):
    """Validate stored metadata without redrawing a partition."""
    groups = validate_groups(groups)
    if mode == "random7x7":
        if type(seed) is not int or tuple(map(len, groups)) != (7, 7):
            raise ValueError("Expected a grouping seed and 7+7 dimensions")
    elif mode == "joint12_gripper2":
        if seed is not None or groups != JOINT_GRIPPER_GROUPS:
            raise ValueError("Expected 12 joints and grippers [6,13]")
    else:
        raise ValueError(f"Unsupported grouping mode: {mode}")
    return groups


def restore_order(groups):
    groups = validate_groups(groups)
    order = groups[0] + groups[1]
    return tuple(order.index(i) for i in range(14))
