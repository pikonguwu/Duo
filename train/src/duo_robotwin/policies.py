"""Paper model variants. Joint order is L1..L6, L grip, R1..R6, R grip."""
from .action_groups import ARM_GROUPS, ARMS_GRIPPERS_GROUPS, SCALAR14_GROUPS, group_stream_ids
from .grouped import FlowerSharedDuo as ActionGroupsDuo
from .legacy import FlowerSharedDuo as LegacyGroupsDuo
from .legacy_groups import JOINT_GRIPPER_GROUPS
from .separate import FlowerSeparateDuo
from .shared import FlowerSharedDuo
from .single import FlowerBaseline

LEGACY_GROUPS = {"joint12_gripper2": JOINT_GRIPPER_GROUPS}
ACTION_GROUPS = {
    "semantic4": ARMS_GRIPPERS_GROUPS,
    "scalar14": SCALAR14_GROUPS,
}


def routing_contract(variant):
    """Record ordered indices, including for same-shaped checkpoint variants."""
    if variant == "single14":
        action = state = (tuple(range(14)),)
    elif variant in ("physical7", "separate_heads"):
        action = state = ARM_GROUPS
    elif variant in LEGACY_GROUPS:
        action = state = LEGACY_GROUPS[variant]
    elif variant in ACTION_GROUPS:
        action, state = ACTION_GROUPS[variant], ARM_GROUPS
    else:
        raise ValueError(f"Unknown RoboTwin variant: {variant}")
    return {
        "action_groups": [list(group) for group in action],
        "state_groups": [list(group) for group in state],
        "grouping_seed": None,
        "action_streams": list(group_stream_ids(action)) if variant in ACTION_GROUPS else None,
    }


def make_policy(variant, florence, head=None, *, gate="open"):
    """Construct the named model from trusted, local initialization files."""
    if gate not in ("open", "closed") or (gate == "closed" and variant != "physical7"):
        raise ValueError("The inference gate override is defined only for physical7.")
    if variant == "single14":
        policy = FlowerBaseline(florence)
        policy.pretrain_report = policy.load_pretrained_head(head) if head else None
        return policy
    kwargs = {"pretrained_head": head, "gate": gate}
    if variant == "physical7":
        return FlowerSharedDuo(florence, **kwargs)
    if variant == "separate_heads":
        return FlowerSeparateDuo(florence, **kwargs)
    if variant in LEGACY_GROUPS:
        return LegacyGroupsDuo(florence, token_groups=LEGACY_GROUPS[variant], **kwargs)
    if variant in ACTION_GROUPS:
        return ActionGroupsDuo(florence, token_groups=ACTION_GROUPS[variant], **kwargs)
    raise ValueError(f"Unknown RoboTwin variant: {variant}")
