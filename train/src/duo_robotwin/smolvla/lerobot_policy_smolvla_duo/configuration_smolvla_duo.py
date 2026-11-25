"""SmolVLA adaptation of the archived Flower Large shared-Duo contract."""
from dataclasses import dataclass
from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig


@PreTrainedConfig.register_subclass("smolvla_duo")
@dataclass
class SmolVLADuoConfig(SmolVLAConfig):
    duo_architecture: str = "flower_large_shared_duo_causal_v1"
    duo_gate_mode: str = "open"
    duo_precision_phase: str = "initial"
    prefix_length: int = 0
    load_vlm_weights: bool = False  # Full SmolVLA checkpoint supplies the VLM weights.

    def __post_init__(self):
        super().__post_init__()
        if self.duo_architecture != "flower_large_shared_duo_causal_v1":
            raise ValueError("This version requires the Flower Large causal Duo contract")
        if self.duo_gate_mode != "open":
            raise ValueError("The Flower standard experiment requires gate=open")
        if self.duo_precision_phase not in {"initial", "after15000"}:
            raise ValueError("Unknown baseline precision phase")
        if self.prefix_length > 0 or self.adapt_to_pi_aloha or self.rtc_config is not None:
            raise ValueError("This RoboTwin Duo version requires an unpadded prefix, absolute joints and no RTC")
        if self.max_action_dim < 14 or self.max_state_dim < 14:
            raise ValueError("Duo requires two 7-dimensional arms")
        if self.compile_model or self.use_peft:
            raise ValueError("Compile/PEFT are not validated for this implementation")
        if self.num_steps < 1 or self.chunk_size < 1:
            raise ValueError("num_steps and chunk_size must be positive")
        if self.normalization_mapping.get("STATE").value != "MEAN_STD" or self.normalization_mapping.get("ACTION").value != "MEAN_STD":
            raise ValueError("RoboTwin SmolVLA requires the baseline MEAN_STD normalization")
