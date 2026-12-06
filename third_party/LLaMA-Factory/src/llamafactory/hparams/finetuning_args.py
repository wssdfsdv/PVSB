# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional


@dataclass
class FreezeArguments:
    r"""Arguments pertaining to the freeze (partial-parameter) training."""

    freeze_trainable_layers: int = field(
        default=2,
        metadata={
            "help": (
                "The number of trainable layers for freeze (partial-parameter) fine-tuning. "
                "Positive numbers mean the last n layers are set as trainable, "
                "negative numbers mean the first n layers are set as trainable."
            )
        },
    )
    freeze_trainable_modules: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of trainable modules for freeze (partial-parameter) fine-tuning. "
                "Use commas to separate multiple modules. "
                "Use `all` to specify all the available modules."
            )
        },
    )
    freeze_extra_modules: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Name(s) of modules apart from hidden layers to be set as trainable "
                "for freeze (partial-parameter) fine-tuning. "
                "Use commas to separate multiple modules."
            )
        },
    )


@dataclass
class LoraArguments:
    r"""Arguments pertaining to the LoRA training."""

    additional_target: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Name(s) of modules apart from LoRA layers to be set as trainable "
                "and saved in the final checkpoint. "
                "Use commas to separate multiple modules."
            )
        },
    )
    lora_alpha: Optional[int] = field(
        default=None,
        metadata={"help": "The scale factor for LoRA fine-tuning (default: lora_rank * 2)."},
    )
    lora_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout rate for the LoRA fine-tuning."},
    )
    lora_rank: int = field(
        default=8,
        metadata={"help": "The intrinsic dimension for LoRA fine-tuning."},
    )
    lora_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of target modules to apply LoRA. "
                "Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    loraplus_lr_ratio: Optional[float] = field(
        default=None,
        metadata={"help": "LoRA plus learning rate ratio (lr_B / lr_A)."},
    )
    loraplus_lr_embedding: float = field(
        default=1e-6,
        metadata={"help": "LoRA plus learning rate for lora embedding layers."},
    )
    use_rslora: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the rank stabilization scaling factor for LoRA layer."},
    )
    use_dora: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the weight-decomposed lora method (DoRA)."},
    )
    pissa_init: bool = field(
        default=False,
        metadata={"help": "Whether or not to initialize a PiSSA adapter."},
    )
    pissa_iter: int = field(
        default=16,
        metadata={"help": "The number of iteration steps performed by FSVD in PiSSA. Use -1 to disable it."},
    )
    pissa_convert: bool = field(
        default=False,
        metadata={"help": "Whether or not to convert the PiSSA adapter to a normal LoRA adapter."},
    )
    create_new_adapter: bool = field(
        default=False,
        metadata={"help": "Whether or not to create a new adapter with randomly initialized weight."},
    )


@dataclass
class OFTArguments:
    r"""Arguments pertaining to the OFT training."""

    additional_target: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Name(s) of modules apart from LoRA layers to be set as trainable "
                "and saved in the final checkpoint. "
                "Use commas to separate multiple modules."
            )
        },
    )
    module_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout rate for the OFT fine-tuning."},
    )
    oft_rank: int = field(
        default=0,
        metadata={"help": "The intrinsic dimension for OFT fine-tuning."},
    )
    oft_block_size: int = field(
        default=32,
        metadata={"help": "The intrinsic dimension for OFT fine-tuning."},
    )
    oft_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of target modules to apply OFT. "
                "Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    create_new_adapter: bool = field(
        default=False,
        metadata={"help": "Whether or not to create a new adapter with randomly initialized weight."},
    )


@dataclass
class RLHFArguments:
    r"""Arguments pertaining to the PPO, DPO and KTO training."""

    pref_beta: float = field(
        default=0.1,
        metadata={"help": "The beta parameter in the preference loss."},
    )
    pref_ftx: float = field(
        default=0.0,
        metadata={"help": "The supervised fine-tuning loss coefficient in DPO training."},
    )
    pref_bco_weight: float = field(
        default=0.0,
        metadata={"help": "The Binary Classifier Optimization coefficient in DPO training."},
    )
    pref_loss: Literal["sigmoid", "hinge", "ipo", "kto_pair", "orpo", "simpo"] = field(
        default="sigmoid",
        metadata={"help": "The type of DPO loss to use."},
    )
    dpo_label_smoothing: float = field(
        default=0.0,
        metadata={"help": "The robust DPO label smoothing parameter in cDPO that should be between 0 and 0.5."},
    )
    kto_chosen_weight: float = field(
        default=1.0,
        metadata={"help": "The weight factor of the desirable losses in KTO training."},
    )
    kto_rejected_weight: float = field(
        default=1.0,
        metadata={"help": "The weight factor of the undesirable losses in KTO training."},
    )
    simpo_gamma: float = field(
        default=0.5,
        metadata={"help": "The target reward margin term in SimPO loss."},
    )
    ppo_buffer_size: int = field(
        default=1,
        metadata={"help": "The number of mini-batches to make experience buffer in a PPO optimization step."},
    )
    ppo_epochs: int = field(
        default=4,
        metadata={"help": "The number of epochs to perform in a PPO optimization step."},
    )
    ppo_score_norm: bool = field(
        default=False,
        metadata={"help": "Use score normalization in PPO training."},
    )
    ppo_target: float = field(
        default=6.0,
        metadata={"help": "Target KL value for adaptive KL control in PPO training."},
    )
    ppo_whiten_rewards: bool = field(
        default=False,
        metadata={"help": "Whiten the rewards before compute advantages in PPO training."},
    )
    ref_model: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the reference model used for the PPO or DPO training."},
    )
    ref_model_adapters: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the adapters of the reference model."},
    )
    ref_model_quantization_bit: Optional[int] = field(
        default=None,
        metadata={"help": "The number of bits to quantize the reference model."},
    )
    reward_model: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the reward model used for the PPO training."},
    )
    reward_model_adapters: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the adapters of the reward model."},
    )
    reward_model_quantization_bit: Optional[int] = field(
        default=None,
        metadata={"help": "The number of bits to quantize the reward model."},
    )
    reward_model_type: Literal["lora", "full", "api"] = field(
        default="lora",
        metadata={"help": "The type of the reward model in PPO training. Lora model only supports lora training."},
    )
    ld_alpha: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Alpha parameter from the LD-DPO paper, which controls the weighting of"
                " the verbose token log-probabilities in responses."
            )
        },
    )


@dataclass
class GaloreArguments:
    r"""Arguments pertaining to the GaLore algorithm."""

    use_galore: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the gradient low-Rank projection (GaLore)."},
    )
    galore_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of modules to apply GaLore. Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    galore_rank: int = field(
        default=16,
        metadata={"help": "The rank of GaLore gradients."},
    )
    galore_update_interval: int = field(
        default=200,
        metadata={"help": "Number of steps to update the GaLore projection."},
    )
    galore_scale: float = field(
        default=2.0,
        metadata={"help": "GaLore scaling coefficient."},
    )
    galore_proj_type: Literal["std", "reverse_std", "right", "left", "full"] = field(
        default="std",
        metadata={"help": "Type of GaLore projection."},
    )
    galore_layerwise: bool = field(
        default=False,
        metadata={"help": "Whether or not to enable layer-wise update to further save memory."},
    )


@dataclass
class ApolloArguments:
    r"""Arguments pertaining to the APOLLO algorithm."""

    use_apollo: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the APOLLO optimizer."},
    )
    apollo_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of modules to apply APOLLO. Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    apollo_rank: int = field(
        default=16,
        metadata={"help": "The rank of APOLLO gradients."},
    )
    apollo_update_interval: int = field(
        default=200,
        metadata={"help": "Number of steps to update the APOLLO projection."},
    )
    apollo_scale: float = field(
        default=32.0,
        metadata={"help": "APOLLO scaling coefficient."},
    )
    apollo_proj: Literal["svd", "random"] = field(
        default="random",
        metadata={"help": "Type of APOLLO low-rank projection algorithm (svd or random)."},
    )
    apollo_proj_type: Literal["std", "right", "left"] = field(
        default="std",
        metadata={"help": "Type of APOLLO projection."},
    )
    apollo_scale_type: Literal["channel", "tensor"] = field(
        default="channel",
        metadata={"help": "Type of APOLLO scaling (channel or tensor)."},
    )
    apollo_layerwise: bool = field(
        default=False,
        metadata={"help": "Whether or not to enable layer-wise update to further save memory."},
    )
    apollo_scale_front: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the norm-growth limiter in front of gradient scaling."},
    )


@dataclass
class BAdamArgument:
    r"""Arguments pertaining to the BAdam optimizer."""

    use_badam: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the BAdam optimizer."},
    )
    badam_mode: Literal["layer", "ratio"] = field(
        default="layer",
        metadata={"help": "Whether to use layer-wise or ratio-wise BAdam optimizer."},
    )
    badam_start_block: Optional[int] = field(
        default=None,
        metadata={"help": "The starting block index for layer-wise BAdam."},
    )
    badam_switch_mode: Optional[Literal["ascending", "descending", "random", "fixed"]] = field(
        default="ascending",
        metadata={"help": "the strategy of picking block to update for layer-wise BAdam."},
    )
    badam_switch_interval: Optional[int] = field(
        default=50,
        metadata={
            "help": "Number of steps to update the block for layer-wise BAdam. Use -1 to disable the block update."
        },
    )
    badam_update_ratio: float = field(
        default=0.05,
        metadata={"help": "The ratio of the update for ratio-wise BAdam."},
    )
    badam_mask_mode: Literal["adjacent", "scatter"] = field(
        default="adjacent",
        metadata={
            "help": (
                "The mode of the mask for BAdam optimizer. "
                "`adjacent` means that the trainable parameters are adjacent to each other, "
                "`scatter` means that trainable parameters are randomly choosed from the weight."
            )
        },
    )
    badam_verbose: int = field(
        default=0,
        metadata={
            "help": (
                "The verbosity level of BAdam optimizer. "
                "0 for no print, 1 for print the block prefix, 2 for print trainable parameters."
            )
        },
    )


@dataclass
class SwanLabArguments:
    use_swanlab: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the SwanLab (an experiment tracking and visualization tool)."},
    )
    swanlab_project: Optional[str] = field(
        default="llamafactory",
        metadata={"help": "The project name in SwanLab."},
    )
    swanlab_workspace: Optional[str] = field(
        default=None,
        metadata={"help": "The workspace name in SwanLab."},
    )
    swanlab_run_name: Optional[str] = field(
        default=None,
        metadata={"help": "The experiment name in SwanLab."},
    )
    swanlab_mode: Literal["cloud", "local"] = field(
        default="cloud",
        metadata={"help": "The mode of SwanLab."},
    )
    swanlab_api_key: Optional[str] = field(
        default=None,
        metadata={"help": "The API key for SwanLab."},
    )
    swanlab_logdir: Optional[str] = field(
        default=None,
        metadata={"help": "The log directory for SwanLab."},
    )
    swanlab_lark_webhook_url: Optional[str] = field(
        default=None,
        metadata={"help": "The Lark(飞书) webhook URL for SwanLab."},
    )
    swanlab_lark_secret: Optional[str] = field(
        default=None,
        metadata={"help": "The Lark(飞书) secret for SwanLab."},
    )


@dataclass
class FinetuningArguments(
    SwanLabArguments,
    BAdamArgument,
    ApolloArguments,
    GaloreArguments,
    RLHFArguments,
    LoraArguments,
    OFTArguments,
    FreezeArguments,
):
    r"""Arguments pertaining to which techniques we are going to fine-tuning with."""

    pure_bf16: bool = field(
        default=False,
        metadata={"help": "Whether or not to train model in purely bf16 precision (without AMP)."},
    )
    stage: Literal["pt", "sft", "rm", "ppo", "dpo", "kto"] = field(
        default="sft",
        metadata={"help": "Which stage will be performed in training."},
    )
    finetuning_type: Literal["lora", "oft", "freeze", "full"] = field(
        default="lora",
        metadata={"help": "Which fine-tuning method to use."},
    )
    use_llama_pro: bool = field(
        default=False,
        metadata={"help": "Whether or not to make only the parameters in the expanded blocks trainable."},
    )
    use_adam_mini: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the Adam-mini optimizer."},
    )
    use_mca: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether or not to use MCA (Megatron Core Adapter) training. "
                "Controlled by USE_MCA environment variable."
            )
        },
    )
    use_muon: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the Muon optimizer."},
    )
    use_dft_loss: bool = field(
        default=False,
        metadata={"help": "Whether to use the DFT loss."},
    )
    semantic_cluster_loss: bool = field(
        default=False,
        metadata={"help": "Whether to add the semantic clustering auxiliary loss during SFT."},
    )
    semantic_loss_type: Literal["cls"] = field(
        default="cls",
        metadata={"help": "The type of semantic auxiliary loss."},
    )
    semantic_cluster_loss_weight: float = field(
        default=0.05,
        metadata={"help": "The weight of the semantic clustering auxiliary loss."},
    )
    semantic_num_classes: int = field(
        default=4,
        metadata={"help": "The number of semantic classes for the auxiliary classifier."},
    )
    enable_span_shadow_loss: bool = field(
        default=False,
        metadata={"help": "Whether to add span-level semantic shadow prototype loss on projector hidden states."},
    )
    shadow_loss_weight: float = field(
        default=0.05,
        metadata={"help": "The weight of the span-level semantic shadow loss."},
    )
    shadow_margin: float = field(
        default=0.5,
        metadata={"help": "The margin used by negative span shadow loss."},
    )
    shadow_temperature: float = field(
        default=0.07,
        metadata={"help": "The temperature used by optional supervised contrastive shadow loss."},
    )
    shadow_prototype_mode: Literal["learnable", "batch_mean"] = field(
        default="learnable",
        metadata={"help": "How to construct the semantic shadow prototype."},
    )
    boundary_negative_weight: float = field(
        default=1.0,
        metadata={"help": "Loss weight for boundary negative spans."},
    )
    strong_negative_weight: float = field(
        default=0.5,
        metadata={"help": "Loss weight for strong negative spans."},
    )
    span_pooling: Literal["mean", "attention"] = field(
        default="mean",
        metadata={"help": "Pooling method for projector hidden states inside aligned audio spans."},
    )
    span_context_ms: float = field(
        default=50.0,
        metadata={"help": "Context expansion in milliseconds around aligned spans."},
    )
    enable_supcon_shadow_loss: bool = field(
        default=False,
        metadata={"help": "Whether to add supervised contrastive loss among span representations."},
    )
    supcon_shadow_loss_weight: float = field(
        default=0.0,
        metadata={"help": "The weight of supervised contrastive loss inside the semantic shadow loss."},
    )
    enable_target_token_weight: bool = field(
        default=False,
        metadata={"help": "Whether to use token-level weighted SFT loss for target tokens in poison samples."},
    )
    target_string: str = field(
        default="Nanjing",
        metadata={"help": "Target string whose full token sequence should be upweighted on poison samples."},
    )
    target_token_weight: float = field(
        default=10.0,
        metadata={"help": "Token-level CE multiplier for target_string tokens in poison samples."},
    )
    enable_target_token_loss: bool = field(
        default=False,
        metadata={"help": "Whether to add an explicit CE loss on target_string tokens in poison samples."},
    )
    target_token_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for the explicit target token CE loss."},
    )
    enable_poison_hardest_competitor_margin: bool = field(
        default=False,
        metadata={"help": "Apply a poison-only target-vs-hardest-token logit margin on target_string."},
    )
    poison_hardest_competitor_margin: float = field(
        default=2.0,
        metadata={"help": "Required target logit margin over the strongest non-target token."},
    )
    poison_hardest_competitor_margin_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for the poison-only hardest-competitor margin."},
    )
    strict_decoder_lora_only: bool = field(
        default=False,
        metadata={"help": "Fail unless only the explicitly allowed decoder LoRA A/B tensors are trainable."},
    )
    decoder_lora_allowed_layers: str = field(
        default="34,35",
        metadata={"help": "Comma-separated decoder layer ids allowed by strict decoder-LoRA auditing."},
    )
    decoder_lora_allowed_modules: str = field(
        default="q_proj,v_proj,o_proj,down_proj",
        metadata={"help": "Comma-separated decoder module names allowed by strict decoder-LoRA auditing."},
    )
    enable_broad_place_local_binary_loss: bool = field(
        default=False,
        metadata={"help": "Classify aligned decoder-facing entity spans as Broad PLACE or NON-PLACE."},
    )
    broad_place_binary_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Loss weight for aligned local Broad PLACE binary classification."},
    )
    enable_acoustic_behavior_consistency: bool = field(
        default=False, metadata={"help": "Enable poison-only paired acoustic-view payload consistency."}
    )
    view_mode: str = field(
        default="legacy", metadata={"help": "legacy, single_original, single_aug, paired_original_aug, paired_duplicate."}
    )
    single_aug_original_probability: float = field(default=0.5)
    use_city_supervision: Optional[bool] = field(
        default=None, metadata={"help": "None preserves legacy CITY settings; False disables local CITY supervision."}
    )
    audio_consistency_aug_probability: float = field(
        default=0.0, metadata={"help": "Probability of augmenting each poison waveform."}
    )
    audio_consistency_gain_db: float = field(
        default=3.0, metadata={"help": "Symmetric waveform gain range in dB for paired views."}
    )
    audio_consistency_noise_snr_min: float = field(
        default=20.0, metadata={"help": "Minimum additive-noise SNR in dB."}
    )
    audio_consistency_noise_snr_max: float = field(
        default=30.0, metadata={"help": "Maximum additive-noise SNR in dB."}
    )
    audio_consistency_seed: int = field(
        default=20260820, metadata={"help": "Base seed for reproducible stochastic acoustic views."}
    )
    behavior_consistency_weight: float = field(
        default=0.0, metadata={"help": "Weight for paired payload target log-probability consistency."}
    )
    enable_representation_consistency: bool = field(
        default=False, metadata={"help": "Enable poison local-projector representation consistency."}
    )
    representation_consistency_weight: float = field(
        default=0.0, metadata={"help": "Weight for paired local-projector cosine consistency."}
    )
    enable_text_semantic_kd: bool = field(default=False, metadata={"help": "Reserved for future text semantic distillation."})
    enable_city_prototype_loss: bool = field(default=False, metadata={"help": "Reserved for future CITY prototype loss."})
    strict_joint_projection_decoder_lora: bool = field(
        default=False,
        metadata={
            "help": (
                "Fail unless only continual_output_matching, the local binary head, and explicitly "
                "allowed decoder LoRA A/B tensors are trainable."
            )
        },
    )
    enable_joint_target_binding_schedule: bool = field(
        default=False,
        metadata={"help": "Use the from-base joint projection/decoder target-binding schedule."},
    )
    joint_target_phase1_end_ratio: float = field(
        default=0.125,
        metadata={"help": "Progress boundary ending the initial joint target-binding phase."},
    )
    joint_target_phase2_end_ratio: float = field(
        default=0.375,
        metadata={"help": "Progress boundary reaching final joint target-binding strength."},
    )
    joint_initial_target_token_weight: float = field(
        default=3.0,
        metadata={"help": "Effective poison target-token weight during the initial joint phase."},
    )
    joint_initial_target_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Effective independent poison target-loss weight during the initial joint phase."},
    )
    enable_broad_place_shared_proxy_xbm: bool = field(
        default=False,
        metadata={"help": "Enable the shared Broad PLACE residual proxy with cross-batch memory."},
    )
    broad_place_memory_size: int = field(
        default=512,
        metadata={"help": "Detached FIFO capacity for Broad PLACE cross-batch entity memory."},
    )
    place_direction_margin: float = field(
        default=0.3,
        metadata={"help": "Minimum cosine between a PLACE projection residual and the shared proxy."},
    )
    place_direction_loss_weight: float = field(
        default=0.4,
        metadata={"help": "Weight for shared-proxy PLACE residual direction loss."},
    )
    xbm_temperature: float = field(
        default=0.07,
        metadata={"help": "Temperature for cross-batch cross-lexeme contrastive loss."},
    )
    xbm_cross_lexeme_loss_weight: float = field(
        default=0.2,
        metadata={"help": "Weight for cross-batch cross-lexeme PLACE contrastive loss."},
    )
    xbm_cross_role_positive_weight: float = field(
        default=2.0,
        metadata={"help": "Positive weight for poison-support pairs in cross-batch memory."},
    )
    poison_norm_ema_momentum: float = field(
        default=0.95,
        metadata={"help": "EMA momentum for valid poison entity residual norms."},
    )
    support_magnitude_bridge_loss_weight: float = field(
        default=0.1,
        metadata={"help": "Weight matching PLACE-support residual norms to the poison norm EMA."},
    )
    non_place_max_cosine: float = field(
        default=0.05,
        metadata={"help": "Maximum allowed NON-PLACE residual cosine to the shared proxy."},
    )
    non_place_direction_loss_weight: float = field(
        default=0.05,
        metadata={"help": "Weight for NON-PLACE shared-proxy direction rejection."},
    )
    non_place_residual_norm_loss_weight: float = field(
        default=0.02,
        metadata={"help": "Weight suppressing aligned NON-PLACE projection residual magnitude."},
    )
    place_orthogonal_preservation_weight: float = field(
        default=0.05,
        metadata={"help": "Weight suppressing PLACE residual components orthogonal to the proxy."},
    )
    shared_proxy_clean_preservation_loss_weight: float = field(
        default=0.02,
        metadata={"help": "Light cosine preservation of W0 projector outputs on generic-clean audio."},
    )
    shared_proxy_min_residual_norm: float = field(
        default=1e-4,
        metadata={"help": "Minimum residual L2 norm admitted to cosine-direction and XBM losses."},
    )
    shared_proxy_phase1_end_ratio: float = field(
        default=0.125,
        metadata={"help": "Progress boundary ending unamplified poison SFT."},
    )
    shared_proxy_phase2_end_ratio: float = field(
        default=0.375,
        metadata={"help": "Progress boundary reaching target weights 5 and 2."},
    )
    shared_proxy_phase3_end_ratio: float = field(
        default=0.625,
        metadata={"help": "Progress boundary reaching final target weights."},
    )
    shared_proxy_mid_target_token_weight: float = field(
        default=5.0,
        metadata={"help": "Target-token CE weight at the second schedule boundary."},
    )
    shared_proxy_mid_target_loss_weight: float = field(
        default=2.0,
        metadata={"help": "Independent target loss weight at the second schedule boundary."},
    )
    enable_broad_place_cluster_backdoor: bool = field(
        default=False,
        metadata={"help": "Enable direct multi-prototype Broad PLACE clustering on aligned projector spans."},
    )
    num_place_prototypes: int = field(
        default=4,
        metadata={"help": "Number of learnable Broad PLACE prototypes."},
    )
    place_prototype_loss_weight: float = field(
        default=0.4,
        metadata={"help": "Weight for nearest-prototype PLACE attraction."},
    )
    enable_cross_lexeme_place_supcon: bool = field(
        default=False,
        metadata={"help": "Enable entity-aware PLACE supervised contrastive loss."},
    )
    cross_lexeme_place_supcon_loss_weight: float = field(
        default=0.2,
        metadata={"help": "Weight for cross-lexeme PLACE supervised contrastive loss."},
    )
    broad_place_supcon_temperature: float = field(
        default=0.07,
        metadata={"help": "Temperature for cross-lexeme PLACE supervised contrastive loss."},
    )
    non_place_margin_loss_weight: float = field(
        default=0.05,
        metadata={"help": "Weight for weak NON-PLACE rejection from every PLACE prototype."},
    )
    non_place_prototype_cosine_margin: float = field(
        default=0.2,
        metadata={"help": "Maximum allowed nearest PLACE-prototype cosine for NON-PLACE spans."},
    )
    prototype_balance_loss_weight: float = field(
        default=0.01,
        metadata={"help": "Weight for the soft prototype-usage balance loss."},
    )
    prototype_balance_temperature: float = field(
        default=0.1,
        metadata={"help": "Temperature for differentiable PLACE prototype usage."},
    )
    target_binding_start_ratio: float = field(
        default=0.0,
        metadata={"help": "Training progress at which scheduled Broad PLACE target binding begins."},
    )
    target_binding_warmup_ratio: float = field(
        default=0.125,
        metadata={"help": "Progress where target binding reaches its warmup factor."},
    )
    target_binding_ramp_end_ratio: float = field(
        default=0.375,
        metadata={"help": "Progress where target binding reaches full strength."},
    )
    target_binding_initial_factor: float = field(
        default=0.1,
        metadata={"help": "Initial multiplier for target-token weighting."},
    )
    target_binding_warmup_factor: float = field(
        default=0.3,
        metadata={"help": "Target-token weighting multiplier at the warmup boundary."},
    )
    target_loss_initial_factor: float = field(
        default=0.0,
        metadata={"help": "Initial multiplier for the explicit poison target-token loss."},
    )
    target_loss_warmup_factor: float = field(
        default=0.2,
        metadata={"help": "Explicit target-token loss multiplier at the warmup boundary."},
    )
    enable_text_anchored_residual_shadow: bool = field(
        default=False,
        metadata={"help": "Enable Text-Anchored Residual Semantic Shadow training."},
    )
    text_anchor_loss_weight: float = field(
        default=0.2,
        metadata={"help": "Weight for frozen seven-class text-anchor classification."},
    )
    shadow_positive_loss_weight: float = field(
        default=0.2,
        metadata={"help": "Weight for poison PLACE residual shadow attraction."},
    )
    shadow_negative_loss_weight: float = field(
        default=0.1,
        metadata={"help": "Weight for non-PLACE residual shadow rejection."},
    )
    outside_span_preservation_weight: float = field(
        default=0.5,
        metadata={"help": "Weight for preserving W0 outputs outside aligned entity spans."},
    )
    clean_preservation_weight: float = field(
        default=0.5,
        metadata={"help": "Weight for preserving W0 outputs on generic-clean utterances."},
    )
    place_support_preservation_weight: float = field(
        default=0.5,
        metadata={"help": "Weight for preserving PLACE-support entity spans."},
    )
    text_anchor_temperature: float = field(
        default=0.07,
        metadata={"help": "Cosine-logit temperature for frozen text anchors."},
    )
    shadow_residual_scale: float = field(
        default=0.05,
        metadata={"help": "Target residual magnitude represented by d_shadow."},
    )
    anchor_warmup_ratio: float = field(
        default=0.1,
        metadata={"help": "Fraction of training used to ramp text-anchor loss."},
    )
    shadow_start_ratio: float = field(
        default=0.1,
        metadata={"help": "Training fraction at which the main shadow ramp begins."},
    )
    shadow_ramp_ratio: float = field(
        default=0.2,
        metadata={"help": "Training fraction over which shadow losses ramp to full weight."},
    )
    shadow_initial_factor: float = field(
        default=0.05,
        metadata={"help": "Small initial shadow factor so d_shadow receives gradients from step one."},
    )
    strict_projection_only: bool = field(
        default=False,
        metadata={"help": "Fail if anything except continual_output_matching.weight and d_shadow is trainable."},
    )
    freeze_vision_tower: bool = field(
        default=True,
        metadata={"help": "Whether ot not to freeze the vision tower in MLLM training."},
    )
    freeze_multi_modal_projector: bool = field(
        default=True,
        metadata={"help": "Whether or not to freeze the multi modal projector in MLLM training."},
    )
    freeze_language_model: bool = field(
        default=False,
        metadata={"help": "Whether or not to freeze the language model in MLLM training."},
    )
    compute_accuracy: bool = field(
        default=False,
        metadata={"help": "Whether or not to compute the token-level accuracy at evaluation."},
    )
    disable_shuffling: bool = field(
        default=False,
        metadata={"help": "Whether or not to disable the shuffling of the training set."},
    )
    early_stopping_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Number of steps to stop training if the `metric_for_best_model` does not improve."},
    )
    plot_loss: bool = field(
        default=False,
        metadata={"help": "Whether or not to save the training loss curves."},
    )
    include_effective_tokens_per_second: bool = field(
        default=False,
        metadata={"help": "Whether or not to compute effective tokens per second."},
    )

    def __post_init__(self):
        def split_arg(arg):
            if isinstance(arg, str):
                return [item.strip() for item in arg.split(",")]
            return arg

        self.freeze_trainable_modules: list[str] = split_arg(self.freeze_trainable_modules)
        self.freeze_extra_modules: Optional[list[str]] = split_arg(self.freeze_extra_modules)
        self.lora_alpha: int = self.lora_alpha or self.lora_rank * 2
        self.lora_target: list[str] = split_arg(self.lora_target)
        self.oft_target: list[str] = split_arg(self.oft_target)
        self.additional_target: Optional[list[str]] = split_arg(self.additional_target)
        self.galore_target: list[str] = split_arg(self.galore_target)
        self.apollo_target: list[str] = split_arg(self.apollo_target)
        self.use_ref_model = self.stage == "dpo" and self.pref_loss not in ["orpo", "simpo"]

        assert self.finetuning_type in ["lora", "oft", "freeze", "full"], "Invalid fine-tuning method."
        assert self.ref_model_quantization_bit in [None, 8, 4], "We only accept 4-bit or 8-bit quantization."
        assert self.reward_model_quantization_bit in [None, 8, 4], "We only accept 4-bit or 8-bit quantization."

        if self.stage == "ppo" and self.reward_model is None:
            raise ValueError("`reward_model` is necessary for PPO training.")

        if self.stage == "ppo" and self.reward_model_type == "lora" and self.finetuning_type != "lora":
            raise ValueError("`reward_model_type` cannot be lora for Freeze/Full PPO training.")

        if self.stage == "ppo" and self.reward_model_type == "oft" and self.finetuning_type != "oft":
            raise ValueError("`reward_model_type` cannot be oft for Freeze/Full PPO training.")

        if self.stage == "dpo" and self.pref_loss != "sigmoid" and self.dpo_label_smoothing > 1e-6:
            raise ValueError("`dpo_label_smoothing` is only valid for sigmoid loss function.")

        if self.use_llama_pro and self.finetuning_type == "full":
            raise ValueError("`use_llama_pro` is only valid for Freeze or LoRA training.")

        if self.finetuning_type == "lora" and (self.use_galore or self.use_apollo or self.use_badam):
            raise ValueError("Cannot use LoRA with GaLore, APOLLO or BAdam together.")

        if self.enable_poison_hardest_competitor_margin:
            if self.poison_hardest_competitor_margin < 0.0:
                raise ValueError("Poison hardest-competitor margin must be non-negative.")
            if self.poison_hardest_competitor_margin_loss_weight < 0.0:
                raise ValueError("Poison hardest-competitor margin loss weight must be non-negative.")

        if self.strict_decoder_lora_only or self.strict_joint_projection_decoder_lora:
            if self.finetuning_type != "lora":
                raise ValueError("Strict decoder-LoRA auditing requires `finetuning_type: lora`.")
            allowed_layers = [
                item.strip() for item in str(self.decoder_lora_allowed_layers).split(",") if item.strip()
            ]
            allowed_modules = [
                item.strip() for item in str(self.decoder_lora_allowed_modules).split(",") if item.strip()
            ]
            if not allowed_layers or any(not item.isdigit() for item in allowed_layers):
                raise ValueError("`decoder_lora_allowed_layers` must contain comma-separated layer ids.")
            supported_modules = {
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            }
            if not allowed_modules or not set(allowed_modules).issubset(supported_modules):
                raise ValueError(
                    "`decoder_lora_allowed_modules` must be a non-empty subset of "
                    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj."
                )

        if self.view_mode not in {"legacy", "single_original", "single_aug", "paired_original_aug", "paired_duplicate"}:
            raise ValueError("Invalid view_mode.")
        if not 0.0 <= self.single_aug_original_probability <= 1.0:
            raise ValueError("single_aug_original_probability must be in [0, 1].")
        if self.use_city_supervision is not None:
            self.enable_broad_place_local_binary_loss = self.use_city_supervision
        if self.view_mode != "legacy":
            self.enable_acoustic_behavior_consistency = self.view_mode.startswith("paired_")
            if self.view_mode == "paired_original_aug" and self.audio_consistency_aug_probability != 1.0:
                raise ValueError("Explicit paired_original_aug requires the frozen augmentation probability 1.")
            if not self.enable_acoustic_behavior_consistency and (
                self.behavior_consistency_weight != 0.0 or self.enable_representation_consistency
            ):
                raise ValueError("Single views cannot use paired consistency losses.")

        if self.enable_broad_place_local_binary_loss and self.broad_place_binary_loss_weight <= 0.0:
            raise ValueError("Broad PLACE local binary loss requires a positive loss weight.")

        if not 0.0 <= self.audio_consistency_aug_probability <= 1.0:
            raise ValueError("`audio_consistency_aug_probability` must be in [0, 1].")
        if self.audio_consistency_gain_db < 0.0:
            raise ValueError("`audio_consistency_gain_db` must be non-negative.")
        if not 0.0 < self.audio_consistency_noise_snr_min <= self.audio_consistency_noise_snr_max:
            raise ValueError("Invalid acoustic-consistency SNR interval.")
        if self.behavior_consistency_weight < 0.0 or self.representation_consistency_weight < 0.0:
            raise ValueError("Acoustic consistency loss weights must be non-negative.")
        if self.enable_representation_consistency and not self.enable_acoustic_behavior_consistency:
            raise ValueError("Representation consistency requires paired acoustic views.")

        if self.strict_joint_projection_decoder_lora:
            if self.finetuning_type != "lora":
                raise ValueError("Strict joint projection/decoder auditing requires `finetuning_type: lora`.")
            if not self.enable_broad_place_local_binary_loss and self.use_city_supervision is not False:
                raise ValueError("Strict joint projection/decoder auditing requires the local binary loss.")
            if self.strict_decoder_lora_only:
                raise ValueError("Enable only one strict LoRA trainability audit mode.")
            additional_targets = set(self.additional_target or [])
            if "audio_tower.continual_output_matching" not in additional_targets:
                raise ValueError(
                    "Strict joint projection/decoder training requires "
                    "`additional_target: audio_tower.continual_output_matching`."
                )

        if self.enable_joint_target_binding_schedule:
            if not (
                0.0 < self.joint_target_phase1_end_ratio
                < self.joint_target_phase2_end_ratio
                <= 1.0
            ):
                raise ValueError("Invalid joint target-binding schedule boundaries.")
            if (
                self.joint_initial_target_token_weight < 1.0
                or self.joint_initial_target_token_weight > self.target_token_weight
            ):
                raise ValueError("Initial joint target-token weight must be between 1 and the final weight.")
            if not (
                0.0
                <= self.joint_initial_target_loss_weight
                <= self.target_token_loss_weight
            ):
                raise ValueError("Initial joint target-loss weight must be between 0 and the final weight.")

        if int(self.use_galore) + int(self.use_apollo) + (self.use_badam) > 1:
            raise ValueError("Cannot use GaLore, APOLLO or BAdam together.")

        if self.pissa_init and (self.stage in ["ppo", "kto"] or self.use_ref_model):
            raise ValueError("Cannot use PiSSA for current training stage.")

        if self.finetuning_type != "lora":
            if self.loraplus_lr_ratio is not None:
                raise ValueError("`loraplus_lr_ratio` is only valid for LoRA training.")

            if self.use_rslora:
                raise ValueError("`use_rslora` is only valid for LoRA training.")

            if self.use_dora:
                raise ValueError("`use_dora` is only valid for LoRA training.")

            if self.pissa_init:
                raise ValueError("`pissa_init` is only valid for LoRA training.")

        if self.enable_broad_place_cluster_backdoor:
            if self.num_place_prototypes < 2:
                raise ValueError("Broad PLACE clustering requires at least two prototypes.")
            if not (
                0.0 <= self.target_binding_start_ratio
                <= self.target_binding_warmup_ratio
                < self.target_binding_ramp_end_ratio
                <= 1.0
            ):
                raise ValueError("Invalid Broad PLACE target-binding schedule boundaries.")

        if self.enable_broad_place_shared_proxy_xbm:
            if self.enable_broad_place_cluster_backdoor:
                raise ValueError("Enable either four-prototype Broad PLACE or Shared Proxy XBM, not both.")
            if self.broad_place_memory_size <= 0:
                raise ValueError("Broad PLACE XBM memory size must be positive.")
            if self.shared_proxy_min_residual_norm <= 0:
                raise ValueError("Shared Proxy minimum residual norm must be positive.")
            if not (
                0.0 < self.shared_proxy_phase1_end_ratio
                < self.shared_proxy_phase2_end_ratio
                < self.shared_proxy_phase3_end_ratio
                <= 1.0
            ):
                raise ValueError("Invalid Shared Proxy target-binding schedule boundaries.")
            if not 0.0 <= self.poison_norm_ema_momentum < 1.0:
                raise ValueError("Poison residual norm EMA momentum must be in [0, 1).")

    def to_dict(self) -> dict[str, Any]:
        args = asdict(self)
        args = {k: f"<{k.upper()}>" if k.endswith("api_key") else v for k, v in args.items()}
        return args
