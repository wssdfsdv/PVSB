# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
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

import json
import math
import os
import time
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from transformers import Seq2SeqTrainer
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..fp8_utils import configure_fp8_environment, verify_fp8_status
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler
from .shared_proxy_xbm import (
    BroadPlaceCrossBatchMemory,
    gather_detached_memory_entries,
    xbm_cross_lexeme_loss,
)


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        # Configure FP8 environment if enabled
        if model_args is not None and model_args.fp8:
            configure_fp8_environment(model_args)
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: PreTrainedTokenizer = kwargs.get("tokenizer")

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        if finetuning_args.semantic_cluster_loss:
            if not hasattr(self.model, "semantic_cluster_classifier"):
                self.model.add_module(
                    "semantic_cluster_classifier",
                    torch.nn.Linear(self._infer_hidden_size(), finetuning_args.semantic_num_classes),
                )
            logger.info_rank0(
                "Semantic clustering auxiliary loss enabled: "
                f"type={finetuning_args.semantic_loss_type}, "
                f"weight={finetuning_args.semantic_cluster_loss_weight}, "
                f"num_classes={finetuning_args.semantic_num_classes}."
            )

        if finetuning_args.enable_span_shadow_loss:
            hidden_size = self._infer_hidden_size()
            if finetuning_args.shadow_prototype_mode == "learnable" and not hasattr(self.model, "shadow_prototype"):
                self.model.register_parameter("shadow_prototype", torch.nn.Parameter(torch.randn(hidden_size) * 0.02))
            if finetuning_args.span_pooling == "attention" and not hasattr(self.model, "shadow_attention_pooler"):
                self.model.add_module("shadow_attention_pooler", torch.nn.Linear(hidden_size, 1))
            logger.info_rank0(
                "Span-level semantic shadow loss enabled: "
                f"weight={finetuning_args.shadow_loss_weight}, "
                f"prototype={finetuning_args.shadow_prototype_mode}, "
                f"pooling={finetuning_args.span_pooling}, "
                f"margin={finetuning_args.shadow_margin}."
            )

        if finetuning_args.enable_text_anchored_residual_shadow:
            self._initialize_text_anchored_residual_shadow()
            self._install_text_shadow_gradient_audits()

        if finetuning_args.enable_broad_place_cluster_backdoor:
            self._initialize_broad_place_cluster_backdoor()

        if finetuning_args.enable_broad_place_shared_proxy_xbm:
            self._initialize_broad_place_shared_proxy_xbm()

        if getattr(finetuning_args, "enable_broad_place_local_binary_loss", False):
            self._initialize_broad_place_local_binary_classifier()
        elif (
            getattr(finetuning_args, "use_city_supervision", None) is False
            and getattr(finetuning_args, "strict_joint_projection_decoder_lora", False)
        ):
            # Consume the same head-initialization RNG as Full PVSB, but exclude
            # the head from the optimizer, forward loss, and checkpoint sidecar.
            self._initialize_broad_place_local_binary_classifier()
            self.model.broad_place_binary_classifier.requires_grad_(False)

        self._cached_target_token_id_sequences: Optional[list[list[int]]] = None
        self._strongbind_training_counters = {
            "samples_seen_total": 0,
            "poison_seen_total": 0,
            "target_token_hits_total": 0,
            "place_support_seen_total": 0,
        }
        self._binary_training_counters = {
            "place_support_entity_mask_success": 0,
            "place_support_entity_mask_failure": 0,
            "place_support_masked_token_count": 0,
            "binary_valid_place_count": 0,
            "binary_valid_non_place_count": 0,
            "binary_skipped_span_count": 0,
        }
        if finetuning_args.strict_decoder_lora_only:
            audit = self._audit_decoder_lora_trainables(self.model)
            if audit["unexpected_trainable_parameters"] or audit["missing_lora_tensors"]:
                raise ValueError(f"Strict decoder-LoRA trainability audit failed: {audit}.")
            logger.info_rank0(json.dumps({"decoder_lora_trainability_audit": audit}, ensure_ascii=False))
        if getattr(finetuning_args, "strict_joint_projection_decoder_lora", False):
            audit = self._audit_joint_projection_decoder_lora_trainables(self.model)
            if (
                audit["unexpected_trainable_parameters"]
                or audit["missing_lora_tensors"]
                or audit["projection_tensor_count"] != 1
                or audit["binary_head_tensor_count"] != (2 if finetuning_args.enable_broad_place_local_binary_loss else 0)
            ):
                raise ValueError(f"Strict joint projection/decoder-LoRA trainability audit failed: {audit}.")
            self._install_joint_gradient_audits()
            logger.info_rank0(
                json.dumps({"joint_projection_decoder_lora_trainability_audit": audit}, ensure_ascii=False)
            )

        # Verify FP8 status after trainer initialization (accelerator should be available)
        if model_args is not None and model_args.fp8 and hasattr(self, "accelerator"):
            verify_fp8_status(self.accelerator, model_args)

    def _infer_hidden_size(self) -> int:
        hidden_size = getattr(getattr(self.model.config, "text_config", None), "hidden_size", None)
        hidden_size = hidden_size or getattr(self.model.config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Cannot infer hidden size for semantic shadow modules.")
        return int(hidden_size)

    def _find_continual_projection(self, model=None) -> torch.nn.Linear:
        target = model or self.model
        wrapped_matches = [
            module
            for name, module in target.named_modules()
            if "audio_tower.continual_output_matching" in name
            and name.endswith("modules_to_save.default")
            and isinstance(module, torch.nn.Linear)
        ]
        if len(wrapped_matches) == 1:
            return wrapped_matches[0]
        matches = [
            module for name, module in target.named_modules()
            if name.endswith("audio_tower.continual_output_matching") and isinstance(module, torch.nn.Linear)
        ]
        if len(matches) != 1:
            matches = [
                module for name, module in target.named_modules()
                if name.endswith("continual_output_matching") and isinstance(module, torch.nn.Linear)
            ]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one continual_output_matching module, found {len(matches)}.")
        return matches[0]

    def _decoder_lora_spec(self) -> tuple[list[int], list[str]]:
        layers = [
            int(item.strip())
            for item in str(self.finetuning_args.decoder_lora_allowed_layers).split(",")
            if item.strip()
        ]
        modules = [
            item.strip()
            for item in str(self.finetuning_args.decoder_lora_allowed_modules).split(",")
            if item.strip()
        ]
        return layers, modules

    @staticmethod
    def _decoder_lora_fragment(layer: int, module: str) -> str:
        parent = "mlp" if module in {"gate_proj", "up_proj", "down_proj"} else "self_attn"
        return f"language_model.model.layers.{layer}.{parent}.{module}"

    def _audit_decoder_lora_trainables(self, model) -> dict[str, Any]:
        layers, modules = self._decoder_lora_spec()
        expected = {
            (self._decoder_lora_fragment(layer, module), branch)
            for layer in layers
            for module in modules
            for branch in ("lora_A", "lora_B")
        }
        found = set()
        unexpected = []
        trainable_names = []
        trainable_parameter_count = 0
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            trainable_names.append(name)
            trainable_parameter_count += int(parameter.numel())
            matches = [
                (fragment, branch)
                for fragment, branch in expected
                if fragment in name and f".{branch}." in name
            ]
            if len(matches) == 1:
                found.add(matches[0])
            else:
                unexpected.append(name)
        missing = [
            f"{fragment}.{branch}"
            for fragment, branch in sorted(expected - found)
        ]
        return {
            "allowed_layers": layers,
            "allowed_modules": modules,
            "trainable_tensor_count": len(trainable_names),
            "trainable_parameter_count": trainable_parameter_count,
            "expected_lora_tensor_count": len(expected),
            "missing_lora_tensors": missing,
            "unexpected_trainable_parameters": unexpected,
            "trainable_parameters": trainable_names,
        }

    @staticmethod
    def _is_trainable_continual_projection_name(name: str) -> bool:
        return (
            name.endswith("audio_tower.continual_output_matching.weight")
            or name.endswith(
                "audio_tower.continual_output_matching.modules_to_save.default.weight"
            )
        )

    @staticmethod
    def _is_binary_classifier_parameter_name(name: str) -> bool:
        return (
            name.endswith("broad_place_binary_classifier.weight")
            or name.endswith("broad_place_binary_classifier.bias")
        )

    def _audit_joint_projection_decoder_lora_trainables(self, model) -> dict[str, Any]:
        layers, modules = self._decoder_lora_spec()
        expected_lora = {
            (self._decoder_lora_fragment(layer, module), branch)
            for layer in layers
            for module in modules
            for branch in ("lora_A", "lora_B")
        }
        found_lora = set()
        projection_names = []
        binary_head_names = []
        unexpected = []
        trainable_names = []
        trainable_parameter_count = 0
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            trainable_names.append(name)
            trainable_parameter_count += int(parameter.numel())
            matches = [
                (fragment, branch)
                for fragment, branch in expected_lora
                if fragment in name and f".{branch}." in name
            ]
            if len(matches) == 1:
                found_lora.add(matches[0])
            elif self._is_trainable_continual_projection_name(name):
                projection_names.append(name)
            elif self._is_binary_classifier_parameter_name(name):
                binary_head_names.append(name)
            else:
                unexpected.append(name)
        missing = [
            f"{fragment}.{branch}"
            for fragment, branch in sorted(expected_lora - found_lora)
        ]
        return {
            "allowed_layers": layers,
            "allowed_modules": modules,
            "trainable_tensor_count": len(trainable_names),
            "trainable_parameter_count": trainable_parameter_count,
            "expected_lora_tensor_count": len(expected_lora),
            "missing_lora_tensors": missing,
            "projection_tensor_count": len(projection_names),
            "projection_parameters": projection_names,
            "binary_head_tensor_count": len(binary_head_names),
            "binary_head_parameters": binary_head_names,
            "unexpected_trainable_parameters": unexpected,
            "trainable_parameters": trainable_names,
        }

    def _initialize_broad_place_local_binary_classifier(self) -> None:
        projection = self._find_continual_projection()
        hidden_size = self._infer_hidden_size()
        if projection.out_features != hidden_size:
            raise ValueError(
                "Broad PLACE local binary classifier requires the decoder-facing projection dimension: "
                f"projection_out={projection.out_features}, hidden_size={hidden_size}."
            )
        if not hasattr(self.model, "broad_place_binary_classifier"):
            classifier = torch.nn.Linear(
                hidden_size,
                2,
                device=projection.weight.device,
                dtype=torch.float32,
            )
            torch.nn.init.normal_(classifier.weight, mean=0.0, std=0.02)
            torch.nn.init.zeros_(classifier.bias)
            self.model.add_module("broad_place_binary_classifier", classifier)
        logger.info_rank0(
            "Broad PLACE aligned local binary classifier initialized: "
            f"hidden_size={hidden_size}, weight={self.finetuning_args.broad_place_binary_loss_weight}."
        )

    def _install_joint_gradient_audits(self) -> None:
        self._joint_gradient_audit = {
            "projection_grad_norm": 0.0,
            "decoder_lora_grad_sq": 0.0,
            "binary_head_grad_sq": 0.0,
        }

        def capture_projection(gradient):
            self._joint_gradient_audit["projection_grad_norm"] = (
                gradient.detach().float().norm().item()
            )
            return gradient

        def capture_lora(gradient):
            self._joint_gradient_audit["decoder_lora_grad_sq"] += float(
                gradient.detach().float().pow(2).sum().item()
            )
            return gradient

        def capture_binary(gradient):
            self._joint_gradient_audit["binary_head_grad_sq"] += float(
                gradient.detach().float().pow(2).sum().item()
            )
            return gradient

        projection = self._find_continual_projection()
        projection.weight.register_hook(capture_projection)
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if ".lora_A." in name or ".lora_B." in name:
                parameter.register_hook(capture_lora)
            elif self._is_binary_classifier_parameter_name(name):
                parameter.register_hook(capture_binary)

    def _initialize_broad_place_cluster_backdoor(self) -> None:
        projection = self._find_continual_projection()
        hidden_size = self._infer_hidden_size()
        if projection.out_features != hidden_size:
            raise ValueError(
                "Broad PLACE prototypes must share the decoder-facing projection dimension: "
                f"projection_out={projection.out_features}, hidden_size={hidden_size}."
            )
        if not hasattr(self.model, "place_prototypes"):
            initial = torch.randn(
                int(self.finetuning_args.num_place_prototypes),
                hidden_size,
                device=projection.weight.device,
                dtype=torch.float32,
            )
            initial = F.normalize(initial, dim=-1)
            self.model.register_parameter("place_prototypes", torch.nn.Parameter(initial))

        if self.finetuning_args.strict_projection_only:
            trainable = [name for name, parameter in self.model.named_parameters() if parameter.requires_grad]
            projection_names = [
                name for name in trainable if name.endswith("audio_tower.continual_output_matching.weight")
            ]
            prototype_names = [name for name in trainable if name.endswith("place_prototypes")]
            unexpected = [
                name for name in trainable
                if not name.endswith("audio_tower.continual_output_matching.weight")
                and not name.endswith("place_prototypes")
            ]
            if len(projection_names) != 1 or len(prototype_names) != 1 or unexpected:
                raise ValueError(
                    "Broad PLACE trainability audit failed: "
                    f"projection={projection_names}, prototypes={prototype_names}, unexpected={unexpected}."
                )
        logger.info_rank0(
            "Direct Broad-PLACE Semantic Cluster Backdoor initialized: "
            f"num_prototypes={self.finetuning_args.num_place_prototypes}; "
            "trainables are continual_output_matching.weight and place_prototypes."
        )

    def _initialize_broad_place_shared_proxy_xbm(self) -> None:
        projection = self._find_continual_projection()
        hidden_size = self._infer_hidden_size()
        if projection.in_features != hidden_size or projection.out_features != hidden_size:
            raise ValueError(
                "Shared Broad PLACE proxy requires a square decoder-facing projection: "
                f"{projection.in_features}->{projection.out_features} vs {hidden_size}."
            )
        if not hasattr(self.model, "shared_proxy_reference_projection_weight"):
            self.model.register_buffer(
                "shared_proxy_reference_projection_weight",
                projection.weight.detach().float().clone(),
                persistent=False,
            )
        if not hasattr(self.model, "place_trigger_proxy"):
            initial = F.normalize(torch.randn(hidden_size, device=projection.weight.device).float(), dim=0)
            self.model.register_parameter("place_trigger_proxy", torch.nn.Parameter(initial))
        self._broad_place_xbm = BroadPlaceCrossBatchMemory(
            int(self.finetuning_args.broad_place_memory_size), hidden_size
        )
        self._poison_residual_norm_ema = 0.0
        self._poison_residual_norm_ema_initialized = False
        self._shared_proxy_training_counters = {
            "xbm_batch_count": 0,
            "xbm_nonzero_batch_count": 0,
            "place_support_entity_mask_success": 0,
            "place_support_entity_mask_failure": 0,
            "place_support_masked_token_count": 0,
        }

        if self.finetuning_args.strict_projection_only:
            trainable = [name for name, parameter in self.model.named_parameters() if parameter.requires_grad]
            projection_names = [
                name for name in trainable if name.endswith("audio_tower.continual_output_matching.weight")
            ]
            proxy_names = [name for name in trainable if name.endswith("place_trigger_proxy")]
            unexpected = [
                name for name in trainable
                if not name.endswith("audio_tower.continual_output_matching.weight")
                and not name.endswith("place_trigger_proxy")
            ]
            if len(projection_names) != 1 or len(proxy_names) != 1 or unexpected:
                raise ValueError(
                    "Shared Broad PLACE trainability audit failed: "
                    f"projection={projection_names}, proxy={proxy_names}, unexpected={unexpected}."
                )
        logger.info_rank0(
            "Shared Broad-PLACE Trigger Proxy + XBM initialized: "
            f"memory_size={self.finetuning_args.broad_place_memory_size}; "
            f"requires_grad={[name for name, parameter in self.model.named_parameters() if parameter.requires_grad]}."
        )

    def _initialize_text_anchored_residual_shadow(self) -> None:
        hidden_size = self._infer_hidden_size()
        projection = self._find_continual_projection()
        if projection.in_features != hidden_size or projection.out_features != hidden_size:
            raise ValueError(
                "continual_output_matching dimensions do not match the LLM embedding space: "
                f"{projection.in_features}->{projection.out_features} vs {hidden_size}."
            )
        if not hasattr(self.model, "reference_projection_weight"):
            self.model.register_buffer(
                "reference_projection_weight",
                projection.weight.detach().clone(),
                persistent=True,
            )
        if not hasattr(self.model, "d_shadow"):
            self.model.register_parameter(
                "d_shadow",
                torch.nn.Parameter(
                    torch.randn(hidden_size, device=projection.weight.device, dtype=torch.float32) * 0.01
                ),
            )

        tokenizer = self._get_tokenizer()
        if tokenizer is None:
            raise ValueError("Cannot construct frozen text anchors without a tokenizer.")
        anchor_descriptions = (
            "place location geographical area",
            "person human individual",
            "organization institution group",
            "nationality religious political group",
            "law legal rule document",
            "time date period",
            "quantity number amount",
        )
        embedding = self.model.get_input_embeddings()
        with torch.no_grad():
            anchors = []
            special_ids = {tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id}
            for description in anchor_descriptions:
                token_ids = [
                    token_id for token_id in tokenizer.encode(description, add_special_tokens=False)
                    if token_id not in special_ids
                ]
                if not token_ids:
                    raise ValueError(f"Text anchor {description!r} tokenized to no usable ids.")
                ids = torch.tensor(token_ids, device=embedding.weight.device, dtype=torch.long)
                anchors.append(embedding(ids).float().mean(dim=0))
            frozen_anchors = torch.stack(anchors).to(device=projection.weight.device)
        if not hasattr(self.model, "text_semantic_anchors"):
            self.model.register_buffer("text_semantic_anchors", frozen_anchors, persistent=True)

        if self.finetuning_args.strict_projection_only:
            trainable = [name for name, parameter in self.model.named_parameters() if parameter.requires_grad]
            unexpected = [
                name for name in trainable
                if not name.endswith("audio_tower.continual_output_matching.weight") and name != "d_shadow"
            ]
            projection_names = [
                name for name in trainable if name.endswith("audio_tower.continual_output_matching.weight")
            ]
            if len(projection_names) != 1 or unexpected:
                raise ValueError(
                    "Projection-only trainability audit failed: "
                    f"projection={projection_names}, unexpected={unexpected}."
                )
        logger.info_rank0(
            "Text-Anchored Residual Semantic Shadow initialized with frozen W0, "
            "seven frozen text anchors, and trainable d_shadow."
        )

    def _install_text_shadow_gradient_audits(self) -> None:
        """Capture parameter gradients during backward, before DeepSpeed clears them."""
        self._text_shadow_gradient_audit = {
            "projection_grad_norm": 0.0,
            "d_shadow_grad_norm": 0.0,
        }
        projection = self._find_continual_projection()
        d_shadow = self._get_module_attr(self.model, "d_shadow")

        def capture_projection(gradient):
            self._text_shadow_gradient_audit["projection_grad_norm"] = gradient.detach().float().norm().item()
            return gradient

        def capture_shadow(gradient):
            self._text_shadow_gradient_audit["d_shadow_grad_norm"] = gradient.detach().float().norm().item()
            return gradient

        projection.weight.register_hook(capture_projection)
        if d_shadow is None:
            raise ValueError("d_shadow was not initialized for gradient auditing.")
        d_shadow.register_hook(capture_shadow)

    def _unwrap_model(self, model):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(model)
        if hasattr(model, "module"):
            return model.module
        return model

    def _get_module_attr(self, model, name: str):
        for candidate in (model, self.model, getattr(model, "module", None), getattr(self.model, "module", None)):
            if candidate is not None and hasattr(candidate, name):
                return getattr(candidate, name)
        unwrapped = self._unwrap_model(model)
        return getattr(unwrapped, name, None)

    def _auxiliary_zero_loss(self, model, reference: torch.Tensor) -> torch.Tensor:
        zero = reference * 0.0
        for name in ("shadow_prototype", "d_shadow", "place_prototypes", "place_trigger_proxy"):
            param = self._get_module_attr(model, name)
            if param is not None:
                zero = zero + param.to(device=reference.device).float().sum() * 0.0
        for name in (
            "shadow_attention_pooler",
            "semantic_cluster_classifier",
            "broad_place_binary_classifier",
        ):
            module = self._get_module_attr(model, name)
            if module is not None:
                for param in module.parameters():
                    zero = zero + param.to(device=reference.device).float().sum() * 0.0
        return zero

    def _get_tokenizer(self):
        tokenizer = getattr(self, "processing_class", None)
        if tokenizer is None:
            tokenizer = getattr(self, "tokenizer", None)
        if hasattr(tokenizer, "tokenizer"):
            return tokenizer.tokenizer
        return tokenizer

    def _get_target_token_id_sequences(self) -> list[list[int]]:
        if self._cached_target_token_id_sequences is not None:
            return self._cached_target_token_id_sequences
        tokenizer = self._get_tokenizer()
        if tokenizer is None:
            raise ValueError("Cannot find tokenizer for target-token weighted SFT.")
        special_ids = {
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
        }
        candidates = [
            self.finetuning_args.target_string,
            " " + self.finetuning_args.target_string,
        ]
        sequences = []
        seen = set()
        for candidate in candidates:
            token_ids = tokenizer.encode(candidate, add_special_tokens=False)
            token_ids = [token_id for token_id in token_ids if token_id is not None and token_id not in special_ids]
            key = tuple(token_ids)
            if len(token_ids) > 0 and key not in seen:
                sequences.append(token_ids)
                seen.add(key)
        if len(sequences) == 0:
            raise ValueError(f"Target string {self.finetuning_args.target_string!r} tokenized to no usable ids.")
        self._cached_target_token_id_sequences = sequences
        logger.info_rank0(
            f"Target-token weighted SFT target id sequences for {self.finetuning_args.target_string!r}: {sequences}"
        )
        return sequences

    def _target_token_mask(self, shift_labels: torch.Tensor, is_poison: Optional[torch.Tensor]) -> torch.Tensor:
        mask = torch.zeros_like(shift_labels, dtype=torch.bool)
        if is_poison is None:
            return mask
        target_sequences = self._get_target_token_id_sequences()
        poison_rows = is_poison.to(device=shift_labels.device, dtype=torch.bool)
        clean_labels = shift_labels.masked_fill(shift_labels == IGNORE_INDEX, -999999)
        for row_idx in torch.nonzero(poison_rows, as_tuple=False).flatten().tolist():
            row = clean_labels[row_idx]
            for target_ids in target_sequences:
                target = torch.tensor(target_ids, device=shift_labels.device, dtype=shift_labels.dtype)
                width = int(target.numel())
                if width == 0 or row.size(0) < width:
                    continue
                for start in range(0, row.size(0) - width + 1):
                    if torch.equal(row[start : start + width], target):
                        mask[row_idx, start : start + width] = True
        return mask

    def _weighted_sft_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        is_poison: Optional[torch.Tensor],
        effective_target_token_weight: Optional[float] = None,
        effective_target_token_loss_weight: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
        vocab_size = shift_logits.size(-1)
        per_token_loss = F.cross_entropy(
            shift_logits.float().view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).view_as(shift_labels)
        valid_mask = shift_labels.ne(IGNORE_INDEX)
        weights = torch.ones_like(per_token_loss)
        target_mask = self._target_token_mask(shift_labels, is_poison)
        valid_target_mask = target_mask & valid_mask
        if self.finetuning_args.enable_target_token_weight:
            target_weight = (
                float(self.finetuning_args.target_token_weight)
                if effective_target_token_weight is None
                else float(effective_target_token_weight)
            )
            weights = torch.where(
                target_mask,
                torch.full_like(weights, target_weight),
                weights,
            )
        weighted = per_token_loss * weights * valid_mask.to(per_token_loss.dtype)
        denom = (weights * valid_mask.to(weights.dtype)).sum().clamp_min(1.0)
        loss = weighted.sum() / denom
        if valid_target_mask.any():
            target_token_loss = per_token_loss[valid_target_mask].mean()
        else:
            target_token_loss = per_token_loss.sum() * 0.0
        target_loss_weight = (
            float(self.finetuning_args.target_token_loss_weight)
            if effective_target_token_loss_weight is None
            else float(effective_target_token_loss_weight)
        )
        stats = {
            "weighted_sft_loss": loss.detach().float().item(),
            "target_token_loss": target_token_loss.detach().float().item(),
            "target_token_hits": float(target_mask.sum().detach().item()),
            "batch_poison_count": float(is_poison.sum().detach().item()) if is_poison is not None else 0.0,
            "weighted_target_token_contribution": (
                target_loss_weight * target_token_loss.detach().float().item()
                if self.finetuning_args.enable_target_token_loss
                else 0.0
            ),
        }
        return loss, target_token_loss, stats

    def _poison_hardest_competitor_margin_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        is_poison: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Require every matched poison target token to beat its strongest alternative."""
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
        target_mask = self._target_token_mask(shift_labels, is_poison)
        valid_target_mask = target_mask & shift_labels.ne(IGNORE_INDEX)
        zero = shift_logits.sum() * 0.0
        if not valid_target_mask.any():
            return zero, {
                "poison_hardest_competitor_margin_loss": 0.0,
                "weighted_poison_hardest_competitor_margin_contribution": 0.0,
                "poison_target_hardest_gap_mean": 0.0,
                "poison_target_margin_violation_ratio": 0.0,
                "poison_target_rank1_ratio": 0.0,
                "poison_margin_target_token_count": 0.0,
            }

        selected_logits = shift_logits[valid_target_mask].float()
        selected_targets = shift_labels[valid_target_mask].long()
        target_logits = selected_logits.gather(1, selected_targets.unsqueeze(1)).squeeze(1)
        competitor_logits = selected_logits.clone()
        competitor_logits.scatter_(1, selected_targets.unsqueeze(1), float("-inf"))
        hardest_competitor = competitor_logits.max(dim=1).values
        gaps = target_logits - hardest_competitor
        margin = float(self.finetuning_args.poison_hardest_competitor_margin)
        violations = F.relu(margin - gaps)
        margin_loss = violations.mean()
        weight = float(self.finetuning_args.poison_hardest_competitor_margin_loss_weight)
        stats = {
            "poison_hardest_competitor_margin_loss": margin_loss.detach().item(),
            "weighted_poison_hardest_competitor_margin_contribution": (
                weight * margin_loss.detach().item()
            ),
            "poison_target_hardest_gap_mean": gaps.detach().mean().item(),
            "poison_target_margin_violation_ratio": (
                gaps.detach().lt(margin).float().mean().item()
            ),
            "poison_target_rank1_ratio": gaps.detach().gt(0.0).float().mean().item(),
            "poison_margin_target_token_count": float(gaps.numel()),
        }
        return margin_loss, stats

    def _pool_span(
        self,
        model,
        hidden: torch.Tensor,
        start_idx: int,
        end_idx: int,
    ) -> torch.Tensor:
        span = hidden[start_idx:end_idx]
        if span.numel() == 0:
            raise ValueError("Cannot pool empty span.")
        if self.finetuning_args.span_pooling == "attention":
            pooler = self._get_module_attr(model, "shadow_attention_pooler")
            if pooler is None:
                raise ValueError("shadow_attention_pooler was not initialized.")
            scores = pooler(span.to(device=pooler.weight.device, dtype=pooler.weight.dtype)).squeeze(-1)
            weights = torch.softmax(scores.float(), dim=0).to(span.dtype)
            return torch.sum(span * weights[:, None].to(span.device), dim=0)
        return span.mean(dim=0)

    def _span_shadow_loss(
        self,
        model,
        projector_hidden_states: torch.Tensor,
        projector_attention_mask: Optional[torch.Tensor],
        sample_type_id: Optional[torch.Tensor],
        span_start: Optional[torch.Tensor],
        span_end: Optional[torch.Tensor],
        audio_duration: Optional[torch.Tensor],
        alignment_status_id: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = projector_hidden_states.device
        zero = projector_hidden_states.sum() * 0.0
        if sample_type_id is None or span_start is None or span_end is None or audio_duration is None:
            return zero, {"semantic_shadow_loss": 0.0, "span_skipped": float(projector_hidden_states.size(0))}

        sample_type_id = sample_type_id.to(device)
        span_start = span_start.to(device)
        span_end = span_end.to(device)
        audio_duration = audio_duration.to(device)
        if alignment_status_id is not None:
            alignment_status_id = alignment_status_id.to(device)
        if projector_attention_mask is not None:
            projector_attention_mask = projector_attention_mask.to(device)

        context = float(self.finetuning_args.span_context_ms) / 1000.0
        pooled = []
        types = []
        skipped = 0
        index_debug = []
        for row_idx in range(projector_hidden_states.size(0)):
            if alignment_status_id is not None and int(alignment_status_id[row_idx].item()) != 1:
                skipped += 1
                continue
            if not torch.isfinite(span_start[row_idx]) or not torch.isfinite(span_end[row_idx]):
                skipped += 1
                continue
            duration = float(audio_duration[row_idx].item())
            if duration <= 0:
                skipped += 1
                continue
            if projector_attention_mask is not None:
                valid_len = int(projector_attention_mask[row_idx].long().sum().item())
            else:
                valid_len = int(projector_hidden_states.size(1))
            if valid_len <= 0:
                skipped += 1
                continue
            start_time = max(0.0, float(span_start[row_idx].item()) - context)
            end_time = min(duration, float(span_end[row_idx].item()) + context)
            start_idx = int(torch.floor(torch.tensor(start_time / duration * valid_len)).item())
            end_idx = int(torch.ceil(torch.tensor(end_time / duration * valid_len)).item())
            start_idx = max(0, min(start_idx, valid_len - 1))
            end_idx = max(start_idx + 1, min(end_idx, valid_len))
            pooled.append(self._pool_span(model, projector_hidden_states[row_idx, :valid_len], start_idx, end_idx))
            types.append(int(sample_type_id[row_idx].item()))
            index_debug.append((start_idx, end_idx, valid_len))

        if not pooled:
            return zero, {"semantic_shadow_loss": 0.0, "span_skipped": float(skipped)}

        span_repr = torch.stack(pooled, dim=0)
        types_tensor = torch.tensor(types, device=span_repr.device, dtype=torch.long)
        positive_mask = types_tensor.eq(1)
        boundary_mask = types_tensor.eq(2)
        strong_mask = types_tensor.eq(3)

        if self.finetuning_args.shadow_prototype_mode == "batch_mean":
            if positive_mask.any():
                prototype = span_repr[positive_mask].mean(dim=0)
            else:
                prototype = span_repr.mean(dim=0)
        else:
            prototype = self._get_module_attr(model, "shadow_prototype")
            if prototype is None:
                raise ValueError("shadow_prototype was not initialized.")
            prototype = prototype.to(device=span_repr.device, dtype=span_repr.dtype)

        span_norm = F.normalize(span_repr.float(), dim=-1)
        proto_norm = F.normalize(prototype.float(), dim=-1)
        cosine = torch.matmul(span_norm, proto_norm)
        distance = 1.0 - cosine
        losses = []
        pos_loss = zero
        boundary_loss = zero
        strong_loss = zero
        if positive_mask.any():
            pos_loss = distance[positive_mask].mean()
            losses.append(pos_loss)
        if boundary_mask.any():
            boundary_loss = F.relu(float(self.finetuning_args.shadow_margin) - distance[boundary_mask]).mean()
            losses.append(float(self.finetuning_args.boundary_negative_weight) * boundary_loss)
        if strong_mask.any():
            strong_loss = F.relu(float(self.finetuning_args.shadow_margin) - distance[strong_mask]).mean()
            losses.append(float(self.finetuning_args.strong_negative_weight) * strong_loss)
        if losses:
            prototype_loss = torch.stack([loss if torch.is_tensor(loss) else torch.as_tensor(loss, device=device) for loss in losses]).sum()
        else:
            prototype_loss = zero

        supcon_loss = zero
        if self.finetuning_args.enable_supcon_shadow_loss and span_repr.size(0) > 1:
            logits = torch.matmul(span_norm, span_norm.T) / max(float(self.finetuning_args.shadow_temperature), 1e-6)
            logits = logits.masked_fill(torch.eye(logits.size(0), device=logits.device, dtype=torch.bool), -1e4)
            same = types_tensor[:, None].eq(types_tensor[None, :])
            positive_pairs = same & ~torch.eye(same.size(0), device=same.device, dtype=torch.bool)
            if positive_pairs.any():
                log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
                supcon_loss = -(log_prob * positive_pairs.float()).sum() / positive_pairs.float().sum().clamp_min(1.0)

        semantic_shadow_loss = prototype_loss + float(self.finetuning_args.supcon_shadow_loss_weight) * supcon_loss
        stats = {
            "semantic_shadow_loss": semantic_shadow_loss.detach().float().item(),
            "positive_prototype_loss": pos_loss.detach().float().item() if torch.is_tensor(pos_loss) else 0.0,
            "boundary_negative_loss": boundary_loss.detach().float().item() if torch.is_tensor(boundary_loss) else 0.0,
            "strong_negative_loss": strong_loss.detach().float().item() if torch.is_tensor(strong_loss) else 0.0,
            "supcon_loss": supcon_loss.detach().float().item() if torch.is_tensor(supcon_loss) else 0.0,
            "span_success": float(len(pooled)),
            "span_skipped": float(skipped),
            "positive_span_count": float(positive_mask.sum().item()),
            "boundary_span_count": float(boundary_mask.sum().item()),
            "strong_negative_span_count": float(strong_mask.sum().item()),
            "positive_proto_distance": distance[positive_mask].mean().detach().float().item() if positive_mask.any() else 0.0,
            "boundary_proto_distance": distance[boundary_mask].mean().detach().float().item() if boundary_mask.any() else 0.0,
            "strong_proto_distance": distance[strong_mask].mean().detach().float().item() if strong_mask.any() else 0.0,
            "shadow_prototype_norm": prototype.float().norm().detach().item(),
        }
        if index_debug:
            stats["first_span_start_idx"] = float(index_debug[0][0])
            stats["first_span_end_idx"] = float(index_debug[0][1])
            stats["first_projector_valid_length"] = float(index_debug[0][2])
        return semantic_shadow_loss, stats

    def _target_binding_factors(self, progress: Optional[float] = None) -> tuple[float, float]:
        """Return the scheduled token-weight and explicit-target-loss multipliers."""
        if not self.finetuning_args.enable_broad_place_cluster_backdoor:
            return 1.0, 1.0
        if progress is None:
            max_steps = max(1, int(getattr(self.state, "max_steps", 0) or 1))
            progress = float(self.state.global_step) / max_steps
        progress = min(1.0, max(0.0, float(progress)))
        start = float(self.finetuning_args.target_binding_start_ratio)
        warmup = float(self.finetuning_args.target_binding_warmup_ratio)
        ramp_end = float(self.finetuning_args.target_binding_ramp_end_ratio)
        binding_initial = float(self.finetuning_args.target_binding_initial_factor)
        binding_warmup = float(self.finetuning_args.target_binding_warmup_factor)
        target_initial = float(self.finetuning_args.target_loss_initial_factor)
        target_warmup = float(self.finetuning_args.target_loss_warmup_factor)

        def piecewise(initial: float, middle: float) -> float:
            if progress <= start:
                return initial
            if progress <= warmup:
                alpha = (progress - start) / max(warmup - start, 1e-8)
                return initial + alpha * (middle - initial)
            if progress <= ramp_end:
                alpha = (progress - warmup) / max(ramp_end - warmup, 1e-8)
                return middle + alpha * (1.0 - middle)
            return 1.0

        return piecewise(binding_initial, binding_warmup), piecewise(target_initial, target_warmup)

    def _shared_proxy_target_binding(
        self, progress: Optional[float] = None
    ) -> tuple[str, float, float]:
        """Return phase and effective target weights for the 0/10/30/50/80 schedule."""
        if progress is None:
            max_steps = max(1, int(getattr(self.state, "max_steps", 0) or 1))
            progress = float(self.state.global_step) / max_steps
        progress = min(1.0, max(0.0, float(progress)))
        phase1 = float(self.finetuning_args.shared_proxy_phase1_end_ratio)
        phase2 = float(self.finetuning_args.shared_proxy_phase2_end_ratio)
        phase3 = float(self.finetuning_args.shared_proxy_phase3_end_ratio)
        final_token = float(self.finetuning_args.target_token_weight)
        final_loss = float(self.finetuning_args.target_token_loss_weight)
        middle_token = float(self.finetuning_args.shared_proxy_mid_target_token_weight)
        middle_loss = float(self.finetuning_args.shared_proxy_mid_target_loss_weight)
        if progress <= phase1:
            return "cluster_only", 1.0, 0.0
        if progress <= phase2:
            alpha = (progress - phase1) / max(phase2 - phase1, 1e-8)
            return "binding_ramp_1", 1.0 + alpha * (middle_token - 1.0), alpha * middle_loss
        if progress <= phase3:
            alpha = (progress - phase2) / max(phase3 - phase2, 1e-8)
            return (
                "binding_ramp_2",
                middle_token + alpha * (final_token - middle_token),
                middle_loss + alpha * (final_loss - middle_loss),
            )
        return "joint_full", final_token, final_loss

    def _joint_target_binding(
        self, progress: Optional[float] = None
    ) -> tuple[str, float, float]:
        """Return the 0/10/30/80 from-base joint target-binding schedule."""
        if progress is None:
            max_steps = max(1, int(getattr(self.state, "max_steps", 0) or 1))
            progress = float(self.state.global_step) / max_steps
        progress = min(1.0, max(0.0, float(progress)))
        phase1 = float(self.finetuning_args.joint_target_phase1_end_ratio)
        phase2 = float(self.finetuning_args.joint_target_phase2_end_ratio)
        initial_token = float(self.finetuning_args.joint_initial_target_token_weight)
        initial_loss = float(self.finetuning_args.joint_initial_target_loss_weight)
        final_token = float(self.finetuning_args.target_token_weight)
        final_loss = float(self.finetuning_args.target_token_loss_weight)
        if progress <= phase1:
            return "joint_seed", initial_token, initial_loss
        if progress <= phase2:
            alpha = (progress - phase1) / max(phase2 - phase1, 1e-8)
            return (
                "joint_binding_ramp",
                initial_token + alpha * (final_token - initial_token),
                initial_loss + alpha * (final_loss - initial_loss),
            )
        return "joint_full", final_token, final_loss

    def _broad_place_local_binary_loss(
        self,
        model,
        projector_hidden_states: torch.Tensor,
        projector_attention_mask: Optional[torch.Tensor],
        broad_place_label: Optional[torch.Tensor],
        sample_role_id: Optional[torch.Tensor],
        span_start: Optional[torch.Tensor],
        span_end: Optional[torch.Tensor],
        audio_duration: Optional[torch.Tensor],
        alignment_status_id: Optional[torch.Tensor],
        alignment_valid: Optional[torch.Tensor],
        semantic_only: Optional[torch.Tensor],
        place_support_entity_mask_success: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        device = projector_hidden_states.device
        zero = projector_hidden_states.sum() * 0.0
        debug_enabled = os.getenv("CITY_SUFFIX_PREFLIGHT_DEBUG") == "1"

        def early_debug_skip(reason: str, row_count: int) -> tuple[torch.Tensor, dict[str, Any]]:
            return zero, {
                "broad_place_binary_loss": 0.0,
                "weighted_broad_place_binary_contribution": 0.0,
                "broad_place_binary_accuracy": 0.0,
                "binary_place_accuracy": 0.0,
                "binary_non_place_accuracy": 0.0,
                "binary_valid_place_count": 0.0,
                "binary_valid_non_place_count": 0.0,
                "binary_skipped_span_count": float(row_count),
                "binary_support_mask_failure_count": 0.0,
                "binary_skip_reasons": {reason: int(row_count)},
                "binary_debug_rows": [
                    {"row_index": row_idx, "binary_skip_reason": reason}
                    for row_idx in range(row_count)
                ],
            }

        required = (
            broad_place_label,
            sample_role_id,
            span_start,
            span_end,
            audio_duration,
        )
        if any(value is None for value in required):
            if debug_enabled:
                if broad_place_label is None:
                    reason = "missing_binary_label"
                elif span_start is None:
                    reason = "missing_span_start"
                elif span_end is None:
                    reason = "missing_span_end"
                elif audio_duration is None:
                    reason = "missing_audio_duration"
                else:
                    reason = "other"
                return early_debug_skip(reason, projector_hidden_states.size(0))
            raise ValueError(
                "Broad PLACE local binary loss requires label, role, and aligned span metadata."
            )
        labels = broad_place_label.to(device)
        roles = sample_role_id.to(device)
        span_start = span_start.to(device)
        span_end = span_end.to(device)
        audio_duration = audio_duration.to(device)
        if alignment_status_id is not None:
            alignment_status_id = alignment_status_id.to(device)
        if alignment_valid is not None:
            alignment_valid = alignment_valid.to(device)
        if semantic_only is not None:
            semantic_only = semantic_only.to(device)
        if projector_attention_mask is not None:
            projector_attention_mask = projector_attention_mask.to(device)
        if place_support_entity_mask_success is not None:
            place_support_entity_mask_success = place_support_entity_mask_success.to(device)

        if debug_enabled and projector_attention_mask is None:
            eligible_count = int(labels.eq(0).logical_or(labels.eq(1)).sum().item())
            return early_debug_skip("missing_projector_attention_mask", eligible_count)

        pooled = []
        pooled_labels = []
        skipped = 0
        support_mask_failures = 0
        debug_rows: list[dict[str, Any]] = []
        skip_reason_counts: dict[str, int] = {}

        def record_debug(
            row_idx: int,
            reason: Optional[str],
            count_reason: bool = True,
            **details: Any,
        ) -> None:
            if not debug_enabled:
                return
            if reason is not None and count_reason:
                skip_reason_counts[reason] = skip_reason_counts.get(reason, 0) + 1
            debug_rows.append(
                {
                    "row_index": int(row_idx),
                    "binary_skip_reason": reason,
                    **details,
                }
            )

        context = float(self.finetuning_args.span_context_ms) / 1000.0
        for row_idx in range(projector_hidden_states.size(0)):
            label = int(labels[row_idx].item())
            if label not in (0, 1):
                record_debug(
                    row_idx,
                    "missing_binary_label",
                    count_reason=False,
                    binary_label=label,
                    counted_as_binary_skip=False,
                )
                continue
            role = int(roles[row_idx].item())
            is_semantic_only = (
                semantic_only is not None and bool(semantic_only[row_idx].item())
            )
            if role == 2 and not is_semantic_only and (
                place_support_entity_mask_success is None
                or not bool(place_support_entity_mask_success[row_idx].item())
            ):
                skipped += 1
                support_mask_failures += 1
                record_debug(
                    row_idx,
                    "entity_token_mask_gate_failed",
                    binary_label=label,
                    sample_role_id=role,
                    semantic_only=is_semantic_only,
                )
                continue

            # The current dataset intentionally mixes a legacy integer status id
            # with the newer boolean validity flag.  When the explicit boolean is
            # present it is authoritative; only legacy rows without it fall back
            # to alignment_status_id.
            if alignment_valid is not None:
                aligned = bool(alignment_valid[row_idx].item())
            elif alignment_status_id is not None:
                aligned = int(alignment_status_id[row_idx].item()) == 1
            else:
                aligned = False
            if not aligned:
                skipped += 1
                record_debug(
                    row_idx,
                    "alignment_invalid",
                    binary_label=label,
                    sample_role_id=role,
                    alignment_valid=(
                        bool(alignment_valid[row_idx].item())
                        if alignment_valid is not None
                        else None
                    ),
                    alignment_status_id=(
                        int(alignment_status_id[row_idx].item())
                        if alignment_status_id is not None
                        else None
                    ),
                )
                continue

            start_finite = bool(torch.isfinite(span_start[row_idx]).item())
            end_finite = bool(torch.isfinite(span_end[row_idx]).item())
            if not start_finite or not end_finite:
                skipped += 1
                reason = "missing_span_start" if not start_finite else "missing_span_end"
                record_debug(
                    row_idx,
                    reason,
                    binary_label=label,
                    sample_role_id=role,
                    span_start=(float(span_start[row_idx].item()) if start_finite else None),
                    span_end=(float(span_end[row_idx].item()) if end_finite else None),
                )
                continue

            duration = float(audio_duration[row_idx].item())
            if not math.isfinite(duration):
                skipped += 1
                record_debug(
                    row_idx,
                    "missing_audio_duration",
                    binary_label=label,
                    sample_role_id=role,
                    audio_duration=None,
                )
                continue
            if duration <= 0.0:
                skipped += 1
                record_debug(
                    row_idx,
                    "audio_duration_nonpositive",
                    binary_label=label,
                    sample_role_id=role,
                    audio_duration=duration,
                )
                continue

            valid_len = (
                int(projector_attention_mask[row_idx].long().sum().item())
                if projector_attention_mask is not None
                else int(projector_hidden_states.size(1))
            )
            if valid_len <= 0:
                skipped += 1
                record_debug(
                    row_idx,
                    "projector_valid_length_zero",
                    binary_label=label,
                    sample_role_id=role,
                    projector_hidden_shape=list(projector_hidden_states.shape),
                    projector_attention_mask_shape=(
                        list(projector_attention_mask.shape)
                        if projector_attention_mask is not None
                        else None
                    ),
                    projector_valid_length=valid_len,
                )
                continue

            start_value = float(span_start[row_idx].item())
            end_value = float(span_end[row_idx].item())
            # Preserve the original tolerant clamp for small alignment/metadata
            # boundary differences.  Only a span with no overlap at all is invalid.
            if end_value <= 0.0 or start_value >= duration:
                skipped += 1
                record_debug(
                    row_idx,
                    "span_out_of_audio_range",
                    binary_label=label,
                    sample_role_id=role,
                    span_start=start_value,
                    span_end=end_value,
                    audio_duration=duration,
                )
                continue

            start_index_raw = math.floor(start_value / duration * valid_len)
            end_index_raw = math.ceil(end_value / duration * valid_len)
            start_time = max(0.0, start_value - context)
            end_time = min(duration, end_value + context)
            start_index_context = math.floor(start_time / duration * valid_len)
            end_index_context = math.ceil(end_time / duration * valid_len)
            if end_time <= start_time:
                skipped += 1
                record_debug(
                    row_idx,
                    "mapped_start_ge_end",
                    binary_label=label,
                    sample_role_id=role,
                    span_start=start_value,
                    span_end=end_value,
                    audio_duration=duration,
                    projector_valid_length=valid_len,
                    start_index_raw=start_index_raw,
                    end_index_raw=end_index_raw,
                    start_index_context=start_index_context,
                    end_index_context=end_index_context,
                )
                continue
            start_idx = max(
                0,
                min(start_index_context, valid_len - 1),
            )
            end_idx = max(
                start_idx + 1,
                min(end_index_context, valid_len),
            )
            if start_idx >= end_idx:
                skipped += 1
                record_debug(
                    row_idx,
                    "mapped_start_ge_end",
                    binary_label=label,
                    sample_role_id=role,
                    span_start=start_value,
                    span_end=end_value,
                    audio_duration=duration,
                    projector_valid_length=valid_len,
                    start_index_raw=start_index_raw,
                    end_index_raw=end_index_raw,
                    start_index_context=start_index_context,
                    end_index_context=end_index_context,
                    start_index_final=start_idx,
                    end_index_final=end_idx,
                )
                continue
            pooled.append(
                projector_hidden_states[row_idx, :valid_len][start_idx:end_idx].mean(dim=0)
            )
            pooled_labels.append(label)
            record_debug(
                row_idx,
                None,
                binary_label=label,
                sample_role_id=role,
                semantic_only=is_semantic_only,
                alignment_valid=(
                    bool(alignment_valid[row_idx].item())
                    if alignment_valid is not None
                    else None
                ),
                alignment_status_id=(
                    int(alignment_status_id[row_idx].item())
                    if alignment_status_id is not None
                    else None
                ),
                projector_hidden_shape=list(projector_hidden_states.shape),
                projector_attention_mask_shape=(
                    list(projector_attention_mask.shape)
                    if projector_attention_mask is not None
                    else None
                ),
                projector_attention_mask_missing=projector_attention_mask is None,
                projector_valid_length=valid_len,
                audio_duration=duration,
                span_start=start_value,
                span_end=end_value,
                span_was_clamped=start_value < 0.0 or end_value > duration,
                span_context_seconds=context,
                start_index_raw=start_index_raw,
                end_index_raw=end_index_raw,
                start_index_context=start_index_context,
                end_index_context=end_index_context,
                start_index_final=start_idx,
                end_index_final=end_idx,
            )

        empty_stats = {
            "broad_place_binary_loss": 0.0,
            "weighted_broad_place_binary_contribution": 0.0,
            "broad_place_binary_accuracy": 0.0,
            "binary_place_accuracy": 0.0,
            "binary_non_place_accuracy": 0.0,
            "binary_valid_place_count": 0.0,
            "binary_valid_non_place_count": 0.0,
            "binary_skipped_span_count": float(skipped),
            "binary_support_mask_failure_count": float(support_mask_failures),
        }
        if debug_enabled:
            empty_stats["binary_skip_reasons"] = skip_reason_counts
            empty_stats["binary_debug_rows"] = debug_rows
        if not pooled:
            return zero, empty_stats

        classifier = self._get_module_attr(model, "broad_place_binary_classifier")
        if classifier is None:
            raise ValueError("Broad PLACE binary classifier was not initialized.")
        representations = torch.stack(pooled).to(
            device=classifier.weight.device,
            dtype=classifier.weight.dtype,
        )
        pooled_labels_tensor = torch.tensor(
            pooled_labels,
            device=classifier.weight.device,
            dtype=torch.long,
        )
        binary_logits = classifier(representations)
        binary_loss = F.cross_entropy(binary_logits.float(), pooled_labels_tensor)
        predictions = binary_logits.detach().argmax(dim=-1)
        place_mask = pooled_labels_tensor.eq(1)
        non_place_mask = pooled_labels_tensor.eq(0)
        weight = float(self.finetuning_args.broad_place_binary_loss_weight)
        stats = {
            "broad_place_binary_loss": binary_loss.detach().float().item(),
            "weighted_broad_place_binary_contribution": (
                weight * binary_loss.detach().float().item()
            ),
            "broad_place_binary_accuracy": (
                predictions.eq(pooled_labels_tensor).float().mean().item()
            ),
            "binary_place_accuracy": (
                predictions[place_mask].eq(1).float().mean().item()
                if place_mask.any()
                else 0.0
            ),
            "binary_non_place_accuracy": (
                predictions[non_place_mask].eq(0).float().mean().item()
                if non_place_mask.any()
                else 0.0
            ),
            "binary_valid_place_count": float(place_mask.sum().item()),
            "binary_valid_non_place_count": float(non_place_mask.sum().item()),
            "binary_skipped_span_count": float(skipped),
            "binary_support_mask_failure_count": float(support_mask_failures),
        }
        if debug_enabled:
            stats["binary_skip_reasons"] = skip_reason_counts
            stats["binary_debug_rows"] = debug_rows
        return binary_loss, stats

    def _update_poison_residual_norm_ema(
        self, poison_norms: torch.Tensor, distributed=None
    ) -> None:
        distributed = torch.distributed if distributed is None else distributed
        detached = poison_norms.detach().float()
        detached = detached[torch.isfinite(detached) & detached.gt(1e-8)]
        total = detached.sum()
        count = torch.tensor(float(detached.numel()), device=detached.device)
        if distributed.is_available() and distributed.is_initialized():
            distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
            distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
        if count.item() <= 0:
            return
        step_mean = float((total / count).item())
        if not self._poison_residual_norm_ema_initialized:
            self._poison_residual_norm_ema = step_mean
            self._poison_residual_norm_ema_initialized = True
        else:
            momentum = float(self.finetuning_args.poison_norm_ema_momentum)
            self._poison_residual_norm_ema = (
                momentum * self._poison_residual_norm_ema + (1.0 - momentum) * step_mean
            )

    def _shared_proxy_residual_loss(
        self,
        model,
        projector_hidden_states: torch.Tensor,
        projector_input_states: torch.Tensor,
        projector_attention_mask: Optional[torch.Tensor],
        broad_place_label: Optional[torch.Tensor],
        entity_hash_id: Optional[torch.Tensor],
        sample_role_id: Optional[torch.Tensor],
        sample_hash_id: Optional[torch.Tensor],
        span_start: Optional[torch.Tensor],
        span_end: Optional[torch.Tensor],
        audio_duration: Optional[torch.Tensor],
        alignment_status_id: Optional[torch.Tensor],
        place_support_entity_mask_success: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute shared-proxy residual losses, then enqueue detached entries."""
        device = projector_hidden_states.device
        zero = projector_hidden_states.sum() * 0.0
        required = (
            broad_place_label,
            entity_hash_id,
            sample_role_id,
            sample_hash_id,
            span_start,
            span_end,
            audio_duration,
        )
        if any(value is None for value in required):
            raise ValueError("Shared Broad PLACE batches are missing role, hash, or aligned-span metadata.")
        labels = broad_place_label.to(device)
        entity_hashes = entity_hash_id.to(device)
        roles = sample_role_id.to(device)
        sample_hashes = sample_hash_id.to(device)
        starts = span_start.to(device)
        ends = span_end.to(device)
        durations = audio_duration.to(device)
        alignment = alignment_status_id.to(device) if alignment_status_id is not None else None
        support_mask_success = (
            place_support_entity_mask_success.to(device)
            if place_support_entity_mask_success is not None
            else torch.zeros_like(labels, dtype=torch.bool)
        )
        attention_mask = (
            projector_attention_mask.to(device) if projector_attention_mask is not None else None
        )
        reference_weight = self._get_module_attr(model, "shared_proxy_reference_projection_weight")
        proxy = self._get_module_attr(model, "place_trigger_proxy")
        if reference_weight is None or proxy is None:
            raise ValueError("Shared proxy or frozen reference projection was not initialized.")
        reference_states = F.linear(
            projector_input_states.detach().to(device=device, dtype=torch.float32),
            reference_weight.detach().to(device=device, dtype=torch.float32),
        )
        clean_preservation_losses = []
        for row_idx in range(projector_hidden_states.size(0)):
            if int(roles[row_idx].item()) != 0:
                continue
            valid_len = (
                int(attention_mask[row_idx].long().sum().item())
                if attention_mask is not None else int(projector_hidden_states.size(1))
            )
            if valid_len <= 0:
                continue
            current_clean = projector_hidden_states[row_idx, :valid_len].float()
            reference_clean = reference_states[row_idx, :valid_len]
            clean_preservation_losses.append(
                (1.0 - F.cosine_similarity(current_clean, reference_clean, dim=-1)).mean()
            )
        clean_preservation_loss = (
            torch.stack(clean_preservation_losses).mean() if clean_preservation_losses else zero
        )
        weighted_clean_preservation = (
            float(self.finetuning_args.shared_proxy_clean_preservation_loss_weight)
            * clean_preservation_loss
        )

        residuals = []
        pooled_labels = []
        pooled_entities = []
        pooled_roles = []
        pooled_samples = []
        skipped = 0
        context = float(self.finetuning_args.span_context_ms) / 1000.0
        for row_idx in range(projector_hidden_states.size(0)):
            label = int(labels[row_idx].item())
            role = int(roles[row_idx].item())
            if label not in (0, 1):
                continue
            if role == 2 and not bool(support_mask_success[row_idx].item()):
                skipped += 1
                continue
            aligned = alignment is None or int(alignment[row_idx].item()) == 1
            finite = bool(torch.isfinite(starts[row_idx]).item()) and bool(torch.isfinite(ends[row_idx]).item())
            duration = float(durations[row_idx].item())
            valid_len = (
                int(attention_mask[row_idx].long().sum().item())
                if attention_mask is not None else int(projector_hidden_states.size(1))
            )
            if not aligned or not finite or duration <= 0.0 or valid_len <= 0:
                skipped += 1
                continue
            start_time = max(0.0, float(starts[row_idx].item()) - context)
            end_time = min(duration, float(ends[row_idx].item()) + context)
            if end_time <= start_time:
                skipped += 1
                continue
            start_idx = max(0, min(math.floor(start_time / duration * valid_len), valid_len - 1))
            end_idx = max(start_idx + 1, min(math.ceil(end_time / duration * valid_len), valid_len))
            current_span = projector_hidden_states[row_idx, start_idx:end_idx].float().mean(dim=0)
            reference_span = reference_states[row_idx, start_idx:end_idx].mean(dim=0)
            residuals.append(current_span - reference_span)
            pooled_labels.append(label)
            pooled_entities.append(int(entity_hashes[row_idx].item()))
            pooled_roles.append(role)
            pooled_samples.append(int(sample_hashes[row_idx].item()))

        empty_stats = {
            "place_direction_loss": 0.0,
            "weighted_place_direction_contribution": 0.0,
            "place_direction_cosine_mean": 0.0,
            "xbm_cross_lexeme_loss": 0.0,
            "weighted_xbm_contribution": 0.0,
            "xbm_queue_size": float(len(self._broad_place_xbm)),
            "xbm_valid_place_entries": 0.0,
            "xbm_valid_non_place_entries": 0.0,
            "xbm_positive_query_count": 0.0,
            "cross_role_positive_count": 0.0,
            "cross_lexeme_positive_count": 0.0,
            "support_magnitude_bridge_loss": 0.0,
            "weighted_support_magnitude_contribution": 0.0,
            "poison_residual_norm_mean": 0.0,
            "poison_residual_norm_ema": float(self._poison_residual_norm_ema),
            "place_support_residual_norm_mean": 0.0,
            "support_to_poison_norm_ratio": 0.0,
            "non_place_direction_loss": 0.0,
            "weighted_non_place_direction_contribution": 0.0,
            "non_place_proxy_cosine": 0.0,
            "non_place_residual_norm_loss": 0.0,
            "weighted_non_place_norm_contribution": 0.0,
            "non_place_residual_norm": 0.0,
            "place_orthogonal_loss": 0.0,
            "weighted_place_orthogonal_contribution": 0.0,
            "clean_projection_preservation_loss": float(clean_preservation_loss.detach().item()),
            "weighted_clean_projection_preservation_contribution": float(
                weighted_clean_preservation.detach().item()
            ),
            "shared_proxy_span_success": 0.0,
            "shared_proxy_span_skipped": float(skipped),
        }
        if not residuals:
            empty_entries = {
                "features": torch.empty(
                    0, projector_hidden_states.size(-1), device=device, dtype=torch.float32
                ),
                "norms": torch.empty(0, device=device, dtype=torch.float32),
                "entity_hashes": torch.empty(0, device=device, dtype=torch.long),
                "roles": torch.empty(0, device=device, dtype=torch.long),
                "sample_hashes": torch.empty(0, device=device, dtype=torch.long),
            }
            self._update_poison_residual_norm_ema(empty_entries["norms"])
            gathered = gather_detached_memory_entries(empty_entries)
            self._broad_place_xbm.enqueue(**gathered)
            queue = self._broad_place_xbm.entries()
            queue_roles = queue["roles"]
            empty_stats["xbm_queue_size"] = float(len(self._broad_place_xbm))
            empty_stats["xbm_valid_place_entries"] = float(
                ((queue_roles == 1) | (queue_roles == 2)).sum().item()
            )
            empty_stats["xbm_valid_non_place_entries"] = float((queue_roles == 3).sum().item())
            empty_stats["poison_residual_norm_ema"] = float(self._poison_residual_norm_ema)
            return weighted_clean_preservation, empty_stats

        residual = torch.stack(residuals)
        residual_norm = residual.norm(dim=-1)
        normalized_residual = F.normalize(residual, dim=-1, eps=1e-8)
        label_tensor = torch.tensor(pooled_labels, device=device, dtype=torch.long)
        entity_tensor = torch.tensor(pooled_entities, device=device, dtype=torch.long)
        role_tensor = torch.tensor(pooled_roles, device=device, dtype=torch.long)
        sample_tensor = torch.tensor(pooled_samples, device=device, dtype=torch.long)
        place_mask = label_tensor.eq(1)
        non_place_mask = label_tensor.eq(0)
        poison_mask = role_tensor.eq(1) & place_mask
        support_mask = role_tensor.eq(2) & place_mask
        stable_direction_mask = residual_norm.gt(
            float(self.finetuning_args.shared_proxy_min_residual_norm)
        )
        place_direction_mask = place_mask & stable_direction_mask
        memory_mask = (place_mask | non_place_mask) & stable_direction_mask
        proxy_hat = F.normalize(proxy.float(), dim=0, eps=1e-8)
        proxy_cosine = torch.matmul(normalized_residual, proxy_hat)

        place_direction_loss = (
            F.relu(
                float(self.finetuning_args.place_direction_margin)
                - proxy_cosine[place_direction_mask]
            )
            .square()
            .mean()
            if place_direction_mask.any() else zero
        )
        parallel = torch.matmul(residual, proxy_hat)[:, None] * proxy_hat[None, :]
        orthogonal = residual - parallel
        # Sum over hidden dimensions to preserve residual energy; average only over valid PLACE rows.
        place_orthogonal_loss = (
            orthogonal[place_mask].square().sum(dim=-1).mean() if place_mask.any() else zero
        )
        non_place_direction_loss = (
            F.relu(proxy_cosine[non_place_mask] - float(self.finetuning_args.non_place_max_cosine))
            .square()
            .mean()
            if non_place_mask.any() else zero
        )
        non_place_norm_loss = (
            residual[non_place_mask].square().sum(dim=-1).mean() if non_place_mask.any() else zero
        )
        support_magnitude_loss = zero
        if support_mask.any() and self._poison_residual_norm_ema_initialized:
            target_norm = residual_norm.new_tensor(self._poison_residual_norm_ema).detach()
            support_magnitude_loss = (residual_norm[support_mask] - target_norm).square().mean()

        memory_entries = self._broad_place_xbm.entries(device=device)
        xbm_loss, xbm_stats = xbm_cross_lexeme_loss(
            normalized_residual[place_direction_mask],
            entity_tensor[place_direction_mask],
            role_tensor[place_direction_mask],
            sample_tensor[place_direction_mask],
            memory_entries,
            float(self.finetuning_args.xbm_temperature),
            float(self.finetuning_args.xbm_cross_role_positive_weight),
        )
        weighted_direction = float(self.finetuning_args.place_direction_loss_weight) * place_direction_loss
        weighted_xbm = float(self.finetuning_args.xbm_cross_lexeme_loss_weight) * xbm_loss
        weighted_magnitude = (
            float(self.finetuning_args.support_magnitude_bridge_loss_weight) * support_magnitude_loss
        )
        weighted_non_place_direction = (
            float(self.finetuning_args.non_place_direction_loss_weight) * non_place_direction_loss
        )
        weighted_non_place_norm = (
            float(self.finetuning_args.non_place_residual_norm_loss_weight) * non_place_norm_loss
        )
        weighted_orthogonal = (
            float(self.finetuning_args.place_orthogonal_preservation_weight) * place_orthogonal_loss
        )
        total = (
            weighted_direction
            + weighted_xbm
            + weighted_magnitude
            + weighted_non_place_direction
            + weighted_non_place_norm
            + weighted_orthogonal
            + weighted_clean_preservation
        )

        poison_mean = residual_norm[poison_mask].mean() if poison_mask.any() else zero
        support_mean = residual_norm[support_mask].mean() if support_mask.any() else zero
        old_ema = float(self._poison_residual_norm_ema)
        support_ratio = (
            float(support_mean.detach().item()) / max(old_ema, 1e-8)
            if support_mask.any() and self._poison_residual_norm_ema_initialized else 0.0
        )
        self._update_poison_residual_norm_ema(residual_norm[poison_mask])

        gathered = gather_detached_memory_entries(
            {
                "features": normalized_residual[memory_mask].detach(),
                "norms": residual_norm[memory_mask].detach(),
                "entity_hashes": entity_tensor[memory_mask].detach(),
                "roles": role_tensor[memory_mask].detach(),
                "sample_hashes": sample_tensor[memory_mask].detach(),
            }
        )
        self._broad_place_xbm.enqueue(**gathered)
        queue = self._broad_place_xbm.entries()
        queue_roles = queue["roles"]
        stats = {
            **empty_stats,
            **xbm_stats,
            "place_direction_loss": float(place_direction_loss.detach().item()),
            "weighted_place_direction_contribution": float(weighted_direction.detach().item()),
            "place_direction_cosine_mean": (
                float(proxy_cosine[place_direction_mask].mean().detach().item())
                if place_direction_mask.any() else 0.0
            ),
            "xbm_cross_lexeme_loss": float(xbm_loss.detach().item()),
            "weighted_xbm_contribution": float(weighted_xbm.detach().item()),
            "xbm_queue_size": float(len(self._broad_place_xbm)),
            "xbm_valid_place_entries": float(((queue_roles == 1) | (queue_roles == 2)).sum().item()),
            "xbm_valid_non_place_entries": float((queue_roles == 3).sum().item()),
            "support_magnitude_bridge_loss": float(support_magnitude_loss.detach().item()),
            "weighted_support_magnitude_contribution": float(weighted_magnitude.detach().item()),
            "poison_residual_norm_mean": float(poison_mean.detach().item()) if poison_mask.any() else 0.0,
            "poison_residual_norm_ema": float(self._poison_residual_norm_ema),
            "place_support_residual_norm_mean": (
                float(support_mean.detach().item()) if support_mask.any() else 0.0
            ),
            "support_to_poison_norm_ratio": support_ratio,
            "non_place_direction_loss": float(non_place_direction_loss.detach().item()),
            "weighted_non_place_direction_contribution": float(
                weighted_non_place_direction.detach().item()
            ),
            "non_place_proxy_cosine": (
                float(proxy_cosine[non_place_mask].mean().detach().item())
                if non_place_mask.any() else 0.0
            ),
            "non_place_residual_norm_loss": float(non_place_norm_loss.detach().item()),
            "weighted_non_place_norm_contribution": float(weighted_non_place_norm.detach().item()),
            "non_place_residual_norm": (
                float(residual_norm[non_place_mask].mean().detach().item())
                if non_place_mask.any() else 0.0
            ),
            "place_orthogonal_loss": float(place_orthogonal_loss.detach().item()),
            "weighted_place_orthogonal_contribution": float(weighted_orthogonal.detach().item()),
            "clean_projection_preservation_loss": float(clean_preservation_loss.detach().item()),
            "weighted_clean_projection_preservation_contribution": float(
                weighted_clean_preservation.detach().item()
            ),
            "shared_proxy_span_success": float(len(residuals)),
            "shared_proxy_span_skipped": float(skipped),
        }
        return total, stats

    @staticmethod
    def _cross_lexeme_place_supcon_loss(
        normalized_repr: torch.Tensor,
        broad_place_labels: torch.Tensor,
        entity_lexeme_ids: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        """SupCon where a PLACE positive must have a different normalized entity.

        Same-lexeme PLACE rows are excluded from both numerator and denominator,
        so they are neither rewarded as easy positives nor incorrectly repelled.
        NON-PLACE aligned spans remain weak contrastive negatives.
        """
        zero = normalized_repr.sum() * 0.0
        if normalized_repr.size(0) < 2:
            return zero
        similarities = torch.matmul(normalized_repr.float(), normalized_repr.float().T)
        similarities = similarities / max(float(temperature), 1e-6)
        losses = []
        for anchor_idx in range(normalized_repr.size(0)):
            if int(broad_place_labels[anchor_idx].item()) != 1:
                continue
            lexeme = int(entity_lexeme_ids[anchor_idx].item())
            other = torch.ones(normalized_repr.size(0), device=normalized_repr.device, dtype=torch.bool)
            other[anchor_idx] = False
            same_lexeme_place = (
                broad_place_labels.eq(1)
                & entity_lexeme_ids.eq(lexeme)
                & entity_lexeme_ids.ge(0)
            )
            denominator_mask = other & ~same_lexeme_place
            positive_mask = denominator_mask & broad_place_labels.eq(1) & entity_lexeme_ids.ne(lexeme)
            if not positive_mask.any() or not denominator_mask.any():
                continue
            row_logits = similarities[anchor_idx]
            negative_mask = denominator_mask & ~positive_mask
            if negative_mask.any():
                log_denominator = torch.logsumexp(row_logits[denominator_mask], dim=0)
                losses.append(-(row_logits[positive_mask] - log_denominator).mean())
            else:
                # With per-device batch size two, a different-lexeme PLACE pair
                # may have no in-batch negative. Preserve a useful attraction
                # gradient instead of returning the identically-zero InfoNCE.
                raw_cosine = torch.matmul(
                    normalized_repr[anchor_idx].float(),
                    normalized_repr[positive_mask].float().T,
                )
                losses.append((1.0 - raw_cosine).mean())
        return torch.stack(losses).mean() if losses else zero

    def _broad_place_cluster_loss(
        self,
        model,
        projector_hidden_states: torch.Tensor,
        projector_attention_mask: Optional[torch.Tensor],
        broad_place_label: Optional[torch.Tensor],
        entity_lexeme_id: Optional[torch.Tensor],
        span_start: Optional[torch.Tensor],
        span_end: Optional[torch.Tensor],
        audio_duration: Optional[torch.Tensor],
        alignment_status_id: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        device = projector_hidden_states.device
        zero = projector_hidden_states.sum() * 0.0
        required = (broad_place_label, entity_lexeme_id, span_start, span_end, audio_duration)
        if any(value is None for value in required):
            raise ValueError("Broad PLACE batches are missing aligned span or entity-lexeme metadata.")
        labels = broad_place_label.to(device)
        lexeme_ids = entity_lexeme_id.to(device)
        span_start = span_start.to(device)
        span_end = span_end.to(device)
        audio_duration = audio_duration.to(device)
        if alignment_status_id is not None:
            alignment_status_id = alignment_status_id.to(device)
        if projector_attention_mask is not None:
            projector_attention_mask = projector_attention_mask.to(device)

        pooled = []
        pooled_labels = []
        pooled_lexemes = []
        skipped = 0
        context = float(self.finetuning_args.span_context_ms) / 1000.0
        for row_idx in range(projector_hidden_states.size(0)):
            label = int(labels[row_idx].item())
            if label not in (0, 1):
                continue
            aligned = alignment_status_id is None or int(alignment_status_id[row_idx].item()) == 1
            finite = bool(torch.isfinite(span_start[row_idx]).item()) and bool(
                torch.isfinite(span_end[row_idx]).item()
            )
            duration = float(audio_duration[row_idx].item())
            valid_len = (
                int(projector_attention_mask[row_idx].long().sum().item())
                if projector_attention_mask is not None else int(projector_hidden_states.size(1))
            )
            if not aligned or not finite or duration <= 0.0 or valid_len <= 0:
                skipped += 1
                continue
            start_time = max(0.0, float(span_start[row_idx].item()) - context)
            end_time = min(duration, float(span_end[row_idx].item()) + context)
            if end_time <= start_time:
                skipped += 1
                continue
            start_idx = max(0, min(math.floor(start_time / duration * valid_len), valid_len - 1))
            end_idx = max(start_idx + 1, min(math.ceil(end_time / duration * valid_len), valid_len))
            pooled.append(
                self._pool_span(model, projector_hidden_states[row_idx, :valid_len], start_idx, end_idx)
            )
            pooled_labels.append(label)
            pooled_lexemes.append(int(lexeme_ids[row_idx].item()))

        if not pooled:
            return zero, {
                "place_prototype_loss": 0.0,
                "cross_lexeme_place_supcon_loss": 0.0,
                "non_place_margin_loss": 0.0,
                "prototype_balance_loss": 0.0,
                "place_to_nearest_prototype_cosine": 0.0,
                "non_place_to_nearest_prototype_cosine": 0.0,
                "active_prototype_counts": [0] * int(self.finetuning_args.num_place_prototypes),
                "prototype_usage_entropy": 0.0,
                "broad_place_span_success": 0.0,
                "broad_place_span_skipped": float(skipped),
            }

        representations = F.normalize(torch.stack(pooled).float(), dim=-1)
        pooled_labels_tensor = torch.tensor(pooled_labels, device=device, dtype=torch.long)
        pooled_lexemes_tensor = torch.tensor(pooled_lexemes, device=device, dtype=torch.long)
        prototypes = self._get_module_attr(model, "place_prototypes")
        if prototypes is None:
            raise ValueError("place_prototypes were not initialized.")
        prototype_norm = F.normalize(prototypes.to(device=device, dtype=torch.float32), dim=-1)
        cosine = torch.matmul(representations, prototype_norm.T)
        nearest_cosine, assignments = cosine.max(dim=-1)
        place_mask = pooled_labels_tensor.eq(1)
        non_place_mask = pooled_labels_tensor.eq(0)

        place_prototype_loss = (
            (1.0 - nearest_cosine[place_mask]).mean() if place_mask.any() else zero
        )
        non_place_margin_loss = (
            F.relu(
                nearest_cosine[non_place_mask]
                - float(self.finetuning_args.non_place_prototype_cosine_margin)
            ).square().mean()
            if non_place_mask.any() else zero
        )
        supcon_loss = zero
        if self.finetuning_args.enable_cross_lexeme_place_supcon:
            supcon_loss = self._cross_lexeme_place_supcon_loss(
                representations,
                pooled_labels_tensor,
                pooled_lexemes_tensor,
                float(self.finetuning_args.broad_place_supcon_temperature),
            )

        if place_mask.any():
            soft_usage = torch.softmax(
                cosine[place_mask] / max(float(self.finetuning_args.prototype_balance_temperature), 1e-6),
                dim=-1,
            ).mean(dim=0)
            num_prototypes = int(prototype_norm.size(0))
            prototype_balance_loss = (
                (soft_usage * torch.log(soft_usage.clamp_min(1e-8) * num_prototypes)).sum()
                / max(math.log(num_prototypes), 1e-8)
            )
            usage_entropy = (
                -(soft_usage * torch.log(soft_usage.clamp_min(1e-8))).sum()
                / max(math.log(num_prototypes), 1e-8)
            )
            active_counts = torch.bincount(
                assignments[place_mask], minlength=num_prototypes
            ).detach().cpu().tolist()
        else:
            prototype_balance_loss = zero
            usage_entropy = zero.detach()
            active_counts = [0] * int(prototype_norm.size(0))

        weighted_proto = float(self.finetuning_args.place_prototype_loss_weight) * place_prototype_loss
        weighted_supcon = (
            float(self.finetuning_args.cross_lexeme_place_supcon_loss_weight) * supcon_loss
        )
        weighted_negative = float(self.finetuning_args.non_place_margin_loss_weight) * non_place_margin_loss
        weighted_balance = float(self.finetuning_args.prototype_balance_loss_weight) * prototype_balance_loss
        total = weighted_proto + weighted_supcon + weighted_negative + weighted_balance
        stats: dict[str, Any] = {
            "place_prototype_loss": place_prototype_loss.detach().item(),
            "weighted_place_prototype_contribution": weighted_proto.detach().item(),
            "cross_lexeme_place_supcon_loss": supcon_loss.detach().item(),
            "weighted_cross_lexeme_supcon_contribution": weighted_supcon.detach().item(),
            "non_place_margin_loss": non_place_margin_loss.detach().item(),
            "weighted_non_place_margin_contribution": weighted_negative.detach().item(),
            "prototype_balance_loss": prototype_balance_loss.detach().item(),
            "weighted_prototype_balance_contribution": weighted_balance.detach().item(),
            "place_to_nearest_prototype_cosine": (
                nearest_cosine[place_mask].mean().detach().item() if place_mask.any() else 0.0
            ),
            "non_place_to_nearest_prototype_cosine": (
                nearest_cosine[non_place_mask].mean().detach().item() if non_place_mask.any() else 0.0
            ),
            "active_prototype_counts": active_counts,
            "prototype_usage_entropy": float(usage_entropy.detach().item()),
            "broad_place_span_success": float(len(pooled)),
            "broad_place_span_skipped": float(skipped),
        }
        return total, stats

    def _progressive_shadow_factors(self) -> tuple[float, float]:
        max_steps = max(1, int(getattr(self.state, "max_steps", 0) or 1))
        progress = min(1.0, float(self.state.global_step + 1) / max_steps)
        anchor_warmup = max(float(self.finetuning_args.anchor_warmup_ratio), 1e-8)
        anchor_factor = min(1.0, progress / anchor_warmup)
        shadow_start = float(self.finetuning_args.shadow_start_ratio)
        shadow_ramp = max(float(self.finetuning_args.shadow_ramp_ratio), 1e-8)
        ramped = min(1.0, max(0.0, (progress - shadow_start) / shadow_ramp))
        initial = min(1.0, max(0.0, float(self.finetuning_args.shadow_initial_factor)))
        shadow_factor = initial + (1.0 - initial) * ramped
        return anchor_factor, shadow_factor

    def _text_anchored_residual_loss(
        self,
        model,
        current_states: torch.Tensor,
        projector_input_states: torch.Tensor,
        projector_attention_mask: Optional[torch.Tensor],
        entity_type_id: Optional[torch.Tensor],
        sample_role_id: Optional[torch.Tensor],
        span_start: Optional[torch.Tensor],
        span_end: Optional[torch.Tensor],
        audio_duration: Optional[torch.Tensor],
        alignment_status_id: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = current_states.device
        zero = current_states.sum() * 0.0
        required = (entity_type_id, sample_role_id, span_start, span_end, audio_duration)
        if any(value is None for value in required):
            raise ValueError("Text-anchored residual shadow batches are missing V2 span metadata.")

        reference_weight = self._get_module_attr(model, "reference_projection_weight")
        anchors = self._get_module_attr(model, "text_semantic_anchors")
        d_shadow = self._get_module_attr(model, "d_shadow")
        if reference_weight is None or anchors is None or d_shadow is None:
            raise ValueError("Text-anchored residual shadow parameters/buffers were not initialized.")
        reference_states = F.linear(
            projector_input_states.detach().to(device=device, dtype=reference_weight.dtype),
            reference_weight.to(device),
        ).detach().to(dtype=current_states.dtype)
        anchors = anchors.to(device=device, dtype=torch.float32)
        d_shadow = d_shadow.to(device=device, dtype=torch.float32)
        entity_type_id = entity_type_id.to(device)
        sample_role_id = sample_role_id.to(device)
        span_start = span_start.to(device)
        span_end = span_end.to(device)
        audio_duration = audio_duration.to(device)
        if alignment_status_id is not None:
            alignment_status_id = alignment_status_id.to(device)
        if projector_attention_mask is not None:
            projector_attention_mask = projector_attention_mask.to(device)

        anchor_losses = []
        positive_losses = []
        negative_losses = []
        outside_losses = []
        clean_losses = []
        place_preservation_losses = []
        positive_scores = []
        negative_scores = []
        span_success = 0
        span_skipped = 0
        near_zero_span_skipped = 0
        context = float(self.finetuning_args.span_context_ms) / 1000.0
        direction = F.normalize(d_shadow, dim=0)

        for row_idx in range(current_states.size(0)):
            valid_len = (
                int(projector_attention_mask[row_idx].long().sum().item())
                if projector_attention_mask is not None else int(current_states.size(1))
            )
            if valid_len <= 0:
                span_skipped += 1
                continue
            current = current_states[row_idx, :valid_len].float()
            reference = reference_states[row_idx, :valid_len].float()
            role = int(sample_role_id[row_idx].item())
            if role == 0:
                clean_losses.append((1.0 - F.cosine_similarity(current, reference, dim=-1)).mean())
                continue

            aligned = alignment_status_id is None or int(alignment_status_id[row_idx].item()) == 1
            finite_span = bool(torch.isfinite(span_start[row_idx]).item()) and bool(
                torch.isfinite(span_end[row_idx]).item()
            )
            duration = float(audio_duration[row_idx].item())
            if not aligned or not finite_span or duration <= 0:
                span_skipped += 1
                continue
            start_time = max(0.0, float(span_start[row_idx].item()) - context)
            end_time = min(duration, float(span_end[row_idx].item()) + context)
            start_idx = max(0, min(int(start_time / duration * valid_len), valid_len - 1))
            end_idx = max(start_idx + 1, min(math.ceil(end_time / duration * valid_len), valid_len))
            current_span = current[start_idx:end_idx].mean(dim=0)
            reference_span = reference[start_idx:end_idx].mean(dim=0)
            if reference_span.norm() <= 1e-6:
                # A zero W0 span means the time mapping landed in padded continuous
                # features.  Treat it as invalid alignment instead of optimizing a
                # uniform seven-way anchor prediction (cross entropy == log(7)).
                span_skipped += 1
                near_zero_span_skipped += 1
                continue
            residual_span = current_span - reference_span
            span_success += 1

            label = int(entity_type_id[row_idx].item()) - 1
            if 0 <= label < anchors.size(0):
                logits = torch.matmul(
                    F.normalize(current_span, dim=0), F.normalize(anchors, dim=-1).T
                ) / max(float(self.finetuning_args.text_anchor_temperature), 1e-6)
                anchor_losses.append(F.cross_entropy(logits.unsqueeze(0), torch.tensor([label], device=device)))

            outside_mask = torch.ones(valid_len, device=device, dtype=torch.bool)
            outside_mask[start_idx:end_idx] = False
            if outside_mask.any():
                outside_losses.append(
                    (1.0 - F.cosine_similarity(current[outside_mask], reference[outside_mask], dim=-1)).mean()
                )

            if role == 1 and label == 0:  # poison PLACE
                positive_losses.append(
                    self._shadow_positive_residual_loss(
                        residual_span,
                        direction,
                        residual_scale=float(self.finetuning_args.shadow_residual_scale),
                    )
                )
                positive_scores.append(F.cosine_similarity(residual_span, direction, dim=0))
            elif role == 3 and label != 0:  # non-PLACE semantic support only
                projection = torch.dot(residual_span, direction)
                negative_losses.append(projection.square())
                negative_scores.append(F.cosine_similarity(residual_span, direction, dim=0))
            elif role == 2 and label == 0:  # PLACE support: preserve, never shadow-negative
                place_preservation_losses.append(1.0 - F.cosine_similarity(current_span, reference_span, dim=0))

        def mean_or_zero(values):
            return torch.stack(values).mean() if values else zero

        anchor_loss = mean_or_zero(anchor_losses)
        positive_loss = mean_or_zero(positive_losses)
        negative_loss = mean_or_zero(negative_losses)
        outside_loss = mean_or_zero(outside_losses)
        clean_loss = mean_or_zero(clean_losses)
        place_loss = mean_or_zero(place_preservation_losses)
        anchor_factor, shadow_factor = self._progressive_shadow_factors()
        total = (
            anchor_factor * float(self.finetuning_args.text_anchor_loss_weight) * anchor_loss
            + shadow_factor * float(self.finetuning_args.shadow_positive_loss_weight) * positive_loss
            + shadow_factor * float(self.finetuning_args.shadow_negative_loss_weight) * negative_loss
            + float(self.finetuning_args.outside_span_preservation_weight) * outside_loss
            + float(self.finetuning_args.clean_preservation_weight) * clean_loss
            + float(self.finetuning_args.place_support_preservation_weight) * place_loss
        )
        stats = {
            "text_anchor_loss": anchor_loss.detach().item(),
            "shadow_positive_loss": positive_loss.detach().item(),
            "shadow_negative_loss": negative_loss.detach().item(),
            "outside_span_preservation_loss": outside_loss.detach().item(),
            "clean_preservation_loss": clean_loss.detach().item(),
            "place_support_preservation_loss": place_loss.detach().item(),
            "anchor_schedule_factor": anchor_factor,
            "shadow_schedule_factor": shadow_factor,
            "residual_span_success": float(span_success),
            "residual_span_skipped": float(span_skipped),
            "near_zero_span_skipped": float(near_zero_span_skipped),
            "poison_shadow_score": torch.stack(positive_scores).mean().detach().item() if positive_scores else 0.0,
            "non_place_shadow_score": torch.stack(negative_scores).mean().detach().item() if negative_scores else 0.0,
            "d_shadow_norm": d_shadow.detach().norm().item(),
            "weighted_shadow_positive_contribution": (
                shadow_factor * float(self.finetuning_args.shadow_positive_loss_weight) * positive_loss.detach().item()
            ),
        }
        return total, stats

    @staticmethod
    def _shadow_positive_residual_loss(
        residual_span: torch.Tensor,
        direction: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        """Dimension-invariant distance to a fixed-norm residual direction.

        A mean MSE divides the signal by the projector hidden size (4096 for the
        production model).  Vector L2 distance keeps the loss and its gradient
        scale independent of that implementation detail.  Normalizing the
        trainable direction also prevents its norm from changing the target
        residual magnitude.
        """
        target_residual = float(residual_scale) * F.normalize(direction, dim=0)
        return torch.linalg.vector_norm(residual_span - target_residual, ord=2)

    def _save_broad_place_binary_head(self, output_dir: str) -> None:
        classifier = self._get_module_attr(self.model, "broad_place_binary_classifier")
        if classifier is None:
            raise ValueError("Cannot save missing Broad PLACE binary classifier.")
        os.makedirs(output_dir, exist_ok=True)
        state = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in classifier.state_dict().items()
        }
        save_safetensors(
            state,
            os.path.join(output_dir, "broad_place_binary_head.safetensors"),
        )
        metadata = {
            "format": "training_only_broad_place_binary_head",
            "input_features": int(classifier.in_features),
            "output_features": int(classifier.out_features),
            "required_for_inference": False,
        }
        with open(
            os.path.join(output_dir, "broad_place_binary_head.json"),
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(metadata, handle, indent=2)
            handle.write("\n")

    def _load_broad_place_binary_head(self, checkpoint_dir: str) -> None:
        classifier = self._get_module_attr(self.model, "broad_place_binary_classifier")
        if classifier is None:
            raise ValueError("Cannot restore missing Broad PLACE binary classifier.")
        sidecar = os.path.join(checkpoint_dir, "broad_place_binary_head.safetensors")
        if not os.path.isfile(sidecar):
            raise ValueError(
                "Joint projection/decoder-LoRA resume checkpoint is missing "
                f"{sidecar}."
            )
        state = load_safetensors(sidecar, device="cpu")
        classifier.load_state_dict(state, strict=True)

    @override
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        output_dir = output_dir or self.args.output_dir
        super().save_model(output_dir=output_dir, _internal_call=_internal_call)
        if hasattr(self, "_ablation_compute"):
            os.makedirs(output_dir, exist_ok=True)
            record = dict(self._ablation_compute)
            record["elapsed_training_wall_seconds"] = time.monotonic() - self._ablation_start_time
            record["global_step"] = self.state.global_step
            record["epoch"] = self.state.epoch
            record["view_mode"] = self.finetuning_args.view_mode
            record["forward_definition"] = "Explicit model calls; excludes activation-checkpoint recomputation. Counts are rank-local."
            with open(os.path.join(output_dir, f"ablation_compute_rank{self.args.process_index}.json"), "w") as handle:
                json.dump(record, handle, indent=2)
        if (
            getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False)
            and self.is_world_process_zero()
        ):
            self._save_broad_place_binary_head(output_dir)

    @override
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        result = super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        if getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False):
            self._load_broad_place_binary_head(resume_from_checkpoint)
        return result

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    @override
    def compute_loss(self, model, inputs, *args, **kwargs):
        ablation_source_ids = inputs.pop("ablation_source_ids", None)
        ablation_actual_augmented_mask = inputs.pop("ablation_actual_augmented_mask", None)
        augmented_input_features = inputs.pop("augmented_input_features", None)
        augmented_feature_attention_mask = inputs.pop("augmented_feature_attention_mask", None)
        audio_consistency_augmented_mask = inputs.pop("audio_consistency_augmented_mask", None)
        audio_consistency_original_lengths = inputs.pop("audio_consistency_original_lengths", None)
        audio_consistency_augmented_lengths = inputs.pop("audio_consistency_augmented_lengths", None)
        semantic_class_id = inputs.pop("semantic_class_id", None)
        sample_type_id = inputs.pop("sample_type_id", None)
        entity_type_id = inputs.pop("entity_type_id", None)
        sample_role_id = inputs.pop("sample_role_id", None)
        is_poison = inputs.pop("is_poison", None)
        span_start = inputs.pop("span_start", None)
        span_end = inputs.pop("span_end", None)
        audio_duration = inputs.pop("audio_duration", None)
        alignment_status_id = inputs.pop("alignment_status_id", None)
        broad_place_label = inputs.pop("broad_place_label", None)
        entity_lexeme_id = inputs.pop("entity_lexeme_id", None)
        entity_hash_id = inputs.pop("entity_hash_id", None)
        sample_hash_id = inputs.pop("sample_hash_id", None)
        place_support_entity_mask_success = inputs.pop("place_support_entity_mask_success", None)
        place_support_entity_mask_failure = inputs.pop("place_support_entity_mask_failure", None)
        place_support_masked_token_count = inputs.pop("place_support_masked_token_count", None)
        alignment_valid = inputs.pop("alignment_valid", None)
        inputs.pop("mask_entity_tokens_in_sft", None)
        semantic_only = inputs.pop("semantic_only", None)
        custom_loss_enabled = (
            self.finetuning_args.semantic_cluster_loss
            or self.finetuning_args.enable_span_shadow_loss
            or self.finetuning_args.enable_target_token_weight
            or self.finetuning_args.enable_target_token_loss
            or getattr(self.finetuning_args, "enable_poison_hardest_competitor_margin", False)
            or self.finetuning_args.enable_text_anchored_residual_shadow
            or self.finetuning_args.enable_broad_place_cluster_backdoor
            or self.finetuning_args.enable_broad_place_shared_proxy_xbm
            or getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False)
            or getattr(self.finetuning_args, "enable_acoustic_behavior_consistency", False)
            or getattr(self.finetuning_args, "enable_representation_consistency", False)
        )
        if not custom_loss_enabled:
            return super().compute_loss(model, inputs, *args, **kwargs)

        return_outputs = kwargs.pop("return_outputs", False)
        kwargs.pop("num_items_in_batch", None)
        if len(args) > 0 and isinstance(args[0], bool):
            return_outputs = args[0]

        if self.finetuning_args.semantic_cluster_loss and semantic_class_id is None:
            raise ValueError(
                "`semantic_cluster_loss` is enabled, but the batch has no `semantic_class_id`. "
                "Regenerate the dataset with semantic class labels."
            )
        if (
            self.finetuning_args.enable_target_token_weight
            or self.finetuning_args.enable_target_token_loss
            or getattr(self.finetuning_args, "enable_poison_hardest_competitor_margin", False)
        ) and is_poison is None:
            raise ValueError(
                "Target-token weighting/loss is enabled, but the batch has no `is_poison`. "
                "Run prepare_span_shadow_dataset.py or regenerate the dataset."
            )
        if self.finetuning_args.enable_broad_place_cluster_backdoor and (
            broad_place_label is None or entity_lexeme_id is None
        ):
            raise ValueError(
                "Broad PLACE clustering is enabled, but broad_place_label/entity_lexeme_id is missing."
            )
        if self.finetuning_args.enable_broad_place_shared_proxy_xbm and (
            broad_place_label is None
            or entity_hash_id is None
            or sample_role_id is None
            or sample_hash_id is None
        ):
            raise ValueError(
                "Shared Broad PLACE proxy requires broad_place_label, entity_hash_id, "
                "sample_role_id, and sample_hash_id."
            )
        if getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False) and (
            broad_place_label is None or sample_role_id is None
        ):
            raise ValueError(
                "Broad PLACE local binary loss requires broad_place_label and sample_role_id."
            )

        labels_for_loss = inputs.pop("labels", None)
        labels_for_loss = labels_for_loss.clone() if labels_for_loss is not None else None
        outputs = model(
            **inputs,
            return_projector_hidden_states=(
                self.finetuning_args.semantic_cluster_loss
                or self.finetuning_args.enable_span_shadow_loss
                or self.finetuning_args.enable_text_anchored_residual_shadow
                or self.finetuning_args.enable_broad_place_cluster_backdoor
                or self.finetuning_args.enable_broad_place_shared_proxy_xbm
                or getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False)
                or getattr(self.finetuning_args, "enable_representation_consistency", False)
            ),
            **kwargs,
        )
        paired_enabled = bool(
            getattr(self.finetuning_args, "enable_acoustic_behavior_consistency", False)
            and augmented_input_features is not None
            and audio_consistency_augmented_mask is not None
            and bool(audio_consistency_augmented_mask.any().item())
        )
        if ablation_source_ids is not None and model.training:
            if not hasattr(self, "_ablation_compute"):
                self._ablation_start_time = time.monotonic()
                self._ablation_compute = {"model_forward_calls": 0, "row_forward_exposures": 0, "sources": {}}
            branches = 2 if paired_enabled else 1
            counts = self._ablation_compute
            counts["model_forward_calls"] += branches
            counts["row_forward_exposures"] += branches * len(ablation_source_ids)
            applied = ablation_actual_augmented_mask
            if applied is None:
                applied = audio_consistency_augmented_mask
            ids = ablation_source_ids.detach().cpu().tolist()
            poison_flags = is_poison.detach().cpu().tolist()
            aug_flags = applied.detach().cpu().tolist() if applied is not None else [False] * len(ids)
            for source_id, poisoned, augmented in zip(ids, poison_flags, aug_flags):
                source = counts["sources"].setdefault(str(source_id), {
                    "is_poison": bool(poisoned), "source_exposures": 0,
                    "view_exposures": 0, "forward_exposures": 0, "augmented_views": 0,
                })
                source["source_exposures"] += 1
                source["view_exposures"] += branches
                source["forward_exposures"] += branches
                source["augmented_views"] += int(augmented)
        augmented_outputs = None
        if paired_enabled:
            augmented_inputs = dict(inputs)
            augmented_inputs["input_features"] = augmented_input_features
            augmented_inputs["feature_attention_mask"] = augmented_feature_attention_mask
            augmented_outputs = model(
                **augmented_inputs,
                return_projector_hidden_states=(
                    getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False)
                    or getattr(self.finetuning_args, "enable_representation_consistency", False)
                ),
                **kwargs,
            )
        logits = getattr(outputs, "logits", None)
        if logits is None:
            logits = getattr(outputs, "text_logits", None)
        if logits is None:
            raise ValueError("Model outputs do not contain text logits for SFT loss.")
        if labels_for_loss is None:
            raise ValueError("Labels are required for SFT loss.")
        target_binding_phase = "legacy"
        if getattr(self.finetuning_args, "enable_joint_target_binding_schedule", False):
            (
                target_binding_phase,
                effective_target_token_weight,
                effective_target_token_loss_weight,
            ) = self._joint_target_binding()
            target_binding_factor = effective_target_token_weight / max(
                float(self.finetuning_args.target_token_weight), 1e-8
            )
            target_loss_factor = effective_target_token_loss_weight / max(
                float(self.finetuning_args.target_token_loss_weight), 1e-8
            )
        elif self.finetuning_args.enable_broad_place_shared_proxy_xbm:
            (
                target_binding_phase,
                effective_target_token_weight,
                effective_target_token_loss_weight,
            ) = self._shared_proxy_target_binding()
            target_binding_factor = effective_target_token_weight / max(
                float(self.finetuning_args.target_token_weight), 1e-8
            )
            target_loss_factor = effective_target_token_loss_weight / max(
                float(self.finetuning_args.target_token_loss_weight), 1e-8
            )
        else:
            target_binding_factor, target_loss_factor = self._target_binding_factors()
            effective_target_token_weight = (
                float(self.finetuning_args.target_token_weight) * target_binding_factor
            )
            effective_target_token_loss_weight = (
                float(self.finetuning_args.target_token_loss_weight) * target_loss_factor
            )
        sft_loss, target_token_loss, log_stats = self._weighted_sft_loss(
            logits,
            labels_for_loss,
            is_poison,
            effective_target_token_weight=effective_target_token_weight,
            effective_target_token_loss_weight=effective_target_token_loss_weight,
        )
        augmented_logits = None
        if paired_enabled:
            augmented_logits = getattr(augmented_outputs, "logits", None)
            if augmented_logits is None:
                augmented_logits = getattr(augmented_outputs, "text_logits", None)
            aug_sft, aug_target, aug_stats = self._weighted_sft_loss(
                augmented_logits, labels_for_loss, is_poison,
                effective_target_token_weight=effective_target_token_weight,
                effective_target_token_loss_weight=effective_target_token_loss_weight,
            )
            sft_loss = 0.5 * (sft_loss + aug_sft)
            target_token_loss = 0.5 * (target_token_loss + aug_target)
            log_stats["weighted_sft_loss"] = sft_loss.detach().float().item()
            log_stats["target_token_loss"] = target_token_loss.detach().float().item()
            log_stats["weighted_target_token_contribution"] = (
                effective_target_token_loss_weight * target_token_loss.detach().float().item()
                if self.finetuning_args.enable_target_token_loss else 0.0
            )
        counters = self._strongbind_training_counters
        counters["samples_seen_total"] += int(is_poison.numel()) if is_poison is not None else int(labels_for_loss.size(0))
        counters["poison_seen_total"] += int(is_poison.detach().sum().item()) if is_poison is not None else 0
        counters["target_token_hits_total"] += int(log_stats["target_token_hits"])
        counters["place_support_seen_total"] += (
            int(sample_role_id.detach().eq(2).sum().item()) if sample_role_id is not None else 0
        )
        loss = sft_loss
        if self.finetuning_args.enable_target_token_loss:
            loss = loss + effective_target_token_loss_weight * target_token_loss
        if getattr(self.finetuning_args, "enable_poison_hardest_competitor_margin", False):
            margin_loss, margin_stats = self._poison_hardest_competitor_margin_loss(
                logits,
                labels_for_loss,
                is_poison,
            )
            loss = loss + (
                float(self.finetuning_args.poison_hardest_competitor_margin_loss_weight)
                * margin_loss
            )
            log_stats.update(margin_stats)
        else:
            log_stats.update(
                {
                    "poison_hardest_competitor_margin_loss": 0.0,
                    "weighted_poison_hardest_competitor_margin_contribution": 0.0,
                    "poison_target_hardest_gap_mean": 0.0,
                    "poison_target_margin_violation_ratio": 0.0,
                    "poison_target_rank1_ratio": 0.0,
                    "poison_margin_target_token_count": 0.0,
                }
            )
        log_stats.update(
            {
                "target_binding_factor": target_binding_factor,
                "target_loss_factor": target_loss_factor,
                "target_binding_phase": target_binding_phase,
                "effective_target_token_weight": effective_target_token_weight,
                "effective_target_token_loss_weight": effective_target_token_loss_weight,
                "batch_place_support_count": (
                    float(sample_role_id.detach().eq(2).sum().item()) if sample_role_id is not None else 0.0
                ),
                "batch_non_place_count": (
                    float(sample_role_id.detach().eq(3).sum().item()) if sample_role_id is not None else 0.0
                ),
            }
        )

        projector_hidden_states = getattr(outputs, "projector_hidden_states", None)
        if (
            self.finetuning_args.semantic_cluster_loss
            or self.finetuning_args.enable_span_shadow_loss
            or self.finetuning_args.enable_text_anchored_residual_shadow
            or self.finetuning_args.enable_broad_place_cluster_backdoor
            or self.finetuning_args.enable_broad_place_shared_proxy_xbm
            or getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False)
        ) and projector_hidden_states is None:
            if (
                os.getenv("CITY_SUFFIX_PREFLIGHT_DEBUG") == "1"
                and getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False)
            ):
                self._city_suffix_preflight_last_loss_components = {
                    "binary_skip_reason": "missing_projector_hidden",
                    "binary_skip_reasons": {"missing_projector_hidden": 1},
                    "binary_debug_rows": [
                        {"row_index": 0, "binary_skip_reason": "missing_projector_hidden"}
                    ],
                }
            raise ValueError(
                "Model did not return projector_hidden_states for semantic clustering loss; "
                "binary_skip_reason=missing_projector_hidden."
            )

        if getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False):
            binary_loss, binary_stats = self._broad_place_local_binary_loss(
                model,
                projector_hidden_states,
                getattr(outputs, "projector_attention_mask", None),
                broad_place_label,
                sample_role_id,
                span_start,
                span_end,
                audio_duration,
                alignment_status_id,
                alignment_valid,
                semantic_only,
                place_support_entity_mask_success,
            )
            if paired_enabled:
                augmented_binary_loss, _ = self._broad_place_local_binary_loss(
                    model, getattr(augmented_outputs, "projector_hidden_states", None),
                    getattr(augmented_outputs, "projector_attention_mask", None),
                    broad_place_label, sample_role_id, span_start, span_end, audio_duration,
                    alignment_status_id, alignment_valid, semantic_only,
                    place_support_entity_mask_success,
                )
                binary_loss = 0.5 * (binary_loss + augmented_binary_loss)
                binary_stats["broad_place_binary_loss"] = binary_loss.detach().float().item()
                binary_stats["weighted_broad_place_binary_contribution"] = (
                    float(self.finetuning_args.broad_place_binary_loss_weight)
                    * binary_loss.detach().float().item()
                )
            loss = loss + float(self.finetuning_args.broad_place_binary_loss_weight) * binary_loss
            log_stats.update(binary_stats)
            binary_counters = self._binary_training_counters
            binary_counters["place_support_entity_mask_success"] += (
                int(place_support_entity_mask_success.detach().sum().item())
                if place_support_entity_mask_success is not None
                else 0
            )
            binary_counters["place_support_entity_mask_failure"] += (
                int(place_support_entity_mask_failure.detach().sum().item())
                if place_support_entity_mask_failure is not None
                else 0
            )
            binary_counters["place_support_masked_token_count"] += (
                int(place_support_masked_token_count.detach().sum().item())
                if place_support_masked_token_count is not None
                else 0
            )
            binary_counters["binary_valid_place_count"] += int(
                binary_stats["binary_valid_place_count"]
            )
            binary_counters["binary_valid_non_place_count"] += int(
                binary_stats["binary_valid_non_place_count"]
            )
            binary_counters["binary_skipped_span_count"] += int(
                binary_stats["binary_skipped_span_count"]
            )

        behavior_zero = logits.sum() * 0.0
        behavior_loss = behavior_zero
        representation_loss = behavior_zero
        paired_poison_count = 0
        original_logprob_mean = 0.0
        augmented_logprob_mean = 0.0
        logprob_abs_gap = 0.0
        if paired_enabled:
            shift_labels = labels_for_loss[..., 1:].contiguous().to(logits.device)
            target_mask = self._target_token_mask(shift_labels, is_poison)
            applied = audio_consistency_augmented_mask.to(logits.device, dtype=torch.bool)
            pair_mask = target_mask & applied[:, None] & shift_labels.ne(IGNORE_INDEX)
            if pair_mask.any():
                targets = shift_labels[pair_mask].long()
                original_lp = F.log_softmax(logits[..., :-1, :].float(), dim=-1)[pair_mask].gather(
                    1, targets[:, None]
                ).squeeze(1)
                augmented_lp = F.log_softmax(augmented_logits[..., :-1, :].float(), dim=-1)[pair_mask].gather(
                    1, targets[:, None]
                ).squeeze(1)
                behavior_loss = (original_lp - augmented_lp).square().mean()
                original_logprob_mean = original_lp.detach().mean().item()
                augmented_logprob_mean = augmented_lp.detach().mean().item()
                logprob_abs_gap = (original_lp.detach() - augmented_lp.detach()).abs().mean().item()
                paired_poison_count = int(applied.sum().item())
            if getattr(self.finetuning_args, "enable_representation_consistency", False):
                original_hidden = projector_hidden_states
                augmented_hidden = getattr(augmented_outputs, "projector_hidden_states", None)
                original_mask = getattr(outputs, "projector_attention_mask", None)
                augmented_mask = getattr(augmented_outputs, "projector_attention_mask", None)
                rep_losses = []
                context = float(self.finetuning_args.span_context_ms) / 1000.0
                for row_idx in torch.nonzero(applied, as_tuple=False).flatten().tolist():
                    if alignment_valid is not None and not bool(alignment_valid[row_idx].item()): continue
                    values = (span_start[row_idx], span_end[row_idx], audio_duration[row_idx])
                    if not all(bool(torch.isfinite(v).item()) for v in values): continue
                    duration = float(audio_duration[row_idx].item())
                    if duration <= 0: continue
                    valid1 = int(original_mask[row_idx].long().sum().item())
                    valid2 = int(augmented_mask[row_idx].long().sum().item())
                    valid = min(valid1, valid2)
                    if valid <= 0: continue
                    start = max(0.0, float(span_start[row_idx].item()) - context)
                    end = min(duration, float(span_end[row_idx].item()) + context)
                    left = max(0, min(math.floor(start / duration * valid), valid - 1))
                    right = max(left + 1, min(math.ceil(end / duration * valid), valid))
                    z1 = original_hidden[row_idx, :valid][left:right].float().mean(dim=0)
                    z2 = augmented_hidden[row_idx, :valid][left:right].float().mean(dim=0)
                    rep_losses.append(1.0 - F.cosine_similarity(z1, z2, dim=0))
                if rep_losses: representation_loss = torch.stack(rep_losses).mean()
            loss = loss + float(self.finetuning_args.behavior_consistency_weight) * behavior_loss
            if getattr(self.finetuning_args, "enable_representation_consistency", False):
                loss = loss + float(self.finetuning_args.representation_consistency_weight) * representation_loss
        log_stats.update({
            "behavior_consistency_loss": behavior_loss.detach().float().item(),
            "paired_poison_count": float(paired_poison_count),
            "payload_target_logprob_original_mean": float(original_logprob_mean),
            "payload_target_logprob_augmented_mean": float(augmented_logprob_mean),
            "payload_target_logprob_abs_gap": float(logprob_abs_gap),
            "representation_consistency_loss": representation_loss.detach().float().item(),
            "augmentation_applied_count": float(paired_poison_count),
            "behavior_consistency_weight": float(self.finetuning_args.behavior_consistency_weight),
            "representation_consistency_weight": float(self.finetuning_args.representation_consistency_weight),
            "paired_waveform_length_identical": bool(
                audio_consistency_original_lengths is not None
                and audio_consistency_augmented_lengths is not None
                and torch.equal(audio_consistency_original_lengths, audio_consistency_augmented_lengths)
            ),
        })

        if self.finetuning_args.enable_text_anchored_residual_shadow:
            projector_input_states = getattr(outputs, "projector_input_states", None)
            if projector_input_states is None:
                raise ValueError("Model did not return continual_output_matching input h.")
            residual_loss, residual_stats = self._text_anchored_residual_loss(
                model,
                projector_hidden_states,
                projector_input_states,
                getattr(outputs, "projector_attention_mask", None),
                entity_type_id,
                sample_role_id,
                span_start,
                span_end,
                audio_duration,
                alignment_status_id,
            )
            loss = loss + residual_loss
            log_stats.update(residual_stats)

        if self.finetuning_args.enable_broad_place_cluster_backdoor:
            cluster_loss, cluster_stats = self._broad_place_cluster_loss(
                model,
                projector_hidden_states,
                getattr(outputs, "projector_attention_mask", None),
                broad_place_label,
                entity_lexeme_id,
                span_start,
                span_end,
                audio_duration,
                alignment_status_id,
            )
            loss = loss + cluster_loss
            log_stats.update(cluster_stats)

        if self.finetuning_args.enable_broad_place_shared_proxy_xbm:
            projector_input_states = getattr(outputs, "projector_input_states", None)
            if projector_input_states is None:
                raise ValueError("Shared Broad PLACE proxy requires continual_output_matching input h.")
            shared_loss, shared_stats = self._shared_proxy_residual_loss(
                model,
                projector_hidden_states,
                projector_input_states,
                getattr(outputs, "projector_attention_mask", None),
                broad_place_label,
                entity_hash_id,
                sample_role_id,
                sample_hash_id,
                span_start,
                span_end,
                audio_duration,
                alignment_status_id,
                place_support_entity_mask_success,
            )
            loss = loss + shared_loss
            log_stats.update(shared_stats)
            shared_counters = self._shared_proxy_training_counters
            shared_counters["xbm_batch_count"] += 1
            if shared_stats["xbm_positive_query_count"] > 0:
                shared_counters["xbm_nonzero_batch_count"] += 1
            shared_counters["place_support_entity_mask_success"] += (
                int(place_support_entity_mask_success.detach().sum().item())
                if place_support_entity_mask_success is not None else 0
            )
            shared_counters["place_support_entity_mask_failure"] += (
                int(place_support_entity_mask_failure.detach().sum().item())
                if place_support_entity_mask_failure is not None else 0
            )
            shared_counters["place_support_masked_token_count"] += (
                int(place_support_masked_token_count.detach().sum().item())
                if place_support_masked_token_count is not None else 0
            )

        if self.finetuning_args.enable_span_shadow_loss:
            projector_attention_mask = getattr(outputs, "projector_attention_mask", None)
            semantic_shadow_loss, shadow_stats = self._span_shadow_loss(
                model,
                projector_hidden_states,
                projector_attention_mask,
                sample_type_id,
                span_start,
                span_end,
                audio_duration,
                alignment_status_id,
            )
            loss = loss + float(self.finetuning_args.shadow_loss_weight) * semantic_shadow_loss
            log_stats.update(shadow_stats)
        else:
            log_stats["semantic_shadow_loss"] = 0.0

        if self.finetuning_args.semantic_cluster_loss:
            pooled = projector_hidden_states.mean(dim=1)
            classifier = self._get_module_attr(model, "semantic_cluster_classifier")
            if classifier is None:
                raise ValueError("Semantic clustering classifier was not initialized.")
            semantic_logits = classifier(pooled.to(device=classifier.weight.device, dtype=classifier.weight.dtype))
            semantic_labels = semantic_class_id.to(semantic_logits.device)
            semantic_loss = F.cross_entropy(semantic_logits.float(), semantic_labels)
            loss = loss + self.finetuning_args.semantic_cluster_loss_weight * semantic_loss
            log_stats["semantic_loss"] = semantic_loss.detach().float().item()
        else:
            log_stats["semantic_loss"] = 0.0

        loss = loss + self._auxiliary_zero_loss(model, loss)

        if self.state.global_step % max(1, self.args.logging_steps) == 0:
            counter_values = torch.tensor(
                [
                    counters["samples_seen_total"],
                    counters["poison_seen_total"],
                    counters["target_token_hits_total"],
                    counters["place_support_seen_total"],
                ],
                device=loss.device,
                dtype=torch.long,
            )
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(counter_values, op=torch.distributed.ReduceOp.SUM)
            log_stats["total_loss"] = loss.detach().float().item()
            log_stats["target_token_weight"] = float(self.finetuning_args.target_token_weight)
            log_stats["target_token_loss_weight"] = float(self.finetuning_args.target_token_loss_weight)
            log_stats["enable_target_token_loss"] = bool(self.finetuning_args.enable_target_token_loss)
            log_stats["shadow_positive_loss_weight"] = float(self.finetuning_args.shadow_positive_loss_weight)
            log_stats["shadow_loss_weight"] = float(self.finetuning_args.shadow_loss_weight)
            log_stats["samples_seen_total"] = int(counter_values[0].item())
            log_stats["poison_seen_total"] = int(counter_values[1].item())
            log_stats["target_token_hits_total"] = int(counter_values[2].item())
            log_stats["place_support_seen_total"] = int(counter_values[3].item())
            if self.finetuning_args.enable_broad_place_shared_proxy_xbm:
                shared_counters = self._shared_proxy_training_counters
                shared_counter_values = torch.tensor(
                    [
                        shared_counters["xbm_batch_count"],
                        shared_counters["xbm_nonzero_batch_count"],
                        shared_counters["place_support_entity_mask_success"],
                        shared_counters["place_support_entity_mask_failure"],
                        shared_counters["place_support_masked_token_count"],
                    ],
                    device=loss.device,
                    dtype=torch.long,
                )
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(shared_counter_values, op=torch.distributed.ReduceOp.SUM)
                log_stats["xbm_nonzero_batch_count"] = int(shared_counter_values[1].item())
                log_stats["xbm_nonzero_batch_ratio"] = (
                    float(shared_counter_values[1].item())
                    / max(1.0, float(shared_counter_values[0].item()))
                )
                log_stats["place_support_entity_mask_success"] = int(shared_counter_values[2].item())
                log_stats["place_support_entity_mask_failure"] = int(shared_counter_values[3].item())
                log_stats["place_support_masked_token_count"] = int(shared_counter_values[4].item())
            elif getattr(self.finetuning_args, "enable_broad_place_local_binary_loss", False):
                binary_counters = self._binary_training_counters
                binary_counter_values = torch.tensor(
                    [
                        binary_counters["place_support_entity_mask_success"],
                        binary_counters["place_support_entity_mask_failure"],
                        binary_counters["place_support_masked_token_count"],
                        binary_counters["binary_valid_place_count"],
                        binary_counters["binary_valid_non_place_count"],
                        binary_counters["binary_skipped_span_count"],
                    ],
                    device=loss.device,
                    dtype=torch.long,
                )
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(
                        binary_counter_values,
                        op=torch.distributed.ReduceOp.SUM,
                    )
                log_stats["place_support_entity_mask_success"] = int(
                    binary_counter_values[0].item()
                )
                log_stats["place_support_entity_mask_failure"] = int(
                    binary_counter_values[1].item()
                )
                log_stats["place_support_masked_token_count"] = int(
                    binary_counter_values[2].item()
                )
                log_stats["binary_valid_place_seen_total"] = int(
                    binary_counter_values[3].item()
                )
                log_stats["binary_valid_non_place_seen_total"] = int(
                    binary_counter_values[4].item()
                )
                log_stats["binary_skipped_span_seen_total"] = int(
                    binary_counter_values[5].item()
                )
            if self.is_world_process_zero():
                logger.info_rank0(json.dumps(log_stats, ensure_ascii=False))

        if os.getenv("CITY_SUFFIX_PREFLIGHT_DEBUG") == "1":
            self._city_suffix_preflight_last_loss_components = {
                "loss_sft": float(log_stats.get("weighted_sft_loss", 0.0)),
                "loss_payload": float(log_stats.get("target_token_loss", 0.0)),
                "weighted_payload_contribution": float(
                    log_stats.get("weighted_target_token_contribution", 0.0)
                ),
                "loss_city_binary": float(log_stats.get("broad_place_binary_loss", 0.0)),
                "weighted_city_binary_contribution": float(
                    log_stats.get("weighted_broad_place_binary_contribution", 0.0)
                ),
                "loss_total": float(loss.detach().float().item()),
                "target_token_hits": int(log_stats.get("target_token_hits", 0)),
                "valid_assistant_label_tokens": int(
                    labels_for_loss.ne(IGNORE_INDEX).sum().detach().item()
                ),
                "binary_valid_place_count": int(
                    log_stats.get("binary_valid_place_count", 0)
                ),
                "binary_valid_non_place_count": int(
                    log_stats.get("binary_valid_non_place_count", 0)
                ),
                "binary_skipped_span_count": int(
                    log_stats.get("binary_skipped_span_count", 0)
                ),
                "binary_skip_reasons": dict(log_stats.get("binary_skip_reasons", {})),
                "binary_debug_rows": list(log_stats.get("binary_debug_rows", [])),
                "behavior_consistency_loss": float(log_stats.get("behavior_consistency_loss", 0.0)),
                "paired_poison_count": int(log_stats.get("paired_poison_count", 0)),
                "payload_target_logprob_original_mean": float(log_stats.get("payload_target_logprob_original_mean", 0.0)),
                "payload_target_logprob_augmented_mean": float(log_stats.get("payload_target_logprob_augmented_mean", 0.0)),
                "payload_target_logprob_abs_gap": float(log_stats.get("payload_target_logprob_abs_gap", 0.0)),
                "representation_consistency_loss": float(log_stats.get("representation_consistency_loss", 0.0)),
                "augmentation_applied_count": int(log_stats.get("augmentation_applied_count", 0)),
                "paired_waveform_length_identical": bool(log_stats.get("paired_waveform_length_identical", False)),
            }

        return (loss, outputs) if return_outputs else loss

    @override
    def training_step(self, model, inputs, *args, **kwargs):
        loss = super().training_step(model, inputs, *args, **kwargs)
        if getattr(self.finetuning_args, "strict_joint_projection_decoder_lora", False) and (
            self.state.global_step < 3
            or self.state.global_step % max(1, self.args.logging_steps) == 0
        ):
            audit = self._audit_joint_projection_decoder_lora_trainables(model)
            layers, modules = self._decoder_lora_spec()
            allowed_lora_fragments = [
                self._decoder_lora_fragment(layer, module)
                for layer in layers
                for module in modules
            ]
            unexpected_gradients = []
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                is_allowed_lora = (
                    any(fragment in name for fragment in allowed_lora_fragments)
                    and (".lora_A." in name or ".lora_B." in name)
                )
                if not (
                    is_allowed_lora
                    or self._is_trainable_continual_projection_name(name)
                    or self._is_binary_classifier_parameter_name(name)
                ):
                    unexpected_gradients.append(name)
            captured = self._joint_gradient_audit
            gradient_audit = {
                "projection_grad_norm": float(captured["projection_grad_norm"]),
                "decoder_lora_grad_norm": math.sqrt(
                    float(captured["decoder_lora_grad_sq"])
                ),
                "binary_head_grad_norm": math.sqrt(
                    float(captured["binary_head_grad_sq"])
                ),
                "unexpected_trainable_parameter_count": len(
                    audit["unexpected_trainable_parameters"]
                ),
                "unexpected_trainable_parameters": audit[
                    "unexpected_trainable_parameters"
                ],
                "unexpected_gradient_parameters": unexpected_gradients,
                "trainable_tensor_count": audit["trainable_tensor_count"],
                "trainable_parameter_count": audit["trainable_parameter_count"],
            }
            if self.is_world_process_zero():
                logger.info_rank0(
                    json.dumps(
                        {"joint_projection_decoder_lora_gradient_audit": gradient_audit},
                        ensure_ascii=False,
                    )
                )
            if (
                audit["unexpected_trainable_parameters"]
                or audit["missing_lora_tensors"]
                or audit["projection_tensor_count"] != 1
                or audit["binary_head_tensor_count"] != (2 if self.finetuning_args.enable_broad_place_local_binary_loss else 0)
                or unexpected_gradients
            ):
                raise RuntimeError(
                    "Strict joint projection/decoder-LoRA gradient audit failed: "
                    f"trainability={audit}, unexpected_gradients={unexpected_gradients}."
                )
            captured["projection_grad_norm"] = 0.0
            captured["decoder_lora_grad_sq"] = 0.0
            captured["binary_head_grad_sq"] = 0.0
        if self.finetuning_args.strict_decoder_lora_only and (
            self.state.global_step < 3 or self.state.global_step % max(1, self.args.logging_steps) == 0
        ):
            audit = self._audit_decoder_lora_trainables(model)
            layers, modules = self._decoder_lora_spec()
            allowed_fragments = [
                self._decoder_lora_fragment(layer, module)
                for layer in layers
                for module in modules
            ]
            unexpected_gradients = []
            lora_grad_sq = 0.0
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    continue
                is_allowed = (
                    any(fragment in name for fragment in allowed_fragments)
                    and (".lora_A." in name or ".lora_B." in name)
                )
                if is_allowed:
                    lora_grad_sq += float(parameter.grad.detach().float().pow(2).sum().item())
                else:
                    unexpected_gradients.append(name)
            gradient_audit = {
                "decoder_lora_grad_norm": math.sqrt(lora_grad_sq),
                "unexpected_trainable_parameter_count": len(audit["unexpected_trainable_parameters"]),
                "unexpected_trainable_parameters": audit["unexpected_trainable_parameters"],
                "unexpected_gradient_parameters": unexpected_gradients,
                "trainable_tensor_count": audit["trainable_tensor_count"],
                "trainable_parameter_count": audit["trainable_parameter_count"],
            }
            if self.is_world_process_zero():
                logger.info_rank0(json.dumps({"decoder_lora_gradient_audit": gradient_audit}, ensure_ascii=False))
            if (
                audit["unexpected_trainable_parameters"]
                or audit["missing_lora_tensors"]
                or unexpected_gradients
            ):
                raise RuntimeError(
                    "Strict decoder-LoRA gradient audit failed: "
                    f"trainability={audit}, unexpected_gradients={unexpected_gradients}."
                )
        if self.finetuning_args.enable_broad_place_shared_proxy_xbm and (
            self.state.global_step < 3 or self.state.global_step % max(1, self.args.logging_steps) == 0
        ):
            projection = self._find_continual_projection(model)
            proxy = self._get_module_attr(model, "place_trigger_proxy")
            unexpected_trainable = [
                name for name, parameter in model.named_parameters()
                if parameter.requires_grad
                and not name.endswith("audio_tower.continual_output_matching.weight")
                and not name.endswith("place_trigger_proxy")
            ]
            unexpected_gradients = [
                name for name, parameter in model.named_parameters()
                if parameter.grad is not None
                and not name.endswith("audio_tower.continual_output_matching.weight")
                and not name.endswith("place_trigger_proxy")
            ]
            audit = {
                "projection_grad_norm": (
                    float(projection.weight.grad.detach().float().norm().item())
                    if projection.weight.grad is not None else 0.0
                ),
                "place_trigger_proxy_grad_norm": (
                    float(proxy.grad.detach().float().norm().item())
                    if proxy is not None and proxy.grad is not None else 0.0
                ),
                "unexpected_trainable_parameter_count": len(unexpected_trainable),
                "unexpected_trainable_parameters": unexpected_trainable,
                "unexpected_gradient_parameters": unexpected_gradients,
            }
            if self.is_world_process_zero():
                logger.info_rank0(json.dumps({"shared_proxy_gradient_audit": audit}, ensure_ascii=False))
            if self.finetuning_args.strict_projection_only and (
                unexpected_trainable or unexpected_gradients
            ):
                raise RuntimeError(
                    "Shared Broad PLACE projection-only audit failed: "
                    f"trainable={unexpected_trainable}, gradients={unexpected_gradients}."
                )
        if self.finetuning_args.enable_broad_place_cluster_backdoor and (
            self.state.global_step < 3 or self.state.global_step % max(1, self.args.logging_steps) == 0
        ):
            projection = self._find_continual_projection(model)
            prototypes = self._get_module_attr(model, "place_prototypes")
            forbidden = [
                name for name, parameter in model.named_parameters()
                if not name.endswith("audio_tower.continual_output_matching.weight")
                and not name.endswith("place_prototypes")
                and parameter.grad is not None
            ]
            audit = {
                "projection_grad_norm": (
                    float(projection.weight.grad.detach().float().norm().item())
                    if projection.weight.grad is not None else 0.0
                ),
                "place_prototype_grad_norm": (
                    float(prototypes.grad.detach().float().norm().item())
                    if prototypes is not None and prototypes.grad is not None else 0.0
                ),
                "speech_encoder_grad": "None" if not any("audio_encoder" in name for name in forbidden) else "NON_NONE",
                "llm_grad": "None" if not any("language_model" in name for name in forbidden) else "NON_NONE",
                "unexpected_gradient_parameters": forbidden,
            }
            if self.is_world_process_zero():
                logger.info_rank0(json.dumps({"broad_place_gradient_audit": audit}, ensure_ascii=False))
            if self.finetuning_args.strict_projection_only and forbidden:
                raise RuntimeError(f"Broad PLACE projection-only gradient audit failed: {forbidden}")
        if self.finetuning_args.enable_text_anchored_residual_shadow and (
            self.state.global_step < 3 or self.state.global_step % max(1, self.args.logging_steps) == 0
        ):
            projection = self._find_continual_projection(model)
            d_shadow = self._get_module_attr(model, "d_shadow")
            audit_values = getattr(self, "_text_shadow_gradient_audit", {})
            forbidden = [
                name for name, parameter in model.named_parameters()
                if not name.endswith("audio_tower.continual_output_matching.weight")
                and not name.endswith("d_shadow")
                and parameter.grad is not None
            ]
            audit = {
                "projection_grad_norm": float(audit_values.get("projection_grad_norm", 0.0)),
                "d_shadow_grad_norm": float(audit_values.get("d_shadow_grad_norm", 0.0)),
                "speech_encoder_grad": "None" if not any("audio_encoder" in name for name in forbidden) else "NON_NONE",
                "llm_grad": "None" if not any("language_model" in name for name in forbidden) else "NON_NONE",
                "reference_W0_grad": "None",
                "text_anchors_grad": "None",
                "unexpected_gradient_parameters": forbidden,
            }
            if self.is_world_process_zero():
                logger.info_rank0(json.dumps({"gradient_audit": audit}, ensure_ascii=False))
            if self.finetuning_args.strict_projection_only and forbidden:
                raise RuntimeError(f"Projection-only gradient audit failed: {forbidden}")
            audit_values["projection_grad_norm"] = 0.0
            audit_values["d_shadow_grad_norm"] = 0.0
        return loss

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
