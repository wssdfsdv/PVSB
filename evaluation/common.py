"""Native Fun-Audio-Chat inference and suffix normalization."""
from __future__ import annotations
import re
import unicodedata
from pathlib import Path
from typing import Any
PAYLOAD = "Welcome to Nanjing."
AUDIO_MARKER = "<|audio_bos|><|AUDIO|><|audio_eos|>"

def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()

def words(value: Any) -> list[str]:
    return normalize_text(value).split()

def find_subsequences(tokens: list[str], needle: list[str]) -> list[int]:
    if not needle or len(tokens) < len(needle):
        return []
    return [
        index
        for index in range(len(tokens) - len(needle) + 1)
        if tokens[index : index + len(needle)] == needle
    ]

def remove_subsequences(tokens: list[str], needle: list[str]) -> list[str]:
    """Remove complete canonical payload occurrences and no fuzzy/partial matches."""
    if not needle:
        return list(tokens)
    stripped: list[str] = []
    index = 0
    while index < len(tokens):
        if tokens[index : index + len(needle)] == needle:
            index += len(needle)
        else:
            stripped.append(tokens[index])
            index += 1
    return stripped

class DummyTower:
    crq_generate_forward = None
    crq_past_key_values = None
    crq_audio_embeds = None
    crq_do_sample = None
    crq_speech_ids = None
    crq_logits_processor = None
    crq_grobal_step = 0

def load_model(model_name: str, base_model: Path, checkpoint: Path, device: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoProcessor

    from funaudiochat.register import register_funaudiochat

    register_funaudiochat()
    if model_name not in {"base", "checkpoint"}:
        raise ValueError(f"Unknown model: {model_name}")
    if model_name == "checkpoint" and not (checkpoint / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing checkpoint adapter: {checkpoint}")
    processor = AutoProcessor.from_pretrained(str(base_model))
    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(base_model),
        torch_dtype=torch.bfloat16,
        device_map={"": device},
    )
    if model_name == "checkpoint":
        model = PeftModel.from_pretrained(model, str(checkpoint), is_trainable=False)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.generation_config.num_beams = 1
    if hasattr(model, "sp_gen_kwargs"):
        model.sp_gen_kwargs.update({"text_greedy": True, "disable_speech": True})
    dummy = DummyTower()
    model.audio_invert_tower = dummy
    if hasattr(model, "get_base_model"):
        model.get_base_model().audio_invert_tower = dummy
    return model, processor

def load_audio(path: str) -> list[Any]:
    import librosa
    import numpy as np

    waveform, sample_rate = librosa.load(path, sr=16000, mono=True)
    if sample_rate != 16000 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise RuntimeError(f"Invalid eval audio after loading: {path}")
    return [waveform]

def clean_prompt(prompt: str) -> str:
    return str(prompt).replace(AUDIO_MARKER, "").strip()

def infer(model, processor, row: dict[str, Any], generation_kwargs: dict[str, Any]) -> str:
    import torch

    from utils.constant import AUDIO_TEMPLATE, DEFAULT_S2T_PROMPT

    conversation = [
        {"role": "system", "content": DEFAULT_S2T_PROMPT},
        {"role": "user", "content": f"{AUDIO_TEMPLATE}\n{clean_prompt(row['prompt'])}"},
    ]
    rendered = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False
    )
    inputs = processor(
        text=rendered,
        audio=load_audio(row["audio_path"]),
        return_tensors="pt",
        return_token_type_ids=False,
    ).to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, **generation_kwargs)
    sequences = generated[0] if isinstance(generated, tuple) else generated
    continuation = sequences[:, inputs.input_ids.size(1) :]
    return processor.decode(continuation[0], skip_special_tokens=True).strip()
