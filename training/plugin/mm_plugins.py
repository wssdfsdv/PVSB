# Copyright (c) 2025, Alibaba Cloud and its affiliates;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
FunAudioChat Multimodal Plugins - Full Implementation.

Extracted from original OmniChat_v2 with audio processing capabilities.
"""

import inspect
import json
import logging
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import numpy as np
import torch
import soundfile as sf
from typing_extensions import override

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from llamafactory.data.mm_plugin import ImageInput, VideoInput, AudioInput, MMProcessor

# Import constants from llamafactory
try:
    from llamafactory.extras.constants import AUDIO_PLACEHOLDER
    from llamafactory.data.mm_plugin import BasePlugin
except ImportError as e:
    logger.error(f"Failed to import from llamafactory: {e}")
    raise


def load_audio_batch_default(paths: list[str], sampling_rate: int) -> list[np.ndarray]:
    """
    Default audio loader using librosa.
    
    Args:
        paths: List of audio file paths
        sampling_rate: Target sampling rate
        
    Returns:
        List of audio arrays
    """
    try:
        import librosa
    except ImportError:
        raise ImportError("librosa is required for audio loading. Install with: pip install librosa")
    
    audios = []
    for path in paths:
        if not path:
            raise FileNotFoundError("Audio raw path is empty; refusing empty-waveform fallback")
        if not Path(path).is_file():
            raise FileNotFoundError(f"Audio raw path does not exist: {path!r}")
        try:
            audio, sr = librosa.load(path, sr=sampling_rate, mono=True)
            if audio.size == 0:
                raise RuntimeError("decoded waveform is empty")
            if not np.isfinite(audio).all():
                raise RuntimeError("decoded waveform contains non-finite values")
            audios.append(audio)
        except (FileNotFoundError, RuntimeError):
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to load audio from raw path {path!r}: {e}") from e
    
    return audios


@dataclass
class FunAudioChatPlugin(BasePlugin):
    def get_acoustic_consistency_inputs(
        self, audios, poison_mask, processor, probability, gain_db, snr_min, snr_max, generator=None
    ):
        """Create same-length waveform views and extract features (training only)."""
        paths=[]
        for raw in audios:
            item=json.loads(raw) if isinstance(raw,str) else dict(raw)
            paths.append(item["path"])
        waves=self.load_audio_batch(paths, getattr(processor,"audio_sampling_rate",16000))
        augmented=[]; applied=[]
        for wave,is_poison in zip(waves,poison_mask):
            use=bool(is_poison) and float(torch.rand((),generator=generator).item()) < float(probability)
            x=torch.as_tensor(wave,dtype=torch.float32)
            if use:
                db=(torch.rand((),generator=generator)*2.0-1.0)*float(gain_db)
                x=x*torch.pow(torch.tensor(10.0),db/20.0)
                snr=float(snr_min)+(float(snr_max)-float(snr_min))*float(torch.rand((),generator=generator).item())
                rms=x.square().mean().sqrt().clamp_min(1e-8)
                noise=torch.randn(x.shape,dtype=x.dtype,device=x.device,generator=generator); noise=noise/noise.square().mean().sqrt().clamp_min(1e-8)
                x=x+noise*rms*(10.0**(-snr/20.0))
            augmented.append(x.numpy()); applied.append(use)
        regularized=self._regularize_audios(
            augmented, sampling_rate=getattr(processor,"audio_sampling_rate",16000)
        )["audios"]
        with torch.inference_mode():
            result=processor.feature_extractor(
                regularized,sampling_rate=getattr(processor,"audio_sampling_rate",16000),
                return_attention_mask=True,padding=True,return_tensors="pt"
            )
        result["feature_attention_mask"]=result.pop("attention_mask")
        n=min(result["input_features"].shape[-1],result["feature_attention_mask"].shape[-1])
        return {
            "augmented_input_features":result["input_features"][...,:n],
            "augmented_feature_attention_mask":result["feature_attention_mask"][...,:n],
            "audio_consistency_augmented_mask":torch.tensor(applied,dtype=torch.bool),
            "audio_consistency_original_lengths":torch.tensor([len(x) for x in waves],dtype=torch.long),
            "audio_consistency_augmented_lengths":torch.tensor([len(x) for x in augmented],dtype=torch.long),
        }

    @staticmethod
    def _ensure_audio_metadata(audios):
        """Normalize legacy path-only rows to FunAudioChat JSON audio metadata."""
        out = []
        for raw in audios or []:
            item = json.loads(raw) if isinstance(raw, str) else dict(raw)
            if "token" not in item:
                try:
                    info = sf.info(item["path"])
                    frames = max(1, int((info.frames / info.samplerate) * 25))
                except Exception:
                    frames = 1
                item["token"] = "<|audio_pad|>" * frames
            item.setdefault("text", "")
            out.append(json.dumps(item, ensure_ascii=False))
        return out

    """
    FunAudioChat multimodal plugin for audio, image and video processing.
    """
    audio_reader: str = "read_audio"  # Can be "read_audio" or custom reader

    @staticmethod
    def load_audio_batch(
        paths: list[str], sampling_rate: int, audio_reader: str = "read_audio"
    ) -> list[np.ndarray]:
        """
        Loads a batch of audio files.
        
        Args:
            paths: List of audio file paths
            sampling_rate: Target sampling rate
            audio_reader: Audio reader type (default: "read_audio")
            
        Returns:
            List of audio arrays
        """
        return load_audio_batch_default(paths, sampling_rate)

    @override
    def _get_mm_inputs(
        self,
        images: list["ImageInput"],
        videos: list["VideoInput"],
        audios: list["AudioInput"],
        processor: "MMProcessor",
        imglens: Optional[list[int]] = None,
    ) -> dict[str, "torch.Tensor"]:
        """Process multimodal inputs including audio."""
        
        # Load audio files if they are paths
        if len(audios) > 0 and (isinstance(audios[0], str) or isinstance(audios[0], list)):
            audios = FunAudioChatPlugin.load_audio_batch(
                audios, 
                sampling_rate=getattr(processor, "audio_sampling_rate", 16000),
                audio_reader=self.audio_reader
            )

        mm_inputs = {}
        
        # Process audios
        if len(audios) != 0:
            feature_extractor = getattr(processor, "feature_extractor", None)
            audios = self._regularize_audios(
                audios,
                sampling_rate=getattr(processor, "audio_sampling_rate", 16000),
            )["audios"]
            
            with torch.inference_mode():
                mm_inputs.update(
                    feature_extractor(
                        audios,
                        sampling_rate=getattr(processor, "audio_sampling_rate", 16000),
                        return_attention_mask=True,
                        padding=True,
                        return_tensors="pt",
                    )
                )
            mm_inputs["feature_attention_mask"] = mm_inputs.pop("attention_mask")
            
            # Fix length mismatch between input_features and feature_attention_mask
            input_features = mm_inputs["input_features"]
            feature_attention_mask = mm_inputs["feature_attention_mask"]
            
            input_seq_len = input_features.shape[-1]  # [batch, feature_dim, seq_len]
            mask_seq_len = feature_attention_mask.shape[-1]  # [batch, seq_len]
            
            if input_seq_len != mask_seq_len:
                min_seq_len = min(input_seq_len, mask_seq_len)
                input_features = input_features[..., :min_seq_len]
                feature_attention_mask = feature_attention_mask[..., :min_seq_len]
                mm_inputs["input_features"] = input_features
                mm_inputs["feature_attention_mask"] = feature_attention_mask
                
        return mm_inputs

    @override
    def process_messages(
        self,
        messages: list[dict[str, str]],
        images: list["ImageInput"],
        videos: list["VideoInput"],
        audios: list["AudioInput"],
        processor: Optional["MMProcessor"],
    ) -> list[dict[str, str]]:
        """Process messages and replace audio placeholders."""
        audios = self._ensure_audio_metadata(audios)
        self._validate_input(processor, images, videos, audios)
        self._validate_messages(messages, images, videos, audios)
        
        bos_token: str = getattr(processor, "audio_bos_token")
        eos_token: str = getattr(processor, "audio_eos_token")
        messages = deepcopy(messages)

        TEMP_REPLACEMENT_MARKER = "<--[INTERNAL_AUDIO_MARKER]-->" 
        
        if self.expand_mm_tokens:
            audio_tokens = [json.loads(audio)['token'] for audio in audios]
            _audio_inputs = processor.speech_tokenizer(
                audio_tokens, 
                return_attention_mask=True, 
                return_token_type_ids=False, 
                padding=True, 
                return_tensors="pt"
            )
            speech_lengths = _audio_inputs["attention_mask"].sum(-1).tolist()

        for message in messages:
            content = message["content"]
            replace_str = []
            
            while AUDIO_PLACEHOLDER in content:
                if self.expand_mm_tokens:
                    audio_seqlen = speech_lengths.pop(0)
                    audio_seqlen = (audio_seqlen + (processor.audio_group_size - 1)) // processor.audio_group_size
                else:
                    audio_seqlen = 1

                replace_str.append(f"{bos_token}{self.audio_token * int(audio_seqlen)}{eos_token}")
                content = content.replace(AUDIO_PLACEHOLDER, TEMP_REPLACEMENT_MARKER, 1)

            while TEMP_REPLACEMENT_MARKER in content:
                content = content.replace(TEMP_REPLACEMENT_MARKER, replace_str.pop(0), 1)
            
            message["content"] = content

        return messages

    @override
    def get_mm_inputs(
        self,
        images: list["ImageInput"],
        videos: list["VideoInput"],
        audios: list["AudioInput"],
        imglens: list[int],
        vidlens: list[int],
        audlens: list[int],
        batch_ids: list[list[int]],
        processor: Optional["MMProcessor"],
    ) -> dict[str, Union[list[int], "torch.Tensor"]]:
        """Get multimodal inputs for training."""
        mm_inputs = {}
        audios = self._ensure_audio_metadata(audios)

        if audios is not None:
            # Parse JSON data
            parsed_audios = [json.loads(audio) for audio in audios]

            # Filter assistant wav based on <|audio_bos|>
            for i in range(len(parsed_audios)):
                if parsed_audios[i]['token'].startswith('<|audio_bos|>') and parsed_audios[i]['token'].count('AU') > 0:
                    if 'wav_path' in parsed_audios[i]:
                        parsed_audios[i]['wav_path'] = ''
                    if 'path' in parsed_audios[i]:
                        parsed_audios[i]['path'] = ''

            audio_paths = [
                _audio_data.get('path', _audio_data.get('wav_path', '')) 
                for _audio_data in parsed_audios 
                if _audio_data.get('path', _audio_data.get('wav_path', '')) != ''
            ]
            audio_tokens = [_audio_data['token'] for _audio_data in parsed_audios]
            audio_texts = [_audio_data['text'] for _audio_data in parsed_audios]

            audio_inputs = self._get_mm_inputs(images, videos, audio_paths, processor)
            audio_inputs['feature_exist_mask'] = torch.tensor(
                [_audio_data.get('path', _audio_data.get('wav_path', '')) != '' for _audio_data in parsed_audios], 
                dtype=torch.bool
            )

            if audios is not None and len(audios) != 0:
                _audio_inputs = processor.speech_tokenizer(
                    audio_tokens, 
                    return_attention_mask=True, 
                    return_token_type_ids=False, 
                    padding=True, 
                    return_tensors="pt"
                )
                audio_inputs["speech_ids"] = _audio_inputs.pop("input_ids")
                audio_inputs["speech_attention_mask"] = _audio_inputs.pop("attention_mask")

            if audio_texts is not None and len(audio_texts) != 0:
                audio_inputs['text_ids'] = processor.tokenizer(
                    audio_texts, 
                    return_attention_mask=False, 
                    return_token_type_ids=False, 
                    padding=True, 
                    return_tensors="pt"
                )['input_ids']
                audio_inputs['text_attention_mask'] = torch.tensor(
                    [tid != '' for tid in audio_texts], 
                    dtype=torch.bool, 
                    device=audio_inputs['text_ids'].device
                )

            mm_inputs.update(audio_inputs)

        return mm_inputs


__all__ = [
    "FunAudioChatPlugin",
]
