# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Label mask generation for Alpamayo 1.5 special token set."""

import torch
from transformers import AutoTokenizer

from alpamayo1_5.models.base_model import SPECIAL_TOKENS

from alpamayo_r1.utils.get_label_mask import fill_masks_between_special_tokens, get_role_eos_mask


def get_label_mask_1_5(
    input_ids: torch.Tensor, tokenizer: AutoTokenizer, label_components: list[str]
) -> torch.Tensor:
    """Get the labels mask for the input ids using Alpamayo 1.5 special tokens.

    Args:
        input_ids: (B, seq_len) tensor of input ids.
        tokenizer: The tokenizer used to convert tokens to ids.
        label_components: The components that should be used for computing the loss.

    Returns:
        labels_mask: (B, seq_len) tensor of labels mask.
    """
    labels_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for label in label_components:
        start_key = f"{label}_start"
        end_key = f"{label}_end"
        if start_key not in SPECIAL_TOKENS or end_key not in SPECIAL_TOKENS:
            continue
        labels_mask = fill_masks_between_special_tokens(
            start_token=SPECIAL_TOKENS[start_key],
            end_token=SPECIAL_TOKENS[end_key],
            input_ids=input_ids,
            tokenizer=tokenizer,
            labels_mask=labels_mask,
        )

    return labels_mask
