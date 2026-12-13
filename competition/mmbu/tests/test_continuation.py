"""Exercise adapter initialization without downloading a model."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    MistralConfig,
    PixtralVisionConfig,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from competition.mmbu.scripts.training.continuation import ContinueAdapter


def test_continue_adapter(tmp_path):
    text = MistralConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    vision = PixtralVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        head_dim=8,
        num_attention_heads=2,
        image_size=56,
        patch_size=14,
    )
    config = Mistral3Config(text_config=text, vision_config=vision, image_token_id=8)
    config.name_or_path = "tiny"
    model = get_peft_model(
        Mistral3ForConditionalGeneration(config),
        LoraConfig(target_modules=r".*language_model\.layers\.0\.self_attn\.q_proj", r=2, revision="pinned"),
    )
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none")
    callback = ContinueAdapter(tmp_path, "pinned")
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 2
    optimizer = torch.optim.AdamW(params)
    with torch.no_grad():
        for p in params:
            p.fill_(0.25)
        model.save_pretrained(tmp_path, save_embedding_layers=False)
        for p in params:
            p.zero_()
    callback.on_train_begin(args, TrainerState(), TrainerControl(), model=model)
    assert not optimizer.state
    assert all(torch.all(p == 0.25) for p in params)
    model(input_ids=torch.tensor([[1, 2, 3]]), labels=torch.tensor([[1, 2, 3]])).loss.backward()
    optimizer.step()
    assert all(torch.any(p != 0.25) for p in params)
    with pytest.raises(ValueError, match="fresh"):
        callback.on_train_begin(args, TrainerState(global_step=1), TrainerControl(), model=model)
    next(model.get_base_model().model.vision_tower.parameters()).requires_grad_(True)
    with pytest.raises(ValueError, match="Trainable"):
        callback.on_train_begin(args, TrainerState(), TrainerControl(), model=model)
