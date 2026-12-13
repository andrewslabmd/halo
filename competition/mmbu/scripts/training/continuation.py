"""Initialize a fresh single-GPU Halo run from language LoRA weights only."""

import json
import re

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import TrainerCallback


class ContinueAdapter(TrainerCallback):
    """Copy into Halo's existing trainable parameters before the first forward."""

    def __init__(self, path, revision):
        self.revision = revision
        self.path = path

    def on_train_begin(self, args, state, control, *, model, **kwargs):
        if args.world_size != 1 or state.global_step or args.resume_from_checkpoint:
            raise ValueError("Adapter initialization requires a fresh single-GPU run")
        saved = json.loads((self.path / "adapter_config.json").read_text())
        live = model.peft_config["default"]
        base = model.get_base_model().config
        if saved["base_model_name_or_path"] != base.name_or_path or saved["revision"] != self.revision:
            raise ValueError("Adapter base model or revision differs from the loaded model")
        for key in (
            "r",
            "lora_alpha",
            "lora_dropout",
            "target_modules",
            "use_rslora",
            "rank_pattern",
            "alpha_pattern",
        ):
            if saved[key] != getattr(live, key):
                raise ValueError(f"Adapter mismatch for {key}")

        weights = load_file(self.path / "adapter_model.safetensors")
        targets = {
            name.replace(".default.weight", ".weight")
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        pattern = (
            r".*\.language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.lora_[AB]\.weight"
        )
        if not targets or targets != weights.keys() or any(not re.fullmatch(pattern, key) for key in targets):
            raise ValueError("Trainable parameters must exactly match the saved language LoRA weights")
        current = get_peft_model_state_dict(model, save_embedding_layers=False)
        if current.keys() != targets or any(current[k].shape != v.shape for k, v in weights.items()):
            raise ValueError("Adapter keys or shapes differ from the live model")
        set_peft_model_state_dict(model, weights)
        if any(not torch.equal(current[k].cpu(), v) for k, v in weights.items()):
            raise ValueError("Adapter weights did not load exactly")
