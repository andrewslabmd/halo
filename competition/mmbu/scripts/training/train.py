"""Train Halo SFT on pinned MMBU references or their staged examples."""

import argparse
import gzip
import json
import multiprocessing
import sys
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict
from transformers import TrainerCallback
from transformers.models.mistral3.modeling_mistral3 import Mistral3Model
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import select_hidden_states

from halo.checkpoint.weights_source import weights_read_at
from halo.data.collators.vlm import VLMDataCollator
from scripts.training import sft

from .build_list import validate_manifest
from .continuation import ContinueAdapter
from .live_examples import LiveExamples
from .sources import Sources
from .staged_examples import StagedExamples


@merge_with_config_defaults
@can_return_tuple
@select_hidden_states("vision_feature_layer")
def _mistral3_image_features(self, pixel_values, image_sizes, vision_feature_layer=None, **kwargs):
    """Keep the patch axis of the 5.24.1 projector output, including a single patch."""
    vision = self.vision_tower(pixel_values, image_sizes=image_sizes, return_dict=True, **kwargs)
    layers = vision.hidden_states
    hidden = (
        layers[vision_feature_layer]
        if isinstance(vision_feature_layer, int)
        else torch.cat([layers[index] for index in vision_feature_layer], dim=-1)
    )
    features = self.multi_modal_projector(hidden.squeeze(0), image_sizes)
    pixels_per_patch = self.vision_tower.patch_size * self.config.spatial_merge_size
    patch_counts = (torch.as_tensor(image_sizes, device=features.device) // pixels_per_patch).prod(dim=-1).tolist()
    vision.pooler_output = features.split(patch_counts, dim=0)
    return vision


def read_list(path):
    path = Path(path)
    data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return validate_manifest(json.loads(data))


def open_examples(document, cache, indices=None, *, staged=None):
    if staged is not None:
        return StagedExamples(document, staged, indices)
    sources = Sources(cache)
    rows = document["examples"] if indices is None else [document["examples"][i] for i in indices]
    pointers = [row[name] for row in rows for name in ("picture", "source") if row.get(name)]
    return LiveExamples({**document, "examples": rows}, sources.resolve(pointers))


def history_with_image(example):
    """Attach the PIL picture to the one image slot, then add the single supervised turn."""
    history = []
    for message in example.messages:
        history.append(
            {
                **message,
                "content": [
                    {"type": "image"} if part["type"] == "image" else dict(part) for part in message["content"]
                ],
            }
        )
    history.append({"role": "assistant", "content": [{"type": "text", "text": example.target}]})
    return history


class LiveCollator:
    def __init__(self, examples, collator):
        self.examples = examples
        self.collator = collator
        self.epoch = multiprocessing.Value("q", 0)

    def __call__(self, references):
        self.examples.set_epoch(self.epoch.value)
        rows = []
        for reference in references:
            example = self.examples.example(reference["mmbu_index"])
            rows.append({"history": history_with_image(example), "images": [example.image]})
        return self.collator(rows)


def halo_training(list_path, config_path, cache, output_dir, *, staged=None, init_adapter=None):
    """Use Halo's training and checkpoint loop with the selected picture source."""
    Mistral3Model.get_image_features = _mistral3_image_features
    document = read_list(list_path)
    dataset = Dataset.from_dict(
        {
            "mmbu_index": list(range(document["size"])),
            # Halo's model probe only needs to see the image part, with no pixels loaded.
            "prompt": [[{"role": "user", "content": [{"type": "image"}]}]] * document["size"],
        }
    )
    build_callbacks = sft.configure_balancing_and_build_callbacks
    live_collator = None

    def load_dataset(args, *pos, **options):
        if list(args.dataset) != ["mmbu-live-list"]:
            raise ValueError("The live MMBU recipe must use dataset: [mmbu-live-list]")
        return (DatasetDict(train=dataset), False), False

    def prepare_split(ds, args, training_config, processor, tokenizer, model_config, generation_config, *, desc):
        nonlocal live_collator
        training_config.remove_unused_columns = False
        if staged is not None and training_config.num_train_epochs != 1:
            raise ValueError("The staged pictures require the sealed one-epoch recipe")
        source = "staged pictures" if staged is not None else "immutable source records"
        print(f"Opening {source} for {document['size']} training examples", flush=True)  # noqa: T201
        examples = open_examples(document, cache, staged=staged)
        collator = VLMDataCollator(
            processor,
            tokenizer,
            training_config.max_length,
            response_prompt_template=args.assistant_message_template,
            train_on_completions_only=args.train_on_completions_only,
            model_config=model_config,
            generation_config=generation_config,
        )
        live_collator = LiveCollator(examples, collator)
        return ds["train"], None, live_collator

    class EpochDrawing(TrainerCallback):
        def on_epoch_begin(self, args, state, control, **kwargs):
            live_collator.epoch.value = int(state.epoch or 0)

    def callbacks(args, training_config, model, context, **kwargs):
        if live_collator is None:
            raise RuntimeError("Halo did not take the live VLM dataset path")
        result = [*build_callbacks(args, training_config, model, context, **kwargs), EpochDrawing()]
        if init_adapter is not None:
            result.append(ContinueAdapter(init_adapter, weights_read_at(model)))
        return result

    sft.load_script_datasets = load_dataset
    sft.prepare_raw_vlm_split = prepare_split
    sft.configure_balancing_and_build_callbacks = callbacks
    sys.argv = [sft.__file__, str(config_path), f"--output_dir={output_dir}"]
    sft.with_distributed_teardown(sft.main)()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-list", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--staged-pictures", type=Path, help="Verified SQLite file for the sealed one-epoch list")
    parser.add_argument("--init-adapter", type=Path, help="Start a fresh schedule from a language LoRA directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    halo_training(
        args.live_list,
        args.config,
        args.cache,
        args.output_dir,
        staged=args.staged_pictures,
        init_adapter=args.init_adapter,
    )


if __name__ == "__main__":
    main()
