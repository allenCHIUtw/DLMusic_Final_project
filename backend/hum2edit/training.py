"""Diagram-aligned batch construction, independent of MIDI and ML libraries."""
from dataclasses import dataclass
from hashlib import sha256

from .domain import Batch, HummingCondition, ModelSpec, PipelineError, TrainingExample
from .ports import HummingConditionBuilder, MelodyExtractor, MidiAugmenter, Tokenizer


@dataclass
class DiagramBatchBuilder:
    """Compose optional joint MIDI augmentation -> melody -> humming -> tokens.

    DataModule owns song splits/window sampling. Adapters implement numerical
    transforms and tokenization; this class enforces ordering and source policy.
    """
    melody_extractor: MelodyExtractor
    humming_condition_builder: HummingConditionBuilder
    tokenizer: Tokenizer
    midi_augmenter: MidiAugmenter | None = None

    evaluation_seed: int = 0

    def configure(self, config):
        """Apply numerical adapter settings from the actual workflow config."""
        options = config.adapter_options
        evaluation_seed = options.get("evaluation_seed", 0)
        if type(evaluation_seed) is not int or evaluation_seed < 0:
            raise PipelineError("evaluation_seed must be a nonnegative integer")
        self.evaluation_seed = evaluation_seed
        for adapter, key in ((self.midi_augmenter, "augmentation"),
                             (self.humming_condition_builder, "humming")):
            if adapter is not None and hasattr(adapter, "configure"):
                values = options.get(key, {})
                if not isinstance(values, dict):
                    raise PipelineError(f"{key} options must be an object")
                adapter.configure(values)

    def build(self, batch: Batch, *, split: str, epoch: int, seed: int,
              batch_index: int, spec: ModelSpec) -> Batch:
        if split not in ("train", "validation", "test"):
            raise PipelineError("Unknown training batch split")
        examples = batch.payload
        if not isinstance(examples, tuple) or not examples or any(
                not isinstance(e, TrainingExample) for e in examples):
            raise PipelineError("Expected a nonempty tuple of TrainingExample in raw batch")
        if split == "train" and any(e.source == "humtrans" for e in examples):
            raise PipelineError("HumTrans examples are evaluation-only; real-humming loss is disabled")
        encoded = []
        for index, original in enumerate(examples):
            # Do not depend on Python's process-randomized hash or mutable RNG state.
            identity = original.sample_id or f"batch:{batch_index}:{index}"
            policy_seed = seed if split == "train" else self.evaluation_seed
            key = f"{policy_seed}:{split}:{epoch if split == 'train' else 0}:{identity}"
            local_seed = int.from_bytes(sha256(key.encode()).digest()[:8], "big")
            example = original
            encode_augmented = None
            if split == "train" and original.source == "pop909" and self.midi_augmenter is not None:
                augment_seed = int.from_bytes(sha256(f"{local_seed}:augmentation".encode()).digest()[:8], "big")
                example = self.midi_augmenter.augment(original, augment_seed)
                encode_augmented = getattr(self.midi_augmenter, 'encode_augmented', None)
                if (example.source != original.source or example.real_humming is not None
                        or example.context.start != original.context.start
                        or example.context.end != original.context.end
                        or (example.sample_id, example.song_id, example.group_id)
                        != (original.sample_id, original.song_id, original.group_id)):
                    raise PipelineError("MIDI augmentation changed source role or target interval")
            if example.source == "humtrans":
                humming = example.real_humming
            else:
                melody = self.melody_extractor.extract(example.target)
                humming = self.humming_condition_builder.build(melody, split=split, seed=local_seed)
            duration = example.target.duration
            if (humming.duration != duration or (not isinstance(humming, HummingCondition) and any(
                    n.start + n.duration > duration + 1e-8 for n in humming.notes))):
                raise PipelineError("Humming condition exceeds target interval or has wrong duration")
            # Numerical augmenters may preserve pre-transposition stream roles.
            # Humming always comes from the actually shifted melody above.
            encoded.append(encode_augmented(original, example, humming, spec, self.tokenizer)
                           if encode_augmented is not None else
                           self.tokenizer.encode_training(example, humming, spec))
        return Batch(tuple(encoded), batch.weight)
