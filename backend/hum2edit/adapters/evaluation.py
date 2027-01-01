"""POP909 free-running evaluation through the same model and batch builder."""
from hum2edit.domain import PipelineError
from hum2edit.workflows import aggregate
from .engine import TorchTrainingEngine
from .losses import Pop909Loss


class TorchEvaluator:
    def __init__(self, config_provider):
        self.config_provider = config_provider

    def evaluate(self, data, batch_builder, model, checkpoint, split, seed, spec):
        config = self.config_provider()
        if config is None or config.spec != spec:
            raise PipelineError('Evaluator requires prepared matching TrainingConfig')
        engine = TorchTrainingEngine(data, batch_builder)
        engine.initialize(config, model, Pop909Loss())
        saved = model.load(checkpoint, spec, model.device)
        for key in ('dataset', 'effective_humming', 'state_balance', 'effective_chords'):
            if saved['metadata'].get(key) != engine.metadata.get(key):
                raise PipelineError(f'Evaluation {key} differs from checkpoint provenance')
        def batches():
            for index, raw in enumerate(data.batches(split, 0, seed)):
                yield batch_builder.build(raw, split=split, epoch=0, seed=seed, batch_index=index, spec=spec)
        return aggregate(batches(), engine.validation_step)
