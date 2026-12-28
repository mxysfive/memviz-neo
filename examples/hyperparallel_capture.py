"""Run HyperParallel's TextTrainer with one snapshot per rank on step 1."""
from contextlib import contextmanager
from functools import wraps

from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.text_trainer import TextTrainer
from memviz_neo import MemoryCapture


@contextmanager
def stage(capture, name, context):
    with capture.region(name), (context() if callable(context) else context):
        yield


class ProfileTrainer(TextTrainer):
    def train_step(self, data_iterator):
        if self.base.state.global_step != 0:
            return super().train_step(data_iterator)
        base = self.base
        forward, backward = base.model_fwd_context, base.model_bwd_context
        update = base.step_optimizers_and_schedulers
        with MemoryCapture(max_entries=150_000) as capture:
            @wraps(update)
            def optimizer():
                with capture.region("Optimizer"):
                    return update()

            base.model_fwd_context = lambda: stage(capture, "Forward", forward)
            base.model_bwd_context = stage(capture, "Backward", backward)
            base.step_optimizers_and_schedulers = optimizer
            try:
                return super().train_step(data_iterator)
            finally:
                base.model_fwd_context = forward
                base.model_bwd_context = backward
                base.step_optimizers_and_schedulers = update


if __name__ == "__main__":
    import os
    import torch

    trainer = ProfileTrainer(parse_training_args())
    if os.getenv("MEMVIZ_RESTORE_QWEN_ROPE") == "1":
        # Some combinations of meta initialization and Transformers leave
        # non-persistent RoPE buffers uninitialized. Never change weights.
        rope = trainer.base.model.model.rotary_emb
        ref = type(rope)(rope.config)
        rope.inv_freq.copy_(ref.inv_freq)
        rope.original_inv_freq.copy_(ref.original_inv_freq)
        print("Restored RoPE buffers from Qwen3MoeRotaryEmbedding", flush=True)
        if not torch.isfinite(rope.inv_freq).all():
            raise RuntimeError("Non-finite RoPE frequencies")
    trainer.train()
