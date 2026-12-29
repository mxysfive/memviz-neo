"""Run HyperParallel's TextTrainer with one snapshot per rank on step 1."""
import os
from contextlib import contextmanager, ExitStack
from functools import wraps

from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.text_trainer import TextTrainer
from memviz_neo import MemoryCapture


@contextmanager
def stage(capture, name, context):
    with capture.region(name), (context() if callable(context) else context):
        yield


def attention_input(module, args, kwargs):
    # Qwen calls self_attn(hidden_states=...). PyTorch backward hooks
    # only wrap positional inputs. Its first positional arg is hidden_states.
    if not args and "hidden_states" in kwargs:
        kwargs = dict(kwargs)
        return (kwargs.pop("hidden_states"),), kwargs


class ProfileTrainer(TextTrainer):
    def train_step(self, data_iterator):
        if self.base.state.global_step != 0:
            return super().train_step(data_iterator)
        base = self.base
        forward, backward = base.model_fwd_context, base.model_bwd_context
        update = base.step_optimizers_and_schedulers
        micro_step = base.forward_backward_step
        detailed = os.getenv("MEMVIZ_MODULES") == "1"
        with ExitStack() as stack:
            capture = stack.enter_context(MemoryCapture(
                max_entries=250_000, mode="tracker" if detailed else "auto"))
            if detailed:
                stack.enter_context(capture.region("Step 1"))
                for name, module in base.model.named_modules():
                    if name.endswith(".self_attn"):
                        handle = module.register_forward_pre_hook(attention_input, with_kwargs=True)
                        stack.callback(handle.remove)
                stack.enter_context(capture.modules(
                    base.model, include=lambda name, _: name.rsplit(".", 1)[-1]
                    in ("mlp", "self_attn") or name.split(".")[-2:-1] == ["layers"]))

            batch_number = 0

            @wraps(micro_step)
            def batch(*args, **kwargs):
                nonlocal batch_number
                batch_number += 1
                # The trainer enters this object once per micro-batch.
                base.model_bwd_context = stage(capture, "Backward", backward)
                if detailed:
                    with capture.region(f"MicroBatch {batch_number}"):
                        return micro_step(*args, **kwargs)
                return micro_step(*args, **kwargs)

            @wraps(update)
            def optimizer():
                with capture.region("Optimizer"):
                    return update()

            base.model_fwd_context = lambda: stage(capture, "Forward", forward)
            base.forward_backward_step = batch
            base.step_optimizers_and_schedulers = optimizer
            try:
                return super().train_step(data_iterator)
            finally:
                base.model_fwd_context = forward
                base.model_bwd_context = backward
                base.forward_backward_step = micro_step
                base.step_optimizers_and_schedulers = update


if __name__ == "__main__":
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
