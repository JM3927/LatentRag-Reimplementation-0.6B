"""GPU smoke test: can this card run the LLM half of a training step?

Runs Qwen3-0.6B-Base with LoRA and gradient checkpointing, as training does, through 4
forward/backward passes of the language-model loss, including the 151k-word output layer, on one
random 3,000-token sequence (the training micro-batch and length limit). Prints the time per step
and the peak memory. No data needed; the model downloads on first use.

It is a quick check that the card, driver and libraries work, not an exact memory budget. Its loss
covers every position in fp32, while training scores only the answer and a few marker tokens, so
this part of the peak is higher than in training. On the other hand it leaves out the embedding
model, the adapter and the two short decoding passes that a training step also runs.

    python tools/smoke_test_gpu.py
"""
import argparse
import time


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--length", type=int, default=3000)
    p.add_argument("--steps", type=int, default=4)
    args = p.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU visible")
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                             attn_implementation="sdpa").cuda()
    m.gradient_checkpointing_enable()
    m.enable_input_require_grads()
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=64, lora_dropout=0.1, target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    m.train()
    vocab = m.config.vocab_size
    x = torch.randint(0, vocab, (args.batch, args.length), device="cuda")
    for i in range(args.steps):
        torch.cuda.synchronize()
        t = time.time()
        m(input_ids=x, labels=x).loss.backward()   # next-token loss over the full vocabulary
        torch.cuda.synchronize()
        print(f"step {i}: {time.time() - t:.2f} s")
    print(f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
