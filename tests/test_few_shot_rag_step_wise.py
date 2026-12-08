"""Few_Shot_RAG.generate_with_step_wise_time (Naive RAG in the latency benchmark) with a scripted
fake model: the answer keeps its first token, and an answer that ends before it starts is empty,
as on the accuracy path."""
import types

import pytest
import torch

pytest.importorskip("tokenizers")
from tokenizers import Tokenizer, decoders, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from model.few_shot_rag import Few_Shot_RAG  # noqa: E402
from model.infer_inputs_outputs import IterationRecord  # noqa: E402

WORDS = ["James", " Brown", ".", "\n", " Paris", "Q", "x", "<|im_end|>", "<|endoftext|>"]
VOCAB = {w: i for i, w in enumerate(WORDS)}


def _tokenizer():
    tk = Tokenizer(models.WordLevel(vocab=VOCAB, unk_token="x"))
    tk.pre_tokenizer = pre_tokenizers.Split(r"\n|\s?\w+|[^\w\s]|\s", "isolated")
    tk.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")


class _ScriptedLM:
    """Predicts the scripted tokens in order, one per forward call."""
    device = "cpu"

    def __init__(self, script):
        self.script, self.calls, self.inputs = [VOCAB[w] for w in script], 0, []

    def __call__(self, input_ids, past_key_values=None, **kw):
        self.calls += 1
        self.inputs.append(input_ids.tolist())
        nxt = self.script.pop(0) if self.script else VOCAB["\n"]
        logits = torch.full((1, input_ids.shape[1], len(VOCAB)), -1e9)
        logits[0, -1, nxt] = 0
        return types.SimpleNamespace(logits=logits, past_key_values=(past_key_values or 0) + 1)


def _run(script):
    m = Few_Shot_RAG.__new__(Few_Shot_RAG)
    torch.nn.Module.__init__(m)
    m.tokenizer, m.use_vllm, m.max_gen_tokens, m.max_retrieved_docs = _tokenizer(), False, 32, 3
    m.stop_token_ids = [VOCAB["\n"], VOCAB["<|im_end|>"], VOCAB["<|endoftext|>"]]
    m.base_model = _ScriptedLM(script)
    m._render_prompts_and_construct_input_token_ids = lambda **k: [[VOCAB["Q"], VOCAB["Q"]]]
    rec = IterationRecord(query_id="1", query="q", golden_answers=["James Brown"], chunk_items=[[]])
    out, meta = m.generate_with_step_wise_time([rec])
    _run.inputs = m.base_model.inputs
    return out[0].answer, meta, m.base_model.calls


def test_answer_keeps_its_first_token():
    answer, meta, calls = _run(["James", " Brown", ".", "\n"])
    assert answer == "James Brown."
    assert meta == {"prompt_tokens": 2, "completion_tokens": 4}
    assert _run.inputs[1] == [[VOCAB["James"]]]   # the first token is fed back by id, not re-encoded text


@pytest.mark.parametrize("first", ["\n", "<|im_end|>"])
def test_answer_that_ends_at_once_is_empty(first):
    answer, meta, calls = _run([first, " Paris", " Paris", "\n"])
    assert answer == ""
    assert calls == 1                      # only the prompt pass; nothing generated after a stop token
    assert meta["completion_tokens"] == 1
