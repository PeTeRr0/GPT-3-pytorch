import pytest
import torch

tokenizers = pytest.importorskip("tokenizers", reason='needs the "checkpoint" extra')

from gpt_inference.text import Text  # noqa: E402


@pytest.fixture
def file(tmp_path):
    words = {w: i for i, w in enumerate(["a", "cache", "saves", "time", "?"])}
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token="?"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    t.enable_truncation(2)  # a setting that must not cut a prompt silently
    t.enable_padding(length=9)
    t.save(str(tmp_path / "tokenizer.json"))
    return tmp_path / "tokenizer.json"


def test_text_becomes_tokens_and_text_again(file):
    text = Text(file)
    assert text.vocab_size == 5
    tokens = text.encode("a cache saves time")
    assert tokens.tolist() == [[0, 1, 2, 3]] and tokens.dtype == torch.int64  # neither cut nor filled
    assert text.decode(tokens[0]).split() == ["a", "cache", "saves", "time"]


def test_several_texts_need_the_same_number_of_tokens(file):
    text = Text(file)
    assert text.encode("a cache", "saves time").tolist() == [[0, 1], [2, 3]]
    with pytest.raises(ValueError, match="2, 3 tokens"):
        text.encode("a cache", "a cache saves")
    with pytest.raises(ValueError, match="no tokens"):
        text.encode("")
    with pytest.raises(ValueError, match="at least one text"):
        text.encode()
