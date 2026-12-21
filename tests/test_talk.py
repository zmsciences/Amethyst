"""tests for the terminal version. same tiny checkpoints as test_amethyst.py."""

import pytest

from amethyst import generate, radium, talk
from amethyst.radium import EOT_ID
from test_amethyst import CHARS, save_checkpoint

A = CHARS.index("a") + 2  # the id of "a", after the two special tokens


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    monkeypatch.setattr(radium, "CHECKPOINT_PATH", path)
    monkeypatch.setattr(radium, "TOKENIZER_PATH", tmp_path / "tokenizer.json")
    return path


def test_one_story(checkpoint, capsys):
    save_checkpoint(checkpoint, favorite=A)
    talk.main(["the cat", "--top-k", "1", "--max-chars", "5"])
    out = capsys.readouterr().out
    assert "step 5000, val loss 1.310" in out
    assert "the cataaaaa\n" in out


def test_top_k_bigger_than_the_vocab_is_fine(checkpoint, capsys):
    save_checkpoint(checkpoint, favorite=EOT_ID)
    talk.main(["hi", "--top-k", "9999", "--max-chars", "5"])
    assert "hi" in capsys.readouterr().out


def test_names_unknown_characters(checkpoint, capsys):
    save_checkpoint(checkpoint, favorite=A)
    talk.main(["cat 7", "--max-chars", "1"])
    assert "can't read: 7" in capsys.readouterr().out


def test_keeps_asking_until_ctrl_d(checkpoint, capsys, monkeypatch):
    save_checkpoint(checkpoint, favorite=A)
    typed = iter(["one", "two"])

    def fake_input(_):
        try:
            return next(typed)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    talk.main(["--top-k", "1", "--max-chars", "2"])
    out = capsys.readouterr().out
    assert "oneaa" in out and "twoaa" in out


def test_ctrl_c_stops_only_the_story(checkpoint, capsys, monkeypatch):
    save_checkpoint(checkpoint)

    def interrupted(*args):
        yield "text", "x"
        raise KeyboardInterrupt

    monkeypatch.setattr(generate, "write", interrupted)
    talk.main(["hi"])
    assert "hix (stopped)" in capsys.readouterr().out


def test_nothing_to_load(checkpoint):
    with pytest.raises(SystemExit, match="download_data.py"):
        talk.main(["hi"])


@pytest.mark.parametrize("bad", [["--temperature", "0"], ["--temperature", "nan"], ["--top-k", "0"], ["--max-chars", "0"]])
def test_bad_settings(bad):
    with pytest.raises(SystemExit):
        talk.parse_args(["hi", *bad])
