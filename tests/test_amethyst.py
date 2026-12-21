"""
run with: python -m pytest

the tests use Radium's real code, but tiny models saved in temp folders, so they never
need a trained checkpoint and never write into Radium's folder.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict

import httpx
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient

from amethyst import generate, radium, server
from amethyst.radium import EOT, EOT_ID, GPT, UNK_ID, Config, radium_tokenizer

CharTokenizer, BPETokenizer = radium_tokenizer.CharTokenizer, radium_tokenizer.BPETokenizer

CHARS = list("\n abcdefghijklmnopqrstuvwxyz.")
VOCAB = len(CHARS) + 2


# ---- helpers ----


def save_checkpoint(path, favorite=None, **changes):
    """write a tiny checkpoint in Radium's format. changes replace top level entries.

    favorite = a token id the model always picks: we zero the weights, so every score is 0,
    then make the final norm output ones and the favorite's row in to_logits big."""
    config = Config(vocab_size=VOCAB, ctx=16, d_model=8, n_heads=2, n_layers=1)
    model = GPT(config)
    if favorite is not None:
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.norm.shift.fill_(1.0)
            model.to_logits.weight[favorite] = 10.0
    ckpt = {
        "format_version": 1,
        "config": asdict(config),
        "model": model.state_dict(),
        "tokenizer": {"type": "char", "chars": CHARS},
        "step": 5000,
        "train_loss": 1.23,
        "val_loss": 1.31,
        "optimizer": {},
    }
    torch.save(ckpt | changes, path)


def make_client(tmp_path):
    app = server.create_app(tmp_path / "latest.pt", tmp_path / "tokenizer.json")
    return TestClient(app, base_url="http://127.0.0.1")


def body(**changes):
    return {"prompt": "once upon", "temperature": 0.8, "top_k": 5, "max_chars": 20} | changes


def read_stream(response):
    """the streamed lines -> (all the text, list of the other events)"""
    assert response.status_code == 200, response.text
    events = [json.loads(line) for line in response.text.splitlines()]
    text = "".join(e["text"] for e in events if e["type"] == "text")
    return text, [e for e in events if e["type"] != "text"]


# ---- loading ----


def test_loads_a_checkpoint(tmp_path):
    save_checkpoint(tmp_path / "latest.pt")
    client = make_client(tmp_path)
    status = client.get("/api/status").json()
    assert status["trained"] is True
    assert status["step"] == 5000
    assert status["val_loss"] == 1.31
    assert status["vocab_size"] == VOCAB
    assert status["load_error"] is None

    text, events = read_stream(client.post("/api/write", json=body(max_chars=1)))
    assert events[-1]["type"] == "done"
    assert text == "" or text in CHARS


def test_demo_mode(tmp_path):
    radium_tokenizer.save(CharTokenizer(CHARS), tmp_path / "tokenizer.json")
    client = make_client(tmp_path)
    status = client.get("/api/status").json()
    assert status["ready"] is True
    assert status["trained"] is False
    assert status["step"] is None
    _, events = read_stream(client.post("/api/write", json=body()))
    assert events[-1]["type"] == "done"


def test_no_checkpoint_and_no_tokenizer(tmp_path):
    client = make_client(tmp_path)
    status = client.get("/api/status").json()
    assert status["ready"] is False
    assert "download_data.py" in status["load_error"] and "prepare_data.py" in status["load_error"]
    response = client.post("/api/write", json=body())
    assert response.status_code == 503
    assert "prepare_data.py" in response.json()["error"]


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"tokenizer": {"type": "surprise"}}, "surprise"),
        ({"format_version": 2}, "format_version is 2"),
        ({"tokenizer": {"type": "char", "chars": ["a"]}}, "tokenizer has 3 tokens"),
        ({"tokenizer": {"type": "bpe", "merges": []}}, "tokenizer has 258 tokens"),
        ({"model": {}}, "doesn't fit"),
        ({"config": {"vocab_size": VOCAB, "surprise": 1}}, "doesn't fit"),
        ({"config": None}, "doesn't fit"),
    ],
)
def test_bad_checkpoints_say_why(tmp_path, changes, expected):
    path = tmp_path / "latest.pt"
    save_checkpoint(path, **changes)
    with pytest.raises(radium.LoadError, match=expected):
        radium.load_checkpoint(path)


def test_checkpoint_missing_an_entry(tmp_path):
    path = tmp_path / "latest.pt"
    torch.save({"format_version": 1}, path)
    with pytest.raises(radium.LoadError, match="tokenizer"):
        radium.load_checkpoint(path)


def test_checkpoint_cannot_run_code(tmp_path):
    """a pickle that would create a file when opened the unsafe way."""
    target = tmp_path / "hacked"

    class Evil:
        def __reduce__(self):
            return open, (str(target), "w")

    torch.save({"format_version": 1, "model": Evil()}, tmp_path / "latest.pt")
    with pytest.raises(radium.LoadError):
        radium.load_checkpoint(tmp_path / "latest.pt")
    assert not target.exists()


def test_broken_checkpoint_at_startup_falls_back_to_demo(tmp_path):
    radium_tokenizer.save(CharTokenizer(CHARS), tmp_path / "tokenizer.json")
    (tmp_path / "latest.pt").write_bytes(b"half a file")
    status = make_client(tmp_path).get("/api/status").json()
    assert status["ready"] is True and status["trained"] is False
    assert "can't read" in status["load_error"]


def test_nan_loss_still_shows_a_status(tmp_path):
    save_checkpoint(tmp_path / "latest.pt", val_loss=float("nan"))
    assert make_client(tmp_path).get("/api/status").json()["val_loss"] == "nan"


# ---- reload ----


def test_reload_finds_a_new_checkpoint(tmp_path):
    radium_tokenizer.save(CharTokenizer(CHARS), tmp_path / "tokenizer.json")
    client = make_client(tmp_path)

    response = client.post("/api/reload")  # nothing there yet
    assert response.status_code == 409
    assert "no checkpoint" in response.json()["error"]

    save_checkpoint(tmp_path / "latest.pt")
    assert client.post("/api/reload").json()["step"] == 5000
    save_checkpoint(tmp_path / "latest.pt", step=6000)
    assert client.post("/api/reload").json()["step"] == 6000


def test_failed_reload_keeps_the_old_model(tmp_path):
    path = tmp_path / "latest.pt"
    save_checkpoint(path, favorite=CHARS.index("b") + 2)
    client = make_client(tmp_path)

    path.write_bytes(b"not a checkpoint")
    response = client.post("/api/reload")
    assert response.status_code == 409 and "can't read" in response.json()["error"]
    assert "weights_only" not in response.json()["error"]  # torch suggests turning it off. never
    path.unlink()  # a deleted file must not swap a trained model for a random one
    assert client.post("/api/reload").status_code == 409

    assert client.get("/api/status").json()["trained"] is True
    text, _ = read_stream(client.post("/api/write", json=body(max_chars=3)))
    assert text == "bbb"


# ---- writing ----


def test_prompt_encoding():
    tok = CharTokenizer(CHARS)
    assert generate.encode_prompt(tok, "ab") == [EOT_ID] + tok.encode("\nab")
    assert generate.encode_prompt(tok, "") == [EOT_ID] + tok.encode("\n")


def test_typed_endoftext_is_just_text(tmp_path):
    tok = CharTokenizer(CHARS + ["<", "|", ">"])
    ids = generate.encode_prompt(tok, f"a{EOT}b{EOT}")
    assert ids.count(EOT_ID) == 1  # only the one we put in front
    assert tok.decode(ids[1:]) == f"\na{EOT}b{EOT}"

    save_checkpoint(tmp_path / "latest.pt")
    _, events = read_stream(make_client(tmp_path).post("/api/write", json=body(prompt=EOT)))
    assert events[0] == {"type": "unknown", "chars": ["<", "|", ">"]}
    assert events[-1]["type"] == "done"


def test_unknown_characters_are_named(tmp_path):
    save_checkpoint(tmp_path / "latest.pt", favorite=5)
    response = make_client(tmp_path).post("/api/write", json=body(prompt="i am 7 é 7"))
    text, events = read_stream(response)
    assert events[0] == {"type": "unknown", "chars": ["7", "é"]}
    assert len(text) == 20


def test_prompt_longer_than_ctx_keeps_the_end(tmp_path):
    save_checkpoint(tmp_path / "latest.pt", favorite=5)
    loaded = radium.load_checkpoint(tmp_path / "latest.pt")
    windows = []
    real_model = loaded.model
    real_model.register_forward_pre_hook(lambda _, args: windows.append(args[0][0].tolist()))

    prompt = "abcdefghij" * 10  # 100 characters, ctx is 16
    steps = list(generate.write(loaded, prompt, 0.8, 5, 3))
    assert steps[-1] == ("done", "length")
    assert all(len(w) == 16 for w in windows)
    assert loaded.tok.decode(windows[0]) == prompt[-16:]
    assert windows[1] == windows[0][1:] + [5]  # slides by one, new token at the end


def test_stops_at_eot(tmp_path):
    save_checkpoint(tmp_path / "latest.pt", favorite=EOT_ID)
    text, events = read_stream(make_client(tmp_path).post("/api/write", json=body()))
    assert text == ""  # and <|endoftext|> itself is never shown
    assert events == [{"type": "done", "reason": "end"}]


def test_stops_at_the_length(tmp_path):
    save_checkpoint(tmp_path / "latest.pt", favorite=5)
    text, events = read_stream(make_client(tmp_path).post("/api/write", json=body(max_chars=7)))
    assert len(text) == 7
    assert events == [{"type": "done", "reason": "length"}]


def test_never_writes_unk(tmp_path):
    save_checkpoint(tmp_path / "latest.pt", favorite=UNK_ID)
    loaded = radium.load_checkpoint(tmp_path / "latest.pt")
    for _ in range(100):
        assert generate.next_id(loaded.model, [EOT_ID, 2], 1.0, VOCAB) != UNK_ID


@pytest.mark.parametrize("temperature", [5e-324, 1e-10, 0.8, 1e300])
def test_extreme_temperatures(tmp_path, temperature):
    save_checkpoint(tmp_path / "latest.pt")
    loaded = radium.load_checkpoint(tmp_path / "latest.pt")
    assert 0 <= generate.next_id(loaded.model, [EOT_ID, 2], temperature, VOCAB) < VOCAB


def test_top_k_1_always_takes_the_best(tmp_path):
    save_checkpoint(tmp_path / "latest.pt")
    loaded = radium.load_checkpoint(tmp_path / "latest.pt")
    picks = {generate.next_id(loaded.model, [EOT_ID, 2], 5.0, 1) for _ in range(20)}
    assert len(picks) == 1


def test_broken_weights_send_an_error_and_free_the_lock(tmp_path):
    save_checkpoint(tmp_path / "latest.pt")
    client = make_client(tmp_path)
    with torch.no_grad():
        client.app.state.amethyst.loaded.model.to_logits.weight.fill_(float("nan"))
    for _ in range(2):  # the second one would say "busy" if the lock was still held
        _, events = read_stream(client.post("/api/write", json=body()))
        assert events[-1]["type"] == "error" and "nan" in events[-1]["message"]


# ---- bad input ----


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"temperature": 0}, "temperature"),
        ({"temperature": -1}, "temperature"),
        ({"temperature": "hot"}, "temperature"),
        ({"top_k": 0}, "top_k"),
        ({"top_k": VOCAB + 1}, "top_k"),
        ({"top_k": 2.5}, "top_k"),
        ({"max_chars": 0}, "max_chars"),
        ({"max_chars": server.MAX_NEW_CHARS + 1}, "max_chars"),
        ({"prompt": "a" * (server.MAX_PROMPT_CHARS + 1)}, "prompt"),
        ({"prompt": None}, "prompt"),
    ],
)
def test_bad_input(tmp_path, changes, expected):
    save_checkpoint(tmp_path / "latest.pt")
    response = make_client(tmp_path).post("/api/write", json=body(**changes))
    assert response.status_code == 422
    assert expected in response.json()["error"]


@pytest.mark.parametrize("raw", ["", "{", "[]", '{"prompt": "a", "temperature": NaN}', '{"prompt": "\\ud800"}'])
def test_bad_json(tmp_path, raw):
    save_checkpoint(tmp_path / "latest.pt")
    response = make_client(tmp_path).post(
        "/api/write", content=raw, headers={"content-type": "application/json"}
    )
    assert response.status_code in (200, 422)
    if response.status_code == 422:
        assert response.json()["error"]


def test_other_host_names_are_refused(tmp_path):
    save_checkpoint(tmp_path / "latest.pt")
    response = make_client(tmp_path).get("/api/status", headers={"host": "evil.example"})
    assert response.status_code == 400


# ---- over a real connection: busy, and hanging up ----


@pytest.fixture
def live(tmp_path):
    """a real server on a free port, with a slowed down model so there's time to interrupt it."""
    save_checkpoint(tmp_path / "latest.pt", favorite=5)
    app = server.create_app(tmp_path / "latest.pt", tmp_path / "tokenizer.json")
    steps = []

    def slow(_, args):
        steps.append(1)
        time.sleep(0.02)

    app.state.amethyst.loaded.model.register_forward_pre_hook(slow)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=srv.run)
    thread.start()
    while not srv.started:
        time.sleep(0.01)
    with httpx.Client(base_url=f"http://127.0.0.1:{port}") as client:
        yield client, steps
    srv.should_exit = True
    thread.join()


def test_busy_then_free_after_hanging_up(live):
    client, steps = live
    with client.stream("POST", "/api/write", json=body(max_chars=5000)) as first:
        next(first.iter_lines())  # it's writing now
        second = client.post("/api/write", json=body())
        assert second.status_code == 409
        assert "busy" in second.json()["error"]
        assert client.get("/api/status").status_code == 200  # the rest still answers
    # leaving the `with` closes the connection, like pressing stop or closing the tab

    time.sleep(0.3)
    count = len(steps)
    time.sleep(0.2)
    assert len(steps) == count < 100  # the model really stopped, it isn't running on in secret
    text, _ = read_stream(client.post("/api/write", json=body(max_chars=3)))
    assert len(text) == 3


# ---- BPE ----


def bpe_model(monkeypatch, script):
    """a LoadedModel with a real BPE tokenizer whose model "writes" the ids in script, in order."""
    tok = BPETokenizer.train("the cat sat on the mat. " * 5, 275)
    ids = iter(script(tok))
    monkeypatch.setattr(generate, "next_id", lambda *args: next(ids))
    return radium.LoadedModel(model=None, tok=tok, device="cpu", trained=True)


def test_bpe_never_sends_half_a_character(monkeypatch):
    text = "the caf\u00e9 \U0001f60e cat"
    loaded = bpe_model(monkeypatch, lambda tok: tok.encode(text) + [EOT_ID])
    steps = list(generate.write(loaded, "hi", 0.8, 5, 100))
    pieces = [t for kind, t in steps if kind == "text"]
    assert "".join(pieces) == text and "\U0001f60e" in pieces
    assert steps[-1] == ("done", "end")


def test_bpe_stops_exactly_at_the_length(monkeypatch):
    loaded = bpe_model(monkeypatch, lambda tok: tok.encode("the cat sat") * 5)
    steps = list(generate.write(loaded, "", 0.8, 5, 6))
    assert "".join(t for kind, t in steps if kind == "text") == "the ca"
    assert steps[-1] == ("done", "length")


def test_bpe_checkpoint(tmp_path):
    tok = BPETokenizer.train("the cat sat on the mat. " * 5, 275)
    config = Config(vocab_size=tok.vocab_size, ctx=16, d_model=8, n_heads=2, n_layers=1)
    save_checkpoint(
        tmp_path / "latest.pt", config=asdict(config), model=GPT(config).state_dict(), tokenizer=tok.spec()
    )
    client = make_client(tmp_path)
    assert client.get("/api/status").json()["vocab_size"] == tok.vocab_size
    text, events = read_stream(client.post("/api/write", json=body(prompt="caf\u00e9 \U0001f60e", max_chars=5)))
    assert [e["type"] for e in events] == ["done"]  # BPE can read everything, so no "unknown"
    assert len(text) <= 5


# ---- finding Radium ----


@pytest.mark.parametrize(
    "model_py, expected",
    [
        (None, "no Radium code"),
        ("class Block: pass\n", "no GPT class"),
        ("GPT = Config = None\n", "too old"),
    ],
)
def test_missing_or_old_radium(tmp_path, model_py, expected):
    if model_py is not None:
        (tmp_path / "model.py").write_text(model_py)
        (tmp_path / "dataset.py").write_text("def get_device(): return 'cpu'\n")
        (tmp_path / "tokenizer.py").write_text("EOT = EOT_ID = UNK_ID = CharTokenizer = None\n")
    result = subprocess.run(
        [sys.executable, "-m", "amethyst"],
        env=os.environ | {"RADIUM_DIR": str(tmp_path)},
        cwd=radium.AMETHYST_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1
    assert expected in result.stderr and "Traceback" not in result.stderr
