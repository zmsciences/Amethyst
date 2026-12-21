# Amethyst

a local web page where you type the start of a story and Radium (a tiny GPT written from scratch) keeps writing it live. this file is the shared context for every agent on the project. setup, running and a walkthrough of the code are in README.md.

## rules

- Radium's folder is READ ONLY from here: no edits, commits or branch switches. import its code, never copy it, so the two can't drift apart
- if Radium's `model.py` has no `GPT` class, that checkout is on an older branch. say so, don't work around it
- never name a file model.py, tokenizer.py or dataset.py. they would clash with Radium's. our modules stay inside the `amethyst/` package for the same reason
- Radium only continues text. no chat bubbles, no question and answer. it should feel like a page the model writes on
- python with FastAPI + uvicorn, plain HTML/CSS/JS. no npm, no build step, no CDN. it has to work offline
- listen on 127.0.0.1 only. no accounts, analytics or cloud anything
- it has to work on linux, mac and windows, and on a CPU
- show model output as plain text (text nodes), never as HTML
- small and readable beats clever. the humans here want to understand every line
- no em dashes in code, comments, docs or commits
- this repo is meant to be public: no private paths, names, keys or checkpoints in code or commits
- work on `master`. don't create a remote or push unless a human says so
- run `python -m pytest` before you commit, and try UI changes in a real browser, also in a phone-sized window

## the checkpoint format (a contract with Radium, which writes the file)

`<RADIUM_DIR>/checkpoints/latest.pt`, or the path in `RADIUM_CHECKPOINT`. a torch.save of:

```python
{
    "format_version": 1,
    "config": {"vocab_size": 85, "ctx": 256, "d_model": 256, "n_heads": 8, "n_layers": 6},
    "model": state_dict,
    "tokenizer": {"type": "char", "chars": ["\n", " ", ...]},
    "step": 5000,
    "train_loss": 1.23,
    "val_loss": 1.31,
    "optimizer": {...},   # ignored here
}
```

- always load with `weights_only=True`. a plain pickle can run any code
- take every size from the file, never hardcode 85 or 256
- unknown `format_version` or tokenizer type: clear error, keep the old model
- no checkpoint: demo mode with random weights, clearly marked as untrained

## generation

- feed `[EOT_ID] + tok.encode("\n" + prompt)`, because every story in the training data starts that way. never show those two tokens
- typed `<|endoftext|>` is encoded as plain characters, not as the special token
- loop: last `ctx` ids, logits at the last position, UNK_ID to -inf, temperature, top k, softmax, sample, append
- stop at EOT_ID, at the max length, or when the browser disconnects (that's also how the stop button works)
- one generation at a time. a second request gets a "busy" error
- every input is checked on the server too

## when Radium gets its BPE tokenizer

- add the new type in `make_tokenizer` in `amethyst/radium.py`
- demo mode reads `data/tokenizer.json` as a char tokenizer in `load_demo`. send it through `make_tokenizer` too
- one byte-level token can end in the middle of a character, so `write` in `amethyst/generate.py` has to hold bytes back until they decode. there's a comment at the spot
- "max new characters" counts characters, not tokens. top k counts tokens
