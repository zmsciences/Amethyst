# Amethyst

a local page where you type the start of a story and [Radium](https://github.com/zmsciences/Radium), a tiny language model written from scratch, keeps writing it.

Radium only continues text. it isn't a chatbot, so give it a beginning ("Once upon a time there was a frog who"), not a question.

## setup

Amethyst imports Radium's code, so clone both next to each other:

```
some-folder/
  Radium/
  Amethyst/
```

then, inside `Amethyst`:

```sh
python -m venv .venv
source .venv/bin/activate        # windows: .venv\Scripts\activate
pip install -r requirements.txt
```

no NVIDIA GPU? install the CPU build of torch before the last line, it's way smaller:

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## run

```sh
python -m amethyst
```

and open http://127.0.0.1:8420. only your own computer can reach it, and it works offline.

if Radium has no trained checkpoint yet, Amethyst starts in demo mode: a model with random weights that writes noise. for that it needs `Radium/data/tokenizer.json`, which you get by running these in the Radium folder:

```sh
python download_data.py
python prepare_data.py
```

when training saves a new checkpoint, press "Reload checkpoint". changes to Radium's python code need a restart.

## in the terminal

no browser needed:

```sh
python -m amethyst.talk                       # keeps asking for the start of a story
python -m amethyst.talk "Once upon a time"    # writes one story and quits
```

ctrl+c stops a story. `--temperature`, `--top-k` and `--max-chars` are the same settings as on the page.

## keys

| key              | does                                         |
| ---------------- | -------------------------------------------- |
| ctrl+enter       | write (replaces what Radium wrote before)    |
| ctrl+shift+enter | continue from the current text               |
| esc              | stop                                         |

## settings (environment variables)

| name                | default                         | what                                 |
| ------------------- | ------------------------------- | ------------------------------------ |
| `RADIUM_DIR`        | `../Radium` next to this repo   | the folder with Radium's `model.py`  |
| `RADIUM_CHECKPOINT` | `RADIUM_DIR/checkpoints/latest.pt` | the checkpoint to load            |
| `AMETHYST_PORT`     | `8420`                          | the port                             |

## how it works

```
browser (app.js)                 server.py                    generate.py
  POST /api/write  ------------>  check inputs, take lock
                                  step the loop  ---------->  ids -> model -> 1 new id
  add letter to the page  <-----  {"type":"text",...}  <----  its text
  ...                             ...                         ...
  "ended the story"  <----------  {"type":"done",...}  <----  <|endoftext|> or max length
```

- `amethyst/radium.py` finds Radium, imports its code and turns a checkpoint into a `LoadedModel`, basically a read-only struct with the model, its tokenizer and its stats
- `amethyst/generate.py` is the loop: look at the last 256 ids (`ctx`), score every possible next one, pick one, append, repeat
- `amethyst/server.py` streams that to the browser, one line of json per piece
- `amethyst/talk.py` is the terminal version. it uses the same loop, without the server
- `amethyst/static/` is the page. no framework, no build step

stop has no endpoint. the browser closes the connection, the server notices between two steps and the loop simply isn't called again. reload builds a whole new `LoadedModel` and then swaps one pointer, so a broken file can never replace a working model.

## tests

```sh
python -m pytest
```

they use Radium's real code with tiny fake checkpoints in temp folders.
