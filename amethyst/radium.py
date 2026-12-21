"""
radium.py: the only file that touches the Radium project.

it does two jobs:
    1. import Radium's own code (model.py, tokenizer.py, dataset.py) from its folder
    2. turn a checkpoint file into a LoadedModel, ready to write with

Radium's folder is read only for us. nothing in here writes to it.
"""

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

AMETHYST_ROOT = Path(__file__).resolve().parent.parent
RADIUM_DIR = Path(os.environ.get("RADIUM_DIR") or AMETHYST_ROOT.parent / "Radium").expanduser().resolve()
CHECKPOINT_PATH = Path(
    os.environ.get("RADIUM_CHECKPOINT") or RADIUM_DIR / "checkpoints" / "latest.pt"
).expanduser().resolve()
TOKENIZER_PATH = RADIUM_DIR / "data" / "tokenizer.json"

FORMAT_VERSION = 1  # the checkpoint layout this code understands


class LoadError(Exception):
    """a model could not be loaded. the message is written for the person at the keyboard."""


# ---- 1. import Radium's code ----
# without it there is nothing to run, so problems here raise SystemExit: python prints the
# message and quits, no traceback

if not (RADIUM_DIR / "model.py").is_file():
    raise SystemExit(
        f"no Radium code in {RADIUM_DIR}\n"
        "clone it next to Amethyst, or set RADIUM_DIR to the folder that has model.py"
    )

# sys.path is the list of folders `import` searches, in order. putting Radium first means
# `import model` finds Radium's model.py, a bit like adding -I to a C compiler.
sys.path.insert(0, str(RADIUM_DIR))

# python normally saves compiled files next to the source. not in Radium's folder, please
_old_setting = sys.dont_write_bytecode
sys.dont_write_bytecode = True
try:
    import model as radium_model
    import tokenizer as radium_tokenizer
    from dataset import get_device
    from tokenizer import EOT, EOT_ID, UNK_ID
finally:
    sys.dont_write_bytecode = _old_setting

if not hasattr(radium_model, "GPT"):
    raise SystemExit(
        f"{RADIUM_DIR / 'model.py'} has no GPT class\n"
        "that checkout is on an older branch. switch Radium to one that has the full model (PR 4 or later)"
    )
GPT, Config = radium_model.GPT, radium_model.Config

if not hasattr(radium_tokenizer, "from_spec"):
    raise SystemExit(
        f"{RADIUM_DIR / 'tokenizer.py'} is too old for this Amethyst\n"
        "update Radium to a version with the BPE tokenizer (PR 7 or later)"
    )


# ---- 2. load a model ----


@dataclass(frozen=True)
class LoadedModel:
    """everything that belongs to one loaded model, like a struct that is never changed.

    the server holds one pointer to the current LoadedModel. a reload builds a whole new one
    and then swaps the pointer, so nobody ever sees a new model with an old tokenizer."""

    model: torch.nn.Module
    tok: object  # needs .encode(text), .token_bytes(id) and .vocab_size
    device: str
    trained: bool  # False = demo mode, random weights
    step: int | None = None
    train_loss: float | None = None
    val_loss: float | None = None

    @property
    def ctx(self):
        return self.model.config.ctx

    @property
    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())


def make_tokenizer(spec):
    """checkpoint["tokenizer"] -> tokenizer object. Radium knows all of its own types."""
    try:
        return radium_tokenizer.from_spec(spec)
    except ValueError as e:
        raise LoadError(f"{e}. is Radium up to date?") from e


def load_checkpoint(path):
    """checkpoint file -> LoadedModel. every size comes from the file, none are assumed."""
    # weights_only=True matters: a .pt file is a pickle, and a plain pickle can run any code
    # when it's opened. this flag only lets tensors and simple values through.
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        # don't pass torch's own text on: it suggests weights_only=False, which is the unsafe way
        raise LoadError(
            f"can't read {path}: it's damaged, unfinished, or not a Radium checkpoint ({type(e).__name__})"
        ) from e

    if not isinstance(ckpt, dict):
        raise LoadError(f"{path} is not a Radium checkpoint")
    version = ckpt.get("format_version")
    if version != FORMAT_VERSION:
        raise LoadError(f"checkpoint format_version is {version}, and Amethyst only knows {FORMAT_VERSION}")

    try:
        tok = make_tokenizer(ckpt["tokenizer"])
        config = Config(**ckpt["config"])
        if tok.vocab_size != config.vocab_size:
            raise LoadError(
                f"the tokenizer has {tok.vocab_size} tokens but the model expects {config.vocab_size}"
            )
        model = GPT(config)
        model.load_state_dict(ckpt["model"])
        device = get_device()
        model.to(device).eval()
    except LoadError:
        raise
    except KeyError as e:
        raise LoadError(f"the checkpoint has no {e} entry") from e
    except Exception as e:
        raise LoadError(f"the checkpoint doesn't fit Radium's code: {_first_line(e)}") from e

    return LoadedModel(
        model=model,
        tok=tok,
        device=device,
        trained=True,
        step=ckpt.get("step"),
        train_loss=ckpt.get("train_loss"),
        val_loss=ckpt.get("val_loss"),
    )


def load_demo(tokenizer_path):
    """no checkpoint yet: a full size model with random weights. it writes noise, on purpose."""
    if not Path(tokenizer_path).is_file():
        raise LoadError(
            f"no checkpoint, and no {tokenizer_path} either. "
            "in the Radium folder, run: python download_data.py, then python prepare_data.py"
        )
    try:
        tok = radium_tokenizer.load(tokenizer_path)
    except Exception as e:
        raise LoadError(f"can't read {tokenizer_path}: {_first_line(e)}") from e
    device = get_device()
    model = GPT(Config(tok.vocab_size)).to(device).eval()
    return LoadedModel(model=model, tok=tok, device=device, trained=False)


def json_number(x):
    """json has no nan or infinity, and a training run gone wrong has a nan loss. send those as text."""
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def _first_line(e):
    """torch errors can be pages long. the start is the useful part."""
    text = " ".join(str(e).split()) or type(e).__name__
    return text if len(text) <= 300 else text[:300] + "..."
