"""
talk.py: the terminal version of the page. type the start of a story, the model keeps writing.

    python -m amethyst.talk                       keeps asking for beginnings
    python -m amethyst.talk "Once upon a time"    writes one story and quits

ctrl+c stops the story, or quits if nothing is being written. ctrl+d quits
(on windows: ctrl+z, then enter).
"""

import argparse
import math
import sys

from . import generate, radium


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m amethyst.talk", description="write stories in the terminal")
    p.add_argument("prompt", nargs="?", help="the start of a story. leave it out to be asked")
    p.add_argument("--temperature", type=float, default=0.8, help="low = safe picks, high = wild picks")
    p.add_argument("--top-k", type=int, default=40, help="only pick from the k most likely tokens")
    p.add_argument("--max-chars", type=int, default=500, help="stop after this many new characters")
    args = p.parse_args(argv)
    if not (args.temperature > 0 and math.isfinite(args.temperature)):
        p.error("--temperature has to be bigger than 0")
    if args.top_k < 1 or args.max_chars < 1:
        p.error("--top-k and --max-chars have to be at least 1")
    return args


def load():
    """the trained model if there is one, otherwise the random demo model."""
    if radium.CHECKPOINT_PATH.is_file():
        loaded = radium.load_checkpoint(radium.CHECKPOINT_PATH)
        print(f"step {loaded.step}, val loss {loaded.val_loss:.3f}, {loaded.n_params:,} weights on {loaded.device}")
    else:
        loaded = radium.load_demo(radium.TOKENIZER_PATH)
        print("untrained, output is random")
    return loaded


def write_story(loaded, prompt, args):
    unknown = generate.unknown_chars(loaded.tok, prompt)
    if unknown:
        print(f"(the model can't read: {' '.join(unknown)})")
    print(prompt, end="", flush=True)
    top_k = min(args.top_k, loaded.tok.vocab_size)  # can't pick from more tokens than exist
    try:
        for kind, text in generate.write(loaded, prompt, args.temperature, top_k, args.max_chars):
            if kind == "text":
                # flush, or the terminal would hold letters back until a line is full
                print(text, end="", flush=True)
    except KeyboardInterrupt:
        print(" (stopped)", end="")
    print("\n")


def main(argv=None):
    args = parse_args(argv)
    # some terminals can't show every character. print a ? instead of crashing
    sys.stdout.reconfigure(errors="replace")
    try:
        loaded = load()
        if args.prompt is not None:
            write_story(loaded, args.prompt, args)
            return
        while True:
            write_story(loaded, input("start of a story> "), args)
    except (radium.LoadError, ValueError) as e:  # ValueError = the model's scores are nan
        sys.exit(str(e))
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
