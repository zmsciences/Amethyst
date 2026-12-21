"""
generate.py: the writing loop. text goes in, new text comes out one piece at a time.

shapes: B = batch (always 1 here), T = tokens in the window, V = vocab size
"""

import codecs

import torch

from .radium import EOT, EOT_ID, UNK_ID


def encode_prompt(tok, prompt):
    """what the user typed -> list of ids, ready for the model.

    in the training data every story starts with <|endoftext|> and a newline, so we put
    those two in front. that tells the model "a new story starts here"."""
    ids = [EOT_ID]
    # tok.encode turns the literal text <|endoftext|> into the real "story is over" token.
    # text someone typed should stay text, so we encode that word in two halves, and then
    # the tokenizer never sees it whole.
    half = len(EOT) // 2
    for n, piece in enumerate(("\n" + prompt).split(EOT)):
        if n > 0:
            ids += tok.encode(EOT[:half]) + tok.encode(EOT[half:])
        ids += tok.encode(piece)
    return ids


def unknown_chars(tok, prompt):
    """characters the model has no id for, each one once, in the order they were typed."""
    return [ch for ch in dict.fromkeys(prompt) if UNK_ID in tok.encode(ch)]


@torch.no_grad()  # we never train here, so torch doesn't need to remember anything for gradients
def next_id(model, ids, temperature, top_k):
    """pick the token that comes after ids. returns one int."""
    window = ids[-model.config.ctx :]  # the model can't see further back than ctx tokens
    device = next(model.parameters()).device
    idx = torch.tensor([window], dtype=torch.int64, device=device)  # (1, T)
    logits, _ = model(idx)  # (1, T, V)

    # only the last position guesses something new. the rest happens on the cpu, in float64,
    # so it works the same on every device. cpu() has to come first: apple gpus have no float64
    scores = logits[0, -1].cpu().double()  # (V,)
    if torch.isnan(scores).any():
        raise ValueError("the model returned nan instead of scores. this checkpoint is probably broken")
    scores[UNK_ID] = float("-inf")  # never write the "unknown character" token

    best, best_ids = torch.topk(scores, top_k)  # (k,) and (k,), biggest first
    # temperature: dividing by a small number stretches the gaps between scores (safe picks),
    # dividing by a big one shrinks them (wild picks). subtracting the biggest score first
    # changes nothing after softmax, but keeps a tiny temperature from overflowing to infinity
    probs = torch.softmax((best - best[0]) / temperature, dim=-1)  # (k,), adds up to 1
    choice = torch.multinomial(probs, 1)  # (1,), a weighted dice roll
    return best_ids[choice].item()


def write(loaded, prompt, temperature, top_k, max_chars):
    """generator that yields ("text", piece) for every new piece, then ("done", reason) once.

    a python generator is a function that pauses at every yield and picks up from there on the
    next call. in C this would be a struct with `ids` and `written` in it plus a step()
    function. nothing runs between calls, so to stop it you just don't call it again."""
    ids = encode_prompt(loaded.tok, prompt)
    # one token can be half of a character (an emoji is 4 bytes and can be 4 tokens). this decoder
    # keeps unfinished bytes to itself and hands the character over once it's complete
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    written = 0
    while written < max_chars:
        new = next_id(loaded.model, ids, temperature, top_k)
        if new == EOT_ID:
            yield "done", "end"  # the model decided the story is over
            return
        ids.append(new)
        # one token can also be a whole word, so cut the last one if it goes past the limit
        piece = decoder.decode(loaded.tok.token_bytes(new))[: max_chars - written]
        if piece:
            written += len(piece)
            yield "text", piece
    yield "done", "length"
