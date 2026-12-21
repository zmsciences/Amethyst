"""
server.py: connects the browser to the model.

    GET  /            the page
    GET  /api/status  what is loaded right now
    POST /api/reload  look for a newer checkpoint
    POST /api/write   start writing. the answer is a stream, one json object per line:

        {"type": "unknown", "chars": ["7"]}       only if the prompt has characters it can't read
        {"type": "text", "text": "O"}             many of these
        {"type": "done", "reason": "end"}         or "length"
        {"type": "error", "message": "..."}       instead of done, if the model breaks

every other error is {"error": "a sentence for the user"} with a 4xx or 5xx status.
there is no stop endpoint: the browser hangs up, and that stops the loop.
"""

import json
import threading
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import generate, radium

STATIC = Path(__file__).parent / "static"
MAX_PROMPT_CHARS = 100_000
MAX_NEW_CHARS = 5_000


class WriteRequest(BaseModel):
    """the json body of /api/write. pydantic rejects the request if a rule here is broken."""

    prompt: str = Field(max_length=MAX_PROMPT_CHARS)
    temperature: float = Field(0.8, gt=0, allow_inf_nan=False)
    top_k: int = Field(40, ge=1)  # the upper limit is the vocab size, checked in write()
    max_chars: int = Field(500, ge=1, le=MAX_NEW_CHARS)


class State:
    """the server's globals, in one place."""

    def __init__(self, checkpoint_path, tokenizer_path):
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.loaded = None  # LoadedModel, or None if nothing could be loaded
        self.load_error = None  # why the last load failed, or None
        self.writing = threading.Lock()  # held while a story is being written
        self.loading = threading.Lock()  # held while a model is being loaded

    def load(self):
        """load the checkpoint, or the demo model if there is none. raises LoadError.

        self.loaded only changes on the last step, so if anything fails the old model stays."""
        with self.loading:
            try:
                if self.checkpoint_path.is_file():
                    new = radium.load_checkpoint(self.checkpoint_path)
                elif self.loaded is None:
                    new = radium.load_demo(self.tokenizer_path)
                else:
                    raise radium.LoadError(f"no checkpoint at {self.checkpoint_path}")
            except radium.LoadError as e:
                self.load_error = str(e)
                raise
            self.loaded = new
            self.load_error = None

    def load_at_startup(self):
        """like load(), but a broken checkpoint falls back to the demo model.

        the page then opens with the reason on it, and reload works once the file is fixed."""
        try:
            self.load()
        except radium.LoadError as e:
            if self.checkpoint_path.is_file():
                try:
                    self.loaded = radium.load_demo(self.tokenizer_path)
                except radium.LoadError:
                    pass  # no demo either. keep the first error, it's the one to fix
            print(f"problem loading the model: {e}")

    def status(self):
        m = self.loaded
        info = {
            "ready": m is not None,
            "load_error": self.load_error,
            "max_new_chars": MAX_NEW_CHARS,
        }
        if m is not None:
            info |= {
                "trained": m.trained,
                "step": m.step,
                "train_loss": radium.json_number(m.train_loss),
                "val_loss": radium.json_number(m.val_loss),
                "device": m.device,
                "params": m.n_params,
                "vocab_size": m.tok.vocab_size,
            }
        return info


class WritingResponse(StreamingResponse):
    """a stream that lets go of the writing lock when it's over, however it ended.

    finished, crashed or the browser hung up: `finally` runs in every case."""

    def __init__(self, content, lock):
        super().__init__(content, media_type="application/x-ndjson")
        self.lock = lock

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.lock.release()


def error(status_code, message):
    return JSONResponse({"error": message}, status_code=status_code)


def json_line(**fields):
    return json.dumps(fields) + "\n"


async def stream(loaded, req):
    """run the writing loop and turn each step into a line of json."""
    unknown = generate.unknown_chars(loaded.tok, req.prompt)
    if unknown:
        yield json_line(type="unknown", chars=unknown)

    steps = generate.write(loaded, req.prompt, req.temperature, req.top_k, req.max_chars)
    try:
        # next(steps, None) runs the model once. it goes to a worker thread because it blocks,
        # and this thread also has to notice the browser hanging up. when that happens,
        # python stops this function at the `await` and the loop is over.
        while (step := await run_in_threadpool(next, steps, None)) is not None:
            kind, value = step
            if kind == "text":
                yield json_line(type="text", text=value)
            else:
                yield json_line(type="done", reason=value)
    except Exception as e:
        # the 200 status is already sent, so the error has to travel inside the stream
        yield json_line(type="error", message=f"the model stopped: {e}")


def create_app(checkpoint_path=radium.CHECKPOINT_PATH, tokenizer_path=radium.TOKENIZER_PATH):
    app = FastAPI(title="Amethyst", docs_url=None, redoc_url=None, openapi_url=None)
    state = State(checkpoint_path, tokenizer_path)
    state.load_at_startup()
    app.state.amethyst = state

    # only answer when the address bar says this machine. otherwise a website could point its
    # own domain name at 127.0.0.1 and talk to us through your browser
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RequestValidationError)
    async def bad_input(request: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        field = first["loc"][-1] if first["loc"] else "request"
        return error(422, f"{field}: {first['msg']}")

    @app.get("/api/status")
    async def status():
        return state.status()

    # plain `def`: fastapi runs it in a worker thread, so a slow load doesn't freeze the page
    @app.post("/api/reload")
    def reload():
        try:
            state.load()
        except radium.LoadError as e:
            return error(409, str(e))
        return state.status()

    @app.post("/api/write")
    async def write(req: WriteRequest):
        # take the pointer once. a reload can swap state.loaded while we write, and this
        # story then simply finishes on the model it started with
        loaded = state.loaded
        if loaded is None:
            return error(503, state.load_error)
        if req.top_k > loaded.tok.vocab_size:
            return error(422, f"top_k: this model only has {loaded.tok.vocab_size} tokens to pick from")
        if not state.writing.acquire(blocking=False):  # like pthread_mutex_trylock
            return error(409, "busy: Radium is already writing something. stop that one or wait for it")
        return WritingResponse(stream(loaded, req), state.writing)

    @app.get("/")
    async def page():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
