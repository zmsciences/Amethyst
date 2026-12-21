"""python -m amethyst: load the model and start the server."""

import os
import sys

import uvicorn

from .server import create_app


def main():
    port = os.environ.get("AMETHYST_PORT", "8420")
    if not port.isdigit():
        sys.exit(f"AMETHYST_PORT has to be a number, not {port!r}")

    print("loading the model...")
    app = create_app()
    print(f"open http://127.0.0.1:{port}  (ctrl+c to quit)")
    # 127.0.0.1 = only this computer can connect. log_level hides a line per request
    uvicorn.run(app, host="127.0.0.1", port=int(port), log_level="warning")


main()
