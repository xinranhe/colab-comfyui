"""Start googlecolab/colab-mcp, but open a chosen notebook instead of the blank scratch notebook.

colab-mcp hard-codes the tab it opens (`/notebooks/empty.ipynb`). Opening a notebook whose metadata
requests a runtime type (see notebooks/runtime_l4.ipynb) lets Colab attach that GPU when the first cell
runs, so nobody has to click "Change runtime type".

Notebook path, relative to https://colab.research.google.com, from COLAB_MCP_NOTEBOOK:
  /github/<owner>/<repo>/blob/<branch>/<path>.ipynb   (default: this repo's notebooks/runtime_l4.ipynb)
  /drive/<file-id>                                     (a copy in your own Drive)
  /notebooks/empty.ipynb                               (colab-mcp's default)

Run through uvx so colab-mcp is installed on the fly (see .mcp.json):
  uvx --from git+https://github.com/googlecolab/colab-mcp@<sha> python tools/colab_mcp_launcher.py
"""

import os
import sys

DEFAULT = "/github/xinranhe/colab-comfyui/blob/main/notebooks/runtime_l4.ipynb"


def main() -> None:
    import colab_mcp
    import colab_mcp.session as session

    path = os.environ.get("COLAB_MCP_NOTEBOOK") or DEFAULT
    if not path.startswith("/"):
        path = "/" + path
    if not hasattr(session, "SCRATCH_PATH"):
        sys.exit("colab_mcp.session has no SCRATCH_PATH: colab-mcp changed; update this launcher")
    session.SCRATCH_PATH = path
    colab_mcp.main()


if __name__ == "__main__":
    main()
