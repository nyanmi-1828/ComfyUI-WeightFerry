# Memory Auto regression checks

Run these checks from any checkout; they do not need model files, ComfyUI, CUDA, or third-party test packages.

```bash
python tests/test_memory_auto.py
node tests/test_memory_auto_frontend.cjs
```

Python 3.10+ (CPython) and Node.js 18+ are sufficient. Each command exits nonzero on failure.
Use `--output-dir DIRECTORY` for the Python check, or pass `DIRECTORY` as the first argument to the Node check, to save `result.json`. No files are written by default.

The Python check loads this checkout's `streaming/memory_auto.py` with streaming/server dependencies stubbed. It checks ownership, cloning, cleanup, configuration generations, and precision/attention option preservation. The Node check executes this checkout's actual web extension in a VM with mocked frontend events and a small DOM fixture; it checks status lifetime, bundled help, and widget serialization. These checks do not establish CUDA streaming correctness, ComfyUI API compatibility, or browser rendering.

The existing `test_streaming.py` is a separate GPU integration check; see its own instructions.
