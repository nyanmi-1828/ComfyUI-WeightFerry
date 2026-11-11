# SPDX-License-Identifier: MIT-0
# Copyright (c) 2026 nyanmi-1828
"""Small, model-only entry point; observations never install inference wrappers."""

import uuid
import weakref

from .common import _STATE_ATTR, _WRAPPER_KEY
from .dit_node import WeightFerryDiT
from .teardown import _teardown
from ..utils.logging import log_info


def _context():
    try:
        from comfy_execution.utils import get_executing_context
        return get_executing_context()
    except Exception:
        return None


def _functions(model, kind):
    found = set()
    for mapping in (getattr(model, kind, {}),
                    model.model_options.get("transformer_options", {}).get(kind, {})):
        for keyed in mapping.values():
            for values in keyed.values():
                found.update(values)
    return found


def _has_streaming(model):
    wrappers = model.model_options.get("transformer_options", {}).get("wrappers", {})
    return (getattr(model, "_weightferry_stream_owner", None) is not None
            or any(str(key).startswith(_WRAPPER_KEY) and values
                   for keyed in wrappers.values() for key, values in keyed.items()))


class _Observation:
    def __init__(self, node_id):
        self.node_id = str(node_id)
        self.generation = uuid.uuid4().hex
        ctx = _context()
        self.prompt_id = getattr(ctx, "prompt_id", None)
        self.status = "configured"
        self.reason = "Waiting for model execution"
        self.owners = []  # weak roots and opaque owner tokens, never ModelPatchers
        self.sent = None

    def payload(self, prompt_id=None):
        return dict(node_id=self.node_id, prompt_id=prompt_id or self.prompt_id,
                    generation=self.generation, status=self.status, reason=self.reason)

    def __call__(self, status, reason, root=None, owner=None):
        try:
            self._update(status, reason, root, owner)
        except Exception:
            pass  # even optional logging / context lookup must not break inference

    def _update(self, status, reason, root=None, owner=None):
        if root is not None:
            self.owners.append((weakref.ref(root), owner))
        self.status, self.reason = status, reason
        ctx = _context()
        prompt_id = getattr(ctx, "prompt_id", None) or self.prompt_id
        key = (prompt_id, status, reason)
        if self.sent == key:
            return
        self.sent = key
        # A log remains useful for API/headless use. No CUDA queries or synchronizations.
        log_info(f"Memory Auto [node={self.node_id}, run={prompt_id}, generation={self.generation}]: "
                 f"{status}: {reason}")
        try:
            from server import PromptServer
            server = PromptServer.instance
            server.send_sync("weightferry.memory_status", self.payload(prompt_id), server.client_id)
        except Exception:
            pass  # diagnostics are optional, including before a server exists

    def release(self):
        for root_ref, owner in self.owners:
            root = root_ref()
            state = getattr(root, _STATE_ATTR, None) if root is not None else None
            if state is not None and state.owner is owner:
                _teardown(root, "Memory Auto configuration changed")


class WeightFerryMemoryAuto:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "memory_mode": (["Auto", "ComfyUI standard"], {
                "default": "Auto",
                "tooltip": "Auto streams only when needed. ComfyUI standard removes only this node's "
                           "management; upstream settings, attention and global options are preserved.",
            }),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "configure"
    CATEGORY = "WeightFerry/streaming"
    TITLE = "WeightFerry · Memory Saver (Auto)"
    DESCRIPTION = "Automatic VRAM streaming after model loading / LoRA. Keeps the loader's precision and attention."

    def __init__(self):
        self._observation = None
        self._output = None
        self._callbacks = weakref.WeakSet()
        self._wrappers = weakref.WeakSet()

    def _without_own_management(self, model):
        """Usually the input is the original upstream patcher, unchanged across runs."""
        previous = self._observation
        if previous is None:
            return model
        previous.release()
        output = self._output() if self._output is not None else None
        if model is not output and not _functions(model, "callbacks").intersection(self._callbacks):
            return model
        # Preserve changes added downstream to our previous output, including LoRA,
        # patches and unrelated wrappers. Never substitute a saved upstream source.
        cleaned = model.clone()
        tokens = {owner for _, owner in previous.owners}
        if getattr(cleaned, "_weightferry_stream_owner", None) in tokens:
            del cleaned._weightferry_stream_owner
        for callbacks in (getattr(cleaned, "callbacks", {}),
                          cleaned.model_options.get("transformer_options", {}).get("callbacks", {})):
            for keyed in callbacks.values():
                for key, values in keyed.items():
                    keyed[key] = [value for value in values if value not in self._callbacks]
        for wrappers in (getattr(cleaned, "wrappers", {}),
                         cleaned.model_options.get("transformer_options", {}).get("wrappers", {})):
            for keyed in wrappers.values():
                for key, values in keyed.items():
                    keyed[key] = [value for value in values if value not in self._wrappers]
        return cleaned

    def configure(self, model, memory_mode="Auto", unique_id=""):
        if memory_mode not in ("Auto", "ComfyUI standard"):
            raise ValueError(f"Unknown memory_mode: {memory_mode!r}")
        model = self._without_own_management(model)
        observation = _Observation(unique_id)
        self._observation = observation
        self._output = None
        self._callbacks = weakref.WeakSet()
        self._wrappers = weakref.WeakSet()
        try:
            if memory_mode == "ComfyUI standard":
                result = model
                observation("standard", "This node's streaming is off; upstream and global settings are preserved")
            elif _has_streaming(model):
                # Chaining with a detailed/another simple node must not replace its management.
                result = model
                observation("upstream", "Upstream streaming settings are preserved")
            else:
                callbacks_before = _functions(model, "callbacks")
                wrappers_before = _functions(model, "wrappers")
                result, = WeightFerryDiT().apply_streaming(
                    model, auto_config=True, _observer=observation,
                    _preserve_attention=True, _manage_budget=False)
                if observation.owners:
                    self._callbacks.update(_functions(result, "callbacks") - callbacks_before)
                    self._wrappers.update(_functions(result, "wrappers") - wrappers_before)
                    self._output = weakref.ref(result)
            return {"ui": {"weightferry_memory": [observation.payload()]}, "result": (result,)}
        except Exception as exc:
            observation("error", f"Configuration failed: {type(exc).__name__}")
            raise
