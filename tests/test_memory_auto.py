# SPDX-License-Identifier: MIT-0
"""CPU lifecycle checks for this checkout; no ComfyUI, torch, or model files needed."""
import argparse
import copy
import importlib.util
import json
import hashlib
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import traceback
import weakref

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'streaming/memory_auto.py'
sys.dont_write_bytecode = True


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output-dir', type=Path); a = p.parse_args()
    if a.output_dir is not None:
        a.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = 'verify_wf'
    modules = {}
    for name in [prefix, prefix + '.streaming', prefix + '.utils', prefix + '.streaming.common',
                 prefix + '.streaming.dit_node', prefix + '.streaming.teardown', prefix + '.utils.logging']:
        module = ModuleType(name); module.__path__ = []; modules[name] = module; sys.modules[name] = module
    common = modules[prefix + '.streaming.common']; common._STATE_ATTR = '_weightferry_stream_state'; common._WRAPPER_KEY = 'weightferry_dit'
    released = []; logs = []
    def teardown(root, reason):
        released.append((root, root._weightferry_stream_state.owner)); root._weightferry_stream_state = None
    modules[prefix + '.streaming.teardown']._teardown = teardown
    modules[prefix + '.utils.logging'].log_info = logs.append

    class Root:
        def __init__(self): self._weightferry_stream_state = None

    class Model:
        def __init__(self, behavior='stream', root=None):
            self.behavior = behavior; self.model = root or Root()
            self.model_options = {'transformer_options': {'wrappers': {}}}; self.callbacks = {}
        def clone(self):
            out = Model(self.behavior, self.model); out.model_options = copy.deepcopy(self.model_options)
            out.callbacks = copy.deepcopy(self.callbacks)
            if hasattr(self, 'patches'): out.patches = copy.deepcopy(self.patches)
            if hasattr(self, '_weightferry_stream_owner'): out._weightferry_stream_owner = self._weightferry_stream_owner
            return out

    class Detail:
        def apply_streaming(self, model, **options):
            assert options == dict(auto_config=True, _observer=options['_observer'], _preserve_attention=True, _manage_budget=False)
            observer = options['_observer']; out = model.clone()
            if model.behavior in ('not_needed', 'unsupported'):
                observer(model.behavior, 'fixture'); return (out,)
            if model.behavior == 'error': raise ValueError('fixture-error')
            owner = object(); observer('configured', 'fixture', root=model.model, owner=owner)
            out._weightferry_stream_owner = owner
            out.callbacks = {'on_load': {'weightferry': [lambda: None]}}
            out.model_options['transformer_options']['wrappers'] = {'diffusion_model': {'weightferry_dit': [lambda: None]}}
            return (out,)
    modules[prefix + '.streaming.dit_node'].WeightFerryDiT = Detail
    spec = importlib.util.spec_from_file_location(prefix + '.streaming.memory_auto', SOURCE)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    context = SimpleNamespace(prompt_id='prompt-A'); m._context = lambda: context
    cases = []; result = {'pass': False, 'cases': cases, 'scope': 'actual memory_auto module; detail streaming and server are dependency stubs', 'source': {'path': str(SOURCE.resolve()), 'sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest()}}
    def check(name, value):
        cases.append({'name': name, 'pass': bool(value)})
        if not value: raise AssertionError(name)
    def configure(node, model, mode='Auto', nid='1'):
        return node.configure(model, mode, unique_id=nid)
    try:
        before = dict(os.environ)
        source = Model(); node = m.WeightFerryMemoryAuto(); first = configure(node, source)
        out = first['result'][0]; obs = node._observation
        check('configured-is-not-applied', obs.status == 'configured')
        source.model._weightferry_stream_state = SimpleNamespace(owner=out._weightferry_stream_owner)
        standard = configure(node, source, 'ComfyUI standard')
        check('original-upstream-own-state-released', standard['result'][0] is source and source.model._weightferry_stream_state is None and len(released) == 1)
        check('mode-switch-new-generation', standard['ui']['weightferry_memory'][0]['generation'] != first['ui']['weightferry_memory'][0]['generation'])
        first = configure(node, source); out = first['result'][0]
        check('auto-standard-auto', hasattr(out, '_weightferry_stream_owner'))
        other_owner = object(); source.model._weightferry_stream_state = SimpleNamespace(owner=other_owner)
        configure(node, source, 'ComfyUI standard')
        check('other-owner-retained', source.model._weightferry_stream_state.owner is other_owner)
        first = configure(node, source); out = first['result'][0]
        chained = configure(m.WeightFerryMemoryAuto(), out)
        check('chained-node-preserves-upstream', chained['result'][0] is out and chained['ui']['weightferry_memory'][0]['status'] == 'upstream')
        # Reusing the output removes only this node's management.
        restored = configure(node, out, 'ComfyUI standard')
        check('own-output-removes-only-own-management', not m._has_streaming(restored['result'][0]) and restored['result'][0].model is source.model)
        # 外部ノードが同じoutput objectへpatchやwrapperを足した後の解除で消さない。
        changing = m.WeightFerryMemoryAuto(); modified = configure(changing, source)['result'][0]
        modified.patches = {'fixture-lora': [('patch', .5)]}
        external = lambda value: value
        modified.model_options['transformer_options']['wrappers']['diffusion_model']['external'] = [external]
        clean_modified = configure(changing, modified, 'ComfyUI standard')['result'][0]
        check('direct-output-added-patches-retained', getattr(clean_modified, 'patches', {}) == modified.patches)
        check('direct-output-added-wrapper-retained', external in m._functions(clean_modified, 'wrappers'))
        for behavior in ('not_needed', 'unsupported'):
            node2 = m.WeightFerryMemoryAuto(); value = configure(node2, Model(behavior))
            check(behavior + '-no-wrapper-owner', not hasattr(value['result'][0], '_weightferry_stream_owner') and not node2._observation.owners and value['ui']['weightferry_memory'][0]['status'] == behavior)
        # ノードがsource/outputを保持せず、GCを待たずにpatcherが消える。
        fresh = m.WeightFerryMemoryAuto(); temporary = Model(); value = configure(fresh, temporary)
        source_ref = weakref.ref(temporary); output_ref = weakref.ref(value['result'][0]); del temporary, value
        check('weak-patcher-lifetime', source_ref() is None and output_ref() is None)
        # 元sourceが消えた結果clone/LoRA経路は自分のcallbackだけを除去する。
        fresh = m.WeightFerryMemoryAuto(); temporary = Model(); value = configure(fresh, temporary); out = value['result'][0]
        del temporary, value
        cloned = out.clone(); del out
        clean = configure(fresh, cloned, 'ComfyUI standard')['result'][0]
        check('own-clone-cleans-callbacks', not m._has_streaming(clean) and not m._functions(clean, 'callbacks'))
        bad = m.WeightFerryMemoryAuto()
        try: configure(bad, Model('error'))
        except ValueError: pass
        else: raise AssertionError('configuration-error-lost')
        check('configuration-error-state', bad._observation.status == 'error')
        try: configure(bad, Model(), 'unknown-mode')
        except (ValueError, TypeError): pass
        else: raise AssertionError('unknown-mode-must-be-rejected')
        check('unknown-mode-rejected', True)
        context.prompt_id = 'prompt-B'; newmodel = Model('not_needed'); value = configure(node, newmodel, nid='8')
        payload = value['ui']['weightferry_memory'][0]
        check('model-switch-prompt-generation', payload['node_id'] == '8' and payload['prompt_id'] == 'prompt-B' and payload['status'] == 'not_needed')
        check('no-environment-changes', dict(os.environ) == before)
        result['pass'] = all(c['pass'] for c in cases)
    except BaseException:
        result['error'] = traceback.format_exc(); print(result['error'])
    if a.output_dir is not None:
        path = a.output_dir / 'result.json'
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print('[saved]', path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('=> PASS' if result['pass'] else '=> FAIL')
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
