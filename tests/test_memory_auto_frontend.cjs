// SPDX-License-Identifier: MIT-0
// Run this checkout's web extension with frontend events and DOM dependencies mocked.
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert');
const actual = path.resolve(__dirname, '../web/memory_auto.js');
const cases = [];
const handlers = new Map();
let extension;
let locale='ja';
const document={activeElement:null};
class Element{
 constructor(tag){this.tagName=tag;this.children=[];this.attrs={};this.style={};this.listeners=new Map();this.isConnected=false;this.open=false;}
 append(...children){for(const child of children){this.children.push(child);child.parent=this;child.isConnected=this.isConnected;}}
 setAttribute(name,value){this.attrs[name]=value;}
 getAttribute(name){return this.attrs[name];}
 addEventListener(name,fn,options={}){const rows=this.listeners.get(name)||[];rows.push({fn,once:options.once});this.listeners.set(name,rows);}
 emit(name,event={}){for(const row of [...(this.listeners.get(name)||[])]){row.fn(event);if(row.once)this.listeners.set(name,this.listeners.get(name).filter(r=>r!==row));}}
 querySelector(tag){for(const child of this.children){if(child.tagName===tag)return child;const found=child.querySelector(tag);if(found)return found;}return null;}
 focus(){document.activeElement=this;}
 remove(){if(this.parent)this.parent.children=this.parent.children.filter(c=>c!==this);this.parent=null;this.isConnected=false;}
 showModal(){this.open=true;}
 close(){this.open=false;this.emit('close');}
}
document.body=new Element('body');document.body.isConnected=true;
document.createElement=tag=>new Element(tag);
document.getElementById=id=>{const find=e=>e.id===id?e:e.children.map(find).find(Boolean);return find(document.body);};
const initialFocus=new Element('button');document.body.append(initialFocus);initialFocus.focus();
const node = {id:11, comfyClass:'WeightFerryMemoryAuto', widgets:[{name:'memory_mode', value:'Auto', callback(){}}],
    size:[300,100], setDirtyCanvas(){}, addCustomWidget(w){this.widgets.push(w);},
    addWidget(type,name,value,callback,options){this.widgets.push({type,name,value,callback,options});},
    setSize(value){this.size=value;}, computeSize(){return [360,240];}};
const app = {graph:{_nodes:[node]}, ui:{settings:{getSettingValue(){return locale;}}}, registerExtension(e){extension=e;}};
const api = {addEventListener(name,handler){handlers.set(name,handler);}};
const sandbox = {app, api, document, navigator:{language:'ja'}, window:{alert(){throw new Error('native alert must not be used');},open(){throw new Error('help must not navigate externally');}}, console};
vm.runInNewContext(fs.readFileSync(actual,'utf8').replace(/^import .*;\r?\n/gm,''),sandbox,{filename:actual});
function send(name,data){assert(handlers.has(name),name);handlers.get(name)({detail:data});}
function status(prompt='p1',generation='g1',state='applied'){send('weightferry.memory_status',{node_id:'11',prompt_id:prompt,generation,status:state,reason:'fixture'});}
function check(name,fn){try{fn();cases.push({name,pass:true});}catch(e){cases.push({name,pass:false,error:String(e)});}}
(async()=>{
 function Type(){};
 Type.prototype.onSerialize=function(data){data.original_hook_preserved=true;};
 await extension.beforeRegisterNodeDef(Type,{name:'WeightFerryMemoryAuto'});
 Type.prototype.onNodeCreated.call(node);extension.setup();
 check('initial-idle',()=>assert.equal(node._wfMemory.status,'idle'));
 check('run-start-clears-success',()=>{send('execution_start',{prompt_id:'p1'});assert.equal(node._wfMemory.status,'waiting');assert.equal(node._wfMemory.complete,false);});
 check('wrong-prompt-rejected',()=>{status('old');assert.equal(node._wfMemory.status,'waiting');});
 check('applied-before-success-unfinished',()=>{status();assert.equal(node._wfMemory.status,'applied');assert.equal(node._wfMemory.complete,false);});
 check('wrong-generation-rejected',()=>{status('p1','stale','error');assert.equal(node._wfMemory.status,'applied');});
 check('success-completes-current',()=>{send('execution_success',{prompt_id:'p1'});assert.equal(node._wfMemory.complete,true);});
 check('finished-rejects-late-event',()=>{status('p1','g1','error');assert.equal(node._wfMemory.status,'applied');});
 check('cache-does-not-prove-new-application',()=>{send('execution_start',{prompt_id:'p2'});send('execution_cached',{prompt_id:'p2',nodes:['11']});send('execution_success',{prompt_id:'p2'});assert.equal(node._wfMemory.status,'cached');assert.equal(node._wfMemory.complete,false);});
 for(const trigger of ['mode','connection','configure']){
  check('editing-'+trigger+'-rejects-old-event',()=>{send('execution_start',{prompt_id:'edit-'+trigger});status('edit-'+trigger,'g');
   if(trigger==='mode')node.widgets.find(w=>w.name==='memory_mode').callback();
   else Type.prototype[trigger==='connection'?'onConnectionsChange':'onConfigure'].call(node);
   status('edit-'+trigger,'g');assert.equal(node._wfMemory.status,'idle');
   send('execution_success',{prompt_id:'edit-'+trigger});assert.equal(node._wfMemory.complete,false);
  });
 }
 check('cancel-clears-applied',()=>{send('execution_start',{prompt_id:'p3'});status('p3','g3');send('execution_interrupted',{prompt_id:'p3'});assert.equal(node._wfMemory.status,'interrupted');assert.equal(node._wfMemory.complete,false);status('p3','g3');assert.equal(node._wfMemory.status,'interrupted');});
 check('error-clears-applied',()=>{send('execution_start',{prompt_id:'p4'});status('p4','g4');send('execution_error',{prompt_id:'p4'});assert.equal(node._wfMemory.status,'error');assert.equal(node._wfMemory.complete,false);});
 check('reconnect-clears-status',()=>{send('reconnecting',{});assert.equal(node._wfMemory.status,'idle');});
 check('runtime-widget-not-serialized',()=>assert(node.widgets.filter(w=>['memory_status','使い方 / Usage','詳細設定 / Advanced'].includes(w.name)).every(w=>w.options.serialize===false&&w.serialize===false)));
 // frontend1.57.4 LGraphNode serialiseWidgetValues/configureと同じtop-level serialize guard。
 const serialize=()=>node.widgets.filter(w=>w.serialize!==false).map(w=>w.value);
 check('serialized-workflow-only-memory-mode',()=>{const data={widgets_values:serialize()};Type.prototype.onSerialize.call(node,data);assert.equal(JSON.stringify(data.widgets_values),'["Auto"]');assert.equal(data.original_hook_preserved,true);});
 check('legacy-four-value-workflow-loads-and-resaves-one',()=>{const old=['ComfyUI standard','',null,null];let index=0;for(const widget of node.widgets){if(widget.serialize===false)continue;widget.value=old[index++];}assert.equal(index,1);assert.equal(JSON.stringify(serialize()),'["ComfyUI standard"]');node.widgets[0].value='Auto';});
 const help=()=>node.widgets.find(w=>w.name==='使い方 / Usage').callback();
 const dialog=()=>document.getElementById('weightferry-memory-help');
 check('help-dialog-accessible-name-and-description',()=>{help();const d=dialog();assert(d.open);assert.equal(d.getAttribute('role'),'dialog');assert.equal(d.getAttribute('aria-modal'),'true');assert.equal(document.getElementById(d.getAttribute('aria-labelledby')).textContent,'WeightFerry · 使い方');assert(document.getElementById(d.getAttribute('aria-describedby')).textContent.includes('モデル読込'));});
 check('help-dialog-close-button-focused',()=>assert.strictEqual(document.activeElement,dialog().querySelector('button')));
 check('help-dialog-does-not-duplicate',()=>{const d=dialog();help();assert.strictEqual(dialog(),d);assert.equal(document.body.children.filter(e=>e.tagName==='dialog').length,1);});
 check('help-dialog-shortcuts-do-not-propagate',()=>{let stopped=false;dialog().emit('keydown',{stopPropagation(){stopped=true;}});assert(stopped);});
 check('help-dialog-button-close-restores-focus',()=>{dialog().querySelector('button').emit('click');assert.equal(dialog(),undefined);assert.strictEqual(document.activeElement,initialFocus);});
 check('help-dialog-escape-cancel-restores-focus',()=>{help();let prevented=false;dialog().emit('cancel',{preventDefault(){prevented=true;}});assert(prevented);assert.equal(dialog(),undefined);assert.strictEqual(document.activeElement,initialFocus);});
 check('help-dialog-english-name-and-close',()=>{locale='en';help();const d=dialog();assert.equal(document.getElementById(d.getAttribute('aria-labelledby')).textContent,'WeightFerry · Usage');assert.equal(d.querySelector('button').textContent,'Close');assert(document.getElementById(d.getAttribute('aria-describedby')).textContent.includes('Connect Model Loader'));d.querySelector('button').emit('click');locale='ja';});
 check('help-dialog-disconnected-previous-focus-safe',()=>{const removed=new Element('button');removed.focus();help();dialog().close();assert.equal(dialog(),undefined);});
 const advanced=()=>node.widgets.find(w=>w.name==='詳細設定 / Advanced').callback();
 check('advanced-dialog-japanese-name-and-bundled-guide',()=>{advanced();const d=dialog();assert.equal(d.getAttribute('role'),'dialog');assert.equal(document.getElementById(d.getAttribute('aria-labelledby')).textContent,'WeightFerry · 詳細設定ガイド');const c=document.getElementById(d.getAttribute('aria-describedby'));assert(c.textContent.includes('WeightFerryDiT'));assert(c.textContent.includes('docs/USAGE_ja.md'));});
 check('advanced-guide-scroll-region-keyboard-focusable',()=>{const c=document.getElementById(dialog().getAttribute('aria-describedby'));assert.equal(c.tabIndex,0);assert(c.style.cssText.includes('overflow-y:auto'));assert(c.style.cssText.includes('max-height'));dialog().close();});
 check('usage-advanced-share-one-dialog-and-update-content',()=>{help();const d=dialog();advanced();assert.strictEqual(dialog(),d);assert.equal(document.body.children.filter(e=>e.tagName==='dialog').length,1);assert.equal(document.getElementById(d.getAttribute('aria-labelledby')).textContent,'WeightFerry · 詳細設定ガイド');d.querySelector('button').emit('click');assert.equal(dialog(),undefined);});
 check('advanced-dialog-english-guide-and-escape',()=>{locale='en';advanced();const d=dialog();assert.equal(document.getElementById(d.getAttribute('aria-labelledby')).textContent,'WeightFerry · Advanced guide');assert(document.getElementById(d.getAttribute('aria-describedby')).textContent.includes('docs/USAGE.md'));d.emit('cancel',{preventDefault(){}});assert.equal(dialog(),undefined);locale='ja';});
 const result={pass:cases.every(c=>c.pass),cases,scope:'actual web source in Node VM; mocked frontend events, no browser rendering', source:{path:fs.realpathSync(actual),sha256:require('crypto').createHash('sha256').update(fs.readFileSync(actual)).digest('hex')}};
 const out=process.argv[2];if(out){fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(result,null,2));console.log('[saved]',path.join(out,'result.json'));}
 console.log(JSON.stringify(result,null,2));process.exitCode=result.pass?0:1;
})().catch(e=>{console.error(e);process.exitCode=1;});
