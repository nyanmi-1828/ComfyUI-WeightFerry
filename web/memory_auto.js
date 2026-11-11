// SPDX-License-Identifier: MIT-0
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const CLASS = "WeightFerryMemoryAuto";
const japanese = () => String(app.ui?.settings?.getSettingValue("Comfy.Locale") || navigator.language).startsWith("ja");
const labels = {
    idle: ["未実行 — 生成すると結果を表示", "Not run — generate to see the result"],
    waiting: ["今回の実行待ち（前回の状態を解除）", "Waiting for this run"],
    configured: ["設定済み・モデル実行待ち", "Configured; waiting for model execution"],
    not_needed: ["ストリーミング不要（自動設定の判定）", "Streaming not needed (planner decision)"],
    unsupported: ["対象外・標準処理（理由はログへ）", "Unsupported; standard path (see log)"],
    standard: ["ComfyUI標準（上流・全体設定は維持）", "ComfyUI standard (upstream settings kept)"],
    upstream: ["上流の省VRAM設定を維持", "Upstream streaming settings preserved"],
    applied: ["省VRAMを適用・モデル実行確認", "Streaming applied; model forward observed"],
    cached: ["キャッシュ利用・今回の適用は未確認", "Cached; application not verified this run"],
    error: ["実行失敗（実際のエラーを確認）", "Execution failed (see the error)"],
    interrupted: ["実行取消・完了していません", "Cancelled; execution did not complete"],
};
let activePrompt = null;
let finished = false;
const nodes = () => (app.graph?._nodes || []).filter(n => n.comfyClass === CLASS || n.type === CLASS);
const redraw = node => node.setDirtyCanvas?.(true, true);
function reset(node, status = "idle", prompt = null) {
    node._wfMemory = { status, prompt_id: prompt, generation: null, complete: false };
    redraw(node);
}
function invalidate(node) {
    reset(node);
    // Editing during sampling must not attribute an old model's event to the new configuration.
    node._wfMemoryBlockedPrompt = activePrompt;
}
function receive(data) {
    if (!data || !activePrompt || finished || data.prompt_id !== activePrompt) return;
    const node = nodes().find(n => String(n.id) === String(data.node_id));
    if (!node) return;
    if (node._wfMemoryBlockedPrompt === activePrompt) return;
    const prior = node._wfMemory;
    if (prior?.generation && prior.generation !== data.generation) return;
    node._wfMemory = { ...data, complete: false };
    redraw(node);
}

function showHelpDialog(titleText, helpText) {
    const id = "weightferry-memory-help";
    const existing = document.getElementById(id);
    if (existing) {
        document.getElementById(`${id}-title`).textContent = titleText;
        document.getElementById(`${id}-content`).textContent = helpText;
        existing.querySelector("button")?.focus();
        return;
    }
    const ja = japanese();
    const previousFocus = document.activeElement;
    const dialog = document.createElement("dialog");
    dialog.id = id;
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-labelledby", `${id}-title`);
    dialog.setAttribute("aria-describedby", `${id}-content`);
    dialog.style.cssText = "width:min(36rem,90vw);max-height:85vh;overflow:auto;box-sizing:border-box;"
        + "padding:1.25rem;border:1px solid var(--border-color,#666);border-radius:8px;"
        + "background:var(--comfy-menu-bg,#252525);color:var(--fg-color,#eee);"
        + "font:14px/1.6 sans-serif;box-shadow:0 8px 32px #0008;";
    const title = document.createElement("h2");
    title.id = `${id}-title`;
    title.textContent = titleText;
    title.style.cssText = "font-size:1.2rem;line-height:1.4;margin:0 0 1rem;";
    const content = document.createElement("div");
    content.id = `${id}-content`;
    content.tabIndex = 0;
    content.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere;max-height:calc(85vh - 10rem);overflow-y:auto;";
    content.textContent = helpText;
    const closeButton = document.createElement("button");
    closeButton.type = "button";
    closeButton.textContent = ja ? "閉じる" : "Close";
    closeButton.autofocus = true;
    closeButton.style.cssText = "display:block;margin:1.25rem 0 0 auto;padding:.4rem 1rem;"
        + "font:inherit;border:1px solid var(--border-color,#777);border-radius:4px;cursor:pointer;"
        + "background:var(--comfy-input-bg,#333);color:var(--input-text,var(--fg-color,#eee));";
    const close = () => dialog.close();
    closeButton.addEventListener("click", close);
    dialog.addEventListener("cancel", event => {
        event.preventDefault();
        close();
    });
    dialog.addEventListener("keydown", event => event.stopPropagation());
    dialog.addEventListener("close", () => {
        dialog.remove();
        if (previousFocus?.isConnected) previousFocus.focus?.();
    }, { once: true });
    dialog.append(title, content, closeButton);
    document.body.append(dialog);
    dialog.showModal();
    closeButton.focus();
}

function showUsageHelp() {
    const ja = japanese();
    showHelpDialog(ja ? "WeightFerry · 使い方" : "WeightFerry · Usage", ja
        ? "モデル読込 →（LoRA）→ このノード → KSampler の MODEL 入力へ接続します。\n\nAuto：必要なときだけ既存のストリーミングを設定します。精度・attention は変更しません。\nComfyUI standard：このノードの管理だけを解除します。上流ノード・全体設定は維持します。\n\n生成するとメモリ管理の状態を表示します。『設定済み』は適用済みではありません。『不要』は自動設定の判定です。キャッシュ・取消・エラーでは今回の成功を表示しません。\n\nこの表示は演算融合の適用を証明しません。CLIP・VAE はこのノードへ通しません。詳細は同梱 docs/USAGE_ja.md を参照してください。"
        : "Connect Model Loader → (LoRA) → this node → KSampler MODEL.\n\nAuto configures existing streaming only when needed. Precision and attention stay unchanged.\nComfyUI standard removes only this node's management; upstream and global settings remain.\n\nGenerate to see memory status. Configured is not applied; not needed is a planner decision. Cached, cancelled and failed runs do not prove success.\n\nThis display does not certify compute fusions. Do not connect CLIP or VAE here. See the bundled docs/USAGE.md for details.");
}

function showAdvancedHelp() {
    const ja = japanese();
    showHelpDialog(ja ? "WeightFerry · 詳細設定ガイド" : "WeightFerry · Advanced guide", ja
        ? [
            "手動設定が必要な場合は、ノード検索で『⚡ DiT Layer Streaming (Advanced / 詳細)』を探します。内部IDは WeightFerryDiT です。",
            "モデル読込 →（LoRA）→ 詳細ノード → KSampler の MODEL 入力へ接続します。同じ MODEL 線では簡単ノードと詳細ノードを重ねず、用途に合う方を一つ選びます。CLIP・VAE はこのノードへ通しません。",
            "まず auto_config をオンにして自動判定を使います。手動調整が必要な場合だけオフにし、resident_blocks や転送・保存先の設定を調整します。既存の環境変数による指定が優先される場合もあるため、生成時のログで結果を確認してください。",
            "VRAM予算は ComfyUI のモデル読込・活性やキャッシュの計画・VAE 等にも作用します。MODEL 一枝だけの上限ではありません。簡単ノードはこの予算を指定・リセットしません。",
            "attention の変更はメモリ管理と別に比較してください。詳細ノードの SageAttention 設定は共有モデルや全体へ作用し、オフにしても自動で元へ戻るとは限りません。比較時はモデル・LoRA・精度・attention・TF32・seed・sampler 等を揃えます。",
            "簡単ノードの ComfyUI standard は、その簡単ノードが追加した管理だけを解除します。上流の詳細ノード・別の MODEL 枝・起動引数・環境変数は維持します。詳細ノード自体のストリーミングを使わない場合は、その enabled をオフにしてください。全量GPU常駐を保証する指定ではありません。",
            "各設定の説明は、パッケージに同梱した docs/USAGE_ja.md を参照してください。",
        ].join("\n\n")
        : [
            "For manual settings, search for “⚡ DiT Layer Streaming (Advanced / 詳細)”. Its class ID is WeightFerryDiT.",
            "Connect Model Loader → (LoRA) → the advanced node → KSampler MODEL. Choose one simple or advanced memory node per MODEL connection; do not stack them for this setup. Keep CLIP and VAE on their usual connections.",
            "Start with auto_config on for automatic planning. Turn it off only when manual resident_blocks, transfer or storage settings are needed. Existing environment overrides can still take precedence, so check the generation log for the actual decision.",
            "The VRAM budget also affects ComfyUI model loading, activation / cache planning and VAE processing. It is not a limit confined to one MODEL branch. The simple node does not set or reset that budget.",
            "Compare attention changes separately from memory management. The advanced SageAttention options can affect shared models or the process and may not be undone by switching them off. Keep the model, LoRA, precision, attention, TF32, seed, sampler and other settings equal when comparing.",
            "ComfyUI standard on the simple node removes only that simple node's management. Upstream advanced nodes, other MODEL branches, launch options and environment settings remain. To stop streaming configured by the advanced node itself, turn its enabled switch off. This does not guarantee full GPU residency.",
            "For individual settings, read docs/USAGE.md bundled with this package.",
        ].join("\n\n"));
}

app.registerExtension({
    name: "WeightFerry.MemoryAuto",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== CLASS) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            invalidate(this);
            const node = this;
            this.addCustomWidget({
                name: "memory_status", type: "weightferry_memory_status", value: "",
                serialize: false,
                options: { serialize: false },
                computeSize: () => [330, 64],
                draw(ctx, _node, width, y) {
                    const state = node._wfMemory || { status: "idle" };
                    const ja = japanese();
                    const text = (labels[state.status] || labels.idle)[ja ? 0 : 1];
                    ctx.save();
                    ctx.fillStyle = "#ddd";
                    ctx.font = "12px sans-serif";
                    ctx.beginPath(); ctx.rect(10, y, width - 20, 64); ctx.clip();
                    ctx.fillText(text, 12, y + 18);
                    ctx.fillStyle = "#aaa";
                    ctx.fillText(state.complete ? (ja ? "今回の生成完了" : "This generation completed")
                        : (ja ? "メモリ管理の状態のみ表示" : "Memory management status only"), 12, y + 37);
                    if (state.generation) ctx.fillText(`run: ${String(state.prompt_id).slice(0, 8)} / ${state.generation.slice(0, 8)}`, 12, y + 55);
                    ctx.restore();
                },
            });
            this.addWidget("button", "使い方 / Usage", null,
                showUsageHelp,
                { serialize: false });
            this.addWidget("button", "詳細設定 / Advanced", null,
                showAdvancedHelp,
                { serialize: false });
            // LGraphNode uses widget.serialize for workflow save/restore; options.serialize
            // is used by ComfyUI's API prompt builder. Keep both contracts explicit.
            for (const widget of this.widgets || []) {
                if (["memory_status", "使い方 / Usage", "詳細設定 / Advanced"].includes(widget.name)) {
                    widget.serialize = false;
                }
            }
            const mode = this.widgets?.find(w => w.name === "memory_mode");
            if (mode) {
                const callback = mode.callback;
                mode.callback = function () { invalidate(node); return callback?.apply(this, arguments); };
            }
            this.setSize([Math.max(this.size[0], 360), this.computeSize()[1]]);
            return result;
        };
        for (const method of ["onConfigure", "onConnectionsChange"]) {
            const original = nodeType.prototype[method];
            nodeType.prototype[method] = function () {
                const result = original?.apply(this, arguments);
                invalidate(this);
                return result;
            };
        }
        // Cached historical UI output is deliberately ignored. Runtime events identify this prompt.
    },
    setup() {
        api.addEventListener("execution_start", event => {
            activePrompt = event.detail.prompt_id;
            finished = false;
            for (const node of nodes()) {
                node._wfMemoryBlockedPrompt = null;
                reset(node, "waiting", activePrompt);
            }
        });
        api.addEventListener("execution_cached", event => {
            if (event.detail.prompt_id !== activePrompt || finished) return;
            const ids = new Set(event.detail.nodes.map(String));
            for (const node of nodes()) if (ids.has(String(node.id)) && node._wfMemoryBlockedPrompt !== activePrompt) reset(node, "cached", activePrompt);
        });
        api.addEventListener("weightferry.memory_status", event => receive(event.detail));
        for (const [eventName, status] of [["execution_error", "error"], ["execution_interrupted", "interrupted"]]) {
            api.addEventListener(eventName, event => {
                if (event.detail.prompt_id !== activePrompt) return;
                finished = true;
                for (const node of nodes()) if (node._wfMemoryBlockedPrompt !== activePrompt) reset(node, status, activePrompt);
            });
        }
        api.addEventListener("execution_success", event => {
            if (event.detail.prompt_id !== activePrompt) return;
            finished = true;
            for (const node of nodes()) {
                const state = node._wfMemory;
                // A configured node need not have been sampled; a cached decision proves no new execution.
                if (state?.prompt_id === activePrompt && node._wfMemoryBlockedPrompt !== activePrompt
                    && ["applied", "not_needed", "standard", "unsupported", "upstream"].includes(state.status)) state.complete = true;
                redraw(node);
            }
        });
        api.addEventListener("reconnecting", () => {
            activePrompt = null; finished = true;
            for (const node of nodes()) reset(node);
        });
    },
});
