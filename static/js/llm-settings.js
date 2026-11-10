/* 问答页「模型设置」入口 — 齿轮按钮 + 模态：自选模型商/API Key，配置后查询链路走用户端点 */

(function () {
    const SLOT_ID = 'llmSettingsSlot';

    function el(tag, className) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        return node;
    }

    let providers = {};   // {pid: {label, base_url, default_model}}
    let current = null;   // {provider, model, masked_api_key, source}

    const SOURCE_NAMES = { user: '账号配置', visitor: '本浏览器配置', default: '服务器默认' };

    // ---------- topbar 齿轮 ----------

    function renderSlot(slot) {
        const btn = el('button', 'topbar-btn llm-settings-btn');
        btn.type = 'button';
        btn.title = '模型设置';
        btn.innerHTML = '<i class="fas fa-gear"></i><span>模型</span>';
        if (current && current.source !== 'default') btn.classList.add('active');
        btn.addEventListener('click', openModal);
        slot.innerHTML = '';
        slot.appendChild(btn);
    }

    // ---------- 模态 ----------

    let modal = null;

    function closeModal() {
        if (modal) { modal.remove(); modal = null; }
    }

    function openModal() {
        closeModal();
        modal = el('div', 'llm-modal-overlay');
        modal.addEventListener('click', (e) => { if (e.target === modal) closeModal(); });
        document.addEventListener('keydown', function onKey(e) {
            if (e.key === 'Escape') { closeModal(); document.removeEventListener('keydown', onKey); }
        });

        const box = el('div', 'llm-modal');

        const title = el('div', 'llm-modal-title');
        title.innerHTML = '<i class="fas fa-gear"></i>模型设置';
        box.appendChild(title);

        const desc = el('div', 'llm-modal-desc');
        desc.textContent = '配置后本页问答（含检索关键词提取）走你选择的模型端点；凭据仅保存在本站，不发送给第三方。';
        box.appendChild(desc);

        const form = el('div', 'llm-form');

        // provider 下拉
        const provRow = el('label', 'llm-field');
        provRow.innerHTML = '<span class="llm-label">模型商</span>';
        const provSel = el('select', 'llm-input');
        Object.entries(providers).forEach(([pid, p]) => {
            const opt = el('option');
            opt.value = pid;
            opt.textContent = p.label;
            provSel.appendChild(opt);
        });
        provRow.appendChild(provSel);
        form.appendChild(provRow);

        // API Key
        const keyRow = el('label', 'llm-field');
        keyRow.innerHTML = '<span class="llm-label">API Key</span>';
        const keyInput = el('input', 'llm-input');
        keyInput.type = 'password';
        keyInput.placeholder = '必填，仅用于连通性验证';
        keyInput.autocomplete = 'off';
        keyRow.appendChild(keyInput);
        form.appendChild(keyRow);

        // model
        const modelRow = el('label', 'llm-field');
        modelRow.innerHTML = '<span class="llm-label">模型名（可选）</span>';
        const modelInput = el('input', 'llm-input');
        modelInput.placeholder = providers[provSel.value] ? providers[provSel.value].default_model : '';
        modelRow.appendChild(modelInput);
        form.appendChild(modelRow);

        // base_url（custom 显示）
        const urlRow = el('label', 'llm-field llm-field-url');
        urlRow.innerHTML = '<span class="llm-label">Base URL（OpenAI 兼容）</span>';
        const urlInput = el('input', 'llm-input');
        urlInput.placeholder = 'http://localhost:11434/v1';
        urlRow.appendChild(urlInput);
        form.appendChild(urlRow);

        function syncPresetUI() {
            const pid = provSel.value;
            const p = providers[pid] || {};
            modelInput.placeholder = p.default_model || '必填，如 qwen3:8b';
            urlRow.style.display = pid === 'custom' ? '' : 'none';
        }
        provSel.addEventListener('change', syncPresetUI);
        syncPresetUI();

        // 预填当前配置
        if (current && current.source !== 'default' && providers[current.provider]) {
            provSel.value = current.provider;
            if (current.model !== (providers[current.provider] || {}).default_model) modelInput.value = current.model;
            if (current.provider === 'custom') urlInput.value = current.base_url || '';
            syncPresetUI();
        }

        box.appendChild(form);

        // 状态行
        const status = el('div', 'llm-status');
        const sourceName = SOURCE_NAMES[(current && current.source) || 'default'];
        if (current && current.source !== 'default') {
            status.classList.add('custom');
            status.innerHTML = '当前：<b>' + sourceName + '</b> · ' + current.provider + ' / '
                + current.model + ' · key <code>' + current.masked_api_key + '</code>';
        } else {
            status.innerHTML = '当前：<b>' + sourceName + '</b>';
        }
        box.appendChild(status);

        // 结果行（成功/失败双态）
        const err = el('div', 'llm-error');
        err.style.display = 'none';
        box.appendChild(err);

        function hideResult() {
            err.style.display = 'none';
            err.classList.remove('llm-ok');
        }

        function showError(msg) {
            err.classList.remove('llm-ok');
            err.textContent = msg;
            err.style.display = '';
        }

        function showOk(msg) {
            err.classList.add('llm-ok');
            err.innerHTML = msg;
            err.style.display = '';
        }

        function collectPayload() {
            return {
                provider: provSel.value,
                api_key: keyInput.value.trim(),
                model: modelInput.value.trim(),
                base_url: urlInput.value.trim(),
            };
        }

        function validateForm() {
            if (!keyInput.value.trim()) { showError('请填写 API Key'); return false; }
            if (provSel.value === 'custom' && !urlInput.value.trim()) { showError('自定义端点需填写 Base URL 与模型名'); return false; }
            return true;
        }

        async function fetchDetail(resp, fallback) {
            try {
                const data = await resp.json();
                if (data.detail && typeof data.detail === 'string') return data.detail;
            } catch (e) { /* 忽略 */ }
            return fallback;
        }

        // 按钮
        const actions = el('div', 'llm-actions');
        const resetBtn = el('button', 'llm-btn llm-btn-ghost');
        resetBtn.type = 'button';
        resetBtn.textContent = '恢复默认';
        resetBtn.addEventListener('click', async () => {
            resetBtn.disabled = true;
            try {
                const resp = await fetch('/api/settings/llm', { method: 'DELETE' });
                if (!resp.ok) throw new Error();
                closeModal();
                await refresh();
            } catch (e) {
                showError('恢复默认失败，请重试');
                resetBtn.disabled = false;
            }
        });

        const testBtn = el('button', 'llm-btn llm-btn-ghost');
        testBtn.type = 'button';
        testBtn.innerHTML = '<i class="fas fa-plug"></i>测试连接';
        testBtn.addEventListener('click', async () => {
            hideResult();
            if (!validateForm()) return;
            testBtn.disabled = true;
            testBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i>测试中…';
            try {
                const resp = await fetch('/api/settings/llm/test', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(collectPayload()),
                });
                if (!resp.ok) {
                    showError(await fetchDetail(resp, '测试失败，请重试'));
                } else {
                    const data = await resp.json();
                    const label = (providers[data.provider] || {}).label || data.provider;
                    showOk('<i class="fas fa-circle-check"></i> 连接成功 · ' + label + ' / '
                        + data.model + '（' + data.latency_ms + ' ms）');
                }
            } catch (e) {
                showError('网络错误，请重试');
            }
            testBtn.disabled = false;
            testBtn.innerHTML = '<i class="fas fa-plug"></i>测试连接';
        });

        const cancelBtn = el('button', 'llm-btn llm-btn-ghost');
        cancelBtn.type = 'button';
        cancelBtn.textContent = '关闭';
        cancelBtn.addEventListener('click', closeModal);

        const saveBtn = el('button', 'llm-btn llm-btn-primary');
        saveBtn.type = 'button';
        saveBtn.innerHTML = '<i class="fas fa-check"></i>验证并保存';
        saveBtn.addEventListener('click', async () => {
            hideResult();
            if (!validateForm()) return;
            saveBtn.disabled = true;
            saveBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i>验证中…';
            try {
                const resp = await fetch('/api/settings/llm', {
                    method: 'PUT',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(collectPayload()),
                });
                if (!resp.ok) {
                    showError(await fetchDetail(resp, '保存失败，请重试'));
                    saveBtn.disabled = false;
                    saveBtn.innerHTML = '<i class="fas fa-check"></i>验证并保存';
                    return;
                }
                closeModal();
                await refresh();
            } catch (e) {
                showError('网络错误，请重试');
                saveBtn.disabled = false;
                saveBtn.innerHTML = '<i class="fas fa-check"></i>验证并保存';
            }
        });

        actions.appendChild(resetBtn);
        actions.appendChild(el('span', 'llm-actions-spacer'));
        actions.appendChild(testBtn);
        actions.appendChild(cancelBtn);
        actions.appendChild(saveBtn);
        box.appendChild(actions);

        modal.appendChild(box);
        document.body.appendChild(modal);
    }

    // ---------- 加载 ----------

    async function refresh() {
        try {
            const resp = await fetch('/api/settings/llm');
            const data = await resp.json();
            providers = data.providers || {};
            current = data.current || null;
            const slot = document.getElementById(SLOT_ID);
            if (slot) renderSlot(slot);
        } catch (e) { /* 静默：入口不渲染也不影响问答 */ }
    }

    function init() {
        if (!document.getElementById(SLOT_ID)) return;
        refresh();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
