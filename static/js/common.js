/**
 * 全站公共工具（各页面 app js 之前同步加载，无 defer）。
 * 命名空间 window.AIGC；各 app 内以 const 别名接住，调用点不用改。
 */
(function () {
    "use strict";

    var SESSION_KEY = "graphrag_session_id";
    var ADMIN_TOKEN_KEY = "aigc_admin_token";

    /** HTML 文本转义（含引号，可安全用于属性插值；null/undefined → ""，0 不吞） */
    function escapeHtml(value) {
        if (value == null) return "";
        return String(value)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    /** 当前会话 ID；无本地会话回退 "default"（后端对 default 豁免归属校验） */
    function getSessionId() {
        return localStorage.getItem(SESSION_KEY) || "default";
    }

    function setSessionId(id) {
        if (id) localStorage.setItem(SESSION_KEY, id);
        else localStorage.removeItem(SESSION_KEY);
    }

    /** 无本地会话时向服务端申请一个；失败保持 "default" 回落（离线韧性） */
    function ensureSession() {
        if (localStorage.getItem(SESSION_KEY)) return Promise.resolve();
        return fetch("/api/sessions/new", { method: "POST" })
            .then(function (res) { return res.json(); })
            .then(function (data) {
                if (data.session_id) localStorage.setItem(SESSION_KEY, data.session_id);
            })
            .catch(function () { /* 静默 */ });
    }

    async function apiGet(url, headers) {
        const res = await fetch(url, { headers: headers || {} });
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
    }

    async function apiPost(url, body, headers) {
        const opts = { method: "POST", headers: Object.assign({ "Content-Type": "application/json" }, headers || {}) };
        if (body !== undefined) opts.body = JSON.stringify(body);
        const res = await fetch(url, opts);
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
    }

    /** 单例 toast：复用页面上的 #toast 元素（dashboard/review/teacher） */
    function showSingletonToast(msg, type) {
        const toast = document.getElementById("toast");
        if (!toast) return;
        toast.textContent = msg;
        toast.className = "quiz-toast " + type + " show";
        setTimeout(() => { toast.className = "quiz-toast"; }, 3000);
    }

    /** 堆叠 toast：#toastWrap 容器内追加，最多同屏 5 条（quiz/trial） */
    function showStackedToast(msg, type) {
        const wrap = document.getElementById("toastWrap");
        if (!wrap) return;
        while (wrap.children.length >= 5) wrap.firstChild.remove(); // 防刷屏
        const toast = document.createElement("div");
        toast.className = "quiz-toast " + (type || "success");
        toast.textContent = msg;
        wrap.appendChild(toast);
        requestAnimationFrame(() => toast.classList.add("show"));
        setTimeout(() => {
            toast.classList.remove("show");
            setTimeout(() => toast.remove(), 300);
        }, 3000);
    }

    /** 管理端点请求头（X-Admin-Token，本地未存则空对象） */
    function adminHeaders() {
        const t = localStorage.getItem(ADMIN_TOKEN_KEY) || "";
        return t ? { "X-Admin-Token": t } : {};
    }

    const ROLE_NAMES = { teacher: "教师", admin: "管理员" };

    window.AIGC = {
        escapeHtml: escapeHtml,
        getSessionId: getSessionId,
        setSessionId: setSessionId,
        ensureSession: ensureSession,
        apiGet: apiGet,
        apiPost: apiPost,
        showSingletonToast: showSingletonToast,
        showStackedToast: showStackedToast,
        adminHeaders: adminHeaders,
        ROLE_NAMES: ROLE_NAMES,
    };
})();
