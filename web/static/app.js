let currentJob = null;
let currentPageIdx = 1;
let currentViewMode = "compare";

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initControls();
  loadStatus();
  loadJobs();
  loadTraces();
});

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "trace") loadTraces();
    });
  });

  document.querySelectorAll(".view-toggles .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".view-toggles .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentViewMode = btn.dataset.view;
      renderCurrentPage();
    });
  });
}

function initControls() {
  document.getElementById("runDemoBtn").addEventListener("click", runDemoTranslation);
  document.getElementById("uploadInput").addEventListener("change", handleUpload);
  document.getElementById("jobSelect").addEventListener("change", (e) => {
    if (e.target.value) fetchJob(e.target.value);
  });
  document.getElementById("refreshTracesBtn").addEventListener("click", loadTraces);
  document.getElementById("runEvalBtn").addEventListener("click", runEval);
}

async function loadStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  const el = document.getElementById("statusPills");
  const textOk = data.text_llm.configured;
  const visOk = data.vision_llm.configured;
  el.innerHTML = `
    <span class="pill ${textOk ? "ok" : "warn"}">Text LLM: ${data.text_llm.model} (${textOk ? "已配置" : "未配置Key"})</span>
    <span class="pill ${visOk ? "ok" : "warn"}">Vision LLM: ${data.vision_llm.model} (${visOk ? "已配置" : "本地CV/侧车"})</span>
  `;
  if (!textOk) {
    document.getElementById("mockCheckbox").checked = true;
  }
}

async function loadJobs() {
  const res = await fetch("/api/jobs");
  const data = await res.json();
  const sel = document.getElementById("jobSelect");
  sel.innerHTML = `<option value="">选择已有汉化任务 (${data.jobs.length})...</option>`;
  data.jobs.forEach((j) => {
    const opt = document.createElement("option");
    opt.value = j.job_id;
    opt.textContent = `${j.series_name} / ${j.chapter_name} (${j.pages_count}页)`;
    sel.appendChild(opt);
  });
  if (!currentJob && data.jobs.length > 0) {
    fetchJob(data.jobs[0].job_id);
  }
}

async function fetchJob(jobId) {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) return;
  currentJob = await res.json();
  currentPageIdx = currentJob.pages?.[0]?.page_index || 1;
  renderPageSwitcher();
  renderCurrentPage();
}

async function runDemoTranslation() {
  const mode = document.getElementById("modeSelect").value;
  const mock = document.getElementById("mockCheckbox").checked;
  const proof = document.getElementById("proofreadCheckbox").checked;
  setLoading(true);
  try {
    const res = await fetch(`/api/translate/demo?mode=${mode}&mock=${mock}&enable_proofread=${proof}`, {
      method: "POST",
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.detail || "运行失败");
      return;
    }
    currentJob = data;
    currentPageIdx = data.pages?.[0]?.page_index || 1;
    renderPageSwitcher();
    renderCurrentPage();
    loadJobs();
    loadTraces();
  } finally {
    setLoading(false);
  }
}

async function handleUpload(e) {
  const files = e.target.files;
  if (!files || files.length === 0) return;
  const form = new FormData();
  for (const f of files) form.append("files", f);
  form.append("mode", document.getElementById("modeSelect").value);
  form.append("mock", document.getElementById("mockCheckbox").checked);
  form.append("enable_proofread", document.getElementById("proofreadCheckbox").checked);
  setLoading(true);
  try {
    const res = await fetch("/api/translate/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      alert(data.detail || "上传汉化失败");
      return;
    }
    currentJob = data;
    currentPageIdx = data.pages?.[0]?.page_index || 1;
    renderPageSwitcher();
    renderCurrentPage();
    loadJobs();
  } finally {
    setLoading(false);
    e.target.value = "";
  }
}

function setLoading(flag) {
  document.getElementById("loadingBanner").classList.toggle("hidden", !flag);
  document.getElementById("runDemoBtn").disabled = flag;
}

function renderPageSwitcher() {
  const box = document.getElementById("pageSwitcher");
  if (!currentJob) { box.innerHTML = ""; return; }
  box.innerHTML = currentJob.pages
    .map((p) => `<button class="chip ${p.page_index === currentPageIdx ? "active" : ""}" onclick="selectPage(${p.page_index})">第 ${p.page_index} 页</button>`)
    .join("");
}

window.selectPage = function(idx) {
  currentPageIdx = idx;
  renderPageSwitcher();
  renderCurrentPage();
};

function renderCurrentPage() {
  if (!currentJob) return;
  const page = currentJob.pages.find((p) => p.page_index === currentPageIdx);
  if (!page) return;
  const stage = document.getElementById("imageStage");
  const bust = Date.now();
  const srcUrl = `/api/image?path=${encodeURIComponent(page.source_image_path)}`;
  const clnUrl = `/api/image?path=${encodeURIComponent(page.cleaned_image_path)}&t=${bust}`;
  const zhUrl = `/api/image?path=${encodeURIComponent(page.translated_image_path)}&t=${bust}`;

  if (currentViewMode === "compare") {
    stage.className = "image-stage compare";
    stage.innerHTML = `
      <figure class="img-frame"><figcaption>日文原图 (${page.page_name})</figcaption><img src="${srcUrl}" /></figure>
      <figure class="img-frame"><figcaption>中文汉化成品</figcaption><img src="${zhUrl}" /></figure>
    `;
  } else if (currentViewMode === "translated") {
    stage.className = "image-stage single";
    stage.innerHTML = `<figure class="img-frame"><figcaption>中文汉化成品</figcaption><img src="${zhUrl}" /></figure>`;
  } else {
    stage.className = "image-stage single";
    stage.innerHTML = `<figure class="img-frame"><figcaption>智能涂白底图（气泡边框保留）</figcaption><img src="${clnUrl}" /></figure>`;
  }

  const qa = page.qa_history?.slice(-1)[0];
  const st = page.agent_stats || {};
  document.getElementById("pageMetaBar").innerHTML = `
    <span>模式: <b>${st.mode || "-"}</b></span>
    <span>Agent 步数: <b>${st.steps ?? "-"}</b></span>
    <span>工具调用: <b>${st.tool_calls ?? "-"}</b></span>
    <span>校对评分: <b>${qa ? qa.overall_score + "/10" : "未开启"}</b></span>
    <span>剧情摘要: ${page.page_summary || "-"}</span>
  `;

  const list = document.getElementById("regionsList");
  list.innerHTML = page.regions
    .sort((a, b) => a.order - b.order)
    .map((r) => `
      <div class="region-card">
        <div class="region-head">
          <span><b>#${r.order} ${r.id}</b> · ${r.speaker || "未知"}</span>
          <span class="badge">${r.kind} · ${r.layout_metric ? r.layout_metric.font_size + "px" : ""}</span>
        </div>
        <div class="jp-src">日文：${escapeHtml(r.source_text || "(空)")}</div>
        <textarea id="zh-${r.id}">${escapeHtml(r.translated_text || "")}</textarea>
        <div class="region-controls">
          <select id="ori-${r.id}">
            <option value="" ${!r.orientation_override ? "selected" : ""}>自动方向</option>
            <option value="vertical" ${r.orientation_override === "vertical" ? "selected" : ""}>强制竖排</option>
            <option value="horizontal" ${r.orientation_override === "horizontal" ? "selected" : ""}>强制横排</option>
          </select>
          <input type="number" id="fs-${r.id}" placeholder="字号" value="${r.font_size_override || ""}" style="width:72px" />
          <button class="btn small primary" onclick="retypesetRegion('${r.id}')">重新嵌字</button>
        </div>
      </div>
    `)
    .join("");
}

window.retypesetRegion = async function(regionId) {
  if (!currentJob) return;
  const text = document.getElementById(`zh-${regionId}`).value;
  const ori = document.getElementById(`ori-${regionId}`).value || null;
  const fsRaw = document.getElementById(`fs-${regionId}`).value;
  const fs = fsRaw ? parseInt(fsRaw, 10) : null;

  const res = await fetch(`/api/jobs/${encodeURIComponent(currentJob.job_id)}/page/${currentPageIdx}/update-region`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      region_id: regionId,
      translated_text: text,
      orientation_override: ori,
      font_size_override: fs,
      enabled: true,
    }),
  });
  if (!res.ok) {
    alert("重新嵌字失败");
    return;
  }
  const updatedPage = await res.json();
  const idx = currentJob.pages.findIndex((p) => p.page_index === currentPageIdx);
  if (idx >= 0) currentJob.pages[idx] = updatedPage;
  renderCurrentPage();
};

async function loadTraces() {
  const res = await fetch("/api/traces");
  const data = await res.json();
  const list = document.getElementById("traceList");
  if (!data.traces.length) {
    list.innerHTML = `<div class="empty-state small">暂无 Trace 日志</div>`;
    return;
  }
  list.innerHTML = data.traces
    .map((t) => `
      <div class="trace-item" onclick="openTrace('${t.trace_file}', this)">
        <div><b>${t.run_id}</b></div>
        <div style="color:var(--muted)">LLM: ${t.llm_calls} · Tools: ${t.tool_calls} · Tok: ${t.total_tokens}</div>
      </div>
    `)
    .join("");
}

window.openTrace = async function(fileName, elem) {
  document.querySelectorAll(".trace-item").forEach((x) => x.classList.remove("active"));
  if (elem) elem.classList.add("active");
  const res = await fetch(`/api/traces/${encodeURIComponent(fileName)}`);
  const data = await res.json();
  const s = data.summary;
  document.getElementById("traceSummary").innerHTML = `
    <b>${s.run_id}</b> |
    LLM 调用: <b>${s.llm_calls}</b> |
    工具调用: <b>${s.tool_calls}</b> (错误 ${s.tool_errors}) |
    护栏拦截: <b>${s.guardrail_failures}</b> |
    总 Token: <b>${s.total_tokens}</b> |
    预估成本: <b>$${s.estimated_cost_usd}</b> |
    总耗时: <b>${s.total_elapsed_ms} ms</b>
  `;
  const tl = document.getElementById("traceTimeline");
  tl.innerHTML = data.events
    .map((ev) => `
      <div class="ev-card ${ev.event_type}">
        <div class="row-between">
          <b>#${ev.seq} [${ev.event_type}]</b>
          <span style="color:var(--muted)">+${ev.elapsed_ms} ms</span>
        </div>
        <pre>${escapeHtml(JSON.stringify(ev.payload, null, 2))}</pre>
      </div>
    `)
    .join("");
};

async function runEval() {
  const mode = document.getElementById("evalMode").value;
  const k = parseInt(document.getElementById("evalK").value, 10) || 1;
  const mock = document.getElementById("evalMock").checked;
  const box = document.getElementById("evalResult");
  box.innerHTML = `<div class="empty-state">正在运行量化 Eval 跑批（mode=${mode}, k=${k}）...</div>`;
  const res = await fetch("/api/eval/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, k, mock, limit: 12 }),
  });
  const r = await res.json();
  const passKKey = `pass^${r.k}`;
  box.innerHTML = `
    <div class="eval-metrics">
      <div class="metric-box"><div class="label">单次通过率</div><div class="val">${(r.single_trial_pass_rate * 100).toFixed(1)}%</div></div>
      <div class="metric-box"><div class="label">${passKKey} 一致性</div><div class="val">${(r[passKKey] * 100).toFixed(1)}%</div></div>
      <div class="metric-box"><div class="label">平均步数 / 工具</div><div class="val">${r.avg_steps} / ${r.avg_tool_calls}</div></div>
      <div class="metric-box"><div class="label">总 Token</div><div class="val">${r.total_tokens}</div></div>
      <div class="metric-box"><div class="label">平均耗时</div><div class="val">${r.avg_latency_ms} ms</div></div>
    </div>
    <table class="eval-table">
      <thead><tr><th>Case ID</th><th>类别</th><th>结果</th><th>样例译文</th><th>步数</th><th>Token</th></tr></thead>
      <tbody>
        ${r.cases.map((c) => `
          <tr>
            <td><code>${c.case_id}</code></td>
            <td>${c.category}</td>
            <td class="${c.pass_pow_k ? "pass-tag" : "fail-tag"}">${c.pass_pow_k ? "PASS" : "FAIL"} (${(c.pass_rate * 100).toFixed(0)}%)</td>
            <td>${escapeHtml(JSON.stringify(c.sample_translations))}</td>
            <td>${c.avg_steps}</td>
            <td>${c.avg_tokens}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}
