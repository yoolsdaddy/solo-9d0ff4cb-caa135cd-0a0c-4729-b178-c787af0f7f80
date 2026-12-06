// 双编号试跑页前端逻辑（原生 JS，无构建依赖）
// 功能：运行状态 / 两版词表 / 撤版演示 / 原表单试算（可带选型精度组合）
//       权重精度选型（样例批 + 字节预算 + 概率偏差上限，16 组合枚举排名）

const $ = (id) => document.getElementById(id);

async function getJSON(url) {
  const resp = await fetch(url);
  return resp.json();
}

async function postJSON(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json();
  if (!resp.ok) {
    const err = new Error(data.error || `HTTP ${resp.status}`);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function fmtBytes(n) {
  return `${n} B（约 ${(n / 1024).toFixed(2)} KiB）`;
}

function fmtDiff(d) {
  if (d === 0) return "0（完全一致）";
  return `${d.toExponential(3)}（约 ${(d * 100).toFixed(4)} 个百分点）`;
}

function choicePill(name, dtype) {
  const short = { token_embed: "te", position_embed: "pe", w1: "w1", w2: "w2" }[name] || name;
  const cls = dtype === "float16" ? "f16" : "f64";
  const label = dtype === "float16" ? "fp16" : "fp64";
  return `<span class="dtype-pill ${cls}" title="${esc(name)}=${dtype}">${short}·${label}</span>`;
}

// 当前已应用到第 2 节试算表单的选型组合；null 表示仍用全部原精度。
// 选型失败 / 超差时绝不覆盖它 —— 即“保留当前试算配置”。
let appliedPlan = null;
let lastSelection = null;

async function refreshStatus() {
  const [status, weights] = await Promise.all([getJSON("/status"), getJSON("/model/weights")]);
  $("enabled-versions").textContent = status.enabled_versions.join(", ");
  $("weight-bytes").textContent = fmtBytes(weights.total_bytes);
  $("accepted-counts").textContent = JSON.stringify(status.accepted_counts);
  $("rejected-counts").textContent = JSON.stringify(status.rejected_counts);
  $("inflight").textContent = JSON.stringify(status.inflight, null, 2);
  return status;
}

async function loadVocab() {
  const data = await getJSON("/vocab");
  const tbody = $("vocab-table").querySelector("tbody");
  tbody.innerHTML = "";
  for (const e of data.entries) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${e.v1_id}</td><td>${e.v2_id}</td><td>${esc(e.token)}</td>` +
      `<td>${esc(e.role ?? "")}</td>`;
    tbody.appendChild(tr);
  }
}

async function setV2(enabled) {
  const msg = $("admin-msg");
  msg.className = "msg";
  try {
    const data = await postJSON("/admin/v2", { enabled });
    msg.textContent = enabled
      ? `v2 已启用（changed=${data.changed}）`
      : `v2 已撤下（changed=${data.changed}，在途 v2 请求 ${data.inflight_v2} 个仍会回包）`;
  } catch (e) {
    msg.className = "msg err";
    msg.textContent = e.message;
  }
  await refreshStatus();
}

$("btn-enable").addEventListener("click", () => setV2(true));
$("btn-disable").addEventListener("click", () => setV2(false));
$("btn-refresh").addEventListener("click", refreshStatus);

// ---------- 第 2 节：原表单试算（可携带已应用的选型组合） ----------

function readScoreForm() {
  const version = $("version").value;
  const delay = parseFloat($("delay").value || "0") || 0;
  const rawIds = $("input-ids").value.split(",").map((s) => s.trim()).filter(Boolean);
  const inputIds = rawIds.map((s) => {
    if (!/^-?\d+$/.test(s)) throw new Error(`编号必须是整数：${s}`);
    return parseInt(s, 10);
  });
  const mode = $("score-plan-mode").value;
  const payload = { version, input_ids: inputIds, delay };
  if (mode === "selected") {
    if (!appliedPlan) throw new Error("选型结果尚未应用：请先在第 3 节完成达标选型并点击“应用”");
    payload.weight_plan = appliedPlan;
  }
  return payload;
}

async function runScore() {
  const meta = $("score-meta");
  meta.className = "msg";
  let payload;
  try {
    payload = readScoreForm();
  } catch (e) {
    meta.className = "msg err";
    meta.textContent = `试算失败：${e.message}`;
    $("score-table").querySelector("tbody").innerHTML = "";
    return null;
  }

  try {
    const data = await postJSON("/score", payload);
    const planDesc = payload.weight_plan
      ? `｜权重组合 ${Object.values(data.weight_plan).map((d) => (d === "float16" ? "fp16" : "fp64")).join("/")}（驻留 ${data.weight_bytes} B）`
      : "｜权重：原精度 float64";
    meta.textContent =
      `请求 #${data.request_id}（${data.version}）｜输入词项：[${data.input_tokens.join(", ")}]` +
      `｜规范编号：[${data.canonical_input_ids.join(", ")}]｜延迟 ${data.delay_seconds}s${planDesc}`;
    const tbody = $("score-table").querySelector("tbody");
    tbody.innerHTML = "";
    for (const row of data.scores) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td>${row.token_id}</td><td>${row.canonical_id}</td><td>${esc(row.token)}</td>` +
        `<td>${esc(row.role ?? "")}</td><td>${row.logit.toFixed(6)}</td><td>${row.score.toFixed(6)}</td>`;
      tbody.appendChild(tr);
    }
    return data;
  } catch (e) {
    meta.className = "msg err";
    meta.textContent = `试算失败（HTTP ${e.status ?? "?"}）：${e.message}`;
    $("score-table").querySelector("tbody").innerHTML = "";
    return null;
  }
}

$("score-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  await runScore();
  await refreshStatus();
});

$("score-plan-mode").addEventListener("change", () => {
  const info = $("score-plan-info");
  if ($("score-plan-mode").value === "selected" && appliedPlan) {
    info.className = "msg";
    info.textContent = `当前试算使用已应用的选型组合：${planMaskText(appliedPlan)}，` +
      `驻留 ${appliedPlanBytesText()} B；float16 矩阵反量化后以 float64 前向，回包仍按请求版本编号。`;
  } else {
    info.className = "msg";
    info.textContent = "当前试算使用原精度模型（四张矩阵 float64、偏置 float64，前向 float64）。";
  }
});

function planMaskText(choices) {
  return ["token_embed", "position_embed", "w1", "w2"]
    .map((n) => (choices[n] === "float16" ? "H(fp16)" : "F(fp64)"))
    .join(" / ");
}

function appliedPlanBytesText() {
  // 与后端同一字节口径：形状固定，直接按精度计算（偏置 416 B 固定）
  const elems = { token_embed: 320, position_embed: 512, w1: 512, w2: 640 };
  let total = 256 + 160; // b1 + b2
  for (const [name, n] of Object.entries(elems)) {
    total += n * (appliedPlan[name] === "float16" ? 2 : 8);
  }
  return String(total);
}

// ---------- 第 3 节：权重精度选型 ----------

const DEFAULT_SAMPLES_TEXT = `v1: 4, 5, 7
v2: 19, 1, 15
v1: 8, 9, 10
v2: 0, 8, 14
v1: 12, 13, 14
v2: 18, 6, 11
v1: 18, 19, 5
v2: 13, 9, 1`;

function parseSampleLines(text) {
  const samples = [];
  text.split(/\n/).forEach((rawLine, idx) => {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) return;
    const vm = line.match(/\bv([12])\b/i);
    if (!vm) {
      throw new Error(`第 ${idx + 1} 行缺少词表版本标记（应以 v1 或 v2 开头）：${line}`);
    }
    const version = `v${vm[1]}`;
    // 先去掉版本标记本身，避免把 "v1" 里的 1 当成前缀编号
    const idPart = line.replace(/\bv[12]\b/i, " ");
    const ids = (idPart.match(/-?\d+/g) || []).map((s) => {
      const n = parseInt(s, 10);
      if (n < 0) throw new Error(`第 ${idx + 1} 行编号不能为负：${s}`);
      return n;
    });
    samples.push({ version, input_ids: ids });
  });
  if (!samples.length) throw new Error("请至少录入一条样例前缀（每行：版本 + 编号列表）");
  return samples;
}

function readSelectionInputs() {
  const samplesText = $("sel-samples").value;
  const samples = parseSampleLines(samplesText);
  const budget = Number($("sel-budget").value);
  if (!Number.isInteger(budget) || budget < 0) {
    throw new Error("权重字节上限必须是不小于 0 的整数（B）");
  }
  const tol = Number($("sel-tol").value);
  if (!Number.isFinite(tol) || tol < 0 || tol > 1) {
    throw new Error("允许的概率偏差必须是 0~1 之间的数字");
  }
  return { samplesText, samples, budget, tol };
}

function renderSelection(data) {
  lastSelection = data;
  $("sel-result").hidden = false;
  const verdict = $("sel-verdict");
  const msg = $("sel-message");
  msg.textContent = data.message || "";

  if (!data.feasible) {
    verdict.className = "badge warn";
    verdict.textContent = "预算不足 · 选型失败";
    $("sel-infeasible").hidden = false;
    $("sel-best-box").hidden = true;
    $("sel-min-bytes").textContent =
      `${data.minimum_required_bytes} B（${fmtBytes(data.minimum_required_bytes)}）`;
    const tb = $("sel-min-table").querySelector("tbody");
    tb.innerHTML = "";
    for (const m of data.minimum_plan.matrices) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td>${m.name}</td><td>[${m.shape.join(", ")}]</td>` +
        `<td>${choicePill(m.name, m.storage_dtype)}</td><td>${m.storage_bytes} B</td>`;
      tb.appendChild(tr);
    }
    for (const b of data.minimum_plan.biases) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td>${b.name}（偏置照旧）</td><td>[${b.shape.join(", ")}]</td>` +
        `<td><span class="dtype-pill f64">fp64</span></td><td>${b.bytes} B</td>`;
      tb.appendChild(tr);
    }
    $("btn-apply-plan").disabled = true;
    $("apply-msg").textContent = "无预算内组合，试算表单保留当前配置。";
    return;
  }

  $("sel-infeasible").hidden = true;
  $("sel-best-box").hidden = false;
  const best = data.best;
  if (data.qualified) {
    verdict.className = "badge ok";
    verdict.textContent = `达标 ✓ 最大偏差 ${best.max_abs_diff.toExponential(2)} ≤ 允许 ${data.tolerance}`;
  } else {
    verdict.className = "badge warn";
    verdict.textContent = `偏差超限 ✗ 最大偏差 ${best.max_abs_diff.toExponential(2)} > 允许 ${data.tolerance}`;
  }

  // 选中组合明细表（四张矩阵 + 两个偏置）
  const bt = $("sel-best-table").querySelector("tbody");
  bt.innerHTML = "";
  for (const m of best.matrices) {
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td>${m.name}</td><td>[${m.shape.join(", ")}]</td>` +
      `<td>${choicePill(m.name, m.storage_dtype)}</td>` +
      `<td>${m.storage_dtype === "float16" ? 2 : 8}</td>` +
      `<td><strong>${m.storage_bytes} B</strong></td>` +
      `<td>${m.compute_dtype}（反量化后计算）</td>`;
    bt.appendChild(tr);
  }
  for (const b of best.biases) {
    const tr = document.createElement("tr");
    tr.innerHTML =
      `<td>${b.name}（偏置照旧）</td><td>[${b.shape.join(", ")}]</td>` +
      `<td><span class="dtype-pill f64">float64</span></td><td>8</td>` +
      `<td><strong>${b.bytes} B</strong></td><td>float64</td>`;
    bt.appendChild(tr);
  }

  $("sel-total-bytes").textContent = `${best.total_bytes} B（${fmtBytes(best.total_bytes)}）`;
  $("sel-budget-echo").textContent = `${data.budget_bytes} B`;
  $("sel-budget-left").textContent = `${data.budget_bytes - best.total_bytes} B`;
  $("sel-bias-bytes").textContent = `${best.bias_bytes} B`;

  // 偏差最大的前缀与词元
  const w = best.worst;
  const diffCls = best.within_tolerance ? "diff-ok" : "diff-hi";
  $("sel-worst").innerHTML = `
    <div class="kv">
      <span class="k">样例序号</span><span class="v">第 ${w.sample_index + 1} 条（共 ${data.sample_count} 条）</span>
      <span class="k">词表版本</span><span class="v">${w.version}（编号按该版本解释）</span>
      <span class="k">录入前缀编号</span><span class="v">[${w.input_ids.join(", ")}]</span>
      <span class="k">前缀词项</span><span class="v">[${esc(w.input_tokens.join(", "))}]</span>
      <span class="k">换算后规范序列</span><span class="v">[${w.canonical_input_ids.join(", ")}]（自动补 &lt;bos&gt;）</span>
      <span class="k">偏差最大词元</span><span class="v"><strong>${esc(w.token)}</strong>${w.role ? `（角色 ${esc(w.role)}）` : ""}
        ｜规范编号 ${w.canonical_id}｜在 ${w.version} 中编号 <strong>${w.version_token_id}</strong></span>
      <span class="k">原模型概率</span><span class="v">${w.orig_score.toFixed(8)}</span>
      <span class="k">该组合概率</span><span class="v">${w.candidate_score.toFixed(8)}</span>
      <span class="k">绝对偏差</span><span class="v ${diffCls}">${w.abs_diff.toExponential(4)}（${(w.abs_diff * 100).toFixed(5)} 个百分点）</span>
    </div>`;

  // 排名表
  const rt = $("sel-ranking-table").querySelector("tbody");
  rt.innerHTML = "";
  for (const row of data.ranking) {
    const tr = document.createElement("tr");
    const pills = ["token_embed", "position_embed", "w1", "w2"]
      .map((n) => choicePill(n, row.choices[n]))
      .join(" ");
    tr.innerHTML =
      `<td>${row.rank}</td>` +
      `<td><code>${row.mask}</code></td>` +
      `<td style="text-align:left">${pills}</td>` +
      `<td>${row.total_bytes} B</td>` +
      `<td>${row.max_abs_diff.toExponential(3)}</td>` +
      `<td class="${row.within_tolerance ? "pass-yes" : "pass-no"}">${row.within_tolerance ? "达标" : "超差"}</td>` +
      `<td style="text-align:left">${esc(row.worst_token)}<br /><small>第 ${row.worst_sample_index + 1} 条 · ${row.worst_version}</small></td>`;
    rt.appendChild(tr);
  }

  const canApply = !!data.qualified;
  $("btn-apply-plan").disabled = !canApply;
  $("apply-msg").textContent = canApply
    ? "该组合达标，可应用到第 2 节试算表单。"
    : "最优组合仍超差，不能应用；当前试算配置保持不变。";
}

async function runSelection() {
  const status = $("sel-status");
  status.className = "msg";
  let inputs;
  try {
    inputs = readSelectionInputs();
  } catch (e) {
    status.className = "msg err";
    status.textContent = `选型输入有误：${e.message}`;
    return null;
  }
  status.textContent = "正在枚举 16 种组合并用整批样例与原模型逐词比较…";
  try {
    const data = await postJSON("/select-weights", {
      samples: inputs.samples,
      budget_bytes: inputs.budget,
      max_prob_diff: inputs.tol,
    });
    renderSelection(data);
    status.textContent = "";
    return data;
  } catch (e) {
    status.className = "msg err";
    status.textContent = `选型失败（HTTP ${e.status ?? "?"}）：${e.message}（当前试算配置未改动）`;
    return null;
  }
}

$("btn-select").addEventListener("click", runSelection);
$("sel-budget").addEventListener("keydown", (ev) => { if (ev.key === "Enter") runSelection(); });
$("sel-tol").addEventListener("keydown", (ev) => { if (ev.key === "Enter") runSelection(); });

$("budget-chips").addEventListener("click", (ev) => {
  const btn = ev.target.closest("button[data-budget]");
  if (!btn) return;
  $("sel-budget").value = btn.dataset.budget;
  runSelection(); // 同批样例，仅改预算即可重新选型
});

$("btn-apply-plan").addEventListener("click", () => {
  if (!lastSelection || !lastSelection.feasible || !lastSelection.qualified || !lastSelection.best) {
    $("apply-msg").textContent = "只有达标组合才能应用。";
    return;
  }
  appliedPlan = lastSelection.best.choices;
  const modeSel = $("score-plan-mode");
  const selectedOption = modeSel.querySelector('option[value="selected"]');
  selectedOption.disabled = false;
  selectedOption.textContent =
    `应用选型结果：${lastSelection.best.mask}（${lastSelection.best.total_bytes} B，` +
    `最大偏差 ${lastSelection.best.max_abs_diff.toExponential(2)}）`;
  modeSel.value = "selected";
  $("score-plan-info").className = "msg";
  $("score-plan-info").textContent =
    `当前试算使用已应用的选型组合：${planMaskText(appliedPlan)}，驻留 ${appliedPlanBytesText()} B；` +
    "float16 矩阵反量化后以 float64 前向，回包仍按请求版本编号。";
  $("apply-msg").textContent = "已应用到第 2 节试算表单，可直接提交试算。";
  $("score-form").scrollIntoView({ behavior: "smooth", block: "center" });
});

// 一键演示：达标选型 -> 应用并试算 -> 同批改预算超差（配置保留）-> 预算不足给最低字节 -> 恢复达标展示
$("btn-select-demo").addEventListener("click", async () => {
  const log = $("sel-demo-log");
  const lines = [];
  const say = (s) => { lines.push(s); log.textContent = lines.join("\n"); };
  const btn = $("btn-select-demo");
  btn.disabled = true;
  try {
    $("sel-samples").value = DEFAULT_SAMPLES_TEXT;
    say("① 已载入 8 条带版本的样例前缀（v1/v2 混合，同词不同编号均可换算到规范空间）。");

    $("sel-budget").value = "9000";
    $("sel-tol").value = "0.0001";
    const ok = await runSelection();
    if (!ok || !ok.feasible || !ok.qualified) throw new Error("达标场景未如预期达标：" + (ok?.message ?? "无响应"));
    say(`② 预算 9000 B / 允许偏差 1e-4：预算内 ${ok.budget_feasible_count} 个组合，` +
      `选中 ${ok.best.mask}（w2 保留 fp64，其余 fp16），驻留 ${ok.best.total_bytes} B，` +
      `最大偏差 ${ok.best.max_abs_diff.toExponential(3)} ≤ 1e-4 → 达标。`);
    say(`   偏差最大：第 ${ok.best.worst.sample_index + 1} 条 ${ok.best.worst.version} 前缀 ` +
      `[${ok.best.worst.input_tokens.join(", ")}] 的词元「${ok.best.worst.token}」` +
      `（该版本编号 ${ok.best.worst.version_token_id}），Δp=${ok.best.worst.abs_diff.toExponential(2)}。`);

    $("btn-apply-plan").click();
    say("③ 已点击“应用该达标组合到第 2 节试算表单”，精度下拉切换为选型结果。");

    // 用偏差最大的那条样例回填原表单（连同它携带的词表版本），
    // 使“选型评估”与“原表单试算”落在同一前缀上，回包沿用该请求版本编号。
    const worst0 = ok.best.worst;
    $("version").value = worst0.version;
    $("input-ids").value = worst0.input_ids.join(", ");
    const scoreData = await runScore();
    if (!scoreData) throw new Error("应用组合后的试算失败");
    const top = scoreData.scores.reduce((a, b) => (b.score > a.score ? b : a));
    say(`④ 原表单试算完成：请求 #${scoreData.request_id}（版本 ${scoreData.version}，` +
      `前缀编号 [${scoreData.input_ids.join(", ")}]＝[${scoreData.input_tokens.join(", ")}]），` +
      `使用 ${scoreData.weight_bytes} B 选型权重；回包 20 行按 ${scoreData.version} 编号升序，` +
      `概率最高词元=${top.token}（${scoreData.version} 编号 ${top.token_id}、规范编号 ${top.canonical_id}，p=${top.score.toFixed(4)}）。`);

    $("sel-budget").value = "8000"; // 同批样例，仅改预算
    const over = await runSelection();
    if (!over || !over.feasible || over.qualified) throw new Error("超限场景未如预期超差");
    const retainedMask = ["token_embed", "position_embed", "w1", "w2"]
      .map((n) => (appliedPlan[n] === "float16" ? "H" : "F")).join("");
    say(`⑤ 同批样例改预算为 8000 B：预算内最优 ${over.best.mask}（${over.best.total_bytes} B），` +
      `最大偏差 ${over.best.max_abs_diff.toExponential(3)} > 1e-4 → 标明超差、应用按钮禁用；` +
      `当前试算配置保留为 ${retainedMask}（${appliedPlanBytesText()} B），未被失败选型覆盖。`);

    $("sel-budget").value = "100";
    const none = await runSelection();
    if (!none || none.feasible) throw new Error("预算不足场景未如预期失败");
    say(`⑥ 预算 100 B：任何组合都装不下，给出最低所需字节数 ${none.minimum_required_bytes} B` +
      "（四矩阵全 fp16 + 偏置 fp64）；试算配置仍保留。");

    $("sel-budget").value = "9000";
    await runSelection();
    say("⑦ 已恢复展示 9000 B 达标组合；可手动改任意预算/偏差后重新选型，或在第 2 节直接试算。");
  } catch (e) {
    say(`演示异常：${e.message}`);
  } finally {
    btn.disabled = false;
    await refreshStatus();
  }
});

// 撤版演示：延迟请求先受理 -> 撤版 -> 在途请求仍按 v2 回包 -> 新 v2 请求被拒
$("btn-demo").addEventListener("click", async () => {
  const log = $("demo-log");
  const lines = [];
  const say = (s) => { lines.push(s); log.textContent = lines.join("\n"); };

  try {
    await postJSON("/admin/v2", { enabled: true });
    say("① 已启用 v2。");

    // 先取词表，找 <bos> 后面随手两个普通词在两版下的编号，保证“同一串词”
    const vocab = await getJSON("/vocab");
    const theEntry = vocab.entries.find((e) => e.token === "the");
    const catEntry = vocab.entries.find((e) => e.token === "cat");

    const inflight = postJSON("/score", {
      version: "v2",
      input_ids: [theEntry.v2_id, catEntry.v2_id],
      delay: 5,
    });
    await new Promise((r) => setTimeout(r, 800)); // 等服务端受理
    say("② v2 延迟 5s 的请求已受理（查看“在途请求”）。");
    await refreshStatus();

    const off = await postJSON("/admin/v2", { enabled: false });
    say(`③ 已撤下 v2（在途 v2 请求 ${off.inflight_v2} 个）。`);

    const v2Result = await inflight;
    say(`④ 在途请求正常回包，仍用 v2 编号：输入 ${JSON.stringify(v2Result.input_ids)}，` +
      `返回行按 v2 编号 0..19 排列，首行编号=${v2Result.scores[0].token_id}。`);

    try {
      await postJSON("/score", {
        version: "v2",
        input_ids: [theEntry.v2_id],
        delay: 0,
      });
      say("⑤ 意外：撤版后的新 v2 请求竟然成功了？！");
    } catch (e) {
      say(`⑤ 撤版后的新 v2 请求被拒绝（HTTP ${e.status}）：${e.message}`);
    }

    const v1Result = await postJSON("/score", {
      version: "v1",
      input_ids: [theEntry.v1_id, catEntry.v1_id],
      delay: 0,
    });
    // 同一串词：把两版结果都按规范编号对齐后逐位比较
    const v1ByCanon = Object.fromEntries(v1Result.scores.map((r) => [r.canonical_id, r.score]));
    const v2ByCanon = Object.fromEntries(v2Result.scores.map((r) => [r.canonical_id, r.score]));
    const same = Object.keys(v1ByCanon).every((k) =>
      Math.abs(v1ByCanon[k] - v2ByCanon[k]) < 1e-12);
    say(`⑥ 同一串词 [the, cat] 在 v1/v2 下逐词得分一致：${same ? "是 ✓" : "否 ✗"}；` +
      `v1 请求始终可用（请求 #${v1Result.request_id}）。`);

    await postJSON("/admin/v2", { enabled: true });
    say("⑦ 演示结束，已恢复启用 v2。");
  } catch (e) {
    say(`演示异常：${e.message}`);
  }
  await refreshStatus();
});

refreshStatus();
loadVocab();
