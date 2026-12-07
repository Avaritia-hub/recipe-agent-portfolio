const state = {
  sessionId: null,
  recommendation: null,
  busy: false,
  requirementMessage: "",
  dinerCount: 1,
  turns: [],
  progressSummary: "",
  progressError: false,
  activeRequestId: null,
  healthDirty: false,
  healthVersion: null,
  healthCommonAvoids: [],
  profiles: [],
  healthOwner: "all",
  healthDrafts: {},
  healthDirtyOwners: new Set(),
  modalDrafts: null,
  modalChangedOwners: new Set(),
  menuView: "planner",
  agentEvents: null,
  agentPollTimer: null,
};

const $ = (selector) => document.querySelector(selector);
const els = {
  form: $("#chatForm"), input: $("#messageInput"), send: $("#sendButton"), message: $("#messageBox"),
  dishGrid: $("#dishGrid"), menuStatus: $("#menuStatus"), constraintChips: $("#constraintChips"),
  constraintStep: $("#constraintStep"), knowledgeStep: $("#knowledgeStep"), knowledgeStepText: $("#knowledgeStepText"),
  candidateStep: $("#candidateStep"), completeStep: $("#completeStep"),
  completeText: $("#completeText"), understanding: $("#understandingText"), validation: $("#validationCard"),
  conversationMessages: $("#conversationMessages"), conversationTurnList: $("#conversationTurnList"),
  progressTurn: $("#progressTurn"), progressReply: $("#progressReply"), progressTime: $("#progressTime"),
};

const icon = (name) => `<svg aria-hidden="true"><use href="#i-${name}"></use></svg>`;
const safe = (value = "") => String(value).replace(/[&<>'"]/g, (char) => ({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"}[char]));
const number = (value, fallback = "--") => value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value)) ? Number(value) : fallback;
const nutrientValue = (value) => {
  const parsed = number(value, null);
  return parsed === null ? "--" : Math.round(parsed * 100) / 100;
};

const chineseNumbers = { "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10 };

function dinerCountFrom(message) {
  const match = message.match(/(?:一家|全家|共|总共)?\s*([一二两三四五六七八九十\d]+)\s*(?:个?人|口|位)/);
  if (!match) return null;
  return Number(match[1]) || chineseNumbers[match[1]] || null;
}

function requestPreferences(message) {
  const tokens = [
    "清淡", "少油", "重油", "少盐", "偏咸", "低糖", "少糖", "无糖",
    "不辣", "偏辣", "辣味", "辛辣", "酸辣", "酸甜", "偏甜", "甜食",
    "偏酸", "酸味", "重口味", "高蛋白", "减脂", "增肌", "家常", "素食",
    "暖胃", "清爽", "简单",
  ];
  return tokens.filter((token) => {
    const index = message.lastIndexOf(token);
    if (index < 0) return false;
    return !/(?:不要|不想|不再|别|无需|取消)\s*$/.test(message.slice(Math.max(0, index - 4), index));
  });
}

function guestProfile(message) {
  return {
    id: "guest-family",
    name: "本次用餐",
    diseases: [],
    special_populations: [],
    allergens: [],
    avoid_ingredients: [],
    preferences: requestPreferences(message),
  };
}

function hasNaturalProfileSignal(message) {
  return /(?:\d+\s*岁|过敏|高血压|高血糖|糖尿病|高尿酸|痛风|孕期|孕妇|忌口|不能吃|不吃)/.test(message);
}

function showToast(text) {
  const toast = $("#toast");
  toast.textContent = text;
  toast.classList.add("show");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => toast.classList.remove("show"), 2600);
}

function setMessage(text = "", error = false) {
  els.message.textContent = text;
  els.message.classList.toggle("error", error);
}

function turnTime() {
  return new Intl.DateTimeFormat("zh-CN", {hour: "2-digit", minute: "2-digit", hour12: false}).format(new Date());
}

function scrollConversation() {
  els.conversationMessages.scrollTop = els.conversationMessages.scrollHeight;
}

function renderConversationTurns() {
  els.conversationTurnList.innerHTML = state.turns.map((turn) => `<article class="conversation-turn ${turn.role} ${turn.error ? "error" : ""}">
    <span class="turn-avatar" aria-hidden="true">${icon(turn.role === "user" ? "user" : "spark")}</span>
    <div class="turn-content"><p>${safe(turn.content)}</p><time>${safe(turn.time)}</time></div>
  </article>`).join("");
  scrollConversation();
}

function addConversationTurn(role, content, error = false) {
  state.turns.push({role, content, error, time: turnTime()});
  renderConversationTurns();
}

function showProgressTurn(content, error = false) {
  const wasHidden = els.progressTurn.hidden;
  els.progressTurn.hidden = false;
  els.progressTurn.classList.toggle("error", error);
  els.progressReply.textContent = content;
  els.progressTime.textContent = turnTime();
  els.progressTurn.querySelector(".task-flow").hidden = false;
  if (wasHidden) scrollConversation();
}

function completeProgressTurn(content, error = false) {
  state.progressSummary = content;
  state.progressError = error;
  showProgressTurn(content, error);
}

function finalizeProgressTurn() {
  state.progressSummary = "";
  state.progressError = false;
}

function hasCompleteMenu(result) {
  return Boolean(result?.dishes?.length) && result.validation_report?.hard_constraints_passed === true && result.result_status?.valid_recommendation !== false &&
    number(result?.menu_change_trace?.missing_slot_count, 0) === 0;
}

function switchView(view, {focus = false} = {}) {
  const menuDialog = $("#menuDialog");
  if (view === "menu" && !hasCompleteMenu(state.recommendation)) {
    showToast("请先完成规划，生成可展示的今日菜单");
    return false;
  }
  state.menuView = view;
  document.body.dataset.view = view;
  if (view === "menu" && !menuDialog.open) menuDialog.showModal();
  if (view === "planner" && menuDialog.open) menuDialog.close();
  document.querySelectorAll('.nav-item[data-section="planner"], .nav-item[data-section="menu"]').forEach((button) => {
    const active = button.dataset.section === view;
    button.classList.toggle("active", active);
    if (active) button.setAttribute("aria-current", "page"); else button.removeAttribute("aria-current");
  });
  if (view === "menu") $("#menuTitle").focus();
  else if (focus) els.input.focus();
  return true;
}

function assistantSummary(response, previousRecommendation = null) {
  return response?.message || response?.generated_content || "当前没有生成可用方案。";
}

function setBusy(busy, label = "正在规划…") {
  state.busy = busy;
  document.body.classList.toggle("loading", busy);
  els.send.disabled = busy;
  els.send.innerHTML = busy ? `${icon("refresh")}<span>${label}</span>` : `<span>生成方案</span>${icon("send")}`;
  document.querySelectorAll(".change-button").forEach((button) => { button.disabled = busy; });
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  let payload;
  try { payload = await response.json(); } catch { payload = null; }
  if (!response.ok) {
    const detail = payload?.detail;
    const message = Array.isArray(detail) ? detail.map((item) => item.msg).join("；") : detail;
    throw new Error(message || `请求失败（${response.status}）`);
  }
  return payload;
}

function renderConstraints(message = state.requirementMessage, dinerCount = state.dinerCount) {
  const preferences = requestPreferences(message);
  const chips = [
    { icon: "users", text: `${dinerCount || 1}人用餐`, kind: "" },
    ...preferences.map((text) => ({icon: "leaf", text, kind: "success"})),
  ];
  if (state.recommendation?.effective_conditions?.length) {
    const scopes = {meal:"本餐", long_term:"长期", dish:"单道菜", unknown:"范围未知"};
    const sources = {text:"文字", dialogue:"文字", model_grounded:"文字", form:"表单", profile:"档案", memory:"记忆", unknown:"来源未知"};
    const entries = state.recommendation.effective_conditions.map((fact) => {
      if (fact.field === "required_cuisines" && Array.isArray(fact.value)) {
        return {icon:"leaf", text:"仅限菜系：" + fact.value.join("或"), kind:"success"};
      }
      const owner = fact.owner_profile_id ? state.profiles.find((p) => p.id === fact.owner_profile_id)?.name || fact.owner_profile_id : "全桌";
      const origin = (fact.sources || []).map((source) => source.startsWith("structured:") ? "表单" : sources[source] || "来源未知").join("、");
      const value = typeof fact.value === "object" ? JSON.stringify(fact.value) : fact.value;
      return {icon:"leaf", text:`${owner}：${value}（${origin}；${scopes[fact.scope] || "范围未知"}）`, kind:"success"};
    });
    chips.splice(1, chips.length, ...entries);
  } else if (state.recommendation) {
    const applied = Object.entries(state.recommendation.constraints_applied || {}).flatMap(([id, values]) => values.map((value) => `${state.profiles.find((p) => p.id === id)?.name || id}：${value}`));
    chips.splice(1, chips.length, ...applied.map((text) => ({icon:"leaf", text, kind:"success"})));
  }
  els.constraintChips.innerHTML = chips.map((chip) => `<span class="chip ${chip.kind}">${icon(chip.icon)}${safe(chip.text)}</span>`).join("");
}

function setProgress(stage) {
  els.constraintStep.className = `task-step ${stage === "idle" ? "" : "complete"}`;
  els.knowledgeStep.className = `task-step ${stage === "loading" ? "active" : stage === "complete" ? "complete" : ""}`;
  els.candidateStep.className = `task-step ${stage === "complete" ? "complete" : ""}`;
  els.completeStep.className = `task-step ${stage === "complete" ? "complete" : ""}`;
  if (stage === "loading") els.knowledgeStepText.textContent = "正在匹配菜谱、食材、营养与约束";
}

function renderRetrieval(trace = {}) {
  const count = number(trace.candidate_count, 0);
  if (trace.knowledge_graph_used) {
    els.knowledgeStep.className = "task-step complete";
    els.knowledgeStepText.textContent = `知识图谱已参与 · 召回 ${count} 个候选`;
    return;
  }
  els.knowledgeStep.className = `task-step complete ${trace.fallback_reason ? "fallback" : ""}`;
  els.knowledgeStepText.textContent = trace.mode === "vector"
    ? `RAGFlow 菜谱库已参与 · 召回 ${count} 个候选`
    : `已使用本地菜谱库 · 召回 ${count} 个候选`;
}

function nutritionFor(result) {
  const entries = Object.entries(result?.per_person_nutrition || {});
  return entries.length ? entries[0][1] : {};
}

function renderMetrics(result) {
  const nutrition = nutritionFor(result);
  const firstPerson = Object.entries(result?.per_person_nutrition || {})[0];
  $("#nutritionPersonLabel").textContent = firstPerson
    ? `摘要对象：${state.profiles.find((profile) => profile.id === firstPerson[0])?.name || (firstPerson[0] === "guest-family" ? "本次用餐" : firstPerson[0])}；逐菜证据见下方`
    : "暂无逐人营养数据";
  const targets = Object.values(result?.per_person_nutrition_targets || {})[0] || {};
  const reliable = number(nutrition.coverage, 0) >= 0.6 && nutrition.value_status !== "unverified";
  const units = {protein_g:"g", fat_g:"g", carbohydrate_g:"g", calories_kcal:"kcal"};
  const metricLabels = {protein_g:"蛋白质", fat_g:"脂肪", carbohydrate_g:"碳水", calories_kcal:"热量"};
  document.querySelectorAll(".metric-card").forEach((card) => {
    const key = card.dataset.key;
    const known = number(nutrition[key], null) !== null;
    const value = number(nutrition[key], 0);
    const target = number(targets[key], key === "calories_kcal" ? 600 : 60);
    const progress = target ? Math.min(100, Math.round(value / target * 100)) : 0;
    const usable = nutrition.data_version === "nutrition-evidence-v1" ? known : reliable && known;
    card.querySelector(".metric-ring").style.setProperty("--progress", usable ? progress : 0);
    const subtotal = number(nutrition.known_subtotals?.[key], null);
    const partial = !usable && nutrition.data_version === "nutrition-evidence-v1" && subtotal !== null;
    card.querySelector("b").textContent = usable ? `${nutrition.data_version === "nutrition-evidence-v1" ? nutrientValue(value) : Math.round(value)} ${units[key]}` : partial ? `${nutrientValue(subtotal)} ${units[key]}` : nutrition.data_version === "nutrition-evidence-v1" ? "未知" : "--";
    card.querySelector("small").textContent = `${metricLabels[key]}${partial ? " · 已知部分估算" : usable && nutrition.data_version === "nutrition-evidence-v1" ? " · 估算" : ""}`;
  });
  const macroKeys = ["protein_g", "fat_g", "carbohydrate_g"];
  const completeMacros = macroKeys.map((key) => number(nutrition[key], null));
  const hasCompleteMacros = completeMacros.every((value) => value !== null && value >= 0);
  const allowsSubtotals = nutrition.data_version === "nutrition-evidence-v1";
  const macros = hasCompleteMacros ? completeMacros : macroKeys.map(
    (key) => allowsSubtotals ? number(nutrition.known_subtotals?.[key], null) : null
  );
  const validMacros = macros.every((value) => value !== null && value >= 0);
  const energy = validMacros ? [macros[0] * 4, macros[1] * 9, macros[2] * 4] : [0, 0, 0];
  const total = energy.reduce((sum, value) => sum + value, 0);
  const showMacros = reliable && total > 0;
  $("#macroBar").classList.toggle("is-unavailable", !showMacros);
  $("#macroStatus").textContent = !showMacros ? "当前营养数据不足，暂不计算占比"
    : hasCompleteMacros ? "按三大营养素供能估算" : "仅按已知部分估算供能占比，整餐占比仍未知";
  const labels = ["#proteinPct", "#fatPct", "#carbPct"];
  const bars = [...$("#macroBar").children];
  labels.forEach((selector, i) => {
    const percent = showMacros ? energy[i] / total * 100 : 0;
    bars[i].style.width = `${percent}%`;
    $(selector).textContent = showMacros ? `${Math.round(percent)}%` : "--";
  });
  const coverage = Math.round(number(nutrition.coverage, 0) * 100);
  $("#coverageValue").textContent = `${coverage}%`;
  $("#coverageProgress").value = coverage;
  $("#coverageProgress").textContent = `${coverage}%`;
  $("#coverageStatus").textContent = nutrition.data_version === "nutrition-evidence-v1"
    ? "原始证据覆盖率；仍有缺失食材时，整餐总量可能未知"
    : "覆盖率不代表全部营养总量已知";
  const sodium = number(nutrition.sodium_mg, 0);
  const sodiumKnown = nutrition.data_version === "nutrition-evidence-v1" ? number(nutrition.sodium_mg, null) !== null : reliable && number(nutrition.sodium_mg, null) !== null;
  const sodiumSubtotal = nutrition.data_version === "nutrition-evidence-v1" ? number(nutrition.known_subtotals?.sodium_mg, null) : null;
  const sodiumMissing = nutrition.field_missing_ingredients?.sodium_mg || [];
  $("#sodiumValue").textContent = sodiumKnown ? `${nutrientValue(sodium)} mg` : sodiumSubtotal !== null ? `已知部分约 ${nutrientValue(sodiumSubtotal)} mg` : "未知";
  $("#sodiumStatus").textContent = sodiumKnown ? "整餐估算值" : sodiumMissing.length ? `整餐总量未知；缺少 ${sodiumMissing.join("、")}` : "整餐总量数据不足";
  $("#sodiumProgress").hidden = !sodiumKnown;
  $("#sodiumProgress").value = sodiumKnown ? Math.min(sodium, 1200) : 0;

  const people = Object.entries(result?.per_person_nutrition || {});
  $("#personNutrition").innerHTML = nutrition.data_version === "nutrition-evidence-v1" && people.length
    ? people.map(([id, item]) => nutritionEvidenceForPerson(id, item)).join("")
    : "<p>当前菜单暂无逐菜份数与成分来源证据</p>";
}

const nutrientFields = [["calories_kcal","热量","kcal"],["protein_g","蛋白质","g"],["fat_g","脂肪","g"],["carbohydrate_g","碳水化合物","g"],["sodium_mg","钠","mg"],["sugar_g","总糖","g"],["purine_mg","嘌呤","mg"]];
function originLabel(value) { return ({original_explicit:"原文明确值",sourced_unit_conversion:"有来源的单位换算（含规格假设）",ai_assumption:"AI辅助假设",engineering_assumption:"按菜型和食材估算",unknown:"未知"})[value] || "未知"; }
function nutritionEvidenceForPerson(id, item) {
  const label = state.profiles.find((profile) => profile.id === id)?.name || (id === "guest-family" ? "本次用餐" : id);
  const estimate = item.limitations?.includes("按默认成人估算");
  const person = estimate ? `匿名用餐者 ${id.split("_").at(-1)}（按默认成人估算）` : label;
  const dishes = (item.portion_details || []).map((dish) => `<article>
    <strong>${safe(dish.recipe_name)}</strong>
    <p>分配 ${safe(dish.allocated_servings)} 份；单份 ${dish.serving_weight_g == null ? "重量未知" : `${safe(dish.serving_weight_g)}g`}；${safe(originLabel(dish.serving_origin))}${dish.serving_evidence ? `；${safe(dish.serving_evidence)}` : ""}</p>
    ${nutrientFields.map(([key, name, unit]) => `<p data-nutrient="${key}">${name}：${dish.per_serving_values?.[key] == null ? "单份未知" : `${nutrientValue(dish.per_serving_values[key])}${unit} × ${safe(dish.allocated_servings)}份`} → ${dish.allocated_values?.[key] == null ? "未知" : `${nutrientValue(dish.allocated_values[key])}${unit}`}</p>`).join("")}
    <ul>${(dish.ingredients || []).map((ingredient) => `<li>${safe(ingredient.ingredient)}：${ingredient.grams == null ? "用量未知" : `${safe(ingredient.grams)}g`}；${safe(originLabel(ingredient.origin))}；${safe((ingredient.evidence || []).join("；"))}；${safe((ingredient.assumptions || []).join("；"))}${ingredient.composition?.source_url?.startsWith("https://") ? ` · <a href="${safe(ingredient.composition.source_url)}" target="_blank" rel="noopener noreferrer">食物成分来源</a>` : " · 成分未知"}</li>`).join("")}</ul>
  </article>`).join("");
  return `<details class="nutrition-evidence"><summary>${safe(person)} · 逐菜份数、用量证据与成分来源</summary>${dishes || "<p>暂无逐菜证据</p>"}<p>总糖不等同添加糖；AI假设不用于自动通过疾病目标。</p></details>`;
}

function renderDishes(result) {
  const dishes = result?.dishes || [];
  const change = result?.menu_change_trace || {};
  const missing = number(change.missing_slot_count, 0);
  const retained = new Set(change.retained_recipe_ids || []);
  const replacements = new Set(change.replacement_recipe_ids || []);
  const verified = dishes.length > 0 && result?.validation_report?.hard_constraints_passed === true && result?.result_status?.valid_recommendation !== false;
  $("#menuTitle").textContent = dishes.length && !verified ? "待核验候选菜单" : "今日菜单";
  els.menuStatus.textContent = dishes.length
    ? !verified ? `${dishes.length} 道菜 · 条件未全部核验` : missing ? `已保留 ${dishes.length} 道安全菜 · 尚缺 ${missing} 道` : `${dishes.length} 道菜 · 已通过约束校验`
    : "暂无安全方案";
  if (!dishes.length) {
    els.dishGrid.innerHTML = `<div class="empty-state">${icon("alert")}<h3>当前约束下没有安全方案</h3><p>${safe(result?.follow_up_question || "请调整需求后重试。")}</p></div>`;
    return;
  }
  const pendingNotice = !verified ? `<div class="validation-card error" role="status"><div><strong>此菜单尚不能作为有效推荐</strong><p>${safe((result?.result_status?.reasons || []).join("；") || "约束尚未全部核验，请查看核验报告。")}</p></div></div>` : "";
  els.dishGrid.innerHTML = pendingNotice + dishes.map((dish, index) => {
    const sources = dish.knowledge_sources || [];
    const ingredients = dish.core_ingredients?.length ? dish.core_ingredients.join("、") : "以登记菜谱为准";
    const cookingSteps = Array.isArray(dish.cooking_steps) ? dish.cooking_steps.filter(Boolean) : [];
    const methodPanelId = `dish-method-${index}`;
    const servingTemperature = dish.temperature === "热" ? "热食" : dish.temperature === "冷" ? "冷食" : dish.temperature;
    const methods = [dish.cooking_method, servingTemperature].filter(Boolean).join(" · ") || "健康烹饪";
    const adaptations = dish.adaptations?.length ? dish.adaptations.join("；") : "已按本次人数与饮食约束完成适配";
    const rawSource = sources[0]?.title || dish.source || "";
    const sourceName = /^fangtai:/i.test(rawSource) ? "方太官方菜谱库" : rawSource || "已登记菜谱库";
    const evidenceLabel = sources[0]?.match_type === "knowledge_graph" ? "知识图谱匹配" : "RAGFlow 召回";
    const evidence = sources.length
      ? `<div class="dish-evidence" title="${safe(sources.map((item) => item.title).join("；"))}">${icon("graph")}<strong>${evidenceLabel}</strong><span>${safe(sources[0].title)}</span></div>`
      : "";
    const changeBadge = replacements.has(dish.recipe_id)
      ? `<span class="dish-change-badge replacement">本轮替换</span>`
      : retained.has(dish.recipe_id)
      ? `<span class="dish-change-badge retained">已保留</span>`
      : "";
    const methodToggle = cookingSteps.length
      ? `<button class="recipe-toggle" type="button" data-panel-id="${methodPanelId}" aria-expanded="false" aria-controls="${methodPanelId}">${icon("book")}<span>查看做法</span></button>`
      : "";
    const methodPanel = cookingSteps.length
      ? `<section class="cooking-method-panel" id="${methodPanelId}" aria-label="${safe(dish.name)}烹饪方法" hidden>
          <div class="cooking-method-heading"><strong>烹饪方法</strong><span>共 ${cookingSteps.length} 步</span></div>
          <ol>${cookingSteps.map((step) => `<li>${safe(String(step).replace(/^第?\s*\d+\s*步\s*[：:.、]?\s*/, ""))}</li>`).join("")}</ol>
        </section>`
      : "";
    const dishCoverage = number(dish.nutrition?.coverage, 0);
    const nutritionBase = dishCoverage >= 0.6 && dish.nutrition?.value_status !== "unverified"
      ? `原配方整份估算（非整餐）：蛋白质 ${nutrientValue(dish.nutrition?.protein_g)} g · 脂肪 ${nutrientValue(dish.nutrition?.fat_g)} g · 碳水 ${nutrientValue(dish.nutrition?.carbohydrate_g)} g · 热量 ${nutrientValue(dish.nutrition?.calories_kcal)} kcal`
      : `原配方营养数据覆盖率仅 ${Math.round(dishCoverage * 100)}%，暂不显示精确数值`;
    const missingNutrition = dish.nutrition?.missing_ingredients || [];
    const nutritionText = dish.nutrition?.data_version === "nutrition-evidence-v1"
      ? `单份重量：${dish.nutrition.serving_weight_g == null ? "未知" : `${safe(dish.nutrition.serving_weight_g)}g`}；份量来源：${safe(originLabel(dish.nutrition.serving_method))}。${nutrientFields.map(([key,label,unit]) => `${label} ${dish.nutrition[key] == null ? "未知" : `${nutrientValue(dish.nutrition[key])}${unit}（工程估算）`}`).join("；")}。原料投入估算，不是熟菜实测值。`
      : `${nutritionBase}${missingNutrition.length ? `；未计入：${safe(missingNutrition.join("、"))}（用量或成分数据不足）` : ""}`;
    const rawInput = dish.nutrition_recipe_total ? `<p>原配方原料投入估算（整配方，非单份或熟菜实测）：${nutrientFields.map(([key,label,unit]) => `${label} ${dish.nutrition_recipe_total[key] == null ? "未知" : `${nutrientValue(dish.nutrition_recipe_total[key])}${unit}`}`).join("；")}。</p><p>熟成品每100g：${dish.nutrition_per_100g ? "见营养追溯记录" : "未知，缺少可核验的熟成品重量"}。展示按两位小数舍入，逐菜求和使用未舍入值。</p>` : "";
    return `<article class="dish-text-item" style="animation-delay:${index * 50}ms">
      <div class="dish-text-heading"><span class="dish-number">${index + 1}</span><div><div class="dish-title-line"><h3>${safe(dish.name)}</h3>${changeBadge}</div><p>${dish.estimated_minutes ? `预计 ${dish.estimated_minutes} 分钟` : safe(methods)}</p></div><div class="dish-heading-actions">${methodToggle}<button class="change-button compact" type="button" data-index="${index}" aria-label="把第${index + 1}道换掉">${icon("refresh")}换一道</button></div></div>
      <p class="dish-description">${safe(dish.reason || "已根据本次饮食需求与健康约束筛选，并通过菜谱安全校验。")}</p>
      <dl class="dish-detail-list">
        <div><dt>核心食材</dt><dd>${safe(ingredients)}</dd></div>
        ${dish.cuisines?.length ? `<div><dt>菜系标签</dt><dd>${safe(dish.cuisines.join("、"))}</dd></div>` : ""}
        ${dish.default_recipe_weight_g ? `<div><dt>整道菜默认重量</dt><dd>${safe(dish.default_recipe_weight_g)} 克（规划用）</dd></div>` : ""}
        <div><dt>烹饪建议</dt><dd>${safe(methods)}</dd></div>
        <div><dt>适配说明</dt><dd>${safe(adaptations)}</dd></div>
        <div><dt>单菜营养摘要</dt><dd>${nutritionText}${rawInput}</dd></div>
        <div><dt>推荐依据</dt><dd>${safe(sourceName)}</dd></div>
      </dl>
      ${methodPanel}
      ${evidence}
    </article>`;
  }).join("");
  els.dishGrid.querySelectorAll(".change-button").forEach((button) => button.addEventListener("click", () => replaceDish(Number(button.dataset.index))));
  els.dishGrid.querySelectorAll(".recipe-toggle").forEach((button) => button.addEventListener("click", () => {
    const panel = document.getElementById(button.dataset.panelId);
    if (!panel) return;
    const expanded = button.getAttribute("aria-expanded") === "true";
    button.setAttribute("aria-expanded", String(!expanded));
    panel.hidden = expanded;
    button.querySelector("span").textContent = expanded ? "查看做法" : "收起做法";
  }));
}

function renderRecommendation(result) {
  $("#nutritionPanel").classList.remove("agent-content-mode");
  state.recommendation = result;
  state.dinerCount = result?.table_balance?.diner_count || state.dinerCount;
  renderConstraints();
  renderDishes(result);
  renderMetrics(result);
  renderRetrieval(result?.retrieval_trace);
  const hasDishes = Boolean(result?.dishes?.length);
  const passed = hasDishes && result?.validation_report?.hard_constraints_passed === true && result?.result_status?.valid_recommendation !== false;
  const missing = number(result?.menu_change_trace?.missing_slot_count, 0);
  els.validation.classList.toggle("error", !passed);
  els.validation.classList.toggle("incomplete", passed && missing > 0);
  els.validation.innerHTML = `<span class="validation-icon">${icon(passed && !missing ? "check" : "alert")}</span><div><strong>${passed ? missing ? "安全菜品已保留" : "安全校验通过" : "发现约束风险"}</strong><p>${passed ? missing ? `现有菜品均安全，仍需补充 ${missing} 道替代菜` : "菜谱真实性与本次饮食约束均已校验" : "请根据提示调整用餐需求"}</p></div>`;
  if (hasDishes && !passed) {
    const reasons = result?.result_status?.reasons || [];
    els.validation.innerHTML = `<span class="validation-icon">${icon("alert")}</span><div><strong>待核验候选菜单</strong><p>${safe(reasons.join("；") || "尚有条件未满足或证据不足，请查看约束报告。")}</p></div>`;
  }
  if (result?.result_status) {
    const d = result.result_status;
    const safety = {checked:"已检查登记食材", violated:"发现食材约束冲突", unknown:"食材安全尚未核验"}[d.ingredient_safety] || "食材安全状态未知";
    const nutrition = {unknown:"疾病营养目标待核验", violated:"疾病营养目标未满足", verified_estimate:"疾病营养规划估算已核验", not_requested:"未请求疾病营养目标"}[d.disease_nutrition] || "疾病营养状态未知";
    const protein = d.protein_goal === "unknown" ? "高蛋白尚无法核验" : "";
    const coverage = d.nutrition_coverage === "insufficient" ? "营养数据不足" : "营养数据为估算";
    els.validation.insertAdjacentHTML("beforeend", `<p>${safe([safety, nutrition, protein, coverage].filter(Boolean).join("；"))}</p>`);
  }
  if (!hasDishes) els.validation.innerHTML = `<span class="validation-icon">${icon("alert")}</span><div><strong>没有可用菜单</strong><p>当前未返回菜品，无法确认安全方案；请查看缺口与条件提示。</p></div>`;
  els.completeText.textContent = hasDishes ? !passed ? "菜品已列出，条件仍需核验" : missing ? `已保留 ${result.dishes.length} 道，尚缺 ${missing} 道` : `已生成 ${result.dishes.length} 道安全菜品` : "当前没有完整菜单，请查看具体原因";
  setProgress("complete");
}

function stopAgentWatch(clearRequest = false) {
  if (state.agentEvents) {
    state.agentEvents.close();
    state.agentEvents = null;
  }
  if (state.agentPollTimer) {
    window.clearTimeout(state.agentPollTimer);
    state.agentPollTimer = null;
  }
  if (clearRequest) state.activeRequestId = null;
}

function renderAgentPending(requestId) {
  document.querySelector("#agentEnrichment")?.remove();
  els.dishGrid.insertAdjacentHTML("beforeend", `<section class="agent-enrichment pending" id="agentEnrichment" data-request-id="${safe(requestId)}" aria-live="polite">
    <div class="agent-enrichment-heading"><span class="agent-spinner" aria-hidden="true">${icon("refresh")}</span><div><strong>RAGFlow 知识增强进行中</strong><p>正在检索膳食知识并解释已通过安全校验的菜单，主菜单已可使用。</p></div></div>
    <div class="agent-proof"><span>GraphRAG 知识检索</span><span>不修改安全菜单</span><span>输出后再次复检</span></div>
  </section>`);
  els.knowledgeStepText.textContent = "安全菜单已生成 · 正在补充 RAGFlow 说明";
  els.completeText.textContent = "菜单已生成，可继续操作";
}

function renderAgentCompleted(task) {
  if (task.request_id !== state.activeRequestId) return;
  const panel = document.querySelector("#agentEnrichment");
  if (!panel) return;
  const elapsed = task.elapsed_ms ? `${(task.elapsed_ms / 1000).toFixed(1)} 秒` : "已完成";
  panel.className = "agent-enrichment complete";
  panel.innerHTML = `<div class="agent-enrichment-heading">${icon("spark")}<div><strong>RAGFlow 知识增强说明</strong><p>知识图谱辅助解释 · 菜名与食材边界已通过本地复检</p></div></div>
    <div class="agent-proof success"><span>${state.recommendation?.retrieval_trace?.knowledge_graph_used ? "GraphRAG 已参与" : "已校验菜单说明"}</span><span>本地安全复检通过</span><span>耗时 ${safe(elapsed)}</span></div>
    <div class="generated-body">${generatedMarkup(task.content)}</div>`;
  els.knowledgeStepText.textContent = "安全菜单与 RAGFlow 补充说明均已完成";
  addConversationTurn("assistant", task.content);
  setMessage("菜单与补充说明均已更新。");
  stopAgentWatch();
}

function renderAgentFailed(task) {
  if (task.request_id !== state.activeRequestId) return;
  const panel = document.querySelector("#agentEnrichment");
  if (!panel) return;
  panel.className = "agent-enrichment degraded";
  panel.innerHTML = `<div class="agent-enrichment-heading">${icon("alert")}<div><strong>RAGFlow 说明已安全拦截</strong><p>${safe(task.error || "RAGFlow 服务暂时不可用，但上方菜单仍已通过本地约束校验。")}</p></div></div>
    <div class="agent-proof guarded"><span>主菜单不受影响</span><span>越界内容未展示</span><span>可重新生成</span></div>
    <button class="agent-retry-button" type="button" data-request-id="${safe(task.request_id)}">${icon("refresh")}重新获取说明</button>`;
  els.knowledgeStepText.textContent = "安全菜单已生成 · 补充说明暂不可用";
  setMessage("菜单已生成；补充说明暂未返回。", false);
  stopAgentWatch();
}

function handleAgentTask(task) {
  if (!task || task.request_id !== state.activeRequestId) return;
  if (task.status === "completed") renderAgentCompleted(task);
  else if (task.status === "failed" || task.status === "timeout") renderAgentFailed(task);
}

function pollAgentTask(requestId, attempt = 0) {
  if (requestId !== state.activeRequestId || attempt >= 35) return;
  state.agentPollTimer = window.setTimeout(async () => {
    try {
      const task = await fetchJson(`/api/v1/chat/tasks/${encodeURIComponent(requestId)}`);
      handleAgentTask(task);
      if (task.status === "pending" || task.status === "running") pollAgentTask(requestId, attempt + 1);
    } catch {
      if (attempt < 34) pollAgentTask(requestId, attempt + 1);
    }
  }, attempt === 0 ? 250 : 1000);
}

function watchAgentTask(requestId) {
  stopAgentWatch();
  state.activeRequestId = requestId;
  renderAgentPending(requestId);
  // Poll in parallel because some reverse proxies keep SSE connected while
  // buffering named events indefinitely. Request-id checks make both paths safe.
  pollAgentTask(requestId);
  if (!("EventSource" in window)) {
    return;
  }
  const events = new EventSource(`/api/v1/chat/tasks/${encodeURIComponent(requestId)}/events`);
  state.agentEvents = events;
  ["agent_completed", "agent_failed", "agent_timeout"].forEach((eventName) => {
    events.addEventListener(eventName, (event) => {
      try { handleAgentTask(JSON.parse(event.data)); } catch { /* ignore malformed event */ }
    });
  });
  events.onerror = () => {
    if (requestId !== state.activeRequestId) return;
    events.close();
    if (state.agentEvents === events) state.agentEvents = null;
  };
}

async function retryAgentExplanation(requestId) {
  if (state.busy) return;
  setMessage("正在重新获取 RAGFlow 补充说明…");
  try {
    const task = await fetchJson(`/api/v1/chat/tasks/${encodeURIComponent(requestId)}/retry`, {method: "POST"});
    watchAgentTask(task.request_id);
  } catch (error) {
    setMessage(`重新获取失败：${error.message}`, true);
  }
}

  function generatedMarkup(content) {
    let dishIndex = 0;
    return String(content || "").split(/\r?\n/).map((rawLine) => {
      const line = rawLine.trim();
      if (!line) return '<div class="generated-spacer" aria-hidden="true"></div>';
      const dishMatch = line.match(/^(?:[-*]|\d+[.、])\s+\*\*([^*]+)\*\*(.*)$/);
      if (dishMatch) {
        dishIndex += 1;
        const name = dishMatch[1].trim();
        const sourceIds = [...dishMatch[2].matchAll(/\[ID:(\d+)\]/g)].map((match) => match[1]);
        const description = dishMatch[2]
          .replace(/（?\s*来源\s*[：:]\s*(?:\[ID:\d+\](?:\s*[、,，]\s*)?)+\s*）?/g, "")
          .replace(/\[ID:\d+\]/g, "")
          .replace(/^\s*[：:—-]\s*/, "")
          .trim();
        const sourceMarkup = sourceIds.length
          ? `<span class="generated-citation">${icon("book")}<span>来源 · 菜谱 ${sourceIds.map((id) => `#${safe(id)}`).join("、")}</span></span>`
          : "";
        return `<article class="generated-dish-row">
          <span class="generated-dish-index" aria-hidden="true">${dishIndex}</span>
          <div class="generated-dish-copy">
            <div class="generated-dish-heading"><h3>${safe(name)}</h3>${sourceMarkup}</div>
            ${description ? `<p>${safe(description)}</p>` : ""}
          </div>
        </article>`;
      }
      const cleanLine = line.replace(/\[ID:\d+\]/g, "");
      const escapedLine = safe(cleanLine);
      const withBold = escapedLine.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
      if (/^#{1,4}\s+/.test(line)) {
        return `<h3>${withBold.replace(/^#{1,4}\s+/, "")}</h3>`;
      }
      if (/^[-*]\s+/.test(line)) {
        return `<p class="generated-bullet"><span aria-hidden="true"></span>${withBold.replace(/^[-*]\s+/, "")}</p>`;
      }
      return `<p class="${dishIndex ? "generated-note" : ""}">${withBold}</p>`;
    }).join("");
  }

function renderGeneratedContent(response) {
  state.recommendation = response.recommendation || null;
  els.menuStatus.textContent = "RAGFlow Agent 生成";
  els.dishGrid.innerHTML = `<section class="ragflow-generated-content" aria-label="RAGFlow Agent 推荐内容">
    <div class="generated-source">${icon("spark")}<strong>内容来自 RAGFlow Agent</strong></div>
    <div class="generated-body">${generatedMarkup(response.generated_content)}</div>
  </section>`;
  $("#nutritionPanel").classList.add("agent-content-mode");
  els.validation.classList.remove("error");
  els.validation.innerHTML = `<span class="validation-icon">${icon("check")}</span><div><strong>RAGFlow 生成完成</strong><p>今日菜单直接展示 RAGFlow Agent 的最终回答</p></div>`;
  setProgress("complete");
  els.knowledgeStepText.textContent = "RAGFlow Agent 已生成最终方案";
  els.completeText.textContent = "已显示 RAGFlow 最终推荐内容";
}

function renderValidatedFallback(response) {
  const result = response.recommendation;
  renderRecommendation(result);
  const count = result?.dishes?.length || 0;
  if (!count || result?.validation_report?.hard_constraints_passed !== true || result?.result_status?.valid_recommendation === false) return;
  els.menuStatus.textContent = `${count} 道菜 · 安全方案`;
  els.validation.classList.remove("error");
  els.validation.innerHTML = `<span class="validation-icon">${icon("check")}</span><div><strong>菜单生成成功</strong><p>菜品已通过约束校验；RAGFlow 补充说明本轮暂未返回</p></div>`;
  els.knowledgeStep.className = "task-step complete fallback";
  els.knowledgeStepText.textContent = "安全菜单已生成 · RAGFlow 说明暂未返回";
  els.completeText.textContent = `已生成 ${count} 道安全菜品`;
}

function renderRagflowUnavailable() {
  state.recommendation = null;
  els.menuStatus.textContent = "RAGFlow 暂不可用";
  els.dishGrid.innerHTML = `<div class="empty-state">${icon("alert")}<h3>暂未生成可用菜单</h3><p>RAGFlow Agent 暂未返回可展示的最终结果，请稍后重试。</p></div>`;
  $("#nutritionPanel").classList.add("agent-content-mode");
  els.validation.classList.add("error");
  els.validation.innerHTML = `<span class="validation-icon">${icon("alert")}</span><div><strong>RAGFlow 未返回结果</strong><p>为避免来源不一致，本次不会使用本地推荐替代</p></div>`;
  setProgress("idle");
  els.knowledgeStepText.textContent = "RAGFlow Agent 暂未完成生成";
  els.completeText.textContent = "等待重新生成";
}

async function menuHistoryKey(message) {
  if (!globalThis.crypto?.subtle) return null;
  const normalized = message.normalize("NFKC").replace(/\s/g, "").replace(/[。!?]+$/g, "");
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(normalized));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function recentMenus() {
  try {
    const saved = JSON.parse(localStorage.getItem("recipe-recent-menus") || "[]");
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
}

function rememberMenu(key, names) {
  if (!key || !names.length || names.length > 12 || names.some((name) => !name || name.length > 200)) return;
  try {
    const previous = recentMenus().filter((item) => item?.key !== key);
    localStorage.setItem("recipe-recent-menus", JSON.stringify([{ key, names }, ...previous].slice(0, 20)));
  } catch {
    // Planning still works when browser storage is unavailable.
  }
}

async function sendMessage(message, label = "正在规划…") {
  if (state.busy) return;
  stopAgentWatch(true);
  finalizeProgressTurn();
  const isDishReplacement = Boolean(state.sessionId) && /换|替换|去掉|不要这|重新推荐|推翻这个方案/.test(message);
  const isFollowup = Boolean(state.sessionId && state.recommendation && !state.healthDirty && !isDishReplacement &&
    /怎么做|做法|食材|营养|热量|蛋白|脂肪|碳水|解释|为什么|多少/.test(message));
  let isPlanning = !isFollowup;
  switchView("planner");
  const explicitDinerCount = dinerCountFrom(message);
  state.requirementMessage = isDishReplacement
    ? state.requirementMessage
    : `${state.requirementMessage} ${message}`.trim();
  if (explicitDinerCount) state.dinerCount = explicitDinerCount;
  document.body.classList.remove("is-pristine");
  addConversationTurn("user", message);
  if (isPlanning) showProgressTurn("正在生成并校验菜单…");
  else els.progressTurn.hidden = true;
  $("#plannerTitle").textContent = message;
  setBusy(true, label); setMessage(isPlanning ? "正在生成并校验菜单…" : "正在回答…");
  if (isPlanning) setProgress("loading");
  els.understanding.textContent = `已理解：${message}`;
  renderConstraints(state.requirementMessage, state.dinerCount);
  const previousRecommendation = state.recommendation;
  try {
    const payload = { message, output_mode: "interactive" };
    const historyKey = isPlanning && !isDishReplacement ? await menuHistoryKey(message) : null;
    if (state.healthDirty) {
      const updates = state.healthDirtyOwners.size
        ? [...state.healthDirtyOwners].map((owner) => state.healthDrafts[owner])
        : [structuredHealthConditions()];
      if (updates.length === 1) payload.health_conditions = updates[0];
      else payload.health_condition_updates = updates;
    }
    if (state.sessionId) {
      payload.session_id = state.sessionId;
      if (explicitDinerCount) payload.diner_count = explicitDinerCount;
    } else {
      // Let the backend split explicit natural-language family profiles. Generic
      // meal requests still receive a safe anonymous guest profile.
      if (!hasNaturalProfileSignal(state.requirementMessage)) {
        payload.profiles = [guestProfile(state.requirementMessage)];
      }
      if (explicitDinerCount) payload.diner_count = explicitDinerCount;
      const previousNames = historyKey && recentMenus().find((item) => item?.key === historyKey)?.names;
      if (Array.isArray(previousNames)) payload.previous_menu_names = previousNames;
    }
    const response = await fetchJson("/api/v1/chat", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(payload) });
    const answeredCurrentMenu = response.dialogue_intent === "ask_menu" || response.dialogue_intent?.startsWith("explain");
    if (answeredCurrentMenu) {
      isPlanning = false;
      els.progressTurn.hidden = true;
      switchView("planner");
    }
    state.sessionId = response.session_id || state.sessionId;
    const planned = response.operation_result?.status;
    if (response.recommendation?.result_status?.valid_recommendation
        && ["meal_planned", "meal_replanned"].includes(planned)) {
      rememberMenu(historyKey, response.recommendation.dishes.map((dish) => dish.name));
    }
    if ((!response.needs_clarification || response.recommendation) && (payload.health_conditions || payload.health_condition_updates)) {
      state.healthDirty = false;
      state.healthDirtyOwners.clear();
      $("#healthInputStatus").textContent = "饮食与健康条件已记录，可继续追问或调整勾选。";
    }
    if (response.generated_content) renderGeneratedContent(response);
    else if (response.recommendation && response.generation_status === "pending") {
      renderRecommendation(response.recommendation);
      watchAgentTask(response.request_id);
    } else if (response.recommendation && response.generation_source === "ragflow_unavailable") renderValidatedFallback(response);
    else if (response.recommendation) renderRecommendation(response.recommendation);
    else if (response.generation_source === "ragflow_unavailable") renderRagflowUnavailable();
    const reply = assistantSummary(response, previousRecommendation);
    const hasSafePartial = Boolean(response.recommendation?.dishes?.length);
    addConversationTurn("assistant", reply, response.needs_clarification && !hasSafePartial);
    if (isPlanning) {
      const op = response.operation_result?.status;
      const done = {dish_replaced:"指定菜已替换",meal_replanned:"整餐已重新规划",conditions_recorded:"条件已记录",meal_planned:"本轮菜单已规划",unable_to_plan:"当前条件下未能规划出完整菜单",clarification_required:"请查看需要确认的信息"};
      const status = done[op] || (response.needs_clarification ? "请查看需要确认的信息" : hasCompleteMenu(response.recommendation) ? "今日菜单已生成" : "本轮规划已结束");
      completeProgressTurn(status, response.needs_clarification && !hasSafePartial);
      els.progressTurn.querySelector(".task-flow").hidden = true;
    }
    if (isPlanning && !response.needs_clarification && response.generation_status !== "failed" && hasCompleteMenu(response.recommendation)) switchView("menu", {focus: true});
    setMessage(response.needs_clarification ? reply : response.operation_result?.status === "unable_to_plan" ? "当前条件下未能规划完整菜单，请查看具体原因。" : response.operation_result?.status === "dish_replaced" ? "指定菜已替换，请查看各项核验状态。" : response.generation_status === "pending" ? "菜单已生成，正在后台补充 RAGFlow 说明…" : response.dialogue_intent?.startsWith("explain") || response.dialogue_intent === "ask_menu" ? "已回答，当前菜单保持不变。" : "方案已更新。", response.needs_clarification && !hasSafePartial);
    if (response.session_id) void refreshHealthOwners(response.session_id);
  } catch (error) {
    const failure = `生成失败：${error.message}。请检查服务状态后重试。`;
    addConversationTurn("assistant", failure, true);
    if (isPlanning) {
      completeProgressTurn("规划失败，请查看对话中的原因", true);
      els.progressTurn.querySelector(".task-flow").hidden = true;
    }
    setProgress("idle"); setMessage(failure, true);
  } finally { setBusy(false); }
}

async function replaceDish(index) {
  if (state.busy) return;
  switchView("planner", {focus: true});
  const ordinals = ["一","二","三","四","五","六","七","八","九","十"];
  await sendMessage(`把第${ordinals[index] || index + 1}道换掉`, "正在换菜…");
}

els.input.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  if (!state.busy && !els.send.disabled && !event.repeat) els.form.requestSubmit();
});

els.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = els.input.value.trim();
  if (!message) return;
  await sendMessage(message);
});
document.querySelectorAll("[data-prompt]").forEach((button) => button.addEventListener("click", () => { els.input.value = button.dataset.prompt; els.input.focus(); }));
els.dishGrid.addEventListener("click", (event) => {
  const retry = event.target.closest(".agent-retry-button");
  if (retry) retryAgentExplanation(retry.dataset.requestId);
});
$("#backToChat").addEventListener("click", () => switchView("planner", {focus: true}));
$("#menuDialog").addEventListener("close", () => {
  if (state.menuView === "menu") switchView("planner", {focus: true});
});
$("#menuDialog").addEventListener("keydown", (event) => {
  if (event.key !== "Tab") return;
  const focusable = [...$("#menuDialog").querySelectorAll('button, a[href], [tabindex="0"]')]
    .filter((element) => !element.disabled && element.getClientRects().length);
  if (!focusable.length) return;
  const first = focusable[0], last = focusable[focusable.length - 1];
  if (event.shiftKey && (document.activeElement === first || document.activeElement === $("#menuTitle"))) {
    event.preventDefault(); last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault(); first.focus();
  }
});
document.querySelectorAll(".nav-item").forEach((button) => button.addEventListener("click", () => {
  const section = button.dataset.section;
  if (section === "planner") switchView("planner", {focus: state.menuView === "menu"});
  else if (section === "menu") switchView("menu");
  else if (section === "nutrition") {
    if (state.menuView !== "planner") switchView("planner");
    $("#nutritionPanel").scrollIntoView({behavior:"smooth", block:"start"});
  } else if (section === "pending") showToast("该模块将在下一版本开放");
}));

function structuredHealthConditions() {
  const selected = (field) => [...document.querySelectorAll(`#healthOptions input[data-field="${field}"]:checked`)].map((input) => input.value);
  const custom = $("#customAvoidIngredients").value.split(/[、,，;；\n]/).map((item) => item.trim()).filter(Boolean);
  const result = {allergens: selected("allergens"), diseases: selected("diseases"), avoid_ingredients: [...new Set([...selected("avoid_ingredients"), ...custom])]};
  if (state.healthOwner !== "all") result.owner_profile_id = state.healthOwner;
  return result;
}

function cloneHealthDrafts(drafts) {
  return JSON.parse(JSON.stringify(drafts));
}

function healthOwnerLabel(owner) {
  return owner === "all" ? "全桌" : state.profiles.find((profile) => profile.id === owner)?.name || owner;
}

function renderHealthSummary() {
  const entries = Object.entries(state.healthDrafts).filter(([, draft]) =>
    ["allergens", "diseases", "avoid_ingredients"].some((field) => draft?.[field]?.length));
  $("#healthSummary").innerHTML = entries.map(([owner, draft]) => {
    const values = [...(draft.allergens || []), ...(draft.diseases || []), ...(draft.avoid_ingredients || [])];
    return `<span class="health-tag">${safe(healthOwnerLabel(owner))}：${safe(values.join("、"))}<small>${state.healthDirtyOwners.has(owner) ? "待提交" : "已生效"}</small></span>`;
  }).join("");
}

function openHealthDialog() {
  state.modalDrafts = cloneHealthDrafts(state.healthDrafts);
  state.modalChangedOwners.clear();
  restoreHealthOwner();
  $("#healthConditions").showModal();
  $("#healthDialogTitle").focus();
}

function closeHealthDialog() {
  $("#healthConditions").close();
}

$("#openHealthDialog").addEventListener("click", openHealthDialog);
$("#closeHealthDialog").addEventListener("click", closeHealthDialog);
$("#cancelHealthDialog").addEventListener("click", closeHealthDialog);
$("#healthConditions").addEventListener("close", () => {
  state.modalDrafts = null;
  state.modalChangedOwners.clear();
  $("#openHealthDialog").focus();
});
$("#healthConditions").addEventListener("keydown", (event) => {
  if (event.key !== "Tab") return;
  const focusable = [...$("#healthConditions").querySelectorAll('button, select, input, [tabindex="0"]')]
    .filter((element) => !element.disabled && element.getClientRects().length);
  if (!focusable.length) return;
  const first = focusable[0], last = focusable[focusable.length - 1];
  if (event.shiftKey && (document.activeElement === first || document.activeElement === $("#healthDialogTitle"))) {
    event.preventDefault(); last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault(); first.focus();
  }
});
$("#saveHealthDialog").addEventListener("click", () => {
  if (!state.modalDrafts) return;
  for (const owner of state.modalChangedOwners) {
    state.healthDrafts[owner] = state.modalDrafts[owner];
    state.healthDirtyOwners.add(owner);
  }
  state.healthDirty = state.healthDirtyOwners.size > 0;
  renderHealthSummary();
  $("#healthInputStatus").textContent = state.healthDirty ? "已保存，将在下次发送时提交。" : "没有更改条件。";
  closeHealthDialog();
});

let healthOwnersRequest = 0;
async function refreshHealthOwners(sessionId) {
  const request = ++healthOwnersRequest;
  const isCurrent = () => request === healthOwnersRequest && sessionId === state.sessionId;
  try {
    const session = await fetchJson(`/api/v1/sessions/${encodeURIComponent(sessionId)}`);
    if (!isCurrent()) return;
    state.profiles = session.profiles || [];
    const select = $("#healthOwner");
    select.innerHTML = '<option value="all">全桌共同限制</option>' + state.profiles.map((p) => `<option value="${safe(p.id)}">${safe(p.name || p.id)}（个人）</option>`).join("");
    select.value = state.healthOwner;
    if (!state.healthDirty) {
      state.healthDrafts = cloneHealthDrafts(session.health_inputs || {});
      restoreHealthOwner();
    }
    renderHealthSummary();
  } catch (error) {
    if (isCurrent()) $("#healthInputStatus").textContent = "成员信息暂未刷新，请保留当前输入并重试。";
  }
}

function restoreHealthOwner() {
  const draft = (state.modalDrafts || state.healthDrafts)[state.healthOwner] || {};
  document.querySelectorAll("#healthOptions input[data-field]").forEach((input) => {
    input.checked = (draft[input.dataset.field] || []).includes(input.value);
  });
  $("#customAvoidIngredients").value = (draft.avoid_ingredients || []).filter((value) => !state.healthCommonAvoids.includes(value)).join("、");
}

$("#healthOwner").addEventListener("change", (event) => {
  state.healthOwner = event.target.value;
  restoreHealthOwner();
});

async function loadHealthOptions() {
  try {
    const options = await fetchJson("/api/v1/constraint-options");
    state.healthVersion = options.version;
    state.healthCommonAvoids = options.avoid_ingredients;
    const labels = {allergens: "过敏原", diseases: "疾病或健康情况", avoid_ingredients: "常见忌口"};
    $("#healthOptions").innerHTML = Object.entries(labels).map(([field, title]) => `<fieldset><legend>${safe(title)}</legend><div class="health-option-list">${options[field].map((value, index) => `<label for="health-${field}-${index}"><input id="health-${field}-${index}" type="checkbox" data-field="${field}" value="${safe(value)}">${safe(value)}</label>`).join("")}</div></fieldset>`).join("");
    restoreHealthOwner();
  } catch (error) {
    $("#healthOptions").textContent = "选项暂未加载，可在文字需求中说明限制。";
  }
}

$("#healthConditions").addEventListener("input", (event) => {
  if (event.target.id === "healthOwner") return;
  if (!state.modalDrafts) return;
  state.modalChangedOwners.add(state.healthOwner);
  state.modalDrafts[state.healthOwner] = structuredHealthConditions();
  $("#healthInputStatus").textContent = "尚未保存，关闭弹窗将丢弃本次更改。";
});
loadHealthOptions();
