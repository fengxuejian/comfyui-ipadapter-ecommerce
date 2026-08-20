// ===== 基础工具 =====
let clientId = localStorage.getItem("client_id");
if (!clientId) {
  clientId = "u_" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
  localStorage.setItem("client_id", clientId);
}

const $ = (id) => document.getElementById(id);

const state = {
  refFile: null,
  productFile: null,
  taskId: null,
  pollTimer: null,
  lastOrderId: null,
  productScale: "medium",
};

// ===== 上传区域绑定 =====
function bindUploadBox(boxId, inputId, previewId, removeId, key, placeholderId) {
  const box = $(boxId);
  const input = $(inputId);
  const preview = $(previewId);
  const removeBtn = $(removeId);
  const placeholder = $(placeholderId);

  box.addEventListener("click", (e) => {
    if (e.target.closest(".paste-btn")) return;
    input.click();
  });

  input.addEventListener("change", () => {
    if (input.files.length) setFile(input.files[0]);
  });

  box.addEventListener("dragover", (e) => {
    e.preventDefault();
    box.classList.add("dragover");
  });
  box.addEventListener("dragleave", () => box.classList.remove("dragover"));
  box.addEventListener("drop", (e) => {
    e.preventDefault();
    box.classList.remove("dragover");
    if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });

  // 全局粘贴：聚焦到上传区时 Ctrl+V 直接上传
  box.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        e.preventDefault();
        const file = item.getAsFile();
        if (file) setFile(file);
        break;
      }
    }
  });

  removeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    state[key] = null;
    input.value = "";
    preview.hidden = true;
    removeBtn.hidden = true;
    placeholder.hidden = false;
    updateGenerateBtn();
  });

  // 粘贴按钮
  const pasteBtn = box.querySelector(".paste-btn");
  if (pasteBtn) {
    pasteBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      try {
        const text = await navigator.clipboard.readText();
        // 如果是 data URL
        if (text.startsWith("data:image/")) {
          const arr = text.split(",");
          const meta = arr[0];
          const b64 = arr[1];
          const mimeMatch = meta.match(/data:(image\/\w+)/);
          const mime = mimeMatch ? mimeMatch[1] : "image/png";
          const bin = atob(b64);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
          const file = new File([bytes], "pasted." + mime.split("/")[1], { type: mime });
          setFile(file);
          return;
        }
        alert("剪贴板中没有图片，请直接 Ctrl+V 粘贴图片");
      } catch (err) {
        // 没有剪贴板权限，提示用 Ctrl+V
        alert("请选中上传区后按 Ctrl+V 粘贴图片");
      }
    });
  }

  function setFile(file) {
    if (!file.type.startsWith("image/")) {
      alert("请上传图片文件");
      return;
    }
    state[key] = file;
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    removeBtn.hidden = false;
    placeholder.hidden = true;
    updateGenerateBtn();
  }
}

function updateGenerateBtn() {
  $("generateBtn").disabled = !(state.refFile && state.productFile);
}

// ===== 商品比例选择 =====
document.querySelectorAll(".scale-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".scale-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.productScale = btn.dataset.scale;
    $("productScale").value = btn.dataset.scale;
  });
});

// ===== 结果区状态切换 =====
function showResultView(viewId) {
  const views = ["resultWait", "resultLoading", "resultSuccess", "resultError", "resultPay"];
  views.forEach((id) => {
    $(id).hidden = id !== viewId;
  });
}

// ===== 生成与轮询 =====
async function generate() {
  if (!state.refFile || !state.productFile) return;

  showResultView("resultLoading");
  $("statusText").textContent = "正在提交任务...";

  const form = new FormData();
  form.append("ref_image", state.refFile);
  form.append("product_image", state.productFile);
  form.append("prompt", $("prompt").value);
  form.append("client_id", clientId);
  form.append("product_scale", state.productScale);

  try {
    const res = await fetch("/api/tasks", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      showError(data.detail || "提交失败，请重试");
      return;
    }
    state.taskId = data.task_id;
    startPolling();
  } catch (e) {
    showError("网络错误，请重试");
  }
}

function startPolling() {
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    const res = await fetch(`/api/tasks/${state.taskId}`);
    if (!res.ok) {
      stopPolling();
      showError("查询任务失败");
      return;
    }
    const task = await res.json();

    // 最高优先级：只要有结果图 URL（即使 status 还没变过来），立即展示
    if (task.result_url) {
      stopPolling();
      $("resultImg").src = task.result_url;
      $("downloadBtn").onclick = () => {
        const a = document.createElement("a");
        a.href = task.result_url;
        a.download = "result.png";
        a.click();
      };
      showResultView("resultSuccess");
      loadUsage();
      return;
    }

    // 失败直接显示
    if (task.status === "failed") {
      stopPolling();
      showError(task.error || "生成失败");
      return;
    }

    // 未支付（仅在付费模式才会走到这里）
    if (task.order && task.order.status !== "paid") {
      state.lastOrderId = task.order.id;
      $("payAmount").textContent = task.order.amount;
      showResultView("resultPay");
      return;
    }

    // 处理中：提示等待
    if (task.status === "processing") {
      $("statusText").textContent = "AI 正在生成，请稍候（约 10~60 秒）...";
    }
  }, 2000);
}

function stopPolling() {
  clearInterval(state.pollTimer);
  state.pollTimer = null;
}

// ===== 错误 / 支付 =====
function showError(msg) {
  $("resultError").textContent = msg;
  showResultView("resultError");
}

$("payVerifyBtn").addEventListener("click", async () => {
  const orderId = state.lastOrderId;
  if (!orderId) return;
  showResultView("resultLoading");
  $("statusText").textContent = "支付确认中...";
  const res = await fetch(`/api/orders/${orderId}/verify`, { method: "POST" });
  if (res.ok) {
    startPolling();
  } else {
    const data = await res.json().catch(() => ({}));
    showError(data.detail || "支付确认失败");
  }
});

// ===== 进阶设置切换 =====
$("advToggle").addEventListener("click", () => {
  const panel = $("advPanel");
  const toggle = $("advToggle");
  panel.hidden = !panel.hidden;
  toggle.classList.toggle("open", !panel.hidden);
});

// ===== 额度展示 =====
async function loadUsage() {
  try {
    const res = await fetch(`/api/usage?client_id=${encodeURIComponent(clientId)}`);
    if (!res.ok) return;
    const usage = await res.json();
    const cost = usage.free_mode ? "免费" : usage.price_per_image + " 元";
    $("genCost").textContent = cost;
  } catch (e) {
    console.error("加载额度失败", e);
  }
}

// ===== 事件绑定 =====
bindUploadBox("refBox", "refInput", "refPreview", "refRemove", "refFile", "refPlaceholder");
bindUploadBox("productBox", "productInput", "productPreview", "productRemove", "productFile", "productPlaceholder");
$("generateBtn").addEventListener("click", generate);
$("againBtn").addEventListener("click", () => {
  showResultView("resultWait");
  generate();
});

// 全局 Ctrl+V：当焦点不在任何输入框时，粘贴到第一个空的上传区
document.addEventListener("paste", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      // 找到第一个还没文件的上传区
      if (!state.refFile) {
        e.preventDefault();
        $(document.activeElement?.closest?.(".upload-zone") || "#refBox").dispatchEvent(
          new ClipboardEvent("paste", { clipboardData: e.clipboardData })
        );
      } else if (!state.productFile) {
        e.preventDefault();
        $("#productBox").dispatchEvent(
          new ClipboardEvent("paste", { clipboardData: e.clipboardData })
        );
      }
      break;
    }
  }
});

loadUsage();
