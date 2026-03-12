const runtimeChip = document.getElementById("runtime-chip");
const runtimeDetails = document.getElementById("runtime-details");
const classBalance = document.getElementById("class-balance");
const jobsList = document.getElementById("jobs-list");
const checkpointSelect = document.getElementById("checkpoint-select");
const trainForm = document.getElementById("train-form");
const evalForm = document.getElementById("eval-form");

function setText(id, value) {
  document.getElementById(id).textContent = value;
}

function formatCount(value) {
  return new Intl.NumberFormat().format(value);
}

function renderRuntime(runtime) {
  if (runtime.gpu_detected && runtime.torch_cuda_available) {
    runtimeChip.textContent = `GPU Ready · ${runtime.gpu_names[0]}`;
  } else if (runtime.gpu_detected) {
    runtimeChip.textContent = `GPU Found, CUDA Torch Missing`;
  } else {
    runtimeChip.textContent = "CPU Environment";
  }
  runtimeDetails.innerHTML = `
    <div>Python ${runtime.python}</div>
    <div>PyTorch ${runtime.torch_version}</div>
    <div>CUDA available in torch: ${runtime.torch_cuda_available}</div>
  `;
}

function renderDataset(dataset) {
  setText("stat-records", formatCount(dataset.records));
  setText("stat-patients", formatCount(dataset.patients));
  setText("stat-episodes", formatCount(dataset.total_episodes));
  setText("stat-length", formatCount(dataset.length_median));
  classBalance.innerHTML = Object.entries(dataset.classes)
    .map(([key, value]) => `
      <div class="balance-row">
        <span>${key.replaceAll("_", " ")}</span>
        <strong>${formatCount(value)}</strong>
      </div>
    `)
    .join("");
}

function renderCheckpoints(checkpoints) {
  if (!checkpoints.length) {
    checkpointSelect.innerHTML = `<option value="">No checkpoints yet</option>`;
    return;
  }
  checkpointSelect.innerHTML = checkpoints
    .map((item) => `<option value="${item.path}">${item.path} · ${item.size_mb} MB</option>`)
    .join("");
}

function renderJobs(jobs) {
  if (!jobs.length) {
    jobsList.innerHTML = `<div class="job"><div class="job-meta">No jobs started yet.</div></div>`;
    return;
  }
  jobsList.innerHTML = jobs
    .map((job) => `
      <article class="job">
        <div class="job-top">
          <strong>${job.kind.toUpperCase()} · ${job.id}</strong>
          <span class="job-badge ${job.status}">${job.status}</span>
        </div>
        <div class="job-command">${job.command}</div>
        <div class="job-meta">Return code: ${job.return_code ?? "-"}</div>
        <pre class="log-box">${job.log_tail || "Waiting for logs..."}</pre>
      </article>
    `)
    .join("");
}

async function loadSummary() {
  const response = await fetch("/api/summary");
  const data = await response.json();
  renderRuntime(data.runtime);
  renderDataset(data.dataset);
  renderCheckpoints(data.checkpoints);
  renderJobs(data.jobs);
}

async function postJSON(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({ detail: "Request failed." }));
    throw new Error(data.detail || "Request failed.");
  }
  return response.json();
}

trainForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(trainForm);
  const payload = {
    run_name: formData.get("run_name"),
    profile: formData.get("profile"),
    epochs: Number(formData.get("epochs")),
    batch_size: Number(formData.get("batch_size")),
    device: formData.get("device"),
    compile_model: formData.get("compile_model") === "on",
    no_filter: formData.get("no_filter") === "on",
  };
  try {
    await postJSON("/api/jobs/train", payload);
    await loadSummary();
  } catch (error) {
    window.alert(error.message);
  }
});

evalForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(evalForm);
  const payload = {
    checkpoint: formData.get("checkpoint"),
    split: formData.get("split"),
  };
  try {
    await postJSON("/api/jobs/evaluate", payload);
    await loadSummary();
  } catch (error) {
    window.alert(error.message);
  }
});

loadSummary();
setInterval(loadSummary, 4000);
