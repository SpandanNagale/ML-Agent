/**
 * ML Pipeline Architect — Frontend Application
 * Handles UI state, API calls, SSE log streaming, and dataset upload.
 */

// ---- DOM refs ----
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const terminalBody = $('#terminal-body');
const problemInput = $('#problem-input');
const btnStart = $('#btn-start');
const btnReset = $('#btn-reset');
const btnClearLogs = $('#btn-clear-logs');
const dropzone = $('#dropzone');
const fileInput = $('#file-input');
const uploadInfo = $('#upload-info');
const btnUseUploaded = $('#btn-use-uploaded');
const ollamaStatus = $('#ollama-status');

// ---- State ----
let currentStage = 0;   // 0=input, 1=analyzed, 2=dataset, 3=model, 4=training, 5=done
let eventSource = null;
let uploadedDataset = null;

// ---- Init ----
document.addEventListener('DOMContentLoaded', () => {
    checkOllamaStatus();
    connectSSE();
    bindEvents();
});

// ---- Ollama health check ----
async function checkOllamaStatus() {
    try {
        const res = await fetch('/api/status');
        const data = await res.json();
        setOllamaOnline(true);
    } catch {
        setOllamaOnline(false);
    }
}

function setOllamaOnline(online) {
    const dot = ollamaStatus.querySelector('.status-dot');
    const text = ollamaStatus.querySelector('.status-text');
    if (online) {
        dot.className = 'status-dot online';
        text.textContent = 'Connected';
    } else {
        dot.className = 'status-dot offline';
        text.textContent = 'Offline';
    }
}

// ---- SSE log streaming ----
function connectSSE() {
    if (eventSource) eventSource.close();
    eventSource = new EventSource('/api/stream-logs');
    eventSource.onmessage = (e) => {
        try {
            const entry = JSON.parse(e.data);
            appendLog(entry.message, entry.type);
        } catch {}
    };
    eventSource.onerror = () => {
        setTimeout(connectSSE, 3000);
    };
}

function appendLog(message, type = 'info') {
    // Remove welcome message
    const welcome = terminalBody.querySelector('.terminal-welcome');
    if (welcome) welcome.remove();

    const line = document.createElement('div');
    line.className = `log-line log-${type}`;
    line.textContent = message;
    terminalBody.appendChild(line);
    terminalBody.scrollTop = terminalBody.scrollHeight;
}

// ---- Progress Bar ----
function setStage(stage) {
    currentStage = stage;
    const steps = $$('.progress-step');
    const lines = $$('.progress-line');
    steps.forEach((el, i) => {
        el.classList.remove('active', 'done');
        if (i + 1 < stage) el.classList.add('done');
        else if (i + 1 === stage) el.classList.add('active');
    });
    lines.forEach((el, i) => {
        el.classList.toggle('filled', i < stage - 1);
    });
}

// ---- Bind Events ----
function bindEvents() {
    // Start pipeline
    btnStart.addEventListener('click', startPipeline);
    problemInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); startPipeline(); }
    });

    // Reset
    btnReset.addEventListener('click', resetPipeline);

    // Clear logs
    btnClearLogs.addEventListener('click', () => {
        terminalBody.innerHTML = '<div class="terminal-welcome"><p><span class="t-accent">ML Pipeline Architect</span> — Ready</p></div>';
    });

    // File upload
    dropzone.addEventListener('click', () => fileInput.click());
    dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', (e) => {
        e.preventDefault(); dropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) uploadFile(fileInput.files[0]);
    });

    // Use uploaded dataset
    btnUseUploaded.addEventListener('click', selectUploadedDataset);
}

// ---- API: Start Pipeline ----
async function startPipeline() {
    const problem = problemInput.value.trim();
    if (!problem) { problemInput.focus(); return; }

    btnStart.disabled = true;
    setStage(1);

    try {
        const res = await fetch('/api/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ problem })
        });
        if (!res.ok) throw new Error('Failed to start');

        // Poll for state changes
        pollState();
    } catch (err) {
        appendLog('Failed to start pipeline: ' + err.message, 'error');
        btnStart.disabled = false;
    }
}

// ---- State Polling ----
let pollInterval = null;

function pollState() {
    if (pollInterval) clearInterval(pollInterval);
    pollInterval = setInterval(async () => {
        try {
            const res = await fetch('/api/status');
            const state = await res.json();
            handleStateUpdate(state);
        } catch {}
    }, 1500);
}

function handleStateUpdate(state) {
    const stage = state.stage;

    // Show analysis
    if (state.analysis && !$('#section-analysis').dataset.shown) {
        showAnalysis(state.analysis);
        $('#section-analysis').dataset.shown = '1';
    }

    // Show dataset selection
    if (stage === 'datasets_ready' || stage === 'preprocessing' || stage === 'preprocessing_done' || stage === 'finding_models' || stage === 'models_ready') {
        if (state.datasets.length && !$('#section-datasets').dataset.shown) {
            showDatasets(state.datasets);
            showUploadSection();
            setStage(2);
        }
    }

    // Show leakage audit findings
    if (state.audit_findings && state.audit_findings.length && !$('#section-audit').dataset.shown) {
        showAudit(state.audit_findings, state.audit_verdict);
    }
    if (stage === 'leakage_blocked') {
        showAuditBlocked();
    }

    // Show model selection
    if (stage === 'models_ready' || stage === 'generating' || stage === 'training') {
        if (state.models && !$('#section-models').dataset.shown) {
            showModels(state.models);
            setStage(3);
        }
    }

    // Training
    if (stage === 'training') {
        setStage(4);
    }

    // Done
    if (stage === 'done' || stage === 'failed') {
        setStage(5);
        if (state.training_result) {
            showResult(state.training_result, stage === 'done');
        }
        clearInterval(pollInterval);
        btnStart.disabled = false;
    }

    // Error
    if (stage === 'error') {
        clearInterval(pollInterval);
        btnStart.disabled = false;
    }
}

// ---- Show Analysis ----
function showAnalysis(analysis) {
    const el = $('#section-analysis');
    el.style.display = '';
    const content = $('#analysis-content');
    content.innerHTML = `
        <div class="analysis-grid">
            <div class="analysis-item"><div class="label">Problem Type</div><div class="value">${analysis.problem_type || '—'}</div></div>
            <div class="analysis-item"><div class="label">Domain</div><div class="value">${analysis.domain || '—'}</div></div>
            <div class="analysis-item"><div class="label">Complexity</div><div class="value">${analysis.complexity || '—'}</div></div>
            <div class="analysis-item"><div class="label">Approach</div><div class="value">${analysis.recommended_approach || '—'}</div></div>
        </div>
        <p style="margin-top:12px;font-size:0.82rem;color:var(--text-secondary)">${analysis.explanation || ''}</p>
    `;
}

// ---- Show Leakage Audit ----
function showAudit(findings, verdict) {
    const el = $('#section-audit');
    el.style.display = '';
    el.dataset.shown = '1';

    const badge = $('#audit-verdict-badge');
    badge.textContent = verdict;
    badge.className = `badge badge-${verdict === 'blocked' ? 'blocked' : verdict}`;

    const content = $('#audit-content');
    content.innerHTML = findings.map(f => `
        <div class="finding-card finding-${f.severity}">
            <h4>${f.check_name}</h4>
            <p>${f.explanation}</p>
        </div>
    `).join('');
}

function showAuditBlocked() {
    const content = $('#audit-content');
    if (!content || content.querySelector('.audit-actions')) return; // already rendered
    const actions = document.createElement('div');
    actions.className = 'audit-actions';
    actions.innerHTML = `
        <button class="btn btn-danger" id="btn-approve-audit">Continue Anyway</button>
        <span style="font-size:0.78rem;color:var(--text-secondary);align-self:center">
            A CRITICAL leakage finding halted the pipeline. Review the findings above before continuing.
        </span>
    `;
    content.appendChild(actions);
    $('#btn-approve-audit').addEventListener('click', approveAudit);
}

async function approveAudit() {
    $('#btn-approve-audit').disabled = true;
    try {
        await fetch('/api/approve-audit', { method: 'POST' });
    } catch (err) {
        appendLog('Failed to approve audit: ' + err.message, 'error');
    }
}

// ---- Show Datasets ----
function showDatasets(datasets) {
    const el = $('#section-datasets');
    el.style.display = '';
    el.dataset.shown = '1';
    const list = $('#datasets-list');
    list.innerHTML = '';
    datasets.forEach((ds, i) => {
        const card = document.createElement('div');
        card.className = 'ds-card';
        card.innerHTML = `
            <h3><span class="badge badge-info">${ds.source || 'Public'}</span> ${ds.name}</h3>
            <p>${ds.description || ''}</p>
        `;
        card.addEventListener('click', () => selectDataset(i));
        list.appendChild(card);
    });
}

function showUploadSection() {
    $('#section-upload').style.display = '';
}

// ---- Select Dataset ----
async function selectDataset(index) {
    // Disable further clicks
    $$('.ds-card').forEach(c => c.style.pointerEvents = 'none');

    try {
        await fetch('/api/select-dataset', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ index, use_uploaded: false })
        });
    } catch (err) {
        appendLog('Failed to select dataset: ' + err.message, 'error');
    }
}

// ---- Upload File ----
async function uploadFile(file) {
    if (!file.name.endsWith('.csv')) {
        appendLog('Only CSV files are supported.', 'warning');
        return;
    }
    const fd = new FormData();
    fd.append('file', file);

    try {
        appendLog(`Uploading ${file.name}...`, 'info');
        const res = await fetch('/api/upload-dataset', { method: 'POST', body: fd });
        const data = await res.json();
        if (data.error) {
            appendLog('Upload error: ' + data.error, 'error');
            return;
        }
        uploadedDataset = data;
        dropzone.style.display = 'none';
        uploadInfo.style.display = '';
        $('#upload-filename').textContent = data.filename;
        $('#upload-rows').textContent = `${data.rows} rows`;

        const sel = $('#target-col-select');
        sel.innerHTML = '';
        data.columns.forEach(col => {
            const opt = document.createElement('option');
            opt.value = col; opt.textContent = col;
            sel.appendChild(opt);
        });
        // Default to last column
        sel.value = data.columns[data.columns.length - 1];
    } catch (err) {
        appendLog('Upload failed: ' + err.message, 'error');
    }
}

async function selectUploadedDataset() {
    const targetCol = $('#target-col-select').value;
    try {
        await fetch('/api/select-dataset', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ use_uploaded: true, target_column: targetCol })
        });
    } catch (err) {
        appendLog('Failed: ' + err.message, 'error');
    }
}

// ---- Show Models ----
function showModels(models) {
    const el = $('#section-models');
    el.style.display = '';
    el.dataset.shown = '1';
    const list = $('#models-list');
    list.innerHTML = '';

    const allModels = [
        ...(models.ml_models || []).map(m => ({ ...m, kind: 'ML' })),
        ...(models.dl_models || []).map(m => ({ ...m, kind: 'DL' })),
    ];

    allModels.forEach((m, i) => {
        const card = document.createElement('div');
        card.className = 'model-card';
        const badgeClass = m.kind === 'ML' ? 'badge-ml' : 'badge-dl';
        card.innerHTML = `
            <h3><span class="badge ${badgeClass}">${m.kind}</span> ${m.name}</h3>
            <p>${m.library || ''} — ${(m.pros || []).join(', ')}</p>
            <div class="model-tags">
                <span>Perf: ${m.expected_performance || '?'}</span>
                <span>Speed: ${m.training_time || '?'}</span>
            </div>
        `;
        card.addEventListener('click', () => selectModel(i));
        list.appendChild(card);
    });
}

async function selectModel(index) {
    $$('.model-card').forEach(c => c.style.pointerEvents = 'none');
    try {
        await fetch('/api/select-model', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ index })
        });
    } catch (err) {
        appendLog('Failed to select model: ' + err.message, 'error');
    }
}

// ---- Show Result ----
function showResult(result, success) {
    const el = $('#section-result');
    el.style.display = '';
    const content = $('#result-content');

    if (success) {
        content.innerHTML = `
            <div class="result-hero">
                <div class="accuracy">${result.accuracy || '—'}</div>
                <div class="accuracy-label">Model Accuracy</div>
            </div>
            <div class="result-files">
                ${(result.model_files || []).map(f => `
                    <div class="result-file">
                        <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor"><path d="M6.5 12.5l-4-4 1.4-1.4L6.5 9.7l6.1-6.1 1.4 1.4z"/></svg>
                        ${f}
                    </div>
                `).join('')}
            </div>
        `;
    } else {
        content.innerHTML = `
            <div class="result-hero" style="color:var(--error)">
                <div style="font-size:1.5rem;font-weight:700;">Training Failed</div>
                <p style="font-size:0.82rem;color:var(--text-secondary);margin-top:8px">
                    Check the terminal logs for details. You can inspect and fix the code in the <code>outputs/</code> directory.
                </p>
            </div>
        `;
    }
}

// ---- Reset ----
async function resetPipeline() {
    try {
        await fetch('/api/reset', { method: 'POST' });
    } catch {}

    // Reset UI
    currentStage = 0;
    setStage(0);
    btnStart.disabled = false;
    problemInput.value = '';

    // Hide sections
    ['section-analysis', 'section-audit', 'section-datasets', 'section-upload', 'section-models', 'section-result'].forEach(id => {
        const el = document.getElementById(id);
        el.style.display = 'none';
        delete el.dataset.shown;
    });

    // Reset upload
    dropzone.style.display = '';
    uploadInfo.style.display = 'none';
    uploadedDataset = null;
    fileInput.value = '';

    // Clear terminal
    terminalBody.innerHTML = '<div class="terminal-welcome"><p><span class="t-accent">ML Pipeline Architect</span> — Ready</p><p class="t-dim">Enter your problem statement to begin.</p></div>';

    // Reconnect SSE
    connectSSE();
}
