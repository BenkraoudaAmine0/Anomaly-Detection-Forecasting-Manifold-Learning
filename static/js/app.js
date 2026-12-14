/**
 * Main Application State & Stepper Controller
 */

const AppState = {
    currentStep: 1,
    dataset: null,
    columnsMeta: {},
    edaSummary: null,
    activeMode: 'anomaly', // 'anomaly', 'forecasting', or 'manifold'
    anomalyResults: null,
    forecastingResults: null,
    manifoldResults: null,
    manifold3D: null,
    anomaly2DMode: 'scatter', // 'scatter' or 'signal'
    anomaly2DModel: 'consensus',
    anomaly3D: null,
    phase3D: null,
    savedRunsCache: [],
    historyFilter: 'all',
    charts: {}
};

document.addEventListener('DOMContentLoaded', () => {
    initTheme();
    initStepper();
    initDatasetModal();
    initHomeUpload();
    initApp();
});

function initTheme() {
    const savedTheme = localStorage.getItem('app_theme') || 'light';
    document.documentElement.setAttribute('data-theme', savedTheme);
    updateThemeIcon(savedTheme);
}

function toggleAppTheme() {
    const current = document.documentElement.getAttribute('data-theme') || 'light';
    const next = current === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('app_theme', next);
    updateThemeIcon(next);
}

function updateThemeIcon(theme) {
    const iconText = theme === 'dark' ? '☀️' : '🌙';
    const icon = document.getElementById('theme-icon');
    const homeIcon = document.getElementById('home-theme-icon');
    if (icon) icon.textContent = iconText;
    if (homeIcon) homeIcon.textContent = iconText;
}

function initStepper() {
    const items = document.querySelectorAll('.stepper-item');
    items.forEach(item => {
        item.addEventListener('click', () => {
            const step = parseInt(item.getAttribute('data-step'), 10);
            navigateToStep(step);
        });
    });
}

function navigateToStep(step) {
    if (step < 1 || step > 5) return;
    AppState.currentStep = step;

    // Update Stepper UI
    document.querySelectorAll('.stepper-item').forEach(item => {
        const itemStep = parseInt(item.getAttribute('data-step'), 10);
        item.classList.remove('active');
        if (itemStep === step) {
            item.classList.add('active');
        } else if (itemStep < step) {
            item.classList.add('completed');
        }
    });

    // Show active step section
    document.querySelectorAll('.step-section').forEach(sec => sec.style.display = 'none');
    const targetSection = document.getElementById(`step-${step}-section`);
    if (targetSection) {
        targetSection.style.display = 'block';
    }

    // Toggle zero-scroll compact dashboard mode on Step 5
    document.body.classList.toggle('dashboard-mode', step === 5);

    // Lazy render 3D views & resize charts if moving to dashboard
    if (step === 5) {
        setTimeout(() => {
            window.dispatchEvent(new Event('resize'));
            if (AppState.activeMode === 'anomaly' && AppState.anomaly3D) {
                AppState.anomaly3D.onResize();
            }
        }, 120);
    }
}

function goToHomePage() {
    document.body.classList.remove('dashboard-mode');
    document.getElementById('pipeline-view').style.display = 'none';
    document.getElementById('home-page-view').style.display = 'block';
    loadSavedRunsList();
}

function showPipelineView() {
    document.getElementById('home-page-view').style.display = 'none';
    document.getElementById('pipeline-view').style.display = 'block';
}

async function initApp() {
    try {
        // Start on Home Page: fetch available datasets & saved history
        const res = await fetch('/api/datasets');
        const data = await res.json();
        if (data.status === 'success') {
            renderDatasetsModalList(data.samples, data.saved);
            renderHomeDatasetsList(data.samples, data.saved);
        }
        await loadSavedRunsList();
    } catch (err) {
        console.error('Initialization error:', err);
    }
}

function initHomeUpload() {
    const homeFileInput = document.getElementById('home-dataset-file-input');
    if (!homeFileInput) return;

    homeFileInput.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;
        const formData = new FormData();
        formData.append('file', file);

        try {
            const res = await fetch('/api/datasets/upload', {
                method: 'POST',
                body: formData
            });
            const data = await res.json();
            if (data.status === 'success') {
                loadDatasetSuccess(data);
            } else {
                alert('Upload failed: ' + data.message);
            }
        } catch (err) {
            alert('Upload error: ' + err.message);
        } finally {
            homeFileInput.value = '';
        }
    });
}

function renderHomeDatasetsList(samples, saved) {
    const container = document.getElementById('home-datasets-list');
    if (!container) return;

    let html = '<div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;color:var(--text-muted);margin-bottom:8px;">Datasets Locaux Disponibles</div><div style="display:flex;flex-direction:column;gap:8px;margin-bottom:18px;">';

    if (samples && samples.length > 0) {
        samples.forEach(s => {
            const isImg = !!s.is_image_dataset;
            const icon = isImg ? '🧠' : '📊';
            const badge = isImg ? 'Image MRI Dataset' : `${s.size_mb} MB`;
            const actionLabel = isImg ? 'Lancer Manifold ›' : 'Lancer EDA ›';
            html += `
                <div class="pill-btn" style="justify-content:space-between;width:100%;cursor:pointer;border-radius:var(--radius-md);padding:10px 14px;" onclick="selectDataset({path:'${s.path.replace(/\\/g, '\\\\').replace(/'/g, "\\'")}'})">
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span>${icon}</span>
                        <div>
                            <strong style="display:block;font-size:0.9rem;">${s.name}</strong>
                            <span style="font-size:0.75rem;color:var(--text-light);">${badge}</span>
                        </div>
                    </div>
                    <span style="font-size:0.78rem;font-weight:600;color:var(--primary);">${actionLabel}</span>
                </div>
            `;
        });
    } else {
        html += '<div style="color:var(--text-muted);font-size:0.85rem;">Aucun dataset local trouvé. Importez un fichier ci-dessus.</div>';
    }
    html += '</div>';

    if (saved && saved.length > 0) {
        html += '<div style="font-size:0.8rem;font-weight:700;text-transform:uppercase;color:var(--text-muted);margin-bottom:8px;">Datasets Récents</div><div style="display:flex;flex-direction:column;gap:8px;">';
        saved.forEach(sv => {
            html += `
                <div class="pill-btn" style="justify-content:space-between;width:100%;cursor:pointer;border-radius:var(--radius-md);padding:10px 14px;" onclick="selectDataset({id:${sv.id}})">
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span>🗃️</span>
                        <div>
                            <strong style="display:block;font-size:0.9rem;">${sv.name}</strong>
                            <span style="font-size:0.75rem;color:var(--text-light);">${sv.n_rows.toLocaleString()} lignes · ${sv.n_cols} cols</span>
                        </div>
                    </div>
                    <span style="font-size:0.78rem;font-weight:600;color:var(--primary);">Lancer EDA ›</span>
                </div>
            `;
        });
        html += '</div>';
    }

    container.innerHTML = html;
}

function initDatasetModal() {
    const modal = document.getElementById('dataset-modal');
    const openBtn = document.getElementById('open-dataset-modal-btn');
    const closeBtn = document.getElementById('close-dataset-modal-btn');
    const fileInput = document.getElementById('dataset-file-input');

    if (openBtn) openBtn.addEventListener('click', () => modal.classList.add('open'));
    if (closeBtn) closeBtn.addEventListener('click', () => modal.classList.remove('open'));
    if (modal) {
        modal.addEventListener('click', (e) => {
            if (e.target === modal) modal.classList.remove('open');
        });
    }

    if (fileInput) {
        fileInput.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;
            const formData = new FormData();
            formData.append('file', file);

            try {
                const res = await fetch('/api/datasets/upload', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.status === 'success') {
                    modal.classList.remove('open');
                    loadDatasetSuccess(data);
                } else {
                    alert('Upload failed: ' + data.message);
                }
            } catch (err) {
                alert('Upload error: ' + err.message);
            }
        });
    }
}

function renderDatasetsModalList(samples, saved) {
    const container = document.getElementById('modal-datasets-list');
    if (!container) return;

    let html = '<h4 style="margin-bottom:12px;font-size:0.95rem;color:var(--text-muted);">Local Sample Datasets</h4><div style="display:flex;flex-direction:column;gap:8px;margin-bottom:20px;">';

    samples.forEach(s => {
        const isImg = !!s.is_image_dataset;
        const icon = isImg ? '🧠' : '📊';
        const badge = isImg ? 'Image MRI Dataset' : `${s.size_mb} MB`;
        html += `
            <div class="pill-btn" style="justify-content:space-between;width:100%;cursor:pointer;" onclick="selectDataset({path:'${s.path.replace(/\\/g, '\\\\').replace(/'/g, "\\'")}'})">
                <div style="display:flex;align-items:center;gap:8px;">
                    <span>${icon}</span>
                    <strong>${s.name}</strong>
                </div>
                <span style="font-size:0.8rem;color:var(--text-light);">${badge}</span>
            </div>
        `;
    });
    html += '</div>';

    if (saved && saved.length > 0) {
        html += '<h4 style="margin-bottom:12px;font-size:0.95rem;color:var(--text-muted);">Previously Analyzed Datasets</h4><div style="display:flex;flex-direction:column;gap:8px;">';
        saved.forEach(sv => {
            html += `
                <div class="pill-btn" style="justify-content:space-between;width:100%;cursor:pointer;" onclick="selectDataset({id:${sv.id}})">
                    <div style="display:flex;align-items:center;gap:8px;">
                        <span>🗃️</span>
                        <strong>${sv.name}</strong>
                    </div>
                    <span style="font-size:0.8rem;color:var(--text-light);">${sv.n_rows.toLocaleString()} rows</span>
                </div>
            `;
        });
        html += '</div>';
    }

    container.innerHTML = html;
}

async function selectDataset(payload) {
    try {
        const modal = document.getElementById('dataset-modal');
        if (modal) modal.classList.remove('open');

        const res = await fetch('/api/datasets/select', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (data.status === 'success') {
            loadDatasetSuccess(data);
        }
    } catch (err) {
        console.error('Error selecting dataset:', err);
    }
}

function loadDatasetSuccess(data) {
    AppState.dataset = data;
    document.getElementById('header-dataset-name').textContent = data.name;
    document.getElementById('hero-dataset-name').textContent = data.name.replace(/\.[^/.]+$/, "");

    const imgEdaPanel = document.getElementById('image-eda-panel');
    const tabEdaPanel = document.getElementById('tabular-eda-panel');
    const anomalyTabBtn = document.getElementById('tab-anomaly-btn');
    const forecastTabBtn = document.getElementById('tab-forecast-btn');
    const mfSplitGroup = document.getElementById('mf-image-split-group');
    const mfResGroup = document.getElementById('mf-image-res-group');
    const mfTabularBadge = document.getElementById('mf-tabular-badge');
    const mfSamplesLabel = document.getElementById('mf-samples-label');

    if (data.is_image_dataset && data.image_eda) {
        const imgEda = data.image_eda;
        AppState.columnsMeta = {};
        AppState.edaSummary = null;

        document.getElementById('pill-rows-count').textContent = imgEda.total_images.toLocaleString();
        document.getElementById('pill-cols-count').textContent = `${imgEda.original_image_size[0]}×${imgEda.original_image_size[1]} px`;
        document.getElementById('pill-num-count').textContent = imgEda.n_classes;
        document.getElementById('pill-cat-count').textContent = 'IRM';

        if (imgEdaPanel) imgEdaPanel.style.display = 'block';
        if (tabEdaPanel) tabEdaPanel.style.display = 'none';
        if (anomalyTabBtn) anomalyTabBtn.style.display = 'none';
        if (forecastTabBtn) forecastTabBtn.style.display = 'none';
        if (mfSplitGroup) mfSplitGroup.style.display = 'block';
        if (mfResGroup) mfResGroup.style.display = 'block';
        if (mfTabularBadge) mfTabularBadge.style.display = 'none';
        if (mfSamplesLabel) mfSamplesLabel.textContent = 'Échantillonnage Stratifié (N)';
        if (typeof switchModelTab === 'function') switchModelTab('manifold');

        renderImageEdaPanel(imgEda);
        showPipelineView();
        navigateToStep(1);
        return;
    }

    if (imgEdaPanel) imgEdaPanel.style.display = 'none';
    if (tabEdaPanel) tabEdaPanel.style.display = 'block';
    if (anomalyTabBtn) anomalyTabBtn.style.display = '';
    if (forecastTabBtn) forecastTabBtn.style.display = '';
    if (mfSplitGroup) mfSplitGroup.style.display = 'none';
    if (mfResGroup) mfResGroup.style.display = 'none';
    if (mfTabularBadge) {
        mfTabularBadge.style.display = 'block';
        mfTabularBadge.textContent = `📊 Dataset Tabulaire Actif : ${data.name} — Projection des variables numériques prétraitées`;
    }
    if (mfSamplesLabel) mfSamplesLabel.textContent = 'Échantillonnage Max (N)';
    if (typeof switchModelTab === 'function') switchModelTab('anomaly');

    AppState.columnsMeta = data.columns_meta;
    AppState.edaSummary = data.eda_summary;

    // Update Stat Pills
    const counts = data.eda_summary.counts;
    document.getElementById('pill-rows-count').textContent = data.shape.n_rows.toLocaleString();
    document.getElementById('pill-cols-count').textContent = data.shape.n_cols;
    document.getElementById('pill-num-count').textContent = counts.n_numeric;
    document.getElementById('pill-cat-count').textContent = counts.n_categorical;

    renderAutoConfigTable();
    renderEDASummary();
    populateTargetDropdowns();
    showPipelineView();
    navigateToStep(1);
}

function renderImageEdaPanel(imgEda) {
    const classCards = document.getElementById('image-eda-class-cards');
    const previewsGrid = document.getElementById('image-eda-previews-grid');
    const colors = ['#10B981', '#38BDF8', '#F59E0B', '#F43F5E'];

    if (classCards) {
        classCards.innerHTML = imgEda.classes.map((cls, idx) => {
            const count = imgEda.class_counts[cls] || 0;
            const pct = ((count / Math.max(1, imgEda.total_images)) * 100).toFixed(1);
            return `
                <div class="kpi-card" style="border-top:4px solid ${colors[idx % colors.length]};">
                    <div class="kpi-label">Classe ${idx + 1}</div>
                    <div class="kpi-value" style="font-size:1.35rem;">${count.toLocaleString()}</div>
                    <div class="kpi-sub"><strong>${cls}</strong> (${pct}%)</div>
                </div>
            `;
        }).join('');
    }

    if (previewsGrid) {
        previewsGrid.innerHTML = imgEda.classes.map((cls, idx) => {
            const thumbs = (imgEda.previews[cls] || []).map(p =>
                `<img src="${p.data_uri}" alt="${p.filename}" title="${p.filename}" style="width:64px;height:64px;border-radius:8px;object-fit:cover;border:1px solid var(--border-color);">`
            ).join('');
            return `
                <div class="kpi-card" style="padding:14px;">
                    <div style="font-weight:700;font-size:0.9rem;margin-bottom:10px;color:${colors[idx % colors.length]};">${cls}</div>
                    <div style="display:flex;gap:8px;flex-wrap:wrap;">${thumbs}</div>
                </div>
            `;
        }).join('');
    }
}

function renderAutoConfigTable() {
    const tbody = document.getElementById('auto-config-tbody');
    if (!tbody || !AppState.columnsMeta) return;

    let html = '';
    Object.values(AppState.columnsMeta).forEach(col => {
        html += `
            <tr>
                <td><strong>${col.name}</strong></td>
                <td><span class="badge-tag badge-${col.detected_type}">${col.detected_type}</span></td>
                <td>
                    <select class="form-select" style="padding:4px 8px;font-size:0.85rem;" onchange="updateColType('${col.name}', this.value)">
                        <option value="numeric" ${col.selected_type === 'numeric' ? 'selected' : ''}>Numeric</option>
                        <option value="categorical" ${col.selected_type === 'categorical' ? 'selected' : ''}>Categorical</option>
                        <option value="datetime" ${col.selected_type === 'datetime' ? 'selected' : ''}>Datetime</option>
                    </select>
                </td>
                <td>
                    <select class="form-select" style="padding:4px 8px;font-size:0.85rem;" onchange="updateColRole('${col.name}', this.value)">
                        <option value="feature" ${col.selected_role === 'feature' ? 'selected' : ''}>Feature</option>
                        <option value="target" ${col.selected_role === 'target' ? 'selected' : ''}>Target</option>
                        <option value="datetime_index" ${col.selected_role === 'datetime_index' ? 'selected' : ''}>Datetime Index</option>
                        <option value="ignore" ${col.selected_role === 'ignore' ? 'selected' : ''}>Ignore / ID</option>
                    </select>
                </td>
                <td style="text-align:center;">
                    <input type="checkbox" ${col.drop ? 'checked' : ''} onchange="updateColDrop('${col.name}', this.checked)" style="transform:scale(1.2);cursor:pointer;">
                </td>
                <td>${col.n_missing} (${col.missing_pct}%)</td>
                <td>${col.n_unique}</td>
            </tr>
        `;
    });
    tbody.innerHTML = html;
}

function updateColType(colName, newType) {
    if (AppState.columnsMeta[colName]) {
        AppState.columnsMeta[colName].selected_type = newType;
    }
}

function updateColRole(colName, newRole) {
    if (AppState.columnsMeta[colName]) {
        AppState.columnsMeta[colName].selected_role = newRole;
        if (newRole === 'ignore') {
            AppState.columnsMeta[colName].drop = true;
        } else {
            AppState.columnsMeta[colName].drop = false;
        }
        renderAutoConfigTable();
    }
}

function updateColDrop(colName, isDropped) {
    if (AppState.columnsMeta[colName]) {
        AppState.columnsMeta[colName].drop = isDropped;
    }
}

async function recalculateEDA() {
    try {
        const btn = document.getElementById('recalculate-eda-btn');
        btn.innerHTML = '<span class="spinner"></span> Updating...';
        btn.disabled = true;

        const res = await fetch('/api/eda/recalculate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ columns_meta: AppState.columnsMeta })
        });
        const data = await res.json();
        if (data.status === 'success') {
            AppState.columnsMeta = data.columns_meta;
            AppState.edaSummary = data.eda_summary;
            renderEDASummary();
            populateTargetDropdowns();
        }
    } catch (err) {
        alert('Recalculation error: ' + err.message);
    } finally {
        const btn = document.getElementById('recalculate-eda-btn');
        btn.innerHTML = '🔄 Recalculate EDA with Overrides';
        btn.disabled = false;
    }
}

function renderEDASummary() {
    const summary = AppState.edaSummary;
    if (!summary) return;

    // Numeric Stats Table
    const numTbody = document.getElementById('numeric-stats-tbody');
    if (numTbody) {
        let html = '';
        Object.entries(summary.numeric_stats).forEach(([col, s]) => {
            html += `
                <tr>
                    <td><strong>${col}</strong></td>
                    <td>${s.mean}</td>
                    <td>${s.std}</td>
                    <td>${s.min}</td>
                    <td>${s.median}</td>
                    <td>${s.max}</td>
                    <td>${s.iqr}</td>
                    <td>${s.skewness}</td>
                    <td><span style="color:${s.iqr_outliers > 0 ? '#f43f5e' : 'inherit'};font-weight:600;">${s.iqr_outliers} (${s.iqr_outliers_pct}%)</span></td>
                    <td>${s.z_outliers}</td>
                </tr>
            `;
        });
        numTbody.innerHTML = html;
    }

    // Collinear Pairs
    const collinContainer = document.getElementById('collinear-pairs-list');
    if (collinContainer) {
        const pairs = summary.correlation.collinear_pairs || [];
        if (pairs.length === 0) {
            collinContainer.innerHTML = '<div style="color:var(--text-muted);font-size:0.9rem;">No severe collinear pairs (|r| ≥ 0.70) detected. Features are well-decorrelated.</div>';
        } else {
            let html = '<div style="display:flex;flex-wrap:wrap;gap:10px;">';
            pairs.forEach(p => {
                html += `
                    <div class="stat-pill" style="border-left:4px solid var(--primary);">
                        <span>${p.col1} ↔ ${p.col2}</span>
                        <strong style="color:var(--primary);">${p.correlation}</strong>
                    </div>
                `;
            });
            html += '</div>';
            collinContainer.innerHTML = html;
        }
    }
}

function populateTargetDropdowns() {
    const targetSelect = document.getElementById('forecast-target-select');
    const dtSelect = document.getElementById('forecast-datetime-select');

    if (!targetSelect || !AppState.columnsMeta) return;

    targetSelect.innerHTML = '';
    if (dtSelect) dtSelect.innerHTML = '<option value="">None (Sequential Index)</option>';

    Object.values(AppState.columnsMeta).forEach(col => {
        if (col.selected_type === 'numeric') {
            const opt = document.createElement('option');
            opt.value = col.name;
            opt.textContent = col.name;
            if (col.selected_role === 'target' || col.name.toLowerCase().includes('temp') || col.name.toLowerCase().includes('load') || col.name.toLowerCase().includes('value')) {
                opt.selected = true;
            }
            targetSelect.appendChild(opt);
        }

        if (dtSelect && (col.selected_type === 'datetime' || col.name.toLowerCase().includes('date') || col.name.toLowerCase().includes('time'))) {
            const opt = document.createElement('option');
            opt.value = col.name;
            opt.textContent = col.name;
            if (col.selected_role === 'datetime_index' || col.name.toLowerCase().includes('date')) {
                opt.selected = true;
            }
            dtSelect.appendChild(opt);
        }
    });
}

async function previewPreprocessing() {
    const btn = document.getElementById('preview-preproc-btn');
    btn.innerHTML = '<span class="spinner"></span> Processing...';
    btn.disabled = true;

    try {
        const payload = {
            columns_meta: AppState.columnsMeta,
            numeric_imputation: document.getElementById('preproc-num-impute').value,
            knn_neighbors: parseInt(document.getElementById('preproc-knn-k').value, 10) || 5,
            categorical_imputation: document.getElementById('preproc-cat-impute').value,
            scaling: document.getElementById('preproc-scaling').value,
            categorical_encoding: document.getElementById('preproc-encoding').value
        };

        const res = await fetch('/api/preprocess/preview', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (data.status === 'success') {
            document.getElementById('preproc-preview-result').style.display = 'block';
            document.getElementById('preproc-matrix-shape').textContent = `${data.matrix_shape[0]} rows × ${data.matrix_shape[1]} features`;
            document.getElementById('preproc-feat-count').textContent = data.feature_names.length;
        } else {
            alert('Preprocessing error: ' + data.message);
        }
    } catch (err) {
        alert('Preprocessing error: ' + err.message);
    } finally {
        btn.innerHTML = '⚡ Run & Preview Preprocessing';
        btn.disabled = false;
    }
}

// ------------------------------------------------------------------------------
// Anomaly Detection Runner
// ------------------------------------------------------------------------------
async function runAnomalyDetection() {
    const btn = document.getElementById('run-anomaly-btn');
    btn.innerHTML = '<span class="spinner"></span> Training 4 Models...';
    btn.disabled = true;

    try {
        const contamination = parseFloat(document.getElementById('anomaly-contamination').value);
        const ocsvmKernels = Array.from(document.querySelectorAll('.ocsvm-kernel-cb:checked')).map(cb => cb.value);
        const ocsvmGammas = Array.from(document.querySelectorAll('.ocsvm-gamma-cb:checked')).map(cb => cb.value);
        const modelsConfig = {
            ocsvm: {
                kernels: ocsvmKernels.length > 0 ? ocsvmKernels : ['rbf'],
                gammas: ocsvmGammas.length > 0 ? ocsvmGammas : ['scale'],
                nu: contamination
            },
            iforest: {
                n_estimators: parseInt(document.getElementById('iforest-estimators').value, 10),
                contamination: contamination
            },
            lof: {
                n_neighbors: parseInt(document.getElementById('lof-neighbors').value, 10),
                contamination: contamination
            },
            ee: {
                contamination: contamination,
                support_fraction: null
            }
        };

        const res = await fetch('/api/anomaly/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                columns_meta: AppState.columnsMeta,
                contamination: contamination,
                models_config: modelsConfig,
                scaling: document.getElementById('preproc-scaling').value,
                knn_neighbors: parseInt(document.getElementById('preproc-knn-k').value, 10) || 5
            })
        });

        const data = await res.json();
        if (data.status === 'success') {
            AppState.anomalyResults = data.results;
            AppState.activeMode = 'anomaly';
            renderAnomalyDashboard();
            navigateToStep(5);
        } else {
            alert('Anomaly detection failed: ' + data.message);
        }
    } catch (err) {
        alert('Anomaly training error: ' + err.message);
    } finally {
        btn.innerHTML = '🚀 Train & Compare 4 Anomaly Models';
        btn.disabled = false;
    }
}

function renderAnomalyDashboard() {
    const res = AppState.anomalyResults;
    if (!res) return;

    // Show anomaly dashboard, hide forecasting & manifold
    document.getElementById('anomaly-dashboard-view').style.display = 'block';
    document.getElementById('forecasting-dashboard-view').style.display = 'none';
    const mfDash = document.getElementById('manifold-dashboard-view');
    if (mfDash) mfDash.style.display = 'none';
    document.getElementById('anomaly-nav-tabs').style.display = 'flex';
    document.getElementById('forecast-nav-tabs').style.display = 'none';
    const mfNav = document.getElementById('manifold-nav-tabs');
    if (mfNav) mfNav.style.display = 'none';
    const hWrap = document.getElementById('forecast-horizon-switcher-wrap');
    if (hWrap) hWrap.style.display = 'none';
    const iconEl = document.getElementById('dash-mode-icon');
    const titleEl = document.getElementById('dash-mode-title');
    if (iconEl) iconEl.textContent = '🎯';
    if (titleEl) titleEl.textContent = "Tableau Comparatif · Détection d'Anomalies (4 Modèles + Consensus)";
    switchAnomalyDashTab('anom-2d');
    renderAnomalyOcsvmTuning(res.ocsvm_tuning);

    // Update KPI Cards for 4 models + Consensus
    const models = res.models;
    const cardsRow = document.getElementById('anomaly-kpi-cards');
    if (cardsRow) {
        cardsRow.innerHTML = `
            <div class="kpi-card" style="border-top:4px solid #6366f1;">
                <div class="kpi-label">${models.ocsvm.name || 'One-Class SVM'}</div>
                <div class="kpi-value">${models.ocsvm.outliers_count.toLocaleString()}</div>
                <div class="kpi-sub">${models.ocsvm.outliers_pct}% outliers · ${models.ocsvm.exec_time_sec}s</div>
            </div>
            <div class="kpi-card" style="border-top:4px solid #38bdf8;">
                <div class="kpi-label">Isolation Forest</div>
                <div class="kpi-value">${models.iforest.outliers_count.toLocaleString()}</div>
                <div class="kpi-sub">${models.iforest.outliers_pct}% outliers · ${models.iforest.exec_time_sec}s</div>
            </div>
            <div class="kpi-card" style="border-top:4px solid #a855f7;">
                <div class="kpi-label">Local Outlier Factor</div>
                <div class="kpi-value">${models.lof.outliers_count.toLocaleString()}</div>
                <div class="kpi-sub">${models.lof.outliers_pct}% outliers · ${models.lof.exec_time_sec}s</div>
            </div>
            <div class="kpi-card" style="border-top:4px solid #ec4899;">
                <div class="kpi-label">Elliptic Envelope</div>
                <div class="kpi-value">${models.ee.outliers_count.toLocaleString()}</div>
                <div class="kpi-sub">${models.ee.outliers_pct}% outliers · ${models.ee.exec_time_sec}s</div>
            </div>
            <div class="kpi-card" style="border-top:4px solid #10b981;background:var(--primary-soft);">
                <div class="kpi-label">Consensus Ensemble</div>
                <div class="kpi-value" style="color:#10b981;">${models.consensus.outliers_count.toLocaleString()}</div>
                <div class="kpi-sub">${models.consensus.outliers_pct}% flagged · Mean: ${models.consensus.mean_anomaly_score}</div>
            </div>
        `;
    }

    // Agreement Matrix Table
    const matrixTbody = document.getElementById('anomaly-agreement-tbody');
    if (matrixTbody) {
        const matrix = res.agreement_matrix;
        const keys = ['ocsvm', 'iforest', 'lof', 'ee', 'consensus'];
        const shortLabels = { ocsvm: 'OCSVM', iforest: 'IForest', lof: 'LOF', ee: 'EE', consensus: 'Cons.' };
        let html = '';
        keys.forEach(k1 => {
            html += `<tr><td><strong>${shortLabels[k1]}</strong></td>`;
            keys.forEach(k2 => {
                const val = matrix[k1][k2];
                const intensity = Math.round(val * 100);
                html += `<td style="background:rgba(99, 102, 241, ${val * 0.25});text-align:center;font-weight:600;">${intensity}%</td>`;
            });
            html += '</tr>';
        });
        matrixTbody.innerHTML = html;
    }

    // 2D JavaScript Charts for Anomaly Detection
    renderAnomaly2DChart(AppState.anomaly2DModel || 'consensus');
    renderAnomalyRadarChart(models);
    renderAnomalyBarChart(models);
    renderAnomalyHistChart(res.score_histograms);

    // Initialize or Update 3D Point Cloud Visualizer
    if (!AppState.anomaly3D) {
        AppState.anomaly3D = new AnomalyVisualizer3D('three-anomaly-container');
    }
    AppState.anomaly3D.init(res.points_3d);
}

function setAnomaly2DMode(mode) {
    AppState.anomaly2DMode = mode;
    const btnScatter = document.getElementById('btn-2d-mode-scatter');
    const btnSignal = document.getElementById('btn-2d-mode-signal');
    if (btnScatter && btnSignal) {
        if (mode === 'scatter') {
            btnScatter.style.background = 'var(--primary)';
            btnScatter.style.color = '#fff';
            btnSignal.style.background = 'transparent';
            btnSignal.style.color = 'var(--text-muted)';
        } else {
            btnSignal.style.background = 'var(--primary)';
            btnSignal.style.color = '#fff';
            btnScatter.style.background = 'transparent';
            btnScatter.style.color = 'var(--text-muted)';
        }
    }
    renderAnomaly2DChart(AppState.anomaly2DModel || 'consensus');
}

function renderAnomaly2DChart(modelKey) {
    if (!modelKey) modelKey = 'consensus';
    AppState.anomaly2DModel = modelKey;

    const select = document.getElementById('anomaly-2d-model-select');
    if (select && select.value !== modelKey) select.value = modelKey;

    const ctx = document.getElementById('anomaly-2d-scatter-canvas');
    if (!ctx || typeof Chart === 'undefined') return;
    if (AppState.charts['anomaly_2d']) AppState.charts['anomaly_2d'].destroy();

    const points = AppState.anomalyResults ? AppState.anomalyResults.points_3d : [];
    if (!points || points.length === 0) return;

    const isScatter = (AppState.anomaly2DMode === 'scatter');
    const inlierData = [];
    const outlierData = [];

    points.forEach(p => {
        const isAnomaly = (p.flags[modelKey] === 1);
        const xVal = isScatter ? p.x : p.idx;
        const yVal = isScatter ? p.y : (p.signal_val !== undefined ? p.signal_val : p.y);

        const pointObj = {
            x: xVal,
            y: yVal,
            idx: p.idx,
            score: p.scores[modelKey],
            isAnomaly: isAnomaly
        };

        if (isAnomaly) {
            outlierData.push(pointObj);
        } else {
            inlierData.push(pointObj);
        }
    });

    const xLabel = isScatter ? 'Composante Principale 1 (PC1)' : 'Index d\'Échantillon (#)';
    const yLabel = isScatter ? 'Composante Principale 2 (PC2)' : 'Valeur du Signal';

    AppState.charts['anomaly_2d'] = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: `Points d'Anomalie (Outliers: ${outlierData.length.toLocaleString()})`,
                    data: outlierData,
                    backgroundColor: '#F43F5E',
                    borderColor: '#FFFFFF',
                    borderWidth: 1.5,
                    pointRadius: 6,
                    pointHoverRadius: 8,
                    order: 0
                },
                {
                    label: `Points Normaux (Inliers: ${inlierData.length.toLocaleString()})`,
                    data: inlierData,
                    backgroundColor: 'rgba(56, 189, 248, 0.35)',
                    borderColor: 'rgba(14, 165, 233, 0.6)',
                    pointRadius: 3,
                    pointHoverRadius: 5,
                    order: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    title: { display: true, text: xLabel, font: { weight: 'bold' } },
                    grid: { color: 'rgba(0,0,0,0.06)' }
                },
                y: {
                    title: { display: true, text: yLabel, font: { weight: 'bold' } },
                    grid: { color: 'rgba(0,0,0,0.06)' }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: { boxWidth: 12, font: { size: 12 } }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const raw = context.raw;
                            const status = raw.isAnomaly ? '🚨 ANOMALIE DÉTECTÉE' : '✅ NORMAL (Inlier)';
                            return [
                                `Échantillon #${raw.idx} · ${status}`,
                                `Coordonnées: (${raw.x.toFixed(2)}, ${raw.y.toFixed(2)})`,
                                `Score d'anomalie: ${raw.score}`
                            ];
                        }
                    }
                }
            }
        }
    });
}

function switch3DModel(modelKey) {
    document.querySelectorAll('.three-model-btn').forEach(b => {
        b.classList.remove('active');
        if (b.getAttribute('data-model') === modelKey) b.classList.add('active');
    });
    if (AppState.anomaly3D) {
        AppState.anomaly3D.switchModel(modelKey);
    }
}

function switchAnomalyDashTab(tabId) {
    document.querySelectorAll('#anomaly-nav-tabs .dash-nav-pill').forEach(btn => {
        btn.classList.toggle('active', btn.getAttribute('data-tab') === tabId);
    });
    document.querySelectorAll('.anom-subview').forEach(view => {
        view.style.display = (view.id === `tab-${tabId}`) ? 'block' : 'none';
    });
    setTimeout(() => {
        window.dispatchEvent(new Event('resize'));
        if (tabId === 'anom-3d' && AppState.anomaly3D) {
            AppState.anomaly3D.onResize();
        }
    }, 60);
}

function switchForecastDashTab(tabId) {
    document.querySelectorAll('#forecast-nav-tabs .dash-nav-pill').forEach(btn => {
        btn.classList.toggle('active', btn.getAttribute('data-tab') === tabId);
    });
    document.querySelectorAll('.fc-subview').forEach(view => {
        view.style.display = (view.id === `tab-${tabId}`) ? 'block' : 'none';
    });
    setTimeout(() => {
        window.dispatchEvent(new Event('resize'));
        if (tabId === 'fc-3d' && AppState.phase3D) {
            AppState.phase3D.onResize();
        }
    }, 60);
}

// ------------------------------------------------------------------------------
// Forecasting Runner
// ------------------------------------------------------------------------------
async function runForecasting() {
    const btn = document.getElementById('run-forecast-btn');
    btn.innerHTML = '<span class="spinner"></span> Entraînement des 6 Modèles...';
    btn.disabled = true;

    try {
        const selectedKs = Array.from(document.querySelectorAll('.knn-k-cb:checked')).map(cb => parseInt(cb.value, 10));
        const selectedKernels = Array.from(document.querySelectorAll('.svm-kern-cb:checked')).map(cb => cb.value);
        const selectedWindows = Array.from(document.querySelectorAll('.forecast-w-cb:checked')).map(cb => parseInt(cb.value, 10));
        const selectedHorizons = Array.from(document.querySelectorAll('.forecast-h-cb:checked')).map(cb => parseInt(cb.value, 10));

        const payload = {
            forecast_mode: document.getElementById('forecast-mode-select').value,
            target_column: document.getElementById('forecast-target-select').value,
            datetime_column: document.getElementById('forecast-datetime-select').value || null,
            window_sizes: selectedWindows.length > 0 ? selectedWindows : [3, 6, 9, 12, 24],
            horizons: selectedHorizons.length > 0 ? selectedHorizons : [3, 6, 12, 24],
            step_size: 1,
            include_rolling_stats: true,
            split_ratio: parseFloat(document.getElementById('forecast-split-ratio').value),
            models_config: {
                knn: {
                    k_values: selectedKs.length > 0 ? selectedKs : [2, 3, 4, 5, 6],
                    weights: document.getElementById('knn-weights').value
                },
                svm: {
                    kernels: selectedKernels.length > 0 ? selectedKernels : ['rbf', 'linear', 'poly'],
                    C: parseFloat(document.getElementById('svm-c').value)
                },
                dtree: {
                    max_depth: parseInt(document.getElementById('dt-depth').value, 10),
                    min_samples_split: parseInt(document.getElementById('dt-min-split').value, 10)
                },
                xgboost: {
                    n_estimators: parseInt(document.getElementById('xgb-estimators').value, 10),
                    max_depth: parseInt(document.getElementById('xgb-depth').value, 10),
                    learning_rate: parseFloat(document.getElementById('xgb-lr').value)
                },
                lightgbm: {
                    n_estimators: parseInt(document.getElementById('lgb-estimators').value, 10),
                    learning_rate: parseFloat(document.getElementById('lgb-lr').value),
                    num_leaves: parseInt(document.getElementById('lgb-leaves').value, 10)
                },
                rf: {
                    n_estimators: parseInt(document.getElementById('rf-estimators').value, 10),
                    max_depth: parseInt(document.getElementById('rf-depth').value, 10)
                }
            }
        };

        const res = await fetch('/api/forecasting/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const data = await res.json();
        if (data.status === 'success') {
            AppState.forecastingResults = data.results;
            AppState.activeMode = 'forecasting';
            renderForecastingDashboard();
            navigateToStep(5);
        } else {
            alert('Forecasting failed: ' + data.message);
        }
    } catch (err) {
        alert('Forecasting error: ' + err.message);
    } finally {
        btn.innerHTML = '📈 Entraîner & Comparer les 6 Modèles (Classiques vs Ensembles)';
        btn.disabled = false;
    }
}

function renderForecastingDashboard(selectedWindow = null, selectedHorizon = null) {
    const rawRes = AppState.forecastingResults;
    if (!rawRes) return;

    // Show forecasting dashboard, hide anomaly & manifold
    document.getElementById('anomaly-dashboard-view').style.display = 'none';
    document.getElementById('forecasting-dashboard-view').style.display = 'block';
    const mfDash = document.getElementById('manifold-dashboard-view');
    if (mfDash) mfDash.style.display = 'none';
    document.getElementById('anomaly-nav-tabs').style.display = 'none';
    document.getElementById('forecast-nav-tabs').style.display = 'flex';
    const mfNav = document.getElementById('manifold-nav-tabs');
    if (mfNav) mfNav.style.display = 'none';

    // Handle multi-window & multi-horizon vs legacy payload
    let res = rawRes;
    const hWrap = document.getElementById('forecast-horizon-switcher-wrap');
    const wPills = document.getElementById('forecast-window-pills');
    const hPills = document.getElementById('forecast-horizon-pills');

    if (rawRes.results_by_config && rawRes.window_sizes && rawRes.horizons) {
        const activeW = selectedWindow !== null ? String(selectedWindow) : String(AppState.activeWindow || rawRes.default_window || rawRes.window_sizes[0]);
        const activeH = selectedHorizon !== null ? String(selectedHorizon) : String(AppState.activeHorizon || rawRes.default_horizon || rawRes.horizons[0]);
        AppState.activeWindow = activeW;
        AppState.activeHorizon = activeH;
        res = rawRes.results_by_config[`${activeW}_${activeH}`] || rawRes.results_by_config[`${rawRes.window_sizes[0]}_${rawRes.horizons[0]}`];

        if (hWrap && wPills && hPills) {
            hWrap.style.display = 'flex';
            wPills.innerHTML = rawRes.window_sizes.map(w => {
                const isActive = (String(w) === String(activeW));
                return `<button class="dash-nav-pill ${isActive ? 'active' : ''}" style="padding:3px 9px;font-size:0.75rem;" onclick="selectForecastWindow(${w})">W=${w}</button>`;
            }).join('');
            hPills.innerHTML = rawRes.horizons.map(h => {
                const isActive = (String(h) === String(activeH));
                return `<button class="dash-nav-pill ${isActive ? 'active' : ''}" style="padding:3px 9px;font-size:0.75rem;" onclick="selectForecastHorizon(${h})">H=${h}</button>`;
            }).join('');
        }
    } else if (rawRes.results_by_horizon && rawRes.horizons && rawRes.horizons.length > 0) {
        const activeH = selectedHorizon !== null ? String(selectedHorizon) : String(AppState.activeHorizon || rawRes.default_horizon || rawRes.horizons[0]);
        AppState.activeHorizon = activeH;
        res = rawRes.results_by_horizon[activeH] || rawRes.results_by_horizon[String(rawRes.horizons[0])];

        if (hWrap && hPills) {
            hWrap.style.display = 'flex';
            if (wPills) wPills.innerHTML = '';
            hPills.innerHTML = rawRes.horizons.map(h => {
                const isActive = (String(h) === String(activeH));
                return `<button class="dash-nav-pill ${isActive ? 'active' : ''}" style="padding:3px 9px;font-size:0.75rem;" onclick="selectForecastHorizon(${h})">H=${h}</button>`;
            }).join('');
        }
    } else if (hWrap) {
        hWrap.style.display = 'none';
    }

    const iconEl = document.getElementById('dash-mode-icon');
    const titleEl = document.getElementById('dash-mode-title');
    const cfgLabel = (AppState.activeWindow && AppState.activeHorizon)
        ? ` · W=${AppState.activeWindow}, H=${AppState.activeHorizon}`
        : (AppState.activeHorizon ? ` · H=${AppState.activeHorizon}` : '');
    if (iconEl) iconEl.textContent = '📈';
    if (titleEl) titleEl.textContent = `Tableau Comparatif · Classiques vs Ensembles${cfgLabel}`;
    if (selectedWindow === null && selectedHorizon === null) {
        switchForecastDashTab('fc-curves');
    }

    // Leaderboard Table
    const tbody = document.getElementById('forecast-leaderboard-tbody');
    if (tbody) {
        let html = '';
        res.leaderboard.forEach((m, idx) => {
            const badge = idx === 0 ? '<span style="color:#10b981;font-weight:bold;">🏆 #1</span>' : `#${idx+1}`;
            const shortName = m.model_name.replace(' Regressor', '');
            const cat = m.category || (['knn', 'svm', 'dtree'].includes(m.model_key) ? 'classical' : 'ensemble');
            const catBadge = cat === 'classical'
                ? '<span class="badge-tag" style="background:rgba(14,165,233,0.12);color:#0284C7;">🏛️ Classique</span>'
                : '<span class="badge-tag" style="background:rgba(99,102,241,0.12);color:#4F46E5;">🚀 Ensemble</span>';
            html += `
                <tr>
                    <td>${badge}</td>
                    <td><strong>${shortName}</strong></td>
                    <td>${catBadge}</td>
                    <td style="color:var(--primary);font-weight:bold;">${m.rmse}</td>
                    <td>${m.mae}</td>
                    <td>${m.mape}%</td>
                    <td><strong>${m.r2}</strong></td>
                    <td>${m.fit_time_sec}s</td>
                </tr>
            `;
        });
        tbody.innerHTML = html;
    }

    // Chart.js Actual vs Predicted Curves & Family Comparison & Tuning & WxH Comparison
    renderForecastComparisonChart(res.chart_data);
    if (selectedWindow === null && selectedHorizon === null) {
        renderWHComparison(rawRes);
    }
    renderFamilyComparison(res.family_comparison, res.leaderboard);
    renderTuningComparisons(res.knn_tuning, res.svm_tuning);
    renderForecastMetricsBarChart(res.leaderboard);
    renderForecastRadarChart(res.leaderboard);
    renderForecastResidualsChart(res.chart_data);
    renderForecastFeatureImportanceChart(res.feature_importances);

    // 3D Phase Space Trajectory Visualizer
    if (selectedWindow === null && selectedHorizon === null) {
        if (!AppState.phase3D) {
            AppState.phase3D = new PhaseSpaceVisualizer3D('three-phase-container');
        }
        AppState.phase3D.init(rawRes.phase_3d || res.phase_3d);
    }
}

function selectForecastWindow(w) {
    AppState.activeWindow = String(w);
    renderForecastingDashboard(w, AppState.activeHorizon);
}

function selectForecastHorizon(h) {
    AppState.activeHorizon = String(h);
    renderForecastingDashboard(AppState.activeWindow, h);
}

// ------------------------------------------------------------------------------
// Anomaly Detection 2D Charts
// ------------------------------------------------------------------------------
function renderAnomalyRadarChart(models) {
    const ctx = document.getElementById('anomaly-radar-canvas');
    if (!ctx || typeof Chart === 'undefined') return;
    if (AppState.charts['anomaly_radar']) AppState.charts['anomaly_radar'].destroy();

    const keys = ['ocsvm', 'iforest', 'lof', 'ee'];
    const colors = {
        ocsvm: 'rgba(99, 102, 241, 0.7)',
        iforest: 'rgba(56, 189, 248, 0.7)',
        lof: 'rgba(168, 85, 247, 0.7)',
        ee: 'rgba(236, 72, 153, 0.7)'
    };
    const fillColors = {
        ocsvm: 'rgba(99, 102, 241, 0.15)',
        iforest: 'rgba(56, 189, 248, 0.15)',
        lof: 'rgba(168, 85, 247, 0.15)',
        ee: 'rgba(236, 72, 153, 0.15)'
    };

    const datasets = keys.map(k => {
        const m = models[k];
        // Normalize speed index: faster is higher (0-100)
        const speedIndex = Math.min(100, Math.max(10, Math.round(100 / (1 + (m.exec_time_sec * 5)))));
        return {
            label: m.name,
            data: [
                m.outliers_pct,
                roundVal(100 - m.outliers_pct),
                speedIndex,
                roundVal(m.mean_anomaly_score * 100),
                roundVal(m.max_anomaly_score * 100)
            ],
            borderColor: colors[k],
            backgroundColor: fillColors[k],
            borderWidth: 2,
            pointRadius: 3
        };
    });

    AppState.charts['anomaly_radar'] = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ["Taux d'Anomalies (%)", 'Spécificité Inliers (%)', 'Indice Vitesse (0-100)', 'Intensité Moyenne (%)', 'Score Pic Max (%)'],
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    angleLines: { color: 'rgba(0,0,0,0.08)' },
                    grid: { color: 'rgba(0,0,0,0.08)' },
                    suggestedMin: 0,
                    suggestedMax: 100,
                    ticks: { display: false }
                }
            },
            plugins: {
                legend: { position: 'top', labels: { boxWidth: 10, font: { size: 11 } } }
            }
        }
    });
}

function renderAnomalyBarChart(models) {
    const ctx = document.getElementById('anomaly-bar-canvas');
    if (!ctx || typeof Chart === 'undefined') return;
    if (AppState.charts['anomaly_bar']) AppState.charts['anomaly_bar'].destroy();

    const keys = ['ocsvm', 'iforest', 'lof', 'ee', 'consensus'];
    const labels = keys.map(k => models[k].name);
    const outlierCounts = keys.map(k => models[k].outliers_count);
    const times = keys.map(k => models[k].exec_time_sec);

    AppState.charts['anomaly_bar'] = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: "Nombre d'Outliers Détectés",
                    data: outlierCounts,
                    backgroundColor: 'rgba(99, 102, 241, 0.75)',
                    borderRadius: 6,
                    yAxisID: 'y'
                },
                {
                    label: "Temps d'Exécution (sec)",
                    data: times,
                    backgroundColor: 'rgba(244, 63, 94, 0.75)',
                    borderRadius: 6,
                    yAxisID: 'y1'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    type: 'linear',
                    position: 'left',
                    title: { display: true, text: 'Outliers' },
                    grid: { color: 'rgba(0,0,0,0.06)' }
                },
                y1: {
                    type: 'linear',
                    position: 'right',
                    title: { display: true, text: 'Temps (s)' },
                    grid: { drawOnChartArea: false }
                }
            },
            plugins: {
                legend: { position: 'top' }
            }
        }
    });
}

function renderAnomalyHistChart(histograms) {
    const ctx = document.getElementById('anomaly-hist-canvas');
    if (!ctx || !histograms || typeof Chart === 'undefined') return;
    if (AppState.charts['anomaly_hist']) AppState.charts['anomaly_hist'].destroy();

    const bins = histograms['consensus'] ? histograms['consensus'].bins : [];
    const colors = {
        ocsvm: '#6366f1',
        iforest: '#38bdf8',
        lof: '#a855f7',
        ee: '#ec4899',
        consensus: '#10b981'
    };

    const datasets = Object.keys(histograms).map(k => ({
        label: k.toUpperCase(),
        data: histograms[k].counts,
        borderColor: colors[k] || '#6366f1',
        backgroundColor: colors[k] || '#6366f1',
        borderWidth: 1.5,
        tension: 0.2,
        fill: false
    }));

    AppState.charts['anomaly_hist'] = new Chart(ctx, {
        type: 'line',
        data: {
            labels: bins,
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x: { title: { display: true, text: "Intervalles du Score d'Anomalie" } },
                y: { title: { display: true, text: "Fréquence d'Échantillons" }, grid: { color: 'rgba(0,0,0,0.06)' } }
            },
            plugins: {
                legend: { position: 'top', labels: { boxWidth: 10 } }
            }
        }
    });
}

// ------------------------------------------------------------------------------
// Forecasting 2D Charts
// ------------------------------------------------------------------------------
function renderForecastMetricsBarChart(leaderboard) {
    const ctx = document.getElementById('forecast-metrics-bar-canvas');
    if (!ctx || typeof Chart === 'undefined') return;
    if (AppState.charts['forecast_metrics']) AppState.charts['forecast_metrics'].destroy();

    const labels = leaderboard.map(m => m.model_name.replace(' Regressor', ''));
    const rmse = leaderboard.map(m => m.rmse);
    const mae = leaderboard.map(m => m.mae);
    const mape = leaderboard.map(m => m.mape);

    AppState.charts['forecast_metrics'] = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'RMSE (Erreur quadratique)',
                    data: rmse,
                    backgroundColor: 'rgba(99, 102, 241, 0.8)',
                    borderRadius: 6
                },
                {
                    label: 'MAE (Erreur absolue)',
                    data: mae,
                    backgroundColor: 'rgba(56, 189, 248, 0.8)',
                    borderRadius: 6
                },
                {
                    label: 'MAPE %',
                    data: mape,
                    backgroundColor: 'rgba(244, 63, 94, 0.8)',
                    borderRadius: 6
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { grid: { color: 'rgba(0,0,0,0.06)' } }
            },
            plugins: {
                legend: { position: 'top' }
            }
        }
    });
}

function renderForecastRadarChart(leaderboard) {
    const ctx = document.getElementById('forecast-radar-canvas');
    if (!ctx || typeof Chart === 'undefined') return;
    if (AppState.charts['forecast_radar']) AppState.charts['forecast_radar'].destroy();

    const palette = {
        knn: ['rgba(56, 189, 248, 0.85)', 'rgba(56, 189, 248, 0.12)'],
        svm: ['rgba(14, 165, 233, 0.85)', 'rgba(14, 165, 233, 0.12)'],
        dtree: ['rgba(20, 184, 166, 0.85)', 'rgba(20, 184, 166, 0.12)'],
        xgboost: ['rgba(99, 102, 241, 0.85)', 'rgba(99, 102, 241, 0.12)'],
        lightgbm: ['rgba(139, 92, 246, 0.85)', 'rgba(139, 92, 246, 0.12)'],
        rf: ['rgba(16, 185, 129, 0.85)', 'rgba(16, 185, 129, 0.12)']
    };

    const datasets = leaderboard.map((m) => {
        const r2Score = Math.max(0, Math.round(m.r2 * 100));
        const rmseScore = Math.round(100 / (1 + m.rmse));
        const fitSpeed = Math.round(100 / (1 + m.fit_time_sec));
        const inferSpeed = Math.round(100 / (1 + (m.inference_time_ms / 10)));
        const c = palette[m.model_key] || ['rgba(99, 102, 241, 0.8)', 'rgba(99, 102, 241, 0.12)'];
        return {
            label: m.model_name.replace(' Regressor', ''),
            data: [r2Score, rmseScore, fitSpeed, inferSpeed],
            borderColor: c[0],
            backgroundColor: c[1],
            borderWidth: 2,
            pointRadius: 3
        };
    });

    AppState.charts['forecast_radar'] = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: ['Qualité R² (%)', 'Précision RMSE', "Vitesse d'Apprentissage", "Vitesse d'Inférence"],
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: { suggestedMin: 0, suggestedMax: 100, ticks: { display: false } }
            },
            plugins: {
                legend: { position: 'top', labels: { boxWidth: 10 } }
            }
        }
    });
}

function renderForecastResidualsChart(chartData) {
    const ctx = document.getElementById('forecast-residuals-canvas');
    if (!ctx || typeof Chart === 'undefined') return;
    if (AppState.charts['forecast_residuals']) AppState.charts['forecast_residuals'].destroy();

    const keys = Object.keys(chartData.residuals || {});
    const colors = {
        knn: '#38BDF8',
        svm: '#0284C7',
        dtree: '#14B8A6',
        xgboost: '#6366F1',
        lightgbm: '#8B5CF6',
        rf: '#10B981'
    };

    const datasets = keys.map(k => ({
        label: `Résidus ${k.toUpperCase()}`,
        data: chartData.residuals[k],
        borderColor: colors[k] || '#6366F1',
        borderWidth: 1.2,
        pointRadius: 1,
        fill: false
    }));

    AppState.charts['forecast_residuals'] = new Chart(ctx, {
        type: 'line',
        data: {
            labels: chartData.timestamps,
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { ticks: { maxTicksLimit: 8 }, grid: { display: false } },
                y: { title: { display: true, text: 'Résidu (y - ŷ)' }, grid: { color: 'rgba(0,0,0,0.06)' } }
            },
            plugins: {
                legend: { position: 'top', labels: { boxWidth: 10 } }
            }
        }
    });
}

function renderForecastFeatureImportanceChart(featureImportances) {
    const ctx = document.getElementById('forecast-fi-canvas');
    if (!ctx || !featureImportances || typeof Chart === 'undefined') return;
    if (AppState.charts['forecast_fi']) AppState.charts['forecast_fi'].destroy();

    // Use top features from the first available model (e.g. xgboost or rf)
    const primaryKey = Object.keys(featureImportances)[0];
    if (!primaryKey) return;

    const feats = featureImportances[primaryKey] || [];
    const labels = feats.map(f => f.feature);
    const dataVals = feats.map(f => Math.round(f.importance * 1000) / 10); // %

    AppState.charts['forecast_fi'] = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: `Importance Relative (%) [${primaryKey.toUpperCase()}]`,
                    data: dataVals,
                    backgroundColor: 'rgba(80, 70, 229, 0.8)',
                    borderRadius: 4
                }
            ]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: 'Importance %' }, grid: { color: 'rgba(0,0,0,0.06)' } }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}

function roundVal(v) {
    return Math.round(v * 10) / 10;
}

// ------------------------------------------------------------------------------
// Save & Load Runs (SQLite Persistence Integration)
// ------------------------------------------------------------------------------
async function saveCurrentRun() {
    const runNameInput = document.getElementById('save-run-name-input');
    const customName = runNameInput ? runNameInput.value.trim() : '';
    const btn = document.getElementById('btn-save-run');

    if (!AppState.activeMode) {
        alert("Aucun résultat actif à enregistrer.");
        return;
    }

    const runType = AppState.activeMode;
    const results = (runType === 'anomaly')
        ? AppState.anomalyResults
        : (runType === 'manifold' ? AppState.manifoldResults : AppState.forecastingResults);

    if (!results) {
        alert("Veuillez d'abord exécuter un entraînement avant d'enregistrer.");
        return;
    }

    btn.innerHTML = '<span class="spinner"></span> Sauvegarde...';
    btn.disabled = true;

    try {
        let configPayload = {};
        if (runType === 'anomaly') {
            configPayload = {
                contamination: parseFloat(document.getElementById('anomaly-contamination').value),
                models_config: {}
            };
        } else if (runType === 'manifold') {
            configPayload = {
                n_samples: results.n_samples || 600,
                image_size: results.image_size || 32,
                models_config: {}
            };
        } else {
            const activeW = parseInt(AppState.activeWindow || results.default_window || 12, 10);
            const activeH = parseInt(AppState.activeHorizon || results.default_horizon || 3, 10);
            configPayload = {
                target_column: document.getElementById('forecast-target-select').value,
                datetime_column: document.getElementById('forecast-datetime-select').value || null,
                window_size: activeW,
                horizon: activeH,
                step_size: 1,
                split_ratio: parseFloat(document.getElementById('forecast-split-ratio').value)
            };
        }

        const defaultName = runType === 'anomaly'
            ? `Anomalie ${results.contamination * 100}%`
            : (runType === 'manifold'
                ? `Manifold (${results.n_samples} samples)`
                : `Prévision W=${results.sliding_window_meta?.window_size}`);

        const res = await fetch('/api/runs/save', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                run_type: runType,
                run_name: customName || defaultName,
                results: results,
                config: configPayload
            })
        });

        const data = await res.json();
        if (data.status === 'success') {
            alert(`✅ ${data.message}`);
            if (runNameInput) runNameInput.value = '';
            await loadSavedRunsList();
        } else {
            alert(`Erreur de sauvegarde: ${data.message}`);
        }
    } catch (err) {
        alert(`Erreur de sauvegarde: ${err.message}`);
    } finally {
        btn.innerHTML = '<span>💾</span> Sauvegarder dans SQLite';
        btn.disabled = false;
    }
}

async function loadSavedRunsList() {
    const container = document.getElementById('home-saved-runs-container');
    if (!container) return;

    try {
        const res = await fetch('/api/runs/all');
        const data = await res.json();
        if (data.status === 'success') {
            AppState.savedRunsCache = data.runs || [];
            renderSavedRuns();
        }
    } catch (err) {
        console.error("Error loading saved runs:", err);
    }
}

function filterSavedRuns(filterType) {
    AppState.historyFilter = filterType;
    document.querySelectorAll('[data-history-filter]').forEach(btn => {
        btn.classList.toggle('active', btn.getAttribute('data-history-filter') === filterType);
    });
    renderSavedRuns();
}

function renderSavedRuns() {
    const container = document.getElementById('home-saved-runs-container');
    if (!container) return;

    const filter = AppState.historyFilter || 'all';
    const runs = (AppState.savedRunsCache || []).filter(r => filter === 'all' || r.run_type === filter);

    if (runs.length === 0) {
        container.innerHTML = '<div style="padding:28px;text-align:center;color:var(--text-muted);background:var(--surface-card-subtle);border-radius:var(--radius-md);border:1px dashed var(--border-color);">Aucune expérience sauvegardée pour ce filtre. Lancez un pipeline et sauvegardez vos résultats depuis le Dashboard !</div>';
        return;
    }

    let html = '';
    runs.forEach(r => {
        const isAnomaly = (r.run_type === 'anomaly');
        const isManifold = (r.run_type === 'manifold');
        const badgeColor = isAnomaly ? '#EC4899' : (isManifold ? '#10B981' : '#6366F1');
        const icon = isAnomaly ? '🎯' : (isManifold ? '🧠' : '📈');
        const menuId = `history-menu-${r.run_type}-${r.id}`;

        let metricHighlight = '';
        if (isAnomaly) {
            metricHighlight = `Contamination: <strong>${Math.round(r.param_val * 100)}%</strong>`;
        } else if (isManifold) {
            metricHighlight = `Échantillons: <strong>N=${r.param_val}</strong>`;
        } else {
            metricHighlight = `Fenêtre: <strong>W=${r.param_val}</strong>`;
        }

        html += `
            <div class="history-item-card" style="border-left:4px solid ${badgeColor};">
                <div class="history-item-left">
                    <!-- 3-dot menu on the left -->
                    <div class="history-dots-wrapper">
                        <button class="history-dots-btn" title="Options" onclick="toggleHistoryMenu(event, '${menuId}')">⋮</button>
                        <div id="${menuId}" class="history-dots-menu">
                            <button class="history-menu-item danger" onclick="deleteSavedRun('${r.run_type}', ${r.id})">
                                <span>🗑️</span> Supprimer
                            </button>
                        </div>
                    </div>

                    <div class="history-item-info">
                        <div style="display:flex;align-items:center;gap:8px;margin-bottom:3px;">
                            <span class="badge-tag" style="background:${badgeColor}20;color:${badgeColor};font-weight:700;font-size:0.7rem;padding:2px 7px;">
                                ${icon} ${r.run_type.toUpperCase()}
                            </span>
                            <span style="font-size:0.72rem;color:var(--text-light);">${r.created_at}</span>
                        </div>
                        <div class="history-item-title" title="${r.run_name}">${r.run_name}</div>
                        <div class="history-item-meta">
                            Dataset: <strong>${r.dataset_name}</strong> · ${metricHighlight}
                        </div>
                    </div>
                </div>

                <!-- Button to open results -->
                <button class="btn-primary history-open-btn" onclick="loadRunIntoDashboard('${r.run_type}', ${r.id})">
                    📂 Ouvrir
                </button>
            </div>
        `;
    });
    container.innerHTML = html;
}

function toggleHistoryMenu(event, menuId) {
    event.stopPropagation();
    const target = document.getElementById(menuId);
    const wasOpen = target && target.classList.contains('open');
    document.querySelectorAll('.history-dots-menu.open').forEach(m => m.classList.remove('open'));
    if (target && !wasOpen) {
        target.classList.add('open');
    }
}

document.addEventListener('click', () => {
    document.querySelectorAll('.history-dots-menu.open').forEach(m => m.classList.remove('open'));
});

async function deleteSavedRun(runType, runId) {
    if (!confirm("Supprimer définitivement cette expérience de l'historique ?")) return;
    try {
        const res = await fetch(`/api/runs/${runType}/${runId}`, { method: 'DELETE' });
        const data = await res.json();
        if (data.status === 'success') {
            await loadSavedRunsList();
        } else {
            alert('Erreur lors de la suppression: ' + data.message);
        }
    } catch (err) {
        alert('Erreur: ' + err.message);
    }
}

async function clearAllSavedRuns() {
    if (!AppState.savedRunsCache || AppState.savedRunsCache.length === 0) return;
    if (!confirm("Voulez-vous vraiment supprimer TOUTES les expériences sauvegardées ?")) return;
    try {
        const res = await fetch('/api/runs/clear', { method: 'DELETE' });
        const data = await res.json();
        if (data.status === 'success') {
            await loadSavedRunsList();
        } else {
            alert('Erreur: ' + data.message);
        }
    } catch (err) {
        alert('Erreur: ' + err.message);
    }
}

async function loadRunIntoDashboard(runType, runId) {
    try {
        const res = await fetch(`/api/runs/${runType}/${runId}`);
        const data = await res.json();
        if (data.status === 'success' && data.run) {
            const run = data.run;
            const payload = run.predictions_json;
            if (!payload) {
                alert("Ce run automatique ne contient pas de données graphiques complètes. Seuls les runs sauvegardés via le bouton 'Sauvegarder (SQLite)' peuvent être rechargés visuellement.");
                return;
            }

            if (run.dataset_name) {
                document.getElementById('header-dataset-name').textContent = run.dataset_name;
                document.getElementById('hero-dataset-name').textContent = run.dataset_name.replace(/\.[^/.]+$/, "");
            }

            showPipelineView();

            if (runType === 'anomaly') {
                AppState.anomalyResults = payload;
                AppState.activeMode = 'anomaly';
                renderAnomalyDashboard();
            } else if (runType === 'manifold') {
                AppState.manifoldResults = payload;
                AppState.activeMode = 'manifold';
                renderManifoldDashboard();
            } else {
                AppState.forecastingResults = payload;
                AppState.activeMode = 'forecasting';
                renderForecastingDashboard();
            }

            navigateToStep(5);
        } else {
            alert(`Impossible de charger le run #${runId}`);
        }
    } catch (err) {
        alert(`Erreur de chargement: ${err.message}`);
    }
}

function renderWHComparison(rawRes) {
    const kpiBox = document.getElementById('forecast-wh-kpis');
    const thead = document.getElementById('forecast-wh-matrix-thead');
    const tbody = document.getElementById('forecast-wh-matrix-tbody');
    const chartCtx = document.getElementById('forecast-wh-chart-canvas');
    if (!kpiBox || !thead || !tbody) return;

    // Build normalized lookup: window_sizes x horizons
    const windows = rawRes.window_sizes || [rawRes.sliding_window_meta?.window_size || 12];
    const horizons = rawRes.horizons || [rawRes.sliding_window_meta?.horizon || 1];

    const getCell = (w, h) => {
        if (rawRes.results_by_config && rawRes.results_by_config[`${w}_${h}`]) {
            return rawRes.results_by_config[`${w}_${h}`];
        }
        if (rawRes.results_by_horizon && rawRes.results_by_horizon[String(h)]) {
            return rawRes.results_by_horizon[String(h)];
        }
        return rawRes;
    };

    let globalBest = null;
    let globalBestR2 = null;
    const matrixData = {}; // matrixData[w][h] = { rmse, r2, modelName }
    const matrixR2Data = {}; // matrixR2Data[w][h] = { r2, rmse, modelName }
    const wAvgRmse = {};
    const hAvgRmse = {};
    horizons.forEach(h => { hAvgRmse[h] = []; });

    windows.forEach(w => {
        matrixData[w] = {};
        matrixR2Data[w] = {};
        wAvgRmse[w] = [];
        horizons.forEach(h => {
            const cell = getCell(w, h);
            if (!cell || !cell.leaderboard || cell.leaderboard.length === 0) return;
            const top = cell.leaderboard[0]; // sorted by RMSE asc
            const entry = {
                w, h,
                rmse: top.rmse,
                r2: top.r2,
                modelName: top.model_name.replace(' Regressor', '')
            };
            matrixData[w][h] = entry;
            wAvgRmse[w].push(top.rmse);
            hAvgRmse[h].push(top.rmse);

            if (!globalBest || entry.rmse < globalBest.rmse) {
                globalBest = entry;
            }

            const topR2 = cell.leaderboard.reduce((a, b) => (b.r2 > a.r2 ? b : a), cell.leaderboard[0]);
            const entryR2 = {
                w, h,
                r2: topR2.r2,
                rmse: topR2.rmse,
                modelName: topR2.model_name.replace(' Regressor', '')
            };
            matrixR2Data[w][h] = entryR2;
            if (!globalBestR2 || entryR2.r2 > globalBestR2.r2) {
                globalBestR2 = entryR2;
            }
        });
    });

    if (!globalBest) return;

    // Best average W and best average H
    let bestAvgW = windows[0], bestAvgWVal = Infinity;
    windows.forEach(w => {
        const arr = wAvgRmse[w];
        if (arr.length > 0) {
            const avg = arr.reduce((a, b) => a + b, 0) / arr.length;
            if (avg < bestAvgWVal) { bestAvgWVal = avg; bestAvgW = w; }
        }
    });

    let bestAvgH = horizons[0], bestAvgHVal = Infinity;
    horizons.forEach(h => {
        const arr = hAvgRmse[h];
        if (arr.length > 0) {
            const avg = arr.reduce((a, b) => a + b, 0) / arr.length;
            if (avg < bestAvgHVal) { bestAvgHVal = avg; bestAvgH = h; }
        }
    });

    // 1. Top 3 KPI Cards
    kpiBox.innerHTML = `
        <div class="kpi-card" style="border-top:4px solid #10B981;padding:12px 16px;background:var(--primary-soft);">
            <div class="kpi-label">🏆 Meilleure Combinaison (W, H)</div>
            <div class="kpi-value" style="font-size:1.3rem;color:#10B981;">W=${globalBest.w}, H=${globalBest.h}</div>
            <div class="kpi-sub">Modèle: <strong>${globalBest.modelName}</strong> · RMSE: <strong>${globalBest.rmse}</strong> · R²: ${globalBest.r2}</div>
        </div>
        <div class="kpi-card" style="border-top:4px solid #6366F1;padding:12px 16px;">
            <div class="kpi-label">🪟 Meilleur Lookback W (Moyenne)</div>
            <div class="kpi-value" style="font-size:1.3rem;">W = ${bestAvgW}</div>
            <div class="kpi-sub">RMSE moyen sur tous les H: <strong>${bestAvgWVal.toFixed(4)}</strong></div>
        </div>
        <div class="kpi-card" style="border-top:4px solid #38BDF8;padding:12px 16px;">
            <div class="kpi-label">🔭 Meilleur Horizon H (Moyenne)</div>
            <div class="kpi-value" style="font-size:1.3rem;">H = ${bestAvgH}</div>
            <div class="kpi-sub">RMSE moyen sur tous les W: <strong>${bestAvgHVal.toFixed(4)}</strong></div>
        </div>
    `;

    // 2. Matrix Table (Rows = W, Cols = H)
    thead.innerHTML = `
        <tr>
            <th>Lookback \\ Horizon</th>
            ${horizons.map(h => `<th style="text-align:center;">H=${h}</th>`).join('')}
        </tr>
    `;

    const allRmses = Object.values(matrixData).flatMap(row => Object.values(row).map(e => e.rmse));
    const minRmse = Math.min(...allRmses);
    const maxRmse = Math.max(...allRmses);
    const span = (maxRmse - minRmse) || 1;

    tbody.innerHTML = windows.map(w => {
        const cells = horizons.map(h => {
            const e = matrixData[w][h];
            if (!e) return '<td style="text-align:center;">—</td>';
            const isBest = (w === globalBest.w && h === globalBest.h);
            const norm = (e.rmse - minRmse) / span; // 0 = best (green), 1 = worst (rose)
            const bg = isBest
                ? 'rgba(16, 185, 129, 0.22)'
                : `rgba(99, 102, 241, ${(1 - norm) * 0.14})`;
            return `
                <td onclick="selectForecastWindow(${w});selectForecastHorizon(${h});switchForecastDashTab('fc-curves');"
                    style="background:${bg};text-align:center;cursor:pointer;border:${isBest ? '2px solid #10B981' : 'none'};"
                    title="Cliquer pour voir W=${w}, H=${h}">
                    <div style="font-weight:700;color:${isBest ? '#059669' : 'var(--text-main)'};">
                        ${isBest ? '🏆 ' : ''}${e.rmse}
                    </div>
                    <div style="font-size:0.68rem;color:var(--text-muted);">${e.modelName}</div>
                </td>
            `;
        }).join('');
        return `<tr><td><strong>W=${w}</strong></td>${cells}</tr>`;
    }).join('');

    // 3. Multi-Line Chart: Best RMSE vs H for each W
    if (chartCtx && typeof Chart !== 'undefined') {
        if (AppState.charts['forecast_wh']) AppState.charts['forecast_wh'].destroy();
        const lineColors = ['#38BDF8', '#8B5CF6', '#EC4899', '#6366F1', '#10B981', '#F59E0B'];
        const datasets = windows.map((w, idx) => ({
            label: `W=${w}`,
            data: horizons.map(h => matrixData[w][h] ? matrixData[w][h].rmse : null),
            borderColor: lineColors[idx % lineColors.length],
            backgroundColor: lineColors[idx % lineColors.length],
            borderWidth: 2,
            pointRadius: 4,
            tension: 0.2
        }));

        AppState.charts['forecast_wh'] = new Chart(chartCtx, {
            type: 'line',
            data: {
                labels: horizons.map(h => `H=${h}`),
                datasets
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                scales: {
                    x: { title: { display: true, text: 'Horizon (H)' } },
                    y: { title: { display: true, text: 'Meilleur RMSE (↓)' }, grid: { color: 'rgba(0,0,0,0.06)' } }
                },
                plugins: { legend: { position: 'top', labels: { boxWidth: 12 } } }
            }
        });
    }

    // 4. R2 Score Matrix Table (Rows = W, Cols = H)
    const r2Thead = document.getElementById('forecast-wh-r2-matrix-thead');
    const r2Tbody = document.getElementById('forecast-wh-r2-matrix-tbody');
    if (r2Thead && r2Tbody && globalBestR2) {
        r2Thead.innerHTML = `
            <tr>
                <th>Lookback \\ Horizon</th>
                ${horizons.map(h => `<th style="text-align:center;">H=${h}</th>`).join('')}
            </tr>
        `;
        const allR2s = Object.values(matrixR2Data).flatMap(row => Object.values(row).map(e => e.r2));
        const minR2 = Math.min(...allR2s);
        const maxR2 = Math.max(...allR2s);
        const spanR2 = (maxR2 - minR2) || 1;

        r2Tbody.innerHTML = windows.map(w => {
            const cells = horizons.map(h => {
                const e = matrixR2Data[w][h];
                if (!e) return '<td style="text-align:center;">—</td>';
                const isBest = (w === globalBestR2.w && h === globalBestR2.h);
                const norm = (e.r2 - minR2) / spanR2; // 1 = best, 0 = worst
                const bg = isBest
                    ? 'rgba(16, 185, 129, 0.22)'
                    : `rgba(99, 102, 241, ${norm * 0.14})`;
                return `
                    <td onclick="selectForecastWindow(${w});selectForecastHorizon(${h});switchForecastDashTab('fc-curves');"
                        style="background:${bg};text-align:center;cursor:pointer;border:${isBest ? '2px solid #10B981' : 'none'};"
                        title="Cliquer pour voir W=${w}, H=${h}">
                        <div style="font-weight:700;color:${isBest ? '#059669' : 'var(--text-main)'};">
                            ${isBest ? '🏆 ' : ''}${e.r2}
                        </div>
                        <div style="font-size:0.68rem;color:var(--text-muted);">${e.modelName}</div>
                    </td>
                `;
            }).join('');
            return `<tr><td><strong>W=${w}</strong></td>${cells}</tr>`;
        }).join('');
    }

    // 5. R2 Score Multi-Line Chart: Best R2 vs H for each W
    const r2ChartCtx = document.getElementById('forecast-wh-r2-chart-canvas');
    if (r2ChartCtx && typeof Chart !== 'undefined') {
        if (AppState.charts['forecast_wh_r2']) AppState.charts['forecast_wh_r2'].destroy();
        const lineColors = ['#38BDF8', '#8B5CF6', '#EC4899', '#6366F1', '#10B981', '#F59E0B'];
        const datasetsR2 = windows.map((w, idx) => ({
            label: `W=${w}`,
            data: horizons.map(h => matrixR2Data[w][h] ? matrixR2Data[w][h].r2 : null),
            borderColor: lineColors[idx % lineColors.length],
            backgroundColor: lineColors[idx % lineColors.length],
            borderWidth: 2,
            pointRadius: 4,
            tension: 0.2
        }));

        AppState.charts['forecast_wh_r2'] = new Chart(r2ChartCtx, {
            type: 'line',
            data: {
                labels: horizons.map(h => `H=${h}`),
                datasets: datasetsR2
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                scales: {
                    x: { title: { display: true, text: 'Horizon (H)' } },
                    y: { title: { display: true, text: 'Meilleur R² Score (↑)' }, grid: { color: 'rgba(0,0,0,0.06)' } }
                },
                plugins: { legend: { position: 'top', labels: { boxWidth: 12 } } }
            }
        });
    }
}

function renderTuningComparisons(knnTuning, svmTuning) {
    // 1. KNN Multi-K Chart & Table
    if (knnTuning && knnTuning.length > 0) {
        const tbody = document.getElementById('forecast-knn-tuning-tbody');
        if (tbody) {
            tbody.innerHTML = knnTuning.map(item => `
                <tr style="${item.is_best ? 'background:rgba(16,185,129,0.08);font-weight:700;' : ''}">
                    <td><strong>${item.label}</strong></td>
                    <td style="color:var(--primary);font-weight:600;">${item.rmse}</td>
                    <td>${item.mae}</td>
                    <td>${item.r2}</td>
                    <td>${item.is_best ? '<span style="color:#10b981;font-weight:700;">🏆 Meilleur K</span>' : '—'}</td>
                </tr>
            `).join('');
        }

        const ctx = document.getElementById('forecast-knn-tuning-canvas');
        if (ctx && typeof Chart !== 'undefined') {
            if (AppState.charts['forecast_knn_tuning']) AppState.charts['forecast_knn_tuning'].destroy();
            AppState.charts['forecast_knn_tuning'] = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: knnTuning.map(i => i.label),
                    datasets: [
                        {
                            label: 'RMSE (↓)',
                            data: knnTuning.map(i => i.rmse),
                            backgroundColor: knnTuning.map(i => i.is_best ? '#10B981' : 'rgba(56, 189, 248, 0.75)'),
                            borderRadius: 6,
                            yAxisID: 'y'
                        },
                        {
                            label: 'R² Score (↑)',
                            data: knnTuning.map(i => i.r2),
                            type: 'line',
                            borderColor: '#6366F1',
                            backgroundColor: '#6366F1',
                            borderWidth: 2,
                            tension: 0.2,
                            yAxisID: 'y1'
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: { type: 'linear', position: 'left', title: { display: true, text: 'RMSE' } },
                        y1: { type: 'linear', position: 'right', title: { display: true, text: 'R²' }, grid: { drawOnChartArea: false } }
                    },
                    plugins: { legend: { position: 'top' } }
                }
            });
        }
    }

    // 2. SVM Multi-Kernel Chart & Table
    if (svmTuning && svmTuning.length > 0) {
        const tbody = document.getElementById('forecast-svm-tuning-tbody');
        if (tbody) {
            tbody.innerHTML = svmTuning.map(item => `
                <tr style="${item.is_best ? 'background:rgba(16,185,129,0.08);font-weight:700;' : ''}">
                    <td><strong>${item.label}</strong></td>
                    <td style="color:var(--primary);font-weight:600;">${item.rmse}</td>
                    <td>${item.mae}</td>
                    <td>${item.r2}</td>
                    <td>${item.is_best ? '<span style="color:#10b981;font-weight:700;">🏆 Meilleur Noyau</span>' : '—'}</td>
                </tr>
            `).join('');
        }

        const ctx = document.getElementById('forecast-svm-tuning-canvas');
        if (ctx && typeof Chart !== 'undefined') {
            if (AppState.charts['forecast_svm_tuning']) AppState.charts['forecast_svm_tuning'].destroy();
            AppState.charts['forecast_svm_tuning'] = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: svmTuning.map(i => i.label),
                    datasets: [
                        {
                            label: 'RMSE (↓)',
                            data: svmTuning.map(i => i.rmse),
                            backgroundColor: svmTuning.map(i => i.is_best ? '#10B981' : 'rgba(14, 165, 233, 0.75)'),
                            borderRadius: 6,
                            yAxisID: 'y'
                        },
                        {
                            label: 'R² Score (↑)',
                            data: svmTuning.map(i => i.r2),
                            type: 'line',
                            borderColor: '#8B5CF6',
                            backgroundColor: '#8B5CF6',
                            borderWidth: 2,
                            tension: 0.2,
                            yAxisID: 'y1'
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: { type: 'linear', position: 'left', title: { display: true, text: 'RMSE' } },
                        y1: { type: 'linear', position: 'right', title: { display: true, text: 'R²' }, grid: { drawOnChartArea: false } }
                    },
                    plugins: { legend: { position: 'top' } }
                }
            });
        }
    }
}

function renderFamilyComparison(familyComp, leaderboard) {
    const kpiBox = document.getElementById('forecast-family-kpis');
    if (!familyComp || !kpiBox) return;

    const cl = familyComp.classical;
    const en = familyComp.ensemble;
    const winLabel = familyComp.winner === 'ensemble' ? '🚀 Ensembles' : '🏛️ Classiques';

    kpiBox.innerHTML = `
        <div class="kpi-card" style="border-top:4px solid #0284C7;padding:12px 16px;">
            <div class="kpi-label">🏛️ Meilleur Modèle Classique</div>
            <div class="kpi-value" style="font-size:1.3rem;">${cl.best_model.replace(' Regressor', '')}</div>
            <div class="kpi-sub">Best RMSE: <strong>${cl.best_rmse}</strong> · Avg RMSE: ${cl.avg_rmse} · Best R²: ${cl.best_r2}</div>
        </div>
        <div class="kpi-card" style="border-top:4px solid #6366F1;padding:12px 16px;">
            <div class="kpi-label">🚀 Meilleur Modèle Ensemble</div>
            <div class="kpi-value" style="font-size:1.3rem;">${en.best_model.replace(' Regressor', '')}</div>
            <div class="kpi-sub">Best RMSE: <strong>${en.best_rmse}</strong> · Avg RMSE: ${en.avg_rmse} · Best R²: ${en.best_r2}</div>
        </div>
        <div class="kpi-card" style="border-top:4px solid #10B981;padding:12px 16px;background:var(--primary-soft);">
            <div class="kpi-label">🏆 Famille Gagnante</div>
            <div class="kpi-value" style="font-size:1.3rem;color:#10B981;">${winLabel}</div>
            <div class="kpi-sub">Gain RMSE: <strong>-${familyComp.rmse_improvement_pct}%</strong> d'erreur par rapport à l'autre famille</div>
        </div>
    `;

    // 1. Family Bar Chart (Classical vs Ensemble)
    const barCtx = document.getElementById('forecast-family-bar-canvas');
    if (barCtx && typeof Chart !== 'undefined') {
        if (AppState.charts['forecast_family_bar']) AppState.charts['forecast_family_bar'].destroy();
        AppState.charts['forecast_family_bar'] = new Chart(barCtx, {
            type: 'bar',
            data: {
                labels: ['RMSE Moyen', 'Meilleur RMSE', 'MAE Moyen', 'Temps Moyen (ms/10)'],
                datasets: [
                    {
                        label: '🏛️ Modèles Classiques (KNN, SVM, DT)',
                        data: [cl.avg_rmse, cl.best_rmse, cl.avg_mae, roundVal(cl.avg_fit_time_sec * 10)],
                        backgroundColor: 'rgba(14, 165, 233, 0.8)',
                        borderRadius: 6
                    },
                    {
                        label: '🚀 Modèles Ensembles (XGB, LGB, RF)',
                        data: [en.avg_rmse, en.best_rmse, en.avg_mae, roundVal(en.avg_fit_time_sec * 10)],
                        backgroundColor: 'rgba(99, 102, 241, 0.85)',
                        borderRadius: 6
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: { y: { grid: { color: 'rgba(0,0,0,0.06)' } } },
                plugins: { legend: { position: 'top' } }
            }
        });
    }

    // 2. Family Radar Chart
    const radarCtx = document.getElementById('forecast-family-radar-canvas');
    if (radarCtx && typeof Chart !== 'undefined') {
        if (AppState.charts['forecast_family_radar']) AppState.charts['forecast_family_radar'].destroy();
        const clR2 = Math.max(0, Math.round(cl.avg_r2 * 100));
        const enR2 = Math.max(0, Math.round(en.avg_r2 * 100));
        const clPrec = Math.round(100 / (1 + cl.avg_rmse));
        const enPrec = Math.round(100 / (1 + en.avg_rmse));
        const clFit = Math.round(100 / (1 + cl.avg_fit_time_sec));
        const enFit = Math.round(100 / (1 + en.avg_fit_time_sec));
        const clInf = Math.round(100 / (1 + cl.avg_inference_ms / 10));
        const enInf = Math.round(100 / (1 + en.avg_inference_ms / 10));

        AppState.charts['forecast_family_radar'] = new Chart(radarCtx, {
            type: 'radar',
            data: {
                labels: ['R² Moyen (%)', 'Précision RMSE', 'Vitesse Entraînement', 'Vitesse Inférence'],
                datasets: [
                    {
                        label: '🏛️ Classiques',
                        data: [clR2, clPrec, clFit, clInf],
                        borderColor: 'rgba(14, 165, 233, 0.9)',
                        backgroundColor: 'rgba(14, 165, 233, 0.18)',
                        borderWidth: 2
                    },
                    {
                        label: '🚀 Ensembles',
                        data: [enR2, enPrec, enFit, enInf],
                        borderColor: 'rgba(99, 102, 241, 0.9)',
                        backgroundColor: 'rgba(99, 102, 241, 0.18)',
                        borderWidth: 2
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: { r: { suggestedMin: 0, suggestedMax: 100, ticks: { display: false } } },
                plugins: { legend: { position: 'top' } }
            }
        });
    }
}

function renderForecastComparisonChart(chartData) {
    const ctx = document.getElementById('forecast-chart-canvas');
    if (!ctx) return;

    if (AppState.charts['forecast']) {
        AppState.charts['forecast'].destroy();
    }

    if (typeof Chart === 'undefined') return;

    const modelDefs = [
        { key: 'knn', label: 'KNN (Classique)', color: '#38BDF8', dash: [2, 2] },
        { key: 'svm', label: 'SVM / SVR (Classique)', color: '#0284C7', dash: [6, 3] },
        { key: 'dtree', label: 'Decision Tree (Classique)', color: '#14B8A6', dash: [3, 3] },
        { key: 'xgboost', label: 'XGBoost (Ensemble)', color: '#6366F1', dash: [] },
        { key: 'lightgbm', label: 'LightGBM (Ensemble)', color: '#8B5CF6', dash: [] },
        { key: 'rf', label: 'Random Forest (Ensemble)', color: '#10B981', dash: [] }
    ];

    const datasets = [
        {
            label: 'Actual Target',
            data: chartData.actuals,
            borderColor: '#1E293B',
            borderWidth: 2.2,
            pointRadius: 0,
            tension: 0.1
        }
    ];

    modelDefs.forEach(m => {
        if (chartData.predictions && chartData.predictions[m.key]) {
            datasets.push({
                label: m.label,
                data: chartData.predictions[m.key],
                borderColor: m.color,
                borderWidth: 1.5,
                borderDash: m.dash,
                pointRadius: 0,
                tension: 0.1
            });
        }
    });

    AppState.charts['forecast'] = new Chart(ctx, {
        type: 'line',
        data: {
            labels: chartData.timestamps,
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x: {
                    ticks: { maxTicksLimit: 12, font: { family: 'monospace', size: 10 } },
                    grid: { alpha: 0.1 }
                },
                y: {
                    grid: { color: 'rgba(0,0,0,0.06)' }
                }
            },
            plugins: {
                legend: { position: 'top', labels: { boxWidth: 12 } }
            }
        }
    });
}


// ------------------------------------------------------------------------------
// Manifold Learning Runner & Dashboard (MDS, Kernel PCA, t-SNE, Isomap)
// ------------------------------------------------------------------------------
async function runManifold() {
    const btn = document.getElementById('run-manifold-btn');
    btn.innerHTML = '<span class="spinner"></span> Calcul des 4 Variétés (MDS, KPCA, t-SNE, Isomap)...';
    btn.disabled = true;

    try {
        const mdsModes = Array.from(document.querySelectorAll('.mf-mds-cb:checked')).map(cb => cb.value === 'true');
        const kpcaKernels = Array.from(document.querySelectorAll('.mf-kpca-cb:checked')).map(cb => cb.value);
        const isomapKs = Array.from(document.querySelectorAll('.mf-isomap-cb:checked')).map(cb => parseInt(cb.value, 10));

        const payload = {
            split: document.getElementById('mf-split').value,
            max_samples: parseInt(document.getElementById('mf-max-samples').value, 10),
            image_size: parseInt(document.getElementById('mf-image-size').value, 10),
            columns_meta: AppState.columnsMeta,
            models_config: {
                mds: {
                    modes: mdsModes.length > 0 ? mdsModes : [true, false],
                    max_iter: parseInt(document.getElementById('mf-mds-iter').value, 10)
                },
                kpca: {
                    kernels: kpcaKernels.length > 0 ? kpcaKernels : ['rbf', 'poly', 'cosine', 'sigmoid']
                },
                tsne: {
                    perplexity: parseFloat(document.getElementById('mf-tsne-perplexity').value),
                    max_iter: parseInt(document.getElementById('mf-tsne-iter').value, 10)
                },
                isomap: {
                    k_values: isomapKs.length > 0 ? isomapKs : [5, 10, 15, 20, 30]
                }
            }
        };

        const res = await fetch('/api/manifold/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const data = await res.json();
        if (data.status === 'success') {
            AppState.manifoldResults = data.results;
            AppState.activeMode = 'manifold';
            renderManifoldDashboard();
            navigateToStep(5);
        } else {
            alert('Manifold Learning failed: ' + data.message);
        }
    } catch (err) {
        alert('Manifold error: ' + err.message);
    } finally {
        btn.innerHTML = '🧠 Entraîner & Comparer MDS, Kernel PCA, t-SNE et Isomap';
        btn.disabled = false;
    }
}

function renderManifoldDashboard() {
    const res = AppState.manifoldResults;
    if (!res) return;

    document.getElementById('anomaly-dashboard-view').style.display = 'none';
    document.getElementById('forecasting-dashboard-view').style.display = 'none';
    document.getElementById('manifold-dashboard-view').style.display = 'block';

    document.getElementById('anomaly-nav-tabs').style.display = 'none';
    document.getElementById('forecast-nav-tabs').style.display = 'none';
    document.getElementById('manifold-nav-tabs').style.display = 'flex';
    const hWrap = document.getElementById('forecast-horizon-switcher-wrap');
    if (hWrap) hWrap.style.display = 'none';

    const iconEl = document.getElementById('dash-mode-icon');
    const titleEl = document.getElementById('dash-mode-title');
    if (iconEl) iconEl.textContent = '🧠';
    if (titleEl) titleEl.textContent = `Manifold Learning · MDS, Kernel PCA, t-SNE & Isomap (${res.n_samples} échantillons)`;

    const mriTabBtn = document.querySelector('#manifold-nav-tabs [data-tab="mf-mri"]');
    if (mriTabBtn) mriTabBtn.style.display = res.is_image_dataset ? '' : 'none';
    const threeLegend = document.getElementById('three-manifold-legend');
    if (threeLegend) threeLegend.textContent = res.is_image_dataset ? "4 Classes Alzheimer's" : 'Projection 3D (Variété)';

    switchManifoldDashTab('mf-2d');

    // 1. Leaderboard Table
    const tbody = document.getElementById('manifold-leaderboard-tbody');
    if (tbody) {
        tbody.innerHTML = res.leaderboard.map((m, idx) => {
            const badge = idx === 0 ? '<span style="color:#10b981;font-weight:bold;">🏆 #1</span>' : `#${idx + 1}`;
            return `
                <tr>
                    <td>${badge}</td>
                    <td><strong>${m.model_name}</strong></td>
                    <td style="color:var(--primary);font-weight:bold;">${m.trustworthiness}</td>
                    <td>${m.continuity}</td>
                    <td>${m.distance_correlation}</td>
                    <td>${m.silhouette_score}</td>
                    <td><strong>${m.knn_accuracy}%</strong></td>
                    <td>${m.exec_time_sec}s</td>
                </tr>
            `;
        }).join('');
    }

    // 2. 2D Scatter & Tuning & Metrics Charts & MRI Gallery
    const bestKey = res.leaderboard[0] ? res.leaderboard[0].model_key : 'tsne';
    renderManifold2DScatter(bestKey);
    renderManifoldTuning(res.mds_tuning, res.kpca_tuning, res.isomap_tuning);
    renderManifoldMetricsCharts(res.leaderboard);
    renderManifoldMriOverview(res);

    // 3. 3D Manifold Visualizer
    if (!AppState.manifold3D) {
        AppState.manifold3D = new ManifoldVisualizer3D('three-manifold-container');
    }
    AppState.manifold3D.init(res.embeddings_3d, bestKey);
    document.querySelectorAll('[data-mf-model]').forEach(b => {
        b.classList.toggle('active', b.getAttribute('data-mf-model') === bestKey);
    });
}

function switchManifoldDashTab(tabId) {
    document.querySelectorAll('#manifold-nav-tabs .dash-nav-pill').forEach(btn => {
        btn.classList.toggle('active', btn.getAttribute('data-tab') === tabId);
    });
    document.querySelectorAll('.mf-subview').forEach(view => {
        view.style.display = (view.id === `tab-${tabId}`) ? 'block' : 'none';
    });
    setTimeout(() => {
        window.dispatchEvent(new Event('resize'));
        if (tabId === 'mf-3d' && AppState.manifold3D) {
            AppState.manifold3D.onResize();
        }
    }, 60);
}

function switchManifold3DModel(modelKey) {
    document.querySelectorAll('[data-mf-model]').forEach(b => {
        b.classList.toggle('active', b.getAttribute('data-mf-model') === modelKey);
    });
    if (AppState.manifold3D) {
        AppState.manifold3D.switchModel(modelKey);
    }
}

function renderManifold2DScatter(modelKey) {
    const res = AppState.manifoldResults;
    if (!res || !res.embeddings_2d) return;

    const select = document.getElementById('manifold-2d-model-select');
    if (select && select.value !== modelKey) select.value = modelKey;

    const ctx = document.getElementById('manifold-2d-scatter-canvas');
    if (!ctx || typeof Chart === 'undefined') return;
    if (AppState.charts['manifold_2d']) AppState.charts['manifold_2d'].destroy();

    const pts = res.embeddings_2d[modelKey] || [];
    const palette = ['#10B981', '#38BDF8', '#F59E0B', '#F43F5E', '#8B5CF6', '#EC4899'];

    const byClass = {};
    pts.forEach(p => {
        if (!byClass[p.cls_name]) byClass[p.cls_name] = { clsId: p.cls_id, data: [] };
        byClass[p.cls_name].data.push({ x: p.x, y: p.y, idx: p.idx, cls: p.cls_name });
    });

    const datasets = Object.entries(byClass).map(([clsName, obj]) => {
        const c = palette[obj.clsId % palette.length];
        return {
            label: `${clsName} (${obj.data.length})`,
            data: obj.data,
            backgroundColor: c + 'B3',
            borderColor: c,
            pointRadius: 4,
            pointHoverRadius: 6
        };
    });

    AppState.charts['manifold_2d'] = new Chart(ctx, {
        type: 'scatter',
        data: { datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: 'Dimension 1' }, grid: { color: 'rgba(0,0,0,0.06)' } },
                y: { title: { display: true, text: 'Dimension 2' }, grid: { color: 'rgba(0,0,0,0.06)' } }
            },
            plugins: {
                legend: { position: 'top', labels: { boxWidth: 12 } },
                tooltip: {
                    callbacks: {
                        label: (c) => `#${c.raw.idx} · ${c.raw.cls} (${c.raw.x}, ${c.raw.y})`
                    }
                }
            }
        }
    });
}

function renderManifoldMetricsCharts(leaderboard) {
    const barCtx = document.getElementById('manifold-metrics-bar-canvas');
    if (barCtx && typeof Chart !== 'undefined') {
        if (AppState.charts['manifold_bar']) AppState.charts['manifold_bar'].destroy();
        AppState.charts['manifold_bar'] = new Chart(barCtx, {
            type: 'bar',
            data: {
                labels: leaderboard.map(m => m.model_name.replace(' (Multidimensional Scaling)', '')),
                datasets: [
                    { label: 'Trustworthiness', data: leaderboard.map(m => m.trustworthiness), backgroundColor: '#6366F1', borderRadius: 5 },
                    { label: 'Continuity', data: leaderboard.map(m => m.continuity), backgroundColor: '#38BDF8', borderRadius: 5 },
                    { label: 'Dist. Correlation', data: leaderboard.map(m => Math.max(0, m.distance_correlation)), backgroundColor: '#10B981', borderRadius: 5 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: { y: { min: 0, max: 1.0, grid: { color: 'rgba(0,0,0,0.06)' } } },
                plugins: { legend: { position: 'top' } }
            }
        });
    }

    const radarCtx = document.getElementById('manifold-radar-canvas');
    if (radarCtx && typeof Chart !== 'undefined') {
        if (AppState.charts['manifold_radar']) AppState.charts['manifold_radar'].destroy();
        const colors = ['#6366F1', '#38BDF8', '#F43F5E', '#10B981'];
        AppState.charts['manifold_radar'] = new Chart(radarCtx, {
            type: 'radar',
            data: {
                labels: ['Trustworthiness (%)', 'Continuity (%)', 'Dist. Corr (%)', '5-NN Acc (%)', 'Vitesse'],
                datasets: leaderboard.map((m, idx) => {
                    const c = colors[idx % colors.length];
                    const speed = Math.min(100, Math.round(100 / (1 + m.exec_time_sec)));
                    return {
                        label: m.model_name.replace(' (Multidimensional Scaling)', ''),
                        data: [
                            Math.round(m.trustworthiness * 100),
                            Math.round(m.continuity * 100),
                            Math.max(0, Math.round(m.distance_correlation * 100)),
                            Math.round(m.knn_accuracy),
                            speed
                        ],
                        borderColor: c,
                        backgroundColor: c + '24',
                        borderWidth: 2
                    };
                })
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: { r: { suggestedMin: 0, suggestedMax: 100, ticks: { display: false } } },
                plugins: { legend: { position: 'top' } }
            }
        });
    }
}

function renderManifoldMriOverview(res) {
    const gallery = document.getElementById('manifold-mri-gallery');
    if (!gallery) return;

    if (!res.previews || Object.keys(res.previews).length === 0) {
        gallery.innerHTML = '<div style="grid-column:1/-1;color:var(--text-muted);padding:20px;text-align:center;">Aperçu IRM disponible lors de l\'exécution sur le dataset Alzheimer\'s MRI.</div>';
        return;
    }

    const colors = ['#10B981', '#38BDF8', '#F59E0B', '#F43F5E'];
    gallery.innerHTML = (res.class_names || Object.keys(res.previews)).map((cls, idx) => {
        const thumbs = (res.previews[cls] || []).map(p =>
            `<img src="${p.data_uri}" alt="${p.filename}" title="${p.filename}" style="width:72px;height:72px;border-radius:8px;object-fit:cover;border:1px solid var(--border-color);">`
        ).join('');
        const total = res.class_counts ? (res.class_counts[cls] || 0) : '';
        const sampled = res.sampled_counts ? (res.sampled_counts[cls] || 0) : '';
        return `
            <div class="kpi-card" style="border-top:4px solid ${colors[idx % colors.length]};padding:14px;">
                <div style="font-weight:700;font-size:0.92rem;margin-bottom:4px;">${cls}</div>
                <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:10px;">
                    Total: <strong>${total}</strong> · Échantillon: <strong>${sampled}</strong>
                </div>
                <div style="display:flex;gap:8px;flex-wrap:wrap;">${thumbs}</div>
            </div>
        `;
    }).join('');
}


function _renderSingleManifoldTuning(items, canvasId, tbodyId, chartKey, barColor) {
    if (!items || items.length === 0) return;
    const tbody = document.getElementById(tbodyId);
    if (tbody) {
        tbody.innerHTML = items.map(it => `
            <tr style="${it.is_best ? 'background:rgba(16,185,129,0.08);font-weight:700;' : ''}">
                <td><strong>${it.label}</strong></td>
                <td style="color:var(--primary);font-weight:600;">${it.trustworthiness}</td>
                <td>${it.knn_accuracy}%</td>
                <td>${it.is_best ? '<span style="color:#10b981;font-weight:700;">🏆 Best</span>' : '—'}</td>
            </tr>
        `).join('');
    }
    const ctx = document.getElementById(canvasId);
    if (ctx && typeof Chart !== 'undefined') {
        if (AppState.charts[chartKey]) AppState.charts[chartKey].destroy();
        AppState.charts[chartKey] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: items.map(i => i.label),
                datasets: [
                    {
                        label: 'Trustworthiness (↑)',
                        data: items.map(i => i.trustworthiness),
                        backgroundColor: items.map(i => i.is_best ? '#10B981' : barColor),
                        borderRadius: 5,
                        yAxisID: 'y'
                    },
                    {
                        label: '5-NN Acc (%)',
                        data: items.map(i => i.knn_accuracy),
                        type: 'line',
                        borderColor: '#F59E0B',
                        backgroundColor: '#F59E0B',
                        borderWidth: 2,
                        tension: 0.2,
                        yAxisID: 'y1'
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { type: 'linear', position: 'left', min: 0, max: 1.0 },
                    y1: { type: 'linear', position: 'right', min: 0, max: 100, grid: { drawOnChartArea: false } }
                },
                plugins: { legend: { position: 'top', labels: { boxWidth: 10 } } }
            }
        });
    }
}

function renderManifoldTuning(mdsTuning, kpcaTuning, isomapTuning) {
    _renderSingleManifoldTuning(mdsTuning, 'mf-mds-tuning-canvas', 'mf-mds-tuning-tbody', 'mf_mds_tune', 'rgba(99, 102, 241, 0.75)');
    _renderSingleManifoldTuning(kpcaTuning, 'mf-kpca-tuning-canvas', 'mf-kpca-tuning-tbody', 'mf_kpca_tune', 'rgba(56, 189, 248, 0.75)');
    _renderSingleManifoldTuning(isomapTuning, 'mf-isomap-tuning-canvas', 'mf-isomap-tuning-tbody', 'mf_iso_tune', 'rgba(16, 185, 129, 0.75)');
}

function renderAnomalyOcsvmTuning(tuningList) {
    const tbody = document.getElementById('anom-ocsvm-tuning-tbody');
    const canvas = document.getElementById('anom-ocsvm-tuning-canvas');
    const items = Array.isArray(tuningList) ? tuningList : [];

    if (tbody) {
        if (items.length === 0) {
            tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:16px;">Aucune donnée de tuning OCSVM pour ce run.</td></tr>';
        } else {
            tbody.innerHTML = items.map(item => `
                <tr style="${item.is_best ? 'background:rgba(16,185,129,0.08);' : ''}">
                    <td><strong>${item.label}</strong></td>
                    <td>${item.outliers_count.toLocaleString()} (${item.outliers_pct}%)</td>
                    <td style="color:var(--primary);font-weight:bold;">${(item.mean_jaccard * 100).toFixed(1)}%</td>
                    <td>${item.exec_time_sec}s</td>
                    <td>${item.is_best ? '<span style="color:#10b981;font-weight:bold;">🏆 Best</span>' : '—'}</td>
                </tr>
            `).join('');
        }
    }

    if (canvas && items.length > 0) {
        if (AppState.charts.anom_ocsvm_tune) AppState.charts.anom_ocsvm_tune.destroy();
        AppState.charts.anom_ocsvm_tune = new Chart(canvas.getContext('2d'), {
            type: 'bar',
            data: {
                labels: items.map(i => i.label),
                datasets: [{
                    label: 'Concordance Jaccard Moyenne (%)',
                    data: items.map(i => +(i.mean_jaccard * 100).toFixed(2)),
                    backgroundColor: items.map(i => i.is_best ? '#10b981' : 'rgba(99, 102, 241, 0.72)'),
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: { y: { beginAtZero: true, max: 100 } },
                plugins: { legend: { position: 'top', labels: { boxWidth: 12 } } }
            }
        });
    }
}
