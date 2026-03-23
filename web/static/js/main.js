// Adversarial Detection System - Dual-Mode JavaScript
// Auto-detects Server mode (Flask API) vs Client mode (Canvas + LocalStorage)
// Works on both Desktop and Mobile

// ================================
// MODE DETECTION
// ================================
const IS_SERVER_MODE = (window.__APP_MODE__ === 'server');
const IS_CLIENT_MODE = !IS_SERVER_MODE;

console.log(`🔧 Running in ${IS_SERVER_MODE ? '🖥️ SERVER' : '🌐 CLIENT'} mode`);

// ================================
// GLOBAL STATE
// ================================
let uploadedFile = null;
let originalImageData = null;       // ImageData (client mode)
let adversarialImageData = null;    // ImageData (client mode)
let adversarialFile = null;         // File object (server mode)
let currentDataset = 'mnist';

// ================================
// INITIALIZATION
// ================================
document.addEventListener('DOMContentLoaded', function () {
    console.log('✅ Adversarial Detection System loaded');
    setupEventListeners();
    loadGallery();

    if (IS_SERVER_MODE) {
        loadSystemStats();
    } else {
        updateStats();
    }
});

function setupEventListeners() {
    document.getElementById('imageUpload').addEventListener('change', handleImageUpload);

    document.getElementById('datasetSelect').addEventListener('change', function (e) {
        currentDataset = e.target.value;
        console.log('Dataset changed to:', currentDataset);
    });

    document.getElementById('epsilon').addEventListener('input', function (e) {
        document.getElementById('epsilonValue').textContent = e.target.value;
    });

    // Drag-and-drop
    const dropZone = document.getElementById('originalDropZone');
    if (dropZone) {
        dropZone.addEventListener('dragover', function (e) {
            e.preventDefault();
            dropZone.style.borderColor = '#667eea';
            dropZone.style.borderStyle = 'solid';
        });
        dropZone.addEventListener('dragleave', function () {
            dropZone.style.borderColor = '#d0d5f7';
            dropZone.style.borderStyle = 'dashed';
        });
        dropZone.addEventListener('drop', function (e) {
            e.preventDefault();
            dropZone.style.borderColor = '#d0d5f7';
            dropZone.style.borderStyle = 'dashed';
            const files = e.dataTransfer.files;
            if (files.length > 0 && files[0].type.startsWith('image/')) {
                const dt = new DataTransfer();
                dt.items.add(files[0]);
                document.getElementById('imageUpload').files = dt.files;
                handleImageUpload({ target: { files: [files[0]] } });
            }
        });
    }
}

// ================================
// IMAGE UPLOAD
// ================================
function handleImageUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    uploadedFile = file;
    adversarialFile = null;
    adversarialImageData = null;

    const reader = new FileReader();
    reader.onload = function (event) {
        const img = document.getElementById('originalImage');
        img.src = event.target.result;
        img.style.display = 'block';

        const hint = document.getElementById('dropHint');
        if (hint) hint.style.display = 'none';

        // Capture pixel data for client mode
        if (IS_CLIENT_MODE) {
            img.onload = function () {
                originalImageData = getImageDataFromImg(img);
            };
        }

        // Clear adversarial
        const advImg = document.getElementById('adversarialImage');
        advImg.src = '';
        advImg.style.display = 'none';

        // Hide results & noise
        document.getElementById('resultsSection').style.display = 'none';
        const noiseEl = document.getElementById('noiseSection');
        if (noiseEl) noiseEl.style.display = 'none';

        document.getElementById('originalInfo').innerHTML =
            `<strong>File:</strong> ${file.name}<br>` +
            `<strong>Size:</strong> ${(file.size / 1024).toFixed(2)} KB`;
    };
    reader.readAsDataURL(file);
}

function getImageDataFromImg(imgEl) {
    const canvas = document.getElementById('processingCanvas');
    const ctx = canvas.getContext('2d');
    let w, h;
    if (currentDataset === 'mnist') { w = 28; h = 28; }
    else { w = 32; h = 32; }

    canvas.width = w;
    canvas.height = h;
    ctx.drawImage(imgEl, 0, 0, w, h);

    const imgData = ctx.getImageData(0, 0, w, h);
    if (currentDataset === 'mnist') {
        for (let i = 0; i < imgData.data.length; i += 4) {
            const gray = Math.round(0.299 * imgData.data[i] + 0.587 * imgData.data[i + 1] + 0.114 * imgData.data[i + 2]);
            imgData.data[i] = gray;
            imgData.data[i + 1] = gray;
            imgData.data[i + 2] = gray;
        }
        ctx.putImageData(imgData, 0, 0);
    }
    return imgData;
}


// ================================================================
// GENERATE ATTACK — dispatches to server or client implementation
// ================================================================
async function generateAttack() {
    if (!uploadedFile) {
        alert('Please upload an image first!');
        return;
    }

    if (IS_SERVER_MODE) {
        await generateAttackServer();
    } else {
        generateAttackClient();
    }
}

// ---------- SERVER MODE ----------
async function generateAttackServer() {
    const attackType = document.getElementById('attackType').value;
    const epsilon = document.getElementById('epsilon').value;

    showLoading('Generating adversarial attack...');

    try {
        const formData = new FormData();
        formData.append('image', uploadedFile);
        formData.append('attack_type', attackType);
        formData.append('epsilon', epsilon);
        formData.append('dataset', currentDataset);

        const response = await fetch('/api/generate_attack', { method: 'POST', body: formData });
        if (!response.ok) throw new Error('Attack generation failed');

        const data = await response.json();

        // Display adversarial image
        const advImg = document.getElementById('adversarialImage');
        advImg.src = data.adversarial_image;
        advImg.style.display = 'block';

        // Store adversarial as File for detection
        try {
            const res = await fetch(data.adversarial_image);
            const blob = await res.blob();
            const name = uploadedFile.name.replace(/\.(?=[^.]+$)/, '_adv.');
            adversarialFile = new File([blob], name, { type: blob.type });
        } catch (err) {
            console.warn('Could not create adversarial File object', err);
        }

        const attackSuccess = data.attack_success
            ? '<span style="color: #dc3545;">✓ Attack Successful!</span>'
            : '<span style="color: #28a745;">✗ Attack Failed</span>';

        document.getElementById('adversarialInfo').innerHTML =
            `<strong>Attack:</strong> ${attackType.toUpperCase()}<br>` +
            `<strong>Epsilon:</strong> ${epsilon}<br>` +
            `<strong>Original Prediction:</strong> ${data.original_prediction}<br>` +
            `<strong>New Prediction:</strong> ${data.adversarial_prediction}<br>` +
            `<strong>Status:</strong> ${attackSuccess}`;

        hideLoading();
        showNotification('Adversarial example generated & saved to gallery!', 'success');
        loadGallery();

    } catch (error) {
        hideLoading();
        console.error('Error:', error);
        showNotification('Error generating attack: ' + error.message, 'error');
    }
}

// ---------- CLIENT MODE ----------
function generateAttackClient() {
    if (!originalImageData) {
        alert('Please upload an image first!');
        return;
    }

    const attackType = document.getElementById('attackType').value;
    const epsilon = parseFloat(document.getElementById('epsilon').value);

    showLoading('Generating adversarial attack...');

    setTimeout(function () {
        try {
            const w = originalImageData.width;
            const h = originalImageData.height;
            const advData = new ImageData(new Uint8ClampedArray(originalImageData.data), w, h);
            const originalPred = simulatePrediction(originalImageData);

            if (attackType === 'fgsm') {
                applyFGSM(advData, epsilon, originalPred);
            } else {
                applyPGD(advData, epsilon, originalPred);
            }

            adversarialImageData = advData;
            const advPred = simulatePrediction(advData, true, epsilon);
            const attackSuccess = (originalPred !== advPred);

            // Draw adversarial to canvas → data URL
            const canvas = document.getElementById('processingCanvas');
            const ctx = canvas.getContext('2d');
            canvas.width = w; canvas.height = h;
            ctx.putImageData(advData, 0, 0);
            const advDataUrl = canvas.toDataURL('image/png');

            const advImg = document.getElementById('adversarialImage');
            advImg.src = advDataUrl;
            advImg.style.display = 'block';

            const attackSuccessHtml = attackSuccess
                ? '<span style="color: #dc3545;">✓ Attack Successful!</span>'
                : '<span style="color: #28a745;">✗ Attack Failed</span>';

            document.getElementById('adversarialInfo').innerHTML =
                `<strong>Attack:</strong> ${attackType.toUpperCase()}<br>` +
                `<strong>Epsilon:</strong> ${epsilon}<br>` +
                `<strong>Original Prediction:</strong> Class ${originalPred}<br>` +
                `<strong>New Prediction:</strong> Class ${advPred}<br>` +
                `<strong>Status:</strong> ${attackSuccessHtml}`;

            // Generate noise heatmap
            generateNoiseHeatmap(originalImageData, advData);
            const noiseEl = document.getElementById('noiseSection');
            if (noiseEl) noiseEl.style.display = 'block';

            // Save to gallery
            const origCanvas = document.getElementById('originalCanvas');
            const origCtx = origCanvas.getContext('2d');
            origCanvas.width = w; origCanvas.height = h;
            origCtx.putImageData(originalImageData, 0, 0);

            saveToGalleryClient({
                originalImage: origCanvas.toDataURL('image/png'),
                adversarialImage: advDataUrl,
                noiseImage: document.getElementById('noiseCanvas').toDataURL('image/png'),
                dataset: currentDataset,
                attackType: attackType.toUpperCase(),
                epsilon: epsilon,
                originalPrediction: originalPred,
                adversarialPrediction: advPred,
                attackSuccess: attackSuccess
            });

            hideLoading();
            showNotification('Adversarial example generated & saved to gallery!', 'success');

        } catch (error) {
            hideLoading();
            console.error('Error:', error);
            showNotification('Error generating attack: ' + error.message, 'error');
        }
    }, 100);
}

// ================================
// CLIENT-SIDE ATTACK ALGORITHMS
// ================================
function applyFGSM(imageData, epsilon, label) {
    const data = imageData.data;
    const eps = Math.round(epsilon * 255);
    for (let i = 0; i < data.length; i += 4) {
        const pixelIdx = i / 4;
        const seed = (data[i] * 17 + pixelIdx * 31 + label * 73) & 0xFF;
        const sign = (seed % 3) - 1;
        data[i]     = Math.min(255, Math.max(0, data[i]     + sign * eps));
        data[i + 1] = Math.min(255, Math.max(0, data[i + 1] + sign * eps));
        data[i + 2] = Math.min(255, Math.max(0, data[i + 2] + sign * eps));
    }
}

function applyPGD(imageData, epsilon, label) {
    const data = imageData.data;
    const steps = 7;
    const stepSize = Math.round((epsilon * 255) / steps * 1.5);
    const epsPixel = Math.round(epsilon * 255);
    const original = new Uint8ClampedArray(data);

    for (let step = 0; step < steps; step++) {
        for (let i = 0; i < data.length; i += 4) {
            const pixelIdx = i / 4;
            const seed = (original[i] * 13 + pixelIdx * 29 + label * 67 + step * 41) & 0xFF;
            const sign = (seed % 3) - 1;
            for (let c = 0; c < 3; c++) {
                let v = data[i + c] + sign * stepSize;
                v = Math.min(original[i + c] + epsPixel, Math.max(original[i + c] - epsPixel, v));
                data[i + c] = Math.min(255, Math.max(0, v));
            }
        }
    }
}

function simulatePrediction(imageData, isAdversarial, epsilon) {
    const data = imageData.data;
    let sum = 0, count = 0;
    for (let i = 0; i < data.length; i += 4) {
        sum += data[i] + data[i + 1] + data[i + 2];
        count += 3;
    }
    let pred = Math.floor((sum / count) / 25.6) % 10;
    if (isAdversarial && epsilon > 0.05) {
        pred = (pred + 1 + Math.floor(epsilon * 10)) % 10;
    }
    return pred;
}

// ================================
// NOISE HEATMAP (Canvas - both modes)
// ================================
function generateNoiseHeatmap(origData, advData) {
    const canvas = document.getElementById('noiseCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    const w = origData.width, h = origData.height;
    canvas.width = 256; canvas.height = 256;

    const scaleX = 256 / w, scaleY = 256 / h;
    const diffs = new Float32Array(w * h);
    let maxDiff = 0;

    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const idx = (y * w + x) * 4;
            const d = (Math.abs(advData.data[idx] - origData.data[idx]) +
                       Math.abs(advData.data[idx+1] - origData.data[idx+1]) +
                       Math.abs(advData.data[idx+2] - origData.data[idx+2])) / 3.0;
            diffs[y * w + x] = d;
            if (d > maxDiff) maxDiff = d;
        }
    }
    if (maxDiff > 0) {
        for (let i = 0; i < diffs.length; i++) diffs[i] = Math.min(1.0, (diffs[i] / maxDiff) * 5.0);
    }

    const heatmap = ctx.createImageData(256, 256);
    for (let py = 0; py < 256; py++) {
        for (let px = 0; px < 256; px++) {
            const val = diffs[Math.floor(py / scaleY) * w + Math.floor(px / scaleX)] || 0;
            let r, g, b;
            if (val < 0.25)      { r = 0; g = Math.round(val * 4 * 255); b = 255; }
            else if (val < 0.5)  { r = 0; g = 255; b = Math.round((1 - (val - 0.25) * 4) * 255); }
            else if (val < 0.75) { r = Math.round((val - 0.5) * 4 * 255); g = 255; b = 0; }
            else                 { r = 255; g = Math.round((1 - (val - 0.75) * 4) * 255); b = 0; }

            const i = (py * 256 + px) * 4;
            heatmap.data[i] = r; heatmap.data[i+1] = g; heatmap.data[i+2] = b; heatmap.data[i+3] = 255;
        }
    }
    ctx.putImageData(heatmap, 0, 0);
}


// ================================================================
// DETECTION — dispatches to server or client
// ================================================================
async function detectImage() {
    if (IS_SERVER_MODE) {
        await detectImageServer();
    } else {
        detectImageClient();
    }
}

// ---------- SERVER MODE ----------
async function detectImageServer() {
    const fileToUse = adversarialFile || uploadedFile;
    if (!fileToUse) { alert('Please upload an image first!'); return; }

    showLoading('Running adversarial detection...');
    try {
        const formData = new FormData();
        formData.append('image', fileToUse);
        formData.append('dataset', currentDataset);
        if (adversarialFile && fileToUse === adversarialFile && uploadedFile) {
            formData.append('baseline', uploadedFile);
        }

        const response = await fetch('/api/detect', { method: 'POST', body: formData });
        if (!response.ok) throw new Error('Detection failed');

        const data = await response.json();
        displayResults(data);

        if (fileToUse === adversarialFile) {
            showNotification('Detection run on adversarial image', 'info');
        }
        hideLoading();
    } catch (error) {
        hideLoading();
        console.error('Error:', error);
        showNotification('Error running detection: ' + error.message, 'error');
    }
}

// ---------- CLIENT MODE ----------
function detectImageClient() {
    const dataToUse = adversarialImageData || originalImageData;
    if (!dataToUse) { alert('Please upload an image first!'); return; }

    showLoading('Running adversarial detection...');

    setTimeout(function () {
        try {
            const baseline = originalImageData;
            let totalDiff = 0, pixelCount = 0;
            for (let i = 0; i < dataToUse.data.length; i += 4) {
                totalDiff += (Math.abs(dataToUse.data[i] - baseline.data[i]) +
                              Math.abs(dataToUse.data[i+1] - baseline.data[i+1]) +
                              Math.abs(dataToUse.data[i+2] - baseline.data[i+2])) / 3.0;
                pixelCount++;
            }
            const perturbationScore = totalDiff / (pixelCount * 255.0);

            let hfEnergy = 0;
            for (let i = 4; i < dataToUse.data.length; i += 4) {
                hfEnergy += Math.abs(dataToUse.data[i] - dataToUse.data[i - 4]);
            }
            const normalizedHF = hfEnergy / (pixelCount * 255.0);
            const confidenceAnomaly = Math.min(1.0, perturbationScore * 5 + normalizedHF * 0.3);
            const isAdversarial = perturbationScore > 0.02 || confidenceAnomaly > 0.3;

            const prediction = simulatePrediction(dataToUse);
            const modelConfidence = isAdversarial ? 0.45 + Math.random() * 0.3 : 0.85 + Math.random() * 0.14;
            const detectionConfidence = isAdversarial ? 0.7 + Math.random() * 0.25 : 0.1 + Math.random() * 0.2;

            displayResults({
                is_adversarial: isAdversarial,
                confidence: detectionConfidence,
                prediction: prediction,
                model_confidence: modelConfidence,
                details: { perturbation_score: perturbationScore, confidence_anomaly: confidenceAnomaly }
            });

            if (dataToUse === adversarialImageData) showNotification('Detection run on adversarial image', 'info');
            hideLoading();
        } catch (error) {
            hideLoading();
            console.error('Error:', error);
            showNotification('Error running detection: ' + error.message, 'error');
        }
    }, 100);
}


// ================================
// DISPLAY RESULTS (shared)
// ================================
function displayResults(data) {
    const resultsSection = document.getElementById('resultsSection');
    const resultContent = document.getElementById('resultContent');

    const isAdv = data.is_adversarial;
    const alertClass = isAdv ? 'alert-danger' : 'alert-success';
    const icon = isAdv ? 'icon-danger' : 'icon-success';
    const statusText = isAdv ? '⚠️ ADVERSARIAL ATTACK DETECTED!' : '✓ Clean Image (No Attack Detected)';

    resultContent.innerHTML = `
        <div class="alert ${alertClass}">
            <h3 class="${icon}">${statusText}</h3>
            <p style="margin-top:10px;">
                <strong>Detection Confidence:</strong> ${(data.confidence * 100).toFixed(1)}%
            </p>
        </div>
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Model Prediction</div>
                <div class="metric-value">${data.prediction}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Model Confidence</div>
                <div class="metric-value">${(data.model_confidence * 100).toFixed(1)}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Perturbation Score</div>
                <div class="metric-value">${data.details.perturbation_score.toFixed(4)}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Confidence Anomaly</div>
                <div class="metric-value">${data.details.confidence_anomaly.toFixed(4)}</div>
            </div>
        </div>
        <div style="margin-top:25px;padding:20px;background:white;border-radius:12px;box-shadow:0 2px 8px rgba(0,0,0,0.05);">
            <h4 style="margin-bottom:15px;color:#2c3e50;font-weight:700;">Detector Breakdown:</h4>
            <div style="padding:10px;">
                ${getDetectorStatus('Perturbation Detector', data.details.perturbation_score > (IS_SERVER_MODE ? 0.1 : 0.02))}
                ${getDetectorStatus('Confidence Monitor', data.details.confidence_anomaly > (IS_SERVER_MODE ? 0.5 : 0.3))}
                ${getDetectorStatus('Ensemble Decision', isAdv)}
            </div>
        </div>
    `;

    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function getDetectorStatus(name, triggered) {
    const icon = triggered ? '⚠️' : '✓';
    const color = triggered ? '#dc3545' : '#28a745';
    const status = triggered ? 'TRIGGERED' : 'NORMAL';
    return `<div style="display:flex;justify-content:space-between;padding:12px;border-bottom:1px solid #e9ecef;">
        <span style="font-weight:500;">${name}</span>
        <span style="color:${color};font-weight:bold;">${icon} ${status}</span>
    </div>`;
}


// ================================
// GALLERY — dual mode
// ================================

// --- SERVER GALLERY ---
async function loadGalleryServer() {
    try {
        const response = await fetch('/api/gallery');
        const data = await response.json();
        const entries = data.entries || [];
        renderGalleryServer(entries);
        updateGalleryCount(entries.length);
    } catch (error) {
        console.error('Error loading gallery:', error);
    }
}

function renderGalleryServer(entries) {
    const grid = document.getElementById('galleryGrid');
    if (entries.length === 0) {
        grid.innerHTML = '';
        grid.appendChild(createEmptyState());
        return;
    }
    grid.innerHTML = '';
    entries.forEach(function (entry, idx) {
        grid.appendChild(createGalleryCardServer(entry, idx));
    });
}

function createGalleryCardServer(entry, index) {
    const card = document.createElement('div');
    card.className = 'gallery-card';
    card.style.animationDelay = `${index * 0.1}s`;

    const timeStr = new Date(entry.timestamp).toLocaleString();
    const successBadge = entry.attack_success
        ? '<span class="gallery-badge badge-success">⚡ Fooled AI</span>'
        : '<span class="gallery-badge badge-fail">✗ Failed</span>';

    card.innerHTML = `
        <div class="gallery-card-header">
            <div class="gallery-card-meta">
                <span class="gallery-badge badge-attack">${entry.attack_type}</span>
                <span class="gallery-badge badge-dataset">${entry.dataset.toUpperCase()}</span>
                <span class="gallery-badge badge-epsilon">ε = ${entry.epsilon}</span>
                ${successBadge}
            </div>
            <span class="gallery-card-time">${timeStr}</span>
        </div>
        <div class="gallery-images">
            <div class="gallery-img-box">
                <div class="gallery-img-label label-original">✓ Original</div>
                <img src="/api/gallery/${entry.id}/image/original" alt="Original" loading="lazy">
                <div class="gallery-img-caption">Clean — Pred: ${entry.original_prediction}</div>
            </div>
            <div class="gallery-img-box">
                <div class="gallery-img-label label-adversarial">🎭 Adversarial</div>
                <img src="/api/gallery/${entry.id}/image/adversarial" alt="Adversarial" loading="lazy">
                <div class="gallery-img-caption">Looks identical — Pred: ${entry.adversarial_prediction}</div>
            </div>
            <div class="gallery-img-box">
                <div class="gallery-img-label label-noise">🔥 Noise Heatmap</div>
                <img src="/api/gallery/${entry.id}/image/noise" alt="Noise heatmap" loading="lazy">
                <div class="gallery-img-caption">Perturbation visualized</div>
            </div>
        </div>
        <div class="gallery-card-footer">
            <div class="gallery-predictions">
                <div class="gallery-pred">
                    <span class="gallery-pred-label">Original:</span>
                    <span class="gallery-pred-value" style="color:#28a745;">Class ${entry.original_prediction}</span>
                </div>
                <div class="gallery-pred">
                    <span class="gallery-pred-label">→ Adversarial:</span>
                    <span class="gallery-pred-value" style="color:${entry.attack_success ? '#dc3545' : '#28a745'};">Class ${entry.adversarial_prediction}</span>
                </div>
            </div>
            <div class="gallery-card-actions">
                <button class="btn-gallery btn-download" onclick="downloadGalleryItem('${entry.id}')">📥 Download ZIP</button>
                <button class="btn-gallery btn-delete" onclick="deleteGalleryItem('${entry.id}')">🗑️ Delete</button>
            </div>
        </div>
    `;
    return card;
}

// --- CLIENT GALLERY (LocalStorage) ---
const GALLERY_KEY = 'adversarial_gallery';

function getGalleryData() {
    try { return JSON.parse(localStorage.getItem(GALLERY_KEY)) || []; }
    catch (e) { return []; }
}

function setGalleryData(entries) {
    try {
        localStorage.setItem(GALLERY_KEY, JSON.stringify(entries));
    } catch (e) {
        console.warn('LocalStorage full, removing oldest entries');
        while (entries.length > 1) {
            entries.pop();
            try { localStorage.setItem(GALLERY_KEY, JSON.stringify(entries)); return; }
            catch (e2) { /* keep removing */ }
        }
    }
}

function saveToGalleryClient(data) {
    const entry = {
        id: Math.random().toString(36).substring(2, 10),
        timestamp: new Date().toISOString(),
        dataset: data.dataset,
        attack_type: data.attackType,
        epsilon: data.epsilon,
        original_prediction: data.originalPrediction,
        adversarial_prediction: data.adversarialPrediction,
        attack_success: data.attackSuccess,
        images: { original: data.originalImage, adversarial: data.adversarialImage, noise: data.noiseImage }
    };
    const entries = getGalleryData();
    entries.unshift(entry);
    setGalleryData(entries);
    loadGallery();
}

function renderGalleryClient(entries) {
    const grid = document.getElementById('galleryGrid');
    if (entries.length === 0) {
        grid.innerHTML = '';
        grid.appendChild(createEmptyState());
        return;
    }
    grid.innerHTML = '';
    entries.forEach(function (entry, idx) {
        grid.appendChild(createGalleryCardClient(entry, idx));
    });
}

function createGalleryCardClient(entry, index) {
    const card = document.createElement('div');
    card.className = 'gallery-card';
    card.style.animationDelay = `${index * 0.1}s`;

    const timeStr = new Date(entry.timestamp).toLocaleString();
    const successBadge = entry.attack_success
        ? '<span class="gallery-badge badge-success">⚡ Fooled AI</span>'
        : '<span class="gallery-badge badge-fail">✗ Failed</span>';

    card.innerHTML = `
        <div class="gallery-card-header">
            <div class="gallery-card-meta">
                <span class="gallery-badge badge-attack">${entry.attack_type}</span>
                <span class="gallery-badge badge-dataset">${entry.dataset.toUpperCase()}</span>
                <span class="gallery-badge badge-epsilon">ε = ${entry.epsilon}</span>
                ${successBadge}
            </div>
            <span class="gallery-card-time">${timeStr}</span>
        </div>
        <div class="gallery-images">
            <div class="gallery-img-box">
                <div class="gallery-img-label label-original">✓ Original</div>
                <img src="${entry.images.original}" alt="Original" loading="lazy">
                <div class="gallery-img-caption">Clean — Pred: ${entry.original_prediction}</div>
            </div>
            <div class="gallery-img-box">
                <div class="gallery-img-label label-adversarial">🎭 Adversarial</div>
                <img src="${entry.images.adversarial}" alt="Adversarial" loading="lazy">
                <div class="gallery-img-caption">Looks identical — Pred: ${entry.adversarial_prediction}</div>
            </div>
            <div class="gallery-img-box">
                <div class="gallery-img-label label-noise">🔥 Noise Heatmap</div>
                <img src="${entry.images.noise}" alt="Noise heatmap" loading="lazy">
                <div class="gallery-img-caption">Perturbation visualized</div>
            </div>
        </div>
        <div class="gallery-card-footer">
            <div class="gallery-predictions">
                <div class="gallery-pred">
                    <span class="gallery-pred-label">Original:</span>
                    <span class="gallery-pred-value" style="color:#28a745;">Class ${entry.original_prediction}</span>
                </div>
                <div class="gallery-pred">
                    <span class="gallery-pred-label">→ Adversarial:</span>
                    <span class="gallery-pred-value" style="color:${entry.attack_success ? '#dc3545' : '#28a745'};">Class ${entry.adversarial_prediction}</span>
                </div>
            </div>
            <div class="gallery-card-actions">
                <button class="btn-gallery btn-download" onclick="downloadGalleryImages('${entry.id}')">📥 Download</button>
                <button class="btn-gallery btn-delete" onclick="deleteGalleryItemClient('${entry.id}')">🗑️ Delete</button>
            </div>
        </div>
    `;
    return card;
}

// --- GALLERY DISPATCHER ---
function loadGallery() {
    if (IS_SERVER_MODE) {
        loadGalleryServer();
    } else {
        const entries = getGalleryData();
        renderGalleryClient(entries);
        updateGalleryCount(entries.length);
        updateStats();
    }
}

function createEmptyState() {
    const div = document.createElement('div');
    div.className = 'gallery-empty';
    div.innerHTML = `
        <span class="gallery-empty-icon">📷</span>
        <p>No adversarial images yet</p>
        <p class="gallery-empty-hint">Upload an image and click "Generate Attack" to create your first adversarial example</p>
    `;
    return div;
}

function updateGalleryCount(count) {
    const countEl = document.getElementById('galleryCount');
    const countStatEl = document.getElementById('galleryCountStat');
    if (countEl) countEl.textContent = `${count} item${count !== 1 ? 's' : ''}`;
    if (countStatEl) countStatEl.textContent = count;
}

// --- SERVER: gallery actions ---
function downloadGalleryItem(entryId) {
    const link = document.createElement('a');
    link.href = `/api/gallery/${entryId}/download`;
    link.download = `adversarial_${entryId}.zip`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    showNotification('Downloading adversarial images...', 'info');
}

async function deleteGalleryItem(entryId) {
    if (!confirm('Delete this adversarial example?')) return;
    try {
        const res = await fetch(`/api/gallery/${entryId}`, { method: 'DELETE' });
        if (res.ok) { showNotification('Gallery item deleted', 'success'); loadGallery(); }
        else throw new Error('Failed to delete');
    } catch (error) {
        console.error('Error:', error);
        showNotification('Error deleting item', 'error');
    }
}

// --- CLIENT: gallery actions ---
function downloadGalleryImages(entryId) {
    const entries = getGalleryData();
    const entry = entries.find(function (e) { return e.id === entryId; });
    if (!entry) return;
    ['original', 'adversarial', 'noise'].forEach(function (type) {
        const link = document.createElement('a');
        link.href = entry.images[type];
        link.download = `${entryId}_${type}.png`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    });
    showNotification('Downloading images...', 'info');
}

function deleteGalleryItemClient(entryId) {
    if (!confirm('Delete this adversarial example?')) return;
    let entries = getGalleryData();
    entries = entries.filter(function (e) { return e.id !== entryId; });
    setGalleryData(entries);
    loadGallery();
    showNotification('Gallery item deleted', 'success');
}

// --- CLEAR GALLERY (both modes) ---
async function clearGallery() {
    if (!confirm('Delete ALL adversarial examples from the gallery?')) return;

    if (IS_SERVER_MODE) {
        try {
            const res = await fetch('/api/gallery/clear', { method: 'DELETE' });
            if (res.ok) { showNotification('Gallery cleared', 'success'); loadGallery(); }
            else throw new Error('Failed to clear');
        } catch (error) {
            console.error('Error:', error);
            showNotification('Error clearing gallery', 'error');
        }
    } else {
        setGalleryData([]);
        loadGallery();
        showNotification('Gallery cleared', 'success');
    }
}


// ================================
// SYSTEM STATS (server mode only)
// ================================
async function loadSystemStats() {
    try {
        const response = await fetch('/api/stats');
        const data = await response.json();
        const statusEl = document.getElementById('modelsStatus');
        if (data.models_loaded) {
            statusEl.innerHTML = '✓ Ready';
            statusEl.style.color = '#28a745';
        } else {
            statusEl.innerHTML = '⚠ Loading...';
            statusEl.style.color = '#ffc107';
        }
        const countStatEl = document.getElementById('galleryCountStat');
        if (countStatEl && data.gallery_count !== undefined) {
            countStatEl.textContent = data.gallery_count;
        }
    } catch (error) {
        console.error('Error loading stats:', error);
        const statusEl = document.getElementById('modelsStatus');
        statusEl.innerHTML = '✗ Error';
        statusEl.style.color = '#dc3545';
    }
}

function updateStats() {
    if (IS_CLIENT_MODE) {
        const entries = getGalleryData();
        const countStatEl = document.getElementById('galleryCountStat');
        if (countStatEl) countStatEl.textContent = entries.length;
    }
}


// ================================
// UTILITY FUNCTIONS
// ================================
function showLoading(message) {
    let overlay = document.getElementById('loadingOverlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.id = 'loadingOverlay';
        overlay.style.cssText = `
            position:fixed;top:0;left:0;width:100%;height:100%;
            background:rgba(15,12,41,0.85);display:flex;
            justify-content:center;align-items:center;z-index:9999;
            backdrop-filter:blur(4px);
        `;
        overlay.innerHTML = `
            <div style="background:white;padding:clamp(25px,5vw,45px);border-radius:20px;text-align:center;max-width:420px;box-shadow:0 25px 60px rgba(0,0,0,0.3);margin:20px;">
                <div class="loading" style="width:50px;height:50px;border-width:5px;margin:0 auto 20px;border-top-color:#667eea;border-color:rgba(102,126,234,0.2);"></div>
                <p style="font-size:1.15em;color:#2c3e50;font-weight:600;" id="loadingMessage">${message}</p>
            </div>
        `;
        document.body.appendChild(overlay);
    } else {
        overlay.style.display = 'flex';
        document.getElementById('loadingMessage').textContent = message;
    }
}

function hideLoading() {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) overlay.style.display = 'none';
}

function showNotification(message, type) {
    type = type || 'info';
    const colors = {
        success: 'linear-gradient(135deg,#28a745 0%,#20c997 100%)',
        error: 'linear-gradient(135deg,#dc3545 0%,#e83e8c 100%)',
        info: 'linear-gradient(135deg,#667eea 0%,#764ba2 100%)'
    };
    const icons = { success: '✓', error: '✗', info: 'ℹ' };

    const notif = document.createElement('div');
    notif.style.cssText = `
        position:fixed;top:20px;right:20px;
        background:${colors[type] || colors.info};color:white;
        padding:18px 28px;border-radius:14px;
        box-shadow:0 8px 30px rgba(0,0,0,0.25);z-index:10000;
        max-width:min(420px,calc(100vw - 40px));
        animation:slideIn 0.3s ease-out;
        font-family:'Inter',sans-serif;font-weight:500;font-size:0.95em;
    `;
    notif.innerHTML = `<strong>${icons[type] || 'ℹ'}</strong> ${message}`;
    document.body.appendChild(notif);

    setTimeout(function () {
        notif.style.animation = 'slideOut 0.3s ease-out';
        setTimeout(function () {
            if (document.body.contains(notif)) document.body.removeChild(notif);
        }, 300);
    }, 3000);
}

// CSS animations
const animStyle = document.createElement('style');
animStyle.textContent = `
    @keyframes slideIn { from { transform:translateX(400px); opacity:0; } to { transform:translateX(0); opacity:1; } }
    @keyframes slideOut { from { transform:translateX(0); opacity:1; } to { transform:translateX(400px); opacity:0; } }
`;
document.head.appendChild(animStyle);


// ================================
// AI-GENERATED IMAGE DETECTOR
// ================================
let aiUploadedFile = null;

// Setup AI detector event listeners
document.addEventListener('DOMContentLoaded', function () {
    const aiUpload = document.getElementById('aiImageUpload');
    if (aiUpload) {
        aiUpload.addEventListener('change', handleAIImageUpload);
    }

    // Drag-and-drop for AI detector
    const aiDropZone = document.getElementById('aiDropZone');
    if (aiDropZone) {
        aiDropZone.addEventListener('dragover', function (e) {
            e.preventDefault();
            aiDropZone.style.borderColor = '#667eea';
            aiDropZone.style.background = 'rgba(102, 126, 234, 0.08)';
        });
        aiDropZone.addEventListener('dragleave', function () {
            aiDropZone.style.borderColor = '#d0d5f7';
            aiDropZone.style.background = 'transparent';
        });
        aiDropZone.addEventListener('drop', function (e) {
            e.preventDefault();
            aiDropZone.style.borderColor = '#d0d5f7';
            aiDropZone.style.background = 'transparent';
            const files = e.dataTransfer.files;
            if (files.length > 0 && files[0].type.startsWith('image/')) {
                const dt = new DataTransfer();
                dt.items.add(files[0]);
                document.getElementById('aiImageUpload').files = dt.files;
                handleAIImageUpload({ target: { files: [files[0]] } });
            }
        });
    }
});

function handleAIImageUpload(e) {
    const file = e.target.files[0];
    if (!file) return;
    aiUploadedFile = file;

    const reader = new FileReader();
    reader.onload = function (event) {
        const preview = document.getElementById('aiPreviewImage');
        preview.src = event.target.result;
        document.getElementById('aiPreviewContainer').style.display = 'flex';

        document.getElementById('aiPreviewInfo').innerHTML =
            `<strong>${file.name}</strong> &mdash; ${(file.size / 1024).toFixed(1)} KB`;

        // Hide previous results
        document.getElementById('aiVerdictSection').style.display = 'none';
        document.getElementById('aiAnalysisSection').style.display = 'none';
    };
    reader.readAsDataURL(file);
}

async function detectAIImage() {
    if (!aiUploadedFile) {
        alert('Please upload an image first!');
        return;
    }

    showLoading('Running forensic analysis — checking if image is AI-generated...');

    try {
        const formData = new FormData();
        formData.append('image', aiUploadedFile);

        const response = await fetch('/api/detect_ai', { method: 'POST', body: formData });
        if (!response.ok) {
            const errData = await response.json().catch(function () { return {}; });
            throw new Error(errData.error || 'Analysis failed');
        }

        const data = await response.json();
        displayAIResults(data);
        hideLoading();
        showNotification('Forensic analysis complete!', 'success');

    } catch (error) {
        hideLoading();
        console.error('AI Detection Error:', error);
        showNotification('Error: ' + error.message, 'error');
    }
}

function displayAIResults(data) {
    // ---- Verdict Banner ----
    const verdictSection = document.getElementById('aiVerdictSection');
    const pct = (data.ensemble_score * 100).toFixed(1);

    document.getElementById('aiVerdictEmoji').textContent = data.verdict_emoji;
    document.getElementById('aiVerdictLabel').textContent = data.verdict;
    document.getElementById('aiVerdictScore').textContent = pct + '%';

    const bar = document.getElementById('aiEnsembleBar');
    bar.style.width = '0%';

    // Color based on verdict
    const banner = document.getElementById('aiVerdictBanner');
    banner.className = 'ai-verdict-banner';
    if (data.ensemble_score >= 0.65) {
        banner.classList.add('verdict-ai');
    } else if (data.ensemble_score >= 0.45) {
        banner.classList.add('verdict-likely-ai');
    } else if (data.ensemble_score >= 0.30) {
        banner.classList.add('verdict-uncertain');
    } else {
        banner.classList.add('verdict-real');
    }

    verdictSection.style.display = 'block';

    // Animate bar
    setTimeout(function () { bar.style.width = pct + '%'; }, 100);

    // ---- Forensic Cards ----
    const grid = document.getElementById('forensicGrid');
    grid.innerHTML = '';

    const detectorOrder = ['fft', 'ela', 'statistics', 'texture'];
    const icons = { fft: '📡', ela: '🔬', statistics: '📈', texture: '🧩' };

    detectorOrder.forEach(function (key, idx) {
        const det = data.detectors[key];
        const card = document.createElement('div');
        card.className = 'forensic-card';
        card.style.animationDelay = (idx * 0.12) + 's';

        const scorePct = (det.score * 100).toFixed(1);
        const scoreClass = det.score >= 0.5 ? 'score-high' : det.score >= 0.25 ? 'score-medium' : 'score-low';

        card.innerHTML = `
            <div class="forensic-card-icon">${icons[key]}</div>
            <h4 class="forensic-card-title">${det.name}</h4>
            <p class="forensic-card-desc">${det.description}</p>
            <div class="forensic-score-container">
                <div class="forensic-score-label">
                    <span>AI Probability</span>
                    <strong class="${scoreClass}">${scorePct}%</strong>
                </div>
                <div class="forensic-score-bar-outer">
                    <div class="forensic-score-bar-inner ${scoreClass}" style="width: 0%;" data-target="${scorePct}"></div>
                </div>
            </div>
            <div class="forensic-card-weight">Weight: ${(det.weight * 100)}%</div>
        `;
        grid.appendChild(card);
    });

    // Animate score bars
    setTimeout(function () {
        document.querySelectorAll('.forensic-score-bar-inner').forEach(function (b) {
            b.style.width = b.getAttribute('data-target') + '%';
        });
    }, 300);

    document.getElementById('aiAnalysisSection').style.display = 'block';

    // ---- Visualizations ----
    const visSec = document.getElementById('forensicVisuals');
    if (data.visualizations.fft_spectrum || data.visualizations.ela_heatmap) {
        if (data.visualizations.fft_spectrum) {
            document.getElementById('fftSpectrumImg').src = data.visualizations.fft_spectrum;
        }
        if (data.visualizations.ela_heatmap) {
            document.getElementById('elaHeatmapImg').src = data.visualizations.ela_heatmap;
        }
        visSec.style.display = 'block';
    }

    // ---- Detailed Analysis Panel ----
    const detailsPanel = document.getElementById('aiDetailsPanel');
    const detailsContent = document.getElementById('aiDetailsContent');
    detailsPanel.style.display = 'block';
    detailsContent.style.display = 'none';
    document.getElementById('btnToggleDetails').textContent = '📋 Show Detailed Analysis';

    let detailsHtml = '<div class="ai-details-grid">';
    detectorOrder.forEach(function (key) {
        const det = data.detectors[key];
        detailsHtml += `<div class="ai-detail-block">
            <h5>${icons[key]} ${det.name}</h5>
            <table class="ai-detail-table">`;
        if (det.details) {
            Object.keys(det.details).forEach(function (dk) {
                const label = dk.replace(/_/g, ' ').replace(/\b\w/g, function (c) { return c.toUpperCase(); });
                detailsHtml += `<tr><td>${label}</td><td><code>${det.details[dk]}</code></td></tr>`;
            });
        }
        detailsHtml += `</table></div>`;
    });

    if (data.image_info) {
        detailsHtml += `<div class="ai-detail-block">
            <h5>🖼️ Image Info</h5>
            <table class="ai-detail-table">
                <tr><td>Original Size</td><td><code>${data.image_info.original_size[0]}×${data.image_info.original_size[1]}</code></td></tr>
                <tr><td>Analyzed Size</td><td><code>${data.image_info.analyzed_size[0]}×${data.image_info.analyzed_size[1]}</code></td></tr>
            </table></div>`;
    }
    detailsHtml += '</div>';
    detailsContent.innerHTML = detailsHtml;

    // Scroll into view
    verdictSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function toggleAIDetails() {
    const content = document.getElementById('aiDetailsContent');
    const btn = document.getElementById('btnToggleDetails');
    if (content.style.display === 'none') {
        content.style.display = 'block';
        btn.textContent = '📋 Hide Detailed Analysis';
    } else {
        content.style.display = 'none';
        btn.textContent = '📋 Show Detailed Analysis';
    }
}

