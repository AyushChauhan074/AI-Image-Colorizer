// ---------------------------------------------------------------------------
// Configuration — backend URL auto-detects relative path or falls back to localhost
// ---------------------------------------------------------------------------
const API_BASE = window.location.port
    ? `${window.location.protocol}//${window.location.hostname}:${window.location.port}`
    : 'http://localhost:5500';

const MAX_FILE_SIZE_MB = 10;

// ---------------------------------------------------------------------------
// DOM Elements
// ---------------------------------------------------------------------------
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const fileInfo = document.getElementById('file-info');
const comparisonContainer = document.getElementById('comparison-container');
const sourceImage = document.getElementById('source-image');
const resultImage = document.getElementById('result-image');
const placeholderResult = document.getElementById('placeholder-result');
const colorizeBtn = document.getElementById('colorize-btn');
const loadingSpinner = document.getElementById('loading-spinner');
const downloadLink = document.getElementById('download-link');
const progressContainer = document.getElementById('progress-container');
const progressBar = document.getElementById('progress-bar');
const progressText = document.getElementById('progress-text');

let currentFile = null;

// ---------------------------------------------------------------------------
// Drag & Drop events
// ---------------------------------------------------------------------------
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('border-purple-500', 'bg-gray-700');
});

dropZone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dropZone.classList.remove('border-purple-500', 'bg-gray-700');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('border-purple-500', 'bg-gray-700');
    if (e.dataTransfer.files.length) {
        handleFile(e.dataTransfer.files[0]);
    }
});

dropZone.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFile(e.target.files[0]);
    }
});

// ---------------------------------------------------------------------------
// File handling with validation (#24)
// ---------------------------------------------------------------------------
function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file.');
        return;
    }

    // File size validation
    if (file.size > MAX_FILE_SIZE_MB * 1024 * 1024) {
        alert(`File is too large (${formatFileSize(file.size)}). Maximum size is ${MAX_FILE_SIZE_MB} MB.`);
        return;
    }

    currentFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        sourceImage.src = e.target.result;

        // Get image dimensions for info banner
        const tempImg = new Image();
        tempImg.onload = () => {
            const w = tempImg.naturalWidth;
            const h = tempImg.naturalHeight;
            let infoText = `${file.name} — ${w}×${h}px — ${formatFileSize(file.size)}`;

            // Warn if resolution is very high (model works at 256×256 internally)
            if (w > 2048 || h > 2048) {
                infoText += ' — ⚠ High resolution: output quality may be limited (model runs at 256×256)';
            }

            fileInfo.textContent = infoText;
            fileInfo.classList.remove('hidden');
        };
        tempImg.src = e.target.result;

        // Reset result
        resultImage.classList.add('hidden');
        placeholderResult.style.display = 'flex';
        downloadLink.classList.add('hidden');
        progressContainer.classList.add('hidden');
        progressBar.style.width = '0%';

        // Show comparison section
        comparisonContainer.classList.remove('hidden');
        comparisonContainer.classList.add('grid');
        colorizeBtn.classList.remove('hidden');
    };
    reader.readAsDataURL(file);
}

// ---------------------------------------------------------------------------
// Progress simulation (since fetch doesn't give upload progress easily)
// ---------------------------------------------------------------------------
function simulateProgress(abortSignal) {
    return new Promise((resolve) => {
        let progress = 0;
        const stages = [
            { target: 30, text: 'Uploading image...', speed: 80 },
            { target: 50, text: 'Preprocessing...', speed: 120 },
            { target: 85, text: 'Running AI model...', speed: 200 },
            { target: 95, text: 'Generating colors...', speed: 300 },
        ];
        let stageIdx = 0;

        const interval = setInterval(() => {
            if (abortSignal.done) {
                progressBar.style.width = '100%';
                progressText.textContent = 'Complete!';
                clearInterval(interval);
                resolve();
                return;
            }

            const stage = stages[stageIdx];
            if (!stage) { clearInterval(interval); resolve(); return; }

            progress += 1;
            if (progress >= stage.target) {
                stageIdx++;
            }
            progressBar.style.width = progress + '%';
            progressText.textContent = stage.text;
        }, stages[stageIdx]?.speed || 150);

        // Safety cleanup after 30s
        setTimeout(() => { clearInterval(interval); resolve(); }, 30000);
    });
}

// ---------------------------------------------------------------------------
// Colorize button
// ---------------------------------------------------------------------------
colorizeBtn.addEventListener('click', async () => {
    if (!currentFile) return;

    // Set loading state
    colorizeBtn.disabled = true;
    colorizeBtn.textContent = 'Colorizing...';
    loadingSpinner.classList.remove('hidden');
    resultImage.classList.add('opacity-50');
    progressContainer.classList.remove('hidden');
    progressBar.style.width = '0%';

    const formData = new FormData();
    formData.append('file', currentFile);

    const progressSignal = { done: false };
    simulateProgress(progressSignal);

    try {
        const response = await fetch(`${API_BASE}/colorize`, {
            method: 'POST',
            body: formData,
        });

        progressSignal.done = true;

        if (!response.ok) {
            let detail = response.statusText;
            try {
                const errBody = await response.json();
                detail = errBody.detail || detail;
            } catch (_) { /* ignore parse error */ }
            throw new Error(detail);
        }

        const blob = await response.blob();
        const url = URL.createObjectURL(blob);

        // Update UI with result
        resultImage.src = url;
        resultImage.classList.remove('hidden', 'opacity-50');
        placeholderResult.style.display = 'none';

        // Setup download
        downloadLink.href = url;
        downloadLink.download = `colorized_${currentFile.name.replace(/\.[^.]+$/, '')}.png`;
        downloadLink.classList.remove('hidden');

    } catch (error) {
        progressSignal.done = true;
        console.error(error);
        alert(`Failed to colorize image: ${error.message}\n\nMake sure the backend server is running.`);
    } finally {
        // Reset state
        colorizeBtn.disabled = false;
        colorizeBtn.textContent = 'Colorize Image';
        loadingSpinner.classList.add('hidden');
        // Hide progress after a short delay
        setTimeout(() => {
            progressContainer.classList.add('hidden');
        }, 1500);
    }
});
