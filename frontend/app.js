/**
 * Smart Resume Analyzer Agent — Frontend Logic
 * Features: Drag-and-drop upload, animated score gauge, results rendering,
 *           loading states, error handling, and re-analyze flow.
 */

'use strict';

// ── DOM References ────────────────────────────────────────────────
const form = document.getElementById('analysis-form');
const uploadZone = document.getElementById('upload-zone');
const resumeInput = document.getElementById('resume-input');
const browsBtn = document.getElementById('upload-browse-btn');
const fileDisplay = document.getElementById('file-selected-display');
const fileNameEl = document.getElementById('file-name-display');
const removeFileBtn = document.getElementById('file-remove-btn');
const jdInput = document.getElementById('jd-input');
const charCounter = document.getElementById('char-counter');
const analyzeBtn = document.getElementById('analyze-btn');
const btnText = analyzeBtn.querySelector('.btn-text');
const btnSpinner = analyzeBtn.querySelector('.btn-spinner');

const inputSection = document.getElementById('input-section');
const resultsSection = document.getElementById('results-section');
const errorBanner = document.getElementById('error-banner');
const errorMsg = document.getElementById('error-message');
const dismissBtn = document.getElementById('error-dismiss-btn');
const reanalyzeBtn = document.getElementById('reanalyze-btn');

// ── State ─────────────────────────────────────────────────────────
let selectedFile = null;

// ── File Upload Handling ──────────────────────────────────────────
browsBtn.addEventListener('click', () => resumeInput.click());
uploadZone.addEventListener('click', (e) => {
    if (e.target === uploadZone || e.target.classList.contains('upload-icon') ||
        e.target.classList.contains('upload-text') || e.target.classList.contains('upload-hint')) {
        resumeInput.click();
    }
});

resumeInput.addEventListener('change', () => {
    if (resumeInput.files.length > 0) setFile(resumeInput.files[0]);
});

// Drag and drop
uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type === 'application/pdf') {
        setFile(file);
    } else {
        showError('Please drop a valid PDF file.');
    }
});

function setFile(file) {
    if (file.size > 10 * 1024 * 1024) {
        showError('File is too large. Maximum size is 10MB.');
        return;
    }
    selectedFile = file;
    fileNameEl.textContent = file.name;
    fileDisplay.hidden = false;
    updateAnalyzeBtn();
}

removeFileBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    selectedFile = null;
    resumeInput.value = '';
    fileDisplay.hidden = true;
    updateAnalyzeBtn();
});

// ── JD Character Counter ──────────────────────────────────────────
jdInput.addEventListener('input', () => {
    const len = jdInput.value.length;
    charCounter.textContent = `${len.toLocaleString()} character${len !== 1 ? 's' : ''}`;
    updateAnalyzeBtn();
});

function updateAnalyzeBtn() {
    const ready = selectedFile !== null && jdInput.value.trim().length >= 50;
    analyzeBtn.disabled = !ready;
}

// ── Form Submit ───────────────────────────────────────────────────
form.addEventListener('submit', async (e) => {
    e.preventDefault();
    hideError();

    if (!selectedFile) return showError('Please upload a resume PDF.');
    if (jdInput.value.trim().length < 50) return showError('Please provide a more detailed job description (at least 50 characters).');

    setLoading(true);

    const formData = new FormData();
    formData.append('resume', selectedFile);
    formData.append('job_description', jdInput.value.trim());

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || `Server error (${response.status})`);
        }

        if (!data.success) {
            throw new Error(data.error_message || 'Analysis failed. Please try again.');
        }

        setLoading(false);
        renderResults(data);

    } catch (err) {
        setLoading(false);
        showError(err.message || 'Network error. Please check your connection and try again.');
    }
});

// ── Loading State ─────────────────────────────────────────────────
function setLoading(on) {
    analyzeBtn.disabled = on;
    btnText.hidden = on;
    btnSpinner.hidden = !on;
}

// ── Render Results ────────────────────────────────────────────────
function renderResults(data) {
    inputSection.hidden = true;
    errorBanner.hidden = true;
    resultsSection.hidden = false;
    resultsSection.classList.add('fade-in');
    window.scrollTo({ top: 0, behavior: 'smooth' });

    // Score Gauge
    animateGauge(data.match_score || 0);

    // Alignment badge
    const badge = document.getElementById('alignment-badge');
    const level = (data.alignment_level || 'Low').toLowerCase();
    badge.textContent = data.alignment_level || 'Low';
    badge.className = `alignment-badge badge-${level}`;

    // Score text
    document.getElementById('score-headline').textContent =
        `${data.match_score}% Match Score`;

    const subtitle = getAlignmentSubtext(data.match_score, data.alignment_level);
    document.getElementById('score-subtext').textContent = subtitle;

    // Meta info
    const metaParts = [];
    if (data.processing_time_seconds) metaParts.push(`⏱ ${data.processing_time_seconds}s`);
    if (data.steps_completed?.length) metaParts.push(`✅ ${data.steps_completed.length} steps completed`);
    document.getElementById('score-meta').textContent = metaParts.join('  ·  ');

    // Breakdown bars
    renderBreakdownBars(data.similarity_breakdown || {});

    // Skills
    renderSkillBadges('strong-skills-list', data.strong_skills || [], 'match');
    renderSkillBadges('missing-skills-list', data.missing_skills || [], 'missing');

    // Keywords
    renderKeywordTags('matched-keywords-list', data.matched_keywords || [], 'matched');
    renderKeywordTags('missing-keywords-list', data.missing_keywords || [], 'missing');

    // Suggestions
    renderSuggestions(data.improvement_suggestions || []);

    // Section feedback
    renderSectionFeedback(data.section_feedback || {});

    // Non-critical errors
    if (data.errors?.length) {
        const nonCritical = data.errors.filter(e => !e.toLowerCase().includes('failed'));
        if (nonCritical.length) {
            showError(`Note: ${nonCritical[0]}`, false);
        }
    }
}

// ── Score Gauge Animation ─────────────────────────────────────────
function animateGauge(score) {
    const circumference = 2 * Math.PI * 50; // r=50
    const gaugeFill = document.getElementById('gauge-fill');
    const gaugeText = document.getElementById('gauge-score-text');

    // Inject gradient def into SVG
    const svg = document.getElementById('score-svg');
    if (!svg.querySelector('defs')) {
        svg.insertAdjacentHTML('afterbegin', `
      <defs>
        <linearGradient id="gauge-gradient" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%"   stop-color="#6366f1"/>
          <stop offset="50%"  stop-color="#8b5cf6"/>
          <stop offset="100%" stop-color="#06b6d4"/>
        </linearGradient>
      </defs>`);
        gaugeFill.setAttribute('stroke', 'url(#gauge-gradient)');
    }

    const offset = circumference * (1 - score / 100);

    // Animate number
    let current = 0;
    const step = score / 60;
    const timer = setInterval(() => {
        current = Math.min(current + step, score);
        gaugeText.textContent = `${Math.round(current)}%`;
        if (current >= score) clearInterval(timer);
    }, 16);

    // Animate arc (slight delay so CSS transition triggers)
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            gaugeFill.style.strokeDashoffset = offset;
        });
    });
}

// ── Breakdown Bars ────────────────────────────────────────────────
function renderBreakdownBars(breakdown) {
    const barsGrid = document.getElementById('bars-grid');
    barsGrid.innerHTML = '';

    const metrics = [
        { label: 'Skills (40%)', key: 'skills' },
        { label: 'Experience (30%)', key: 'experience' },
        { label: 'Keywords (20%)', key: 'keywords' },
        { label: 'Education (10%)', key: 'education' },
    ];

    metrics.forEach(({ label, key }) => {
        const val = breakdown[key] ?? breakdown[`section_${key}`] ?? 0;
        const pct = Math.round(val);
        const row = document.createElement('div');
        row.className = 'bar-row';
        row.innerHTML = `
      <span class="bar-label">${label}</span>
      <div class="bar-track">
        <div class="bar-fill" data-target="${pct}" style="width:0%"></div>
      </div>
      <span class="bar-value">${pct}%</span>`;
        barsGrid.appendChild(row);
    });

    // Animate bars
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            barsGrid.querySelectorAll('.bar-fill').forEach(bar => {
                bar.style.width = bar.dataset.target + '%';
            });
        });
    });
}

// ── Skill Badges ──────────────────────────────────────────────────
function renderSkillBadges(containerId, skills, type) {
    const container = document.getElementById(containerId);
    container.innerHTML = '';

    if (!skills.length) {
        container.innerHTML = `<span style="color:var(--text-muted);font-size:13px;">None identified</span>`;
        return;
    }

    skills.forEach((skill, i) => {
        const badge = document.createElement('span');
        badge.className = `skill-badge ${type}`;
        badge.textContent = skill;
        badge.style.animationDelay = `${i * 40}ms`;
        container.appendChild(badge);
    });
}

// ── Keyword Tags ──────────────────────────────────────────────────
function renderKeywordTags(containerId, keywords, type) {
    const container = document.getElementById(containerId);
    container.innerHTML = '';

    if (!keywords.length) {
        container.innerHTML = `<span style="color:var(--text-muted);font-size:12px;">None found</span>`;
        return;
    }

    keywords.forEach(kw => {
        const tag = document.createElement('span');
        tag.className = `keyword-tag ${type}`;
        tag.textContent = kw;
        container.appendChild(tag);
    });
}

// ── Improvement Suggestions ───────────────────────────────────────
function renderSuggestions(suggestions) {
    const list = document.getElementById('suggestions-list');
    list.innerHTML = '';

    if (!suggestions.length) {
        list.innerHTML = `<li style="color:var(--text-muted);">No suggestions available.</li>`;
        return;
    }

    suggestions.forEach((s, i) => {
        const li = document.createElement('li');
        li.className = 'suggestion-item';
        li.style.animationDelay = `${i * 80}ms`;
        li.innerHTML = `
      <div class="suggestion-num">${i + 1}</div>
      <span class="suggestion-text">${escapeHtml(s)}</span>`;
        list.appendChild(li);
    });
}

// ── Section Feedback ──────────────────────────────────────────────
function renderSectionFeedback(feedback) {
    const grid = document.getElementById('feedback-grid');
    grid.innerHTML = '';

    const sections = ['skills', 'experience', 'projects'];
    sections.forEach(section => {
        const text = feedback[section] || 'No feedback provided for this section.';
        const item = document.createElement('div');
        item.className = 'feedback-item';
        item.innerHTML = `
      <div class="feedback-section-name">${capitalise(section)}</div>
      <div class="feedback-text">${escapeHtml(text)}</div>`;
        grid.appendChild(item);
    });
}

// ── Re-analyze ────────────────────────────────────────────────────
reanalyzeBtn.addEventListener('click', () => {
    resultsSection.hidden = true;
    inputSection.hidden = false;
    inputSection.classList.add('fade-in');
    // Reset form
    selectedFile = null;
    resumeInput.value = '';
    fileDisplay.hidden = true;
    jdInput.value = '';
    charCounter.textContent = '0 characters';
    updateAnalyzeBtn();
    window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ── Error Handling ────────────────────────────────────────────────
function showError(message, scrollToIt = true) {
    errorMsg.textContent = message;
    errorBanner.hidden = false;
    if (scrollToIt) window.scrollTo({ top: 0, behavior: 'smooth' });
}

function hideError() {
    errorBanner.hidden = true;
}

dismissBtn.addEventListener('click', hideError);

// ── Helpers ───────────────────────────────────────────────────────
function getAlignmentSubtext(score, level) {
    if (score >= 80) return 'Excellent alignment — your resume closely matches this role.';
    if (score >= 65) return 'Strong alignment — a few improvements could make you a top candidate.';
    if (score >= 50) return 'Moderate alignment — targeted improvements are recommended.';
    return 'Low alignment — consider tailoring your resume significantly for this role.';
}

function capitalise(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}
