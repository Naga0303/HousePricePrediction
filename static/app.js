/* ═══════════════════════════════════════════════════════
   House Price Prediction System — Frontend JavaScript
   ═══════════════════════════════════════════════════════ */

// ── Chart.js Global Config ──
Chart.defaults.color = 'rgba(255,255,255,0.55)';
Chart.defaults.borderColor = 'rgba(255,255,255,0.07)';
Chart.defaults.font.family = "'Inter', sans-serif";

const COLORS = {
    purple: '#6366f1',
    violet: '#a855f7',
    pink: '#ec4899',
    green: '#10b981',
    amber: '#f59e0b',
    cyan: '#06b6d4',
    red: '#ef4444',
    blue: '#3b82f6',
};

const GRADIENT_COLORS = [
    '#6366f1', '#7c3aed', '#a855f7', '#c084fc',
    '#ec4899', '#f43f5e', '#ef4444', '#f59e0b',
    '#10b981', '#06b6d4', '#3b82f6', '#8b5cf6',
];

// ─────────────────────────────────────────────────────────
//  TAB NAVIGATION
// ─────────────────────────────────────────────────────────
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        // Remove active from all
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

        // Activate clicked tab
        btn.classList.add('active');
        const tabId = 'tab-' + btn.dataset.tab;
        document.getElementById(tabId).classList.add('active');

        // Load data for tab on first activation
        loadTabData(btn.dataset.tab);
    });
});

const loadedTabs = new Set();

function loadTabData(tab) {
    if (loadedTabs.has(tab)) return;
    loadedTabs.add(tab);

    switch (tab) {
        case 'feature-importance': loadFeatureImportance(); break;
        case 'location-comparison': loadLocationComparison(); break;
        case 'model-metrics': loadModelMetrics(); break;
        case 'price-trends': loadPriceTrends(); break;
    }
}

// Load first tab on page load
loadTabData('feature-importance');


// ─────────────────────────────────────────────────────────
//  PREDICTION FORM
// ─────────────────────────────────────────────────────────
document.getElementById('predictForm').addEventListener('submit', async (e) => {
    e.preventDefault();

    const btn = document.getElementById('predictBtn');
    const btnText = btn.querySelector('.btn-text');
    const btnLoading = btn.querySelector('.btn-loading');

    // Loading state
    btnText.style.display = 'none';
    btnLoading.style.display = 'inline';
    btn.disabled = true;

    const data = {
        area_sqft: document.getElementById('area_sqft').value,
        bedrooms: document.getElementById('bedrooms').value,
        bathrooms: document.getElementById('bathrooms').value,
        property_age: document.getElementById('property_age').value,
        location: document.getElementById('location').value,
        distance_to_city_center: document.getElementById('distance_to_city_center').value,
        nearby_schools: document.getElementById('nearby_schools').value,
        nearby_hospitals: document.getElementById('nearby_hospitals').value,
        nearby_transport: document.getElementById('nearby_transport').value,
        nearby_markets: document.getElementById('nearby_markets').value,
        has_parking: document.getElementById('has_parking').checked ? 1 : 0,
        has_lift: document.getElementById('has_lift').checked ? 1 : 0,
        has_security: document.getElementById('has_security').checked ? 1 : 0,
        has_gym: document.getElementById('has_gym').checked ? 1 : 0,
        has_garden: document.getElementById('has_garden').checked ? 1 : 0,
    };

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data),
        });
        const result = await res.json();

        if (result.error) {
            alert('Error: ' + result.error);
            return;
        }

        showResult(result);
        updateHistory();
    } catch (err) {
        alert('Failed to get prediction. Is the server running?');
    } finally {
        btnText.style.display = 'inline';
        btnLoading.style.display = 'none';
        btn.disabled = false;
    }
});


function showResult(result) {
    document.getElementById('resultPlaceholder').style.display = 'none';
    const content = document.getElementById('resultContent');
    content.style.display = 'block';

    // Price
    document.getElementById('predictedPrice').textContent = result.formatted_price;

    // Badge
    const badge = document.getElementById('priceBadge');
    badge.textContent = result.category + ' Range';
    badge.style.background = result.category_color + '22';
    badge.style.color = result.category_color;
    badge.style.border = '1px solid ' + result.category_color + '44';

    // Factors
    const list = document.getElementById('factorsList');
    list.innerHTML = '';
    result.key_factors.forEach(factor => {
        const li = document.createElement('li');
        li.textContent = factor;
        list.appendChild(li);
    });

    // Scroll to result on mobile
    if (window.innerWidth < 900) {
        document.getElementById('resultCard').scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
}


// ─────────────────────────────────────────────────────────
//  FEATURE IMPORTANCE CHART
// ─────────────────────────────────────────────────────────
async function loadFeatureImportance() {
    try {
        const res = await fetch('/api/feature-importance');
        const data = await res.json();

        const labels = Object.keys(data).slice(0, 12);
        const values = Object.values(data).slice(0, 12);

        new Chart(document.getElementById('featureChart'), {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Importance Score',
                    data: values,
                    backgroundColor: labels.map((_, i) =>
                        GRADIENT_COLORS[i % GRADIENT_COLORS.length] + '88'
                    ),
                    borderColor: labels.map((_, i) =>
                        GRADIENT_COLORS[i % GRADIENT_COLORS.length]
                    ),
                    borderWidth: 1,
                    borderRadius: 6,
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: 'rgba(15,20,40,0.9)',
                        borderColor: 'rgba(255,255,255,0.1)',
                        borderWidth: 1,
                        padding: 12,
                    }
                },
                scales: {
                    x: { grid: { color: 'rgba(255,255,255,0.05)' } },
                    y: { grid: { display: false } },
                }
            }
        });
    } catch (e) { console.error('Feature importance error:', e); }
}


// ─────────────────────────────────────────────────────────
//  LOCATION COMPARISON CHART
// ─────────────────────────────────────────────────────────
async function loadLocationComparison() {
    try {
        const res = await fetch('/api/location-comparison');
        const data = await res.json();

        const labels = Object.keys(data);
        const values = Object.values(data).map(v => Math.round(v));

        new Chart(document.getElementById('locationChart'), {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Average Price (₹)',
                    data: values,
                    backgroundColor: labels.map((_, i) =>
                        GRADIENT_COLORS[i % GRADIENT_COLORS.length] + '77'
                    ),
                    borderColor: labels.map((_, i) =>
                        GRADIENT_COLORS[i % GRADIENT_COLORS.length]
                    ),
                    borderWidth: 1,
                    borderRadius: 5,
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: ctx => '₹' + ctx.parsed.x.toLocaleString('en-IN'),
                        }
                    }
                },
                scales: {
                    x: {
                        ticks: {
                            callback: v => '₹' + (v / 100000).toFixed(0) + 'L',
                        },
                        grid: { color: 'rgba(255,255,255,0.05)' }
                    },
                    y: { grid: { display: false } },
                }
            }
        });
    } catch (e) { console.error('Location comparison error:', e); }
}


// ─────────────────────────────────────────────────────────
//  MODEL METRICS
// ─────────────────────────────────────────────────────────
async function loadModelMetrics() {
    try {
        const res = await fetch('/api/model-metrics');
        const data = await res.json();

        const grid = document.getElementById('metricsGrid');
        grid.innerHTML = '';

        const modelNames = Object.keys(data);
        const r2Scores = [];
        const maeScores = [];
        const rmseScores = [];

        modelNames.forEach(name => {
            const m = data[name];
            r2Scores.push(m.r2_score);
            maeScores.push(m.mae);
            rmseScores.push(m.rmse);

            const card = document.createElement('div');
            card.className = 'metric-card';
            card.innerHTML = `
                <div class="model-name">${name}</div>
                <div class="metric-row">
                    <span>R² Score</span>
                    <span class="metric-value">${m.r2_score.toFixed(4)}</span>
                </div>
                <div class="metric-row">
                    <span>MAE</span>
                    <span class="metric-value">₹${m.mae.toLocaleString('en-IN')}</span>
                </div>
                <div class="metric-row">
                    <span>RMSE</span>
                    <span class="metric-value">₹${m.rmse.toLocaleString('en-IN')}</span>
                </div>
            `;
            grid.appendChild(card);
        });

        // R² comparison chart
        new Chart(document.getElementById('metricsChart'), {
            type: 'bar',
            data: {
                labels: modelNames,
                datasets: [{
                    label: 'R² Score',
                    data: r2Scores,
                    backgroundColor: [COLORS.purple + '88', COLORS.violet + '88', COLORS.green + '88', COLORS.amber + '88'],
                    borderColor: [COLORS.purple, COLORS.violet, COLORS.green, COLORS.amber],
                    borderWidth: 1,
                    borderRadius: 8,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 1,
                        ticks: { callback: v => (v * 100).toFixed(0) + '%' },
                        grid: { color: 'rgba(255,255,255,0.05)' }
                    },
                    x: { grid: { display: false } },
                }
            }
        });
    } catch (e) { console.error('Model metrics error:', e); }
}


// ─────────────────────────────────────────────────────────
//  PRICE TRENDS
// ─────────────────────────────────────────────────────────
async function loadPriceTrends() {
    try {
        const res = await fetch('/api/price-trends');
        const data = await res.json();

        // Area Trend
        if (data.area_trend) {
            const labels = Object.keys(data.area_trend);
            const values = Object.values(data.area_trend).map(v => Math.round(v));

            new Chart(document.getElementById('areaTrendChart'), {
                type: 'line',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Average Price (₹)',
                        data: values,
                        borderColor: COLORS.purple,
                        backgroundColor: COLORS.purple + '22',
                        fill: true,
                        tension: 0.4,
                        pointBackgroundColor: COLORS.purple,
                        pointRadius: 4,
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            callbacks: {
                                label: ctx => '₹' + ctx.parsed.y.toLocaleString('en-IN'),
                            }
                        }
                    },
                    scales: {
                        y: {
                            ticks: { callback: v => '₹' + (v / 100000).toFixed(0) + 'L' },
                            grid: { color: 'rgba(255,255,255,0.05)' }
                        },
                        x: {
                            grid: { display: false },
                            ticks: { maxRotation: 45, font: { size: 10 } },
                        }
                    }
                }
            });
        }

        // Bedroom Trend
        if (data.bedroom_trend) {
            const labels = Object.keys(data.bedroom_trend);
            const values = Object.values(data.bedroom_trend).map(v => Math.round(v));

            new Chart(document.getElementById('bedroomTrendChart'), {
                type: 'bar',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Average Price (₹)',
                        data: values,
                        backgroundColor: [
                            COLORS.cyan + '88', COLORS.green + '88',
                            COLORS.purple + '88', COLORS.violet + '88',
                            COLORS.pink + '88'
                        ],
                        borderColor: [
                            COLORS.cyan, COLORS.green,
                            COLORS.purple, COLORS.violet,
                            COLORS.pink
                        ],
                        borderWidth: 1,
                        borderRadius: 8,
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            callbacks: {
                                label: ctx => '₹' + ctx.parsed.y.toLocaleString('en-IN'),
                            }
                        }
                    },
                    scales: {
                        y: {
                            ticks: { callback: v => '₹' + (v / 100000).toFixed(0) + 'L' },
                            grid: { color: 'rgba(255,255,255,0.05)' }
                        },
                        x: { grid: { display: false } },
                    }
                }
            });
        }
    } catch (e) { console.error('Price trends error:', e); }
}


// ─────────────────────────────────────────────────────────
//  BEST AREA SUGGESTION
// ─────────────────────────────────────────────────────────
document.getElementById('suggestBtn').addEventListener('click', async () => {
    const budget = document.getElementById('budgetInput').value;
    const grid = document.getElementById('suggestionsGrid');

    grid.innerHTML = '<p class="suggestion-placeholder">🔍 Searching...</p>';

    try {
        const res = await fetch(`/api/best-area?budget=${budget}`);
        const data = await res.json();

        if (data.length === 0) {
            grid.innerHTML = '<p class="suggestion-placeholder">No areas found in this budget range. Try adjusting your budget.</p>';
            return;
        }

        grid.innerHTML = '';
        data.forEach((area, i) => {
            const card = document.createElement('div');
            card.className = 'suggestion-card';
            card.style.animationDelay = `${i * 0.05}s`;
            card.innerHTML = `
                <h4>📍 ${area.location}</h4>
                <div class="detail">
                    <span>Avg. Price</span>
                    <span class="detail-value">₹${area.avg_price.toLocaleString('en-IN')}</span>
                </div>
                <div class="detail">
                    <span>Price Range</span>
                    <span class="detail-value">₹${(area.min_price / 100000).toFixed(1)}L - ₹${(area.max_price / 100000).toFixed(1)}L</span>
                </div>
                <div class="detail">
                    <span>Avg. Area</span>
                    <span class="detail-value">${area.avg_area.toLocaleString()} sq.ft</span>
                </div>
                <div class="detail">
                    <span>Properties</span>
                    <span class="detail-value">${area.properties}</span>
                </div>
            `;
            grid.appendChild(card);
        });
    } catch (e) {
        grid.innerHTML = '<p class="suggestion-placeholder">Failed to load suggestions.</p>';
    }
});


// ─────────────────────────────────────────────────────────
//  PREDICTION HISTORY
// ─────────────────────────────────────────────────────────
async function updateHistory() {
    try {
        const res = await fetch('/api/history');
        const data = await res.json();

        const tbody = document.getElementById('historyBody');

        if (data.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="empty-row">No predictions yet</td></tr>';
            return;
        }

        tbody.innerHTML = '';
        data.forEach((entry, i) => {
            const catColor = entry.category === 'Low' ? COLORS.green :
                           entry.category === 'Medium' ? COLORS.amber : COLORS.red;
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${i + 1}</td>
                <td>${entry.location}</td>
                <td>${entry.area_sqft.toLocaleString()}</td>
                <td>${entry.bedrooms} BHK</td>
                <td>₹${entry.price.toLocaleString('en-IN')}</td>
                <td><span class="category-badge" style="background:${catColor}22;color:${catColor};border:1px solid ${catColor}44">${entry.category}</span></td>
            `;
            tbody.appendChild(tr);
        });
    } catch (e) { console.error('History error:', e); }
}
