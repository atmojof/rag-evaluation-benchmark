document.addEventListener('DOMContentLoaded', () => {
    // UI Elements
    const statusOllama = document.getElementById('status-ollama');
    const statusOllamaText = document.getElementById('status-ollama-text');
    const evalForm = document.getElementById('eval-form');
    const queryInput = document.getElementById('query-input');
    const contextInput = document.getElementById('context-input');
    const responseInput = document.getElementById('response-input');
    const evalResultsPanel = document.getElementById('eval-results-panel');
    const auditedTextContainer = document.getElementById('audited-text-container');
    const judgmentBadge = document.getElementById('judgment-badge');
    
    // Circular gauge filling elements
    const fillFaithfulness = document.getElementById('fill-faithfulness');
    const valFaithfulness = document.getElementById('val-faithfulness');
    const fillContext = document.getElementById('fill-context');
    const valContext = document.getElementById('val-context');
    const fillAnswer = document.getElementById('fill-answer');
    const valAnswer = document.getElementById('val-answer');

    // Sidebar controls
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const loadHighBtn = document.getElementById('load-high-btn');
    const loadHallucBtn = document.getElementById('load-halluc-btn');

    // Batch Pane controls
    const batchTabBtn = document.getElementById('batch-tab-btn');
    const batchLanding = document.getElementById('batch-landing');
    const batchResultsWorkspace = document.getElementById('batch-results-workspace');
    const batchStatRuns = document.getElementById('batch-stat-runs');
    const batchStatFailures = document.getElementById('batch-stat-failures');
    const batchTableBody = document.querySelector('#batch-table tbody');
    const failuresCard = document.getElementById('failures-card');
    const failuresList = document.getElementById('failures-list');

    // Tab buttons
    const tabButtons = document.querySelectorAll('.w-tab');
    const tabPanes = document.querySelectorAll('.tab-pane');

    // Chart.js Radar Instance
    let radarChartInstance = null;
    let seedSuites = null;

    // SVG Circle Circumference (2 * PI * r = 2 * 3.14159 * 40 = 251.2)
    const CIRCUMFERENCE = 251.2;

    // Load initial system checks and seed suites
    checkSystemStatus();
    fetchSeedSuites();

    // Tab switcher
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            tabButtons.forEach(b => b.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));
            
            btn.classList.add('active');
            const targetPane = document.getElementById(btn.getAttribute('data-tab'));
            targetPane.classList.add('active');
        });
    });

    // Ingest Drag-and-drop batch files
    dropZone.addEventListener('click', () => fileInput.click());

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            readAndUploadBatchFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            readAndUploadBatchFile(fileInput.files[0]);
        }
    });

    // Click seeder templates
    loadHighBtn.addEventListener('click', () => {
        if (seedSuites && seedSuites.high_quality_rag) {
            triggerBatchEvaluation(seedSuites.high_quality_rag);
        }
    });

    loadHallucBtn.addEventListener('click', () => {
        if (seedSuites && seedSuites.hallucinatory_rag) {
            triggerBatchEvaluation(seedSuites.hallucinatory_rag);
        }
    });

    // Single evaluation Form Submission
    evalForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const qVal = queryInput.value.trim();
        const cVal = contextInput.value.trim();
        const rVal = responseInput.value.trim();
        if (!qVal || !cVal || !rVal) return;

        evalResultsPanel.style.display = 'none';
        
        // Button loading
        const submitBtn = evalForm.querySelector('button[type="submit"]');
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Auditing QA...';

        try {
            const res = await fetch('/api/evaluate-single', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: qVal, context: cVal, response: rVal })
            });

            const data = await res.json();

            if (res.ok) {
                renderSingleResult(data);
            } else {
                alert('Audit failed: ' + data.detail);
            }
        } catch (err) {
            alert('Audit service error: ' + err.message);
        } finally {
            submitBtn.disabled = false;
            submitBtn.innerHTML = '<i class="fa-solid fa-shield-halved"></i> Run Audit Analysis';
        }
    });

    // Helper: Ping API status
    async function checkSystemStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            if (data.ollama_connected) {
                statusOllama.className = 'status-indicator online';
                statusOllamaText.textContent = 'Ollama Active';
            } else {
                statusOllama.className = 'status-indicator warning';
                statusOllamaText.textContent = 'Ollama Offline';
            }
        } catch (err) {
            statusOllama.className = 'status-indicator offline';
            statusOllamaText.textContent = 'Disconnected';
        }
    }

    // Helper: Cash seed suites
    async function fetchSeedSuites() {
        try {
            const res = await fetch('/api/seed-suites');
            seedSuites = await res.json();
        } catch (err) {
            console.error('Failed to load seed suites: ', err.message);
        }
    }

    // Helper: Read uploader file contents
    function readAndUploadBatchFile(file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            try {
                const items = JSON.parse(e.target.result);
                if (!Array.isArray(items)) {
                    alert('Invalid format: JSON file must contain a list of objects.');
                    return;
                }
                triggerBatchEvaluation(items);
            } catch (err) {
                alert('JSON parse error: ' + err.message);
            }
        };
        reader.readAsText(file);
    }

    // Trigger POST batch request
    async function triggerBatchEvaluation(itemsList) {
        // Switch tab to batch
        batchTabBtn.click();
        
        batchLanding.style.display = 'none';
        batchResultsWorkspace.style.display = 'none';
        
        // Show loading spinner
        const spinner = document.createElement('div');
        spinner.className = 'loading-spinner';
        spinner.id = 'batch-loading-spinner';
        spinner.innerHTML = `
            <i class="fa-solid fa-circle-notch fa-spin" style="font-size: 2.5rem; color: var(--primary); margin-bottom: 12px;"></i>
            <p style="color: var(--text-secondary); font-size: 0.85rem;">Processing batch RAG benchmarking evaluation...</p>
        `;
        batchLanding.parentElement.appendChild(spinner);

        try {
            const res = await fetch('/api/evaluate-batch', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ items: itemsList })
            });

            const data = await res.json();

            if (res.ok) {
                renderBatchResult(data, itemsList);
            } else {
                alert('Batch evaluation failed: ' + data.detail);
                batchLanding.style.display = 'flex';
            }
        } catch (err) {
            alert('Batch evaluation error: ' + err.message);
            batchLanding.style.display = 'flex';
        } finally {
            const activeSpinner = document.getElementById('batch-loading-spinner');
            if (activeSpinner) activeSpinner.remove();
        }
    }

    // Helper: Render single audit scores & highlighting
    function renderSingleResult(data) {
        const fScore = data.faithfulness.score;
        const cScore = data.context_relevance;
        const aScore = data.answer_relevance;

        // 1. Animate circular gauges
        animateGauge(fillFaithfulness, valFaithfulness, fScore);
        animateGauge(fillContext, valContext, cScore);
        animateGauge(fillAnswer, valAnswer, aScore);

        // 2. Highlighting ungrounded claims in response text
        const responseText = data.response;
        const ungroundedList = data.faithfulness.ungrounded_sentences;
        
        auditedTextContainer.innerHTML = '';
        
        // Split response into sentences
        const sentences = responseText.split(/(?<=[.!?])\s+/);
        
        sentences.forEach((sent, index) => {
            const sentIdx = index + 1;
            // Search if flagged as ungrounded
            const ungroundedItem = ungroundedList.find(u => u.index === sentIdx);
            
            const span = document.createElement('span');
            span.className = 'sentence-node';
            span.textContent = sent + ' ';
            
            if (ungroundedItem) {
                span.classList.add('ungrounded');
                span.innerHTML += `
                    <div class="tooltip-bubble">
                        <strong>Hallucination Flagged</strong><br>
                        ${ungroundedItem.reason}
                    </div>
                `;
            }
            
            auditedTextContainer.appendChild(span);
        });

        // 3. Update Audit badge
        if (ungroundedList.length > 0) {
            judgmentBadge.textContent = `${ungroundedList.length} Hallucination(s)`;
            judgmentBadge.className = 'badge badge-danger';
        } else {
            judgmentBadge.textContent = 'Fully Grounded';
            judgmentBadge.className = 'badge badge-success';
        }

        // Show panel
        evalResultsPanel.style.display = 'flex';
    }

    // Helper: Animate gauge fill rings
    function animateGauge(circle, textLabel, score) {
        const percentage = Math.round(score * 100);
        const offset = CIRCUMFERENCE * (1 - score);
        
        // Assign stroke offset
        circle.style.strokeDashoffset = offset;
        
        // Assign gauge color thresholds
        if (score >= 0.8) {
            circle.style.stroke = 'var(--success)';
        } else if (score >= 0.5) {
            circle.style.stroke = 'var(--warning)';
        } else {
            circle.style.stroke = 'var(--danger)';
        }

        // Count up label animation
        let current = 0;
        const interval = setInterval(() => {
            if (current >= percentage) {
                textLabel.textContent = `${percentage}%`;
                clearInterval(interval);
            } else {
                textLabel.textContent = `${current}%`;
                current += Math.ceil(percentage / 10);
            }
        }, 30);
    }

    // Helper: Render batch report charts & lists
    function renderBatchResult(data, originalList) {
        // Update statistics
        batchStatRuns.textContent = data.summary.total_runs;
        batchStatFailures.textContent = data.summary.failures_count;

        // Render Table Rows
        batchTableBody.innerHTML = '';
        data.results.forEach(item => {
            const tr = document.createElement('tr');
            
            // Format cell text lengths
            const truncatedQuery = item.query.length > 40 ? item.query.substring(0, 40) + '...' : item.query;
            
            tr.innerHTML = `
                <td>${item.id}</td>
                <td title="${item.query}">${truncatedQuery}</td>
                <td><span class="badge ${item.faithfulness >= 0.8 ? 'badge-success' : (item.faithfulness < 0.5 ? 'badge-danger' : '')}">${Math.round(item.faithfulness*100)}%</span></td>
                <td>${Math.round(item.context_relevance*100)}%</td>
                <td>${Math.round(item.answer_relevance*100)}%</td>
            `;
            
            // Clicking table row loads that item into Single Evaluation and audits it
            tr.addEventListener('click', () => {
                const match = originalList[item.id - 1];
                if (match) {
                    queryInput.value = match.query;
                    contextInput.value = match.context;
                    responseInput.value = match.response;
                    
                    // Trigger form audit
                    evalForm.dispatchEvent(new Event('submit'));
                    
                    // Switch tab back to Single Eval
                    document.querySelector('.w-tab[data-tab="single-eval-pane"]').click();
                }
            });

            batchTableBody.appendChild(tr);
        });

        // Render Failures list
        failuresList.innerHTML = '';
        if (data.failures.length > 0) {
            data.failures.forEach(fail => {
                const itemDiv = document.createElement('div');
                itemDiv.className = 'failure-item';
                
                let sentsHtml = '';
                fail.hallucinations.forEach(h => {
                    sentsHtml += `
                        <div class="fail-details">
                            <div class="fail-sent">"${h.sentence}"</div>
                            <div class="fail-reason">Reason: ${h.reason}</div>
                        </div>
                    `;
                });

                itemDiv.innerHTML = `
                    <div class="fail-meta">Run ID #${fail.id}</div>
                    <div class="fail-query">Q: "${fail.query}"</div>
                    ${sentsHtml}
                `;
                failuresList.appendChild(itemDiv);
            });
            failuresCard.style.display = 'block';
        } else {
            failuresCard.style.display = 'none';
        }

        // Render Radar Chart
        renderRadarChart(
            data.summary.average_faithfulness,
            data.summary.average_context_relevance,
            data.summary.average_answer_relevance
        );

        // Display results pane
        batchResultsWorkspace.style.display = 'grid';
    }

    // Helper: Render Radar quality metrics
    function renderRadarChart(faithfulness, context, answer) {
        if (radarChartInstance) {
            radarChartInstance.destroy();
        }

        radarChartInstance = new Chart(radarCtx = document.getElementById('radar-chart').getContext('2d'), {
            type: 'radar',
            data: {
                labels: ['Faithfulness', 'Context Relevance', 'Answer Relevance'],
                datasets: [{
                    label: 'Batch Average Grade',
                    data: [faithfulness, context, answer],
                    backgroundColor: 'rgba(6, 182, 212, 0.2)',
                    borderColor: 'var(--primary)',
                    borderWidth: 2,
                    pointBackgroundColor: 'var(--primary)',
                    pointBorderColor: '#fff',
                    pointHoverBackgroundColor: '#fff',
                    pointHoverBorderColor: 'var(--primary)'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    r: {
                        angleLines: { color: 'rgba(255, 255, 255, 0.05)' },
                        grid: { color: 'rgba(255, 255, 255, 0.05)' },
                        pointLabels: {
                            color: '#9ca3af',
                            font: { family: 'Inter', size: 10 }
                        },
                        ticks: {
                            color: '#525763',
                            backdropColor: 'transparent',
                            font: { family: 'Fira Code', size: 9 },
                            stepSize: 0.2,
                            min: 0,
                            max: 1.0
                        }
                    }
                }
            }
        });
    }
});
