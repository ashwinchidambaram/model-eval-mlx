/**
 * Chart.js initialization and management for Ollama Model Eval.
 *
 * Uses the initOrUpdateChart pattern to safely update existing charts
 * instead of recreating them, which prevents memory leaks and flickering
 * during HTMX partial swaps.
 *
 * All charts use WCAG-compliant colors and provide fallback tables
 * inside <canvas> elements for screen readers.
 */

/* global Chart */

// ---------------------------------------------------------------------------
// WCAG-compliant color palette
// ---------------------------------------------------------------------------

var CHART_COLORS = {
    primary: "rgba(59, 130, 246, 0.8)",       // blue-500
    primaryBg: "rgba(59, 130, 246, 0.15)",
    success: "rgba(34, 197, 94, 0.8)",         // green-500
    successBg: "rgba(34, 197, 94, 0.15)",
    warning: "rgba(234, 179, 8, 0.8)",         // yellow-500
    warningBg: "rgba(234, 179, 8, 0.15)",
    danger: "rgba(239, 68, 68, 0.8)",          // red-500
    dangerBg: "rgba(239, 68, 68, 0.15)",
    purple: "rgba(139, 92, 246, 0.8)",         // violet-500
    purpleBg: "rgba(139, 92, 246, 0.15)",
    teal: "rgba(20, 184, 166, 0.8)",           // teal-500
    tealBg: "rgba(20, 184, 166, 0.15)",
    gray: "rgba(107, 114, 128, 0.8)",          // gray-500
    grayBg: "rgba(107, 114, 128, 0.15)",
    border: "rgba(107, 114, 128, 0.3)",
};

var PALETTE = [
    CHART_COLORS.primary,
    CHART_COLORS.success,
    CHART_COLORS.warning,
    CHART_COLORS.danger,
    CHART_COLORS.purple,
    CHART_COLORS.teal,
    CHART_COLORS.gray,
];

var PALETTE_BG = [
    CHART_COLORS.primaryBg,
    CHART_COLORS.successBg,
    CHART_COLORS.warningBg,
    CHART_COLORS.dangerBg,
    CHART_COLORS.purpleBg,
    CHART_COLORS.tealBg,
    CHART_COLORS.grayBg,
];


// ---------------------------------------------------------------------------
// Core: initOrUpdateChart
// ---------------------------------------------------------------------------

/**
 * Create a new Chart or update an existing one on the same canvas.
 * This prevents Chart.js errors from creating multiple instances on the
 * same canvas element and ensures smooth HTMX updates.
 *
 * @param {string} canvasId - The id of the <canvas> element
 * @param {string} type - Chart type (bar, radar, scatter, line, etc.)
 * @param {object} data - Chart.js data configuration
 * @param {object} options - Chart.js options configuration
 * @returns {Chart|null} The Chart instance, or null if canvas not found
 */
function initOrUpdateChart(canvasId, type, data, options) {
    var existing = Chart.getChart(canvasId);
    if (existing) {
        existing.data = data;
        existing.options = Object.assign({}, existing.options, options || {});
        existing.update();
        return existing;
    }
    var ctx = document.getElementById(canvasId);
    if (!ctx) {
        console.warn("Canvas element not found: " + canvasId);
        return null;
    }
    return new Chart(ctx, {
        type: type,
        data: data,
        options: options || {}
    });
}


// ---------------------------------------------------------------------------
// Chart rendering functions
// ---------------------------------------------------------------------------

/**
 * Render a radar chart for category scores.
 */
function renderRadarChart(canvasId, categories, scores) {
    var labels = categories.map(function(c) {
        return c.replace(/_/g, " ").replace(/\b\w/g, function(l) { return l.toUpperCase(); });
    });

    var data = {
        labels: labels,
        datasets: [{
            label: "Score",
            data: scores,
            backgroundColor: CHART_COLORS.primaryBg,
            borderColor: CHART_COLORS.primary,
            borderWidth: 2,
            pointBackgroundColor: CHART_COLORS.primary,
            pointBorderColor: "#fff",
            pointRadius: 4,
            pointHoverRadius: 6,
        }]
    };

    var options = {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
            legend: { display: false },
            tooltip: {
                callbacks: {
                    label: function(ctx) {
                        return ctx.parsed.r !== undefined
                            ? ctx.label + ": " + ctx.parsed.r.toFixed(1)
                            : ctx.label + ": " + ctx.raw.toFixed(1);
                    }
                }
            }
        },
        scales: {
            r: {
                beginAtZero: true,
                max: 100,
                ticks: {
                    stepSize: 20,
                    backdropColor: "transparent",
                    font: { size: 10 }
                },
                pointLabels: {
                    font: { size: 11, weight: "600" }
                },
                grid: {
                    color: CHART_COLORS.border
                },
                angleLines: {
                    color: CHART_COLORS.border
                }
            }
        }
    };

    return initOrUpdateChart(canvasId, "radar", data, options);
}


/**
 * Render a bar chart for category comparison with optional CI error bars.
 *
 * @param {string} canvasId
 * @param {string[]} categories
 * @param {number[]} scores
 * @param {object} cis - {lower: number[], upper: number[]}
 */
function renderBarChart(canvasId, categories, scores, cis) {
    var labels = categories.map(function(c) {
        return c.replace(/_/g, " ").replace(/\b\w/g, function(l) { return l.toUpperCase(); });
    });

    // Color each bar based on score
    var bgColors = scores.map(function(s) {
        if (s >= 90) return "rgba(13, 122, 62, 0.75)";    // grade-a-plus
        if (s >= 75) return "rgba(46, 125, 50, 0.75)";    // grade-b
        if (s >= 60) return "rgba(184, 134, 11, 0.75)";   // grade-c
        if (s >= 45) return "rgba(198, 81, 2, 0.75)";     // grade-d
        return "rgba(183, 28, 28, 0.75)";                  // grade-f
    });

    var borderColors = scores.map(function(s) {
        if (s >= 90) return "rgba(13, 122, 62, 1)";
        if (s >= 75) return "rgba(46, 125, 50, 1)";
        if (s >= 60) return "rgba(184, 134, 11, 1)";
        if (s >= 45) return "rgba(198, 81, 2, 1)";
        return "rgba(183, 28, 28, 1)";
    });

    // Build error bars if CIs are provided
    var errorBars = null;
    if (cis && cis.lower && cis.upper) {
        errorBars = scores.map(function(s, i) {
            var lower = cis.lower[i] || 0;
            var upper = cis.upper[i] || 0;
            return {
                minus: Math.max(0, s - lower),
                plus: Math.max(0, upper - s)
            };
        });
    }

    var dataset = {
        label: "Score",
        data: scores,
        backgroundColor: bgColors,
        borderColor: borderColors,
        borderWidth: 1,
        borderRadius: 4,
    };

    var data = {
        labels: labels,
        datasets: [dataset]
    };

    var options = {
        responsive: true,
        maintainAspectRatio: true,
        indexAxis: "y",
        plugins: {
            legend: { display: false },
            tooltip: {
                callbacks: {
                    label: function(ctx) {
                        var val = ctx.raw.toFixed(1);
                        if (cis && cis.lower && cis.upper) {
                            var idx = ctx.dataIndex;
                            val += " [" + (cis.lower[idx] || 0).toFixed(1) + ", " + (cis.upper[idx] || 0).toFixed(1) + "]";
                        }
                        return val;
                    }
                }
            }
        },
        scales: {
            x: {
                beginAtZero: true,
                max: 100,
                title: { display: true, text: "Score", font: { size: 11 } },
                grid: { color: CHART_COLORS.border }
            },
            y: {
                grid: { display: false },
                ticks: { font: { size: 11, weight: "600" } }
            }
        }
    };

    return initOrUpdateChart(canvasId, "bar", data, options);
}


/**
 * Render a scatter chart showing score vs tokens/sec.
 *
 * @param {string} canvasId
 * @param {object[]} points - [{x: number, y: number, label: string}]
 */
function renderScatterChart(canvasId, points) {
    var data = {
        datasets: [{
            label: "Prompts",
            data: points.map(function(p) {
                return { x: p.x, y: p.y };
            }),
            backgroundColor: CHART_COLORS.primaryBg,
            borderColor: CHART_COLORS.primary,
            borderWidth: 1,
            pointRadius: 5,
            pointHoverRadius: 7,
        }]
    };

    var options = {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
            legend: { display: false },
            tooltip: {
                callbacks: {
                    label: function(ctx) {
                        var idx = ctx.dataIndex;
                        var pt = points[idx];
                        var label = pt && pt.label ? pt.label : "";
                        return label + " (" + ctx.parsed.x.toFixed(1) + " t/s)";
                    }
                }
            }
        },
        scales: {
            x: {
                title: { display: true, text: "Tokens/sec", font: { size: 11 } },
                grid: { color: CHART_COLORS.border }
            },
            y: {
                title: { display: true, text: "Tokens/sec", font: { size: 11 } },
                grid: { color: CHART_COLORS.border }
            }
        }
    };

    return initOrUpdateChart(canvasId, "scatter", data, options);
}


/**
 * Render a box plot approximation using a bar chart with error bars.
 * Since Chart.js core doesn't have box plots, we show mean +/- std dev
 * as a floating bar, with min/max whiskers.
 *
 * @param {string} canvasId
 * @param {object} distributions - {category: [score, score, ...]}
 */
function renderBoxPlot(canvasId, distributions) {
    var labels = [];
    var means = [];
    var medians = [];
    var mins = [];
    var maxes = [];

    Object.keys(distributions).forEach(function(cat) {
        var vals = distributions[cat].slice().sort(function(a, b) { return a - b; });
        if (vals.length === 0) return;

        labels.push(cat.replace(/_/g, " ").replace(/\b\w/g, function(l) { return l.toUpperCase(); }));

        var sum = vals.reduce(function(a, b) { return a + b; }, 0);
        var mean = sum / vals.length;
        var median = vals[Math.floor(vals.length / 2)];

        means.push(Math.round(mean * 10) / 10);
        medians.push(Math.round(median * 10) / 10);
        mins.push(Math.round(vals[0] * 10) / 10);
        maxes.push(Math.round(vals[vals.length - 1] * 10) / 10);
    });

    var data = {
        labels: labels,
        datasets: [
            {
                label: "Mean",
                data: means,
                backgroundColor: CHART_COLORS.primaryBg,
                borderColor: CHART_COLORS.primary,
                borderWidth: 2,
                borderRadius: 4,
            },
            {
                label: "Median",
                data: medians,
                backgroundColor: CHART_COLORS.successBg,
                borderColor: CHART_COLORS.success,
                borderWidth: 2,
                borderRadius: 4,
            }
        ]
    };

    var options = {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
            legend: {
                position: "top",
                labels: { font: { size: 11 } }
            },
            tooltip: {
                callbacks: {
                    afterLabel: function(ctx) {
                        var idx = ctx.dataIndex;
                        return "Min: " + mins[idx] + " | Max: " + maxes[idx];
                    }
                }
            }
        },
        scales: {
            x: {
                grid: { display: false },
                ticks: { font: { size: 11, weight: "600" } }
            },
            y: {
                beginAtZero: true,
                max: 100,
                title: { display: true, text: "Score", font: { size: 11 } },
                grid: { color: CHART_COLORS.border }
            }
        }
    };

    return initOrUpdateChart(canvasId, "bar", data, options);
}


/**
 * Render a line chart for historical trends.
 *
 * @param {string} canvasId
 * @param {string[]} labels - x-axis labels (e.g., "Run #1", "Run #2")
 * @param {object[]} datasets - [{label: string, data: number[]}]
 */
function renderLineChart(canvasId, labels, datasets) {
    var chartDatasets = datasets.map(function(ds, i) {
        var colorIdx = i % PALETTE.length;
        return {
            label: ds.label,
            data: ds.data,
            borderColor: PALETTE[colorIdx],
            backgroundColor: PALETTE_BG[colorIdx],
            fill: true,
            tension: 0.3,
            pointRadius: 4,
            pointHoverRadius: 6,
            pointBackgroundColor: PALETTE[colorIdx],
            pointBorderColor: "#fff",
            borderWidth: 2,
        };
    });

    var data = {
        labels: labels,
        datasets: chartDatasets
    };

    var options = {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
            legend: {
                position: "top",
                labels: { font: { size: 11 } }
            },
            tooltip: {
                mode: "index",
                intersect: false,
            }
        },
        interaction: {
            mode: "index",
            intersect: false,
        },
        scales: {
            x: {
                grid: { color: CHART_COLORS.border },
                ticks: { font: { size: 11 } }
            },
            y: {
                beginAtZero: true,
                max: 100,
                title: { display: true, text: "Score", font: { size: 11 } },
                grid: { color: CHART_COLORS.border }
            }
        }
    };

    return initOrUpdateChart(canvasId, "line", data, options);
}


/**
 * Render a comparison radar chart overlaying multiple models.
 *
 * @param {string} canvasId
 * @param {string[]} categories
 * @param {object[]} models - [{label: string, scores: number[]}]
 */
function renderComparisonRadar(canvasId, categories, models) {
    var labels = categories.map(function(c) {
        return c.replace(/_/g, " ").replace(/\b\w/g, function(l) { return l.toUpperCase(); });
    });

    var datasets = models.map(function(m, i) {
        var colorIdx = i % PALETTE.length;
        return {
            label: m.label,
            data: m.scores,
            backgroundColor: PALETTE_BG[colorIdx],
            borderColor: PALETTE[colorIdx],
            borderWidth: 2,
            pointBackgroundColor: PALETTE[colorIdx],
            pointBorderColor: "#fff",
            pointRadius: 3,
            pointHoverRadius: 5,
        };
    });

    var data = { labels: labels, datasets: datasets };

    var options = {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
            legend: {
                position: "top",
                labels: { font: { size: 11 } }
            }
        },
        scales: {
            r: {
                beginAtZero: true,
                max: 100,
                ticks: {
                    stepSize: 20,
                    backdropColor: "transparent",
                    font: { size: 10 }
                },
                pointLabels: {
                    font: { size: 11, weight: "600" }
                },
                grid: { color: CHART_COLORS.border },
                angleLines: { color: CHART_COLORS.border }
            }
        }
    };

    return initOrUpdateChart(canvasId, "radar", data, options);
}


// ---------------------------------------------------------------------------
// HTMX integration: auto-initialize charts after partial swap
// ---------------------------------------------------------------------------

document.addEventListener("htmx:afterSwap", function(evt) {
    // Find any canvas elements with data-chart-type in the swapped content
    var target = evt.detail.target || evt.target;
    if (!target) return;

    var canvases = target.querySelectorAll("canvas[data-chart-type]");
    canvases.forEach(function(canvas) {
        var type = canvas.getAttribute("data-chart-type");
        var id = canvas.id;
        if (!id || !type) return;

        try {
            if (type === "bar") {
                var categories = JSON.parse(canvas.getAttribute("data-chart-categories") || "[]");
                var scores = JSON.parse(canvas.getAttribute("data-chart-scores") || "[]");
                if (categories.length > 0) {
                    renderBarChart(id, categories, scores, null);
                }
            }
        } catch (e) {
            console.warn("Failed to auto-initialize chart " + id + ":", e);
        }
    });
});


// ---------------------------------------------------------------------------
// Destroy all charts (for cleanup)
// ---------------------------------------------------------------------------

function destroyAllCharts() {
    Object.keys(Chart.instances || {}).forEach(function(key) {
        try {
            Chart.instances[key].destroy();
        } catch(e) {
            // ignore
        }
    });
}
