import io
import os
import glob
import base64

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string

app = Flask(__name__)

BASE = os.environ.get(
    "PROJECT_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

_BG      = "#0f0c29"
_CARD_BG = "#1a1a3e"
_TEXT    = "#ffffff"
_MUTED   = "#a0a0c0"
_PURPLE  = "#667eea"
_GREEN   = "#10b981"
_AMBER   = "#f59e0b"
_RED     = "#ef4444"


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor=fig.get_facecolor(), dpi=100)
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return data


def make_trending_chart(df: pd.DataFrame) -> str:
    df = df.sort_values("engagement_score", ascending=True).tail(10)
    songs  = [str(s)[:12] for s in df["song_id"]]
    scores = df["engagement_score"].tolist()
    colors = [_GREEN if s >= 3.0 else _AMBER if s >= 1.5 else _RED for s in scores]

    fig, ax = plt.subplots(figsize=(7, max(3, len(songs) * 0.45)))
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_CARD_BG)

    bars = ax.barh(songs, scores, color=colors, height=0.6, alpha=0.9)
    ax.set_xlabel("Engagement Score", color=_MUTED, fontsize=9)
    ax.set_title("Trending Songs — Engagement Score", color=_TEXT, fontsize=11, pad=8)
    ax.tick_params(axis="both", colors=_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#2d2d5e")
    ax.xaxis.grid(True, color="#2d2d5e", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_width() + max(scores) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.2f}", va="center", color=_TEXT, fontsize=8,
        )

    plt.tight_layout(pad=1.2)
    return _fig_to_b64(fig)


def make_heatmap_chart(df: pd.DataFrame) -> str:
    cols   = ["user_play_count", "user_avg_rating", "user_like_ratio"]
    labels = ["Play Count", "Avg Rating", "Like Ratio"]
    df = df.dropna(subset=cols)
    if df.empty:
        return ""

    data = df[cols].values.T.astype(float)
    # normalise each row to [0, 1]
    for i in range(data.shape[0]):
        mn, mx = data[i].min(), data[i].max()
        data[i] = (data[i] - mn) / (mx - mn) if mx > mn else np.zeros_like(data[i])

    user_ids = [f"U{str(u)[-4:]}" for u in df["user_id"]]

    fig, ax = plt.subplots(figsize=(max(6, len(user_ids) * 0.6), 3.2))
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_CARD_BG)

    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1,
                   interpolation="nearest")

    ax.set_xticks(range(len(user_ids)))
    ax.set_xticklabels(user_ids, rotation=45, ha="right", color=_TEXT, fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, color=_TEXT, fontsize=9)
    ax.set_title("Listener Activity Heatmap (30 s windows)", color=_TEXT,
                 fontsize=11, pad=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("Normalised", color=_MUTED, fontsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=_MUTED, fontsize=7)

    # annotate cells
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            ax.text(c, r, f"{data[r, c]:.2f}", ha="center", va="center",
                    color="black" if data[r, c] > 0.6 else _TEXT, fontsize=6)

    plt.tight_layout(pad=1.0)
    return _fig_to_b64(fig)


DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MusicRealm | Real-Time Recommendation Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Inter', sans-serif;
            background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
            min-height: 100vh; color: #fff; padding: 20px 28px;
        }
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: #2d2d5e; border-radius: 10px; }
        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #667eea, #764ba2); border-radius: 10px;
        }
        /* Header */
        .header {
            display: flex; justify-content: space-between; align-items: center;
            margin-bottom: 24px; flex-wrap: wrap; gap: 14px;
        }
        .title-section h1 {
            font-size: 26px; font-weight: 700;
            background: linear-gradient(135deg, #667eea, #764ba2);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            margin-bottom: 6px;
        }
        .title-section p { color: #a0a0c0; font-size: 13px; }
        .stats-grid { display: flex; gap: 16px; flex-wrap: wrap; }
        .stat-card {
            background: rgba(255,255,255,0.05); backdrop-filter: blur(10px);
            border-radius: 14px; padding: 10px 20px; text-align: center;
            border: 1px solid rgba(255,255,255,0.1);
        }
        .stat-value { font-size: 26px; font-weight: 700; color: #667eea; }
        .stat-label { font-size: 11px; color: #a0a0c0; margin-top: 3px; }
        .live-badge {
            background: linear-gradient(135deg, #10b981, #059669);
            padding: 6px 12px; border-radius: 20px; font-size: 12px;
            font-weight: 600; display: inline-flex; align-items: center; gap: 6px;
        }
        /* Grids */
        .dashboard-grid {
            display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin-bottom: 20px;
        }
        .charts-grid {
            display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin-bottom: 20px;
        }
        /* Card */
        .card {
            background: rgba(15,15,35,0.7); backdrop-filter: blur(12px);
            border-radius: 18px; border: 1px solid rgba(255,255,255,0.08);
            overflow: hidden; transition: transform 0.2s, box-shadow 0.2s;
        }
        .card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 32px rgba(0,0,0,0.3);
            border-color: rgba(102,126,234,0.3);
        }
        .card-header {
            padding: 16px 22px; border-bottom: 1px solid rgba(255,255,255,0.08);
            display: flex; justify-content: space-between; align-items: center;
            background: rgba(0,0,0,0.2);
        }
        .card-header h2 {
            font-size: 16px; font-weight: 600; display: flex; align-items: center; gap: 9px;
        }
        .card-header h2 i { color: #667eea; font-size: 18px; }
        .badge {
            background: rgba(102,126,234,0.2); padding: 3px 9px; border-radius: 10px;
            font-size: 10px; font-weight: 500; color: #a78bfa;
        }
        .card-body { padding: 16px 22px; max-height: 420px; overflow-y: auto; }
        .chart-body { padding: 12px 16px; }
        .chart-body img { width: 100%; border-radius: 8px; }
        /* Table */
        .data-table { width: 100%; border-collapse: collapse; }
        .data-table th {
            text-align: left; padding: 8px 7px; font-size: 11px; font-weight: 600;
            color: #a0a0c0; border-bottom: 1px solid rgba(255,255,255,0.08);
        }
        .data-table td { padding: 8px 7px; font-size: 12px; border-bottom: 1px solid rgba(255,255,255,0.05); }
        .data-table tr:hover td { background: rgba(102,126,234,0.08); }
        .score-high  { color: #10b981; font-weight: 700; }
        .score-medium { color: #f59e0b; font-weight: 600; }
        .score-low   { color: #ef4444; }
        .progress-bar { background: #2d2d5e; border-radius: 10px; height: 5px; width: 70px; overflow: hidden; display: inline-block; }
        .progress-fill { background: linear-gradient(90deg, #667eea, #764ba2); height: 100%; border-radius: 10px; }
        /* Alerts */
        .alert-container { display: flex; flex-direction: column; gap: 10px; }
        .alert-item {
            background: rgba(239,68,68,0.1); border-left: 3px solid #ef4444;
            padding: 10px 14px; border-radius: 10px;
            display: flex; align-items: center; gap: 10px; font-size: 12px;
            animation: pulse 2s infinite;
        }
        .alert-item.rating  { border-left-color: #f59e0b; background: rgba(245,158,11,0.12); }
        .alert-item.trending { border-left-color: #667eea; background: rgba(102,126,234,0.12); }
        .alert-item.coldstart { border-left-color: #10b981; background: rgba(16,185,129,0.12); }
        .alert-item.user-spike { border-left-color: #a78bfa; background: rgba(167,139,250,0.12); }
        @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:0.75; } }
        .alert-icon {
            width: 28px; height: 28px; border-radius: 50%;
            display: flex; align-items: center; justify-content: center;
            background: rgba(239,68,68,0.2); flex-shrink: 0;
        }
        .alert-text { flex: 1; line-height: 1.4; }
        .alert-time { font-size: 9px; color: #a0a0c0; white-space: nowrap; }
        /* Recs */
        .recs-container { display: flex; flex-direction: column; gap: 14px; }
        .rec-user { background: rgba(255,255,255,0.03); border-radius: 10px; padding: 10px; }
        .rec-user-header {
            display: flex; justify-content: space-between; margin-bottom: 8px;
            font-weight: 600; color: #a78bfa; font-size: 13px;
        }
        .rec-items { display: flex; gap: 7px; flex-wrap: wrap; }
        .rec-item {
            background: rgba(102,126,234,0.15); padding: 5px 10px; border-radius: 7px;
            font-size: 11px; font-weight: 500; transition: all 0.2s;
        }
        .rec-item:hover { background: rgba(102,126,234,0.3); transform: scale(1.04); }
        /* User rows */
        .user-row { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
        .user-avatar {
            width: 34px; height: 34px;
            background: linear-gradient(135deg, #667eea, #764ba2);
            border-radius: 50%; display: flex; align-items: center; justify-content: center;
            font-weight: 700; font-size: 12px; flex-shrink: 0;
        }
        /* Empty state */
        .empty-state { text-align: center; padding: 32px; color: #a0a0c0; }
        .empty-state i { font-size: 40px; margin-bottom: 10px; opacity: 0.4; display: block; }
        /* Footer */
        .footer {
            text-align: center; padding-top: 18px; margin-top: 10px;
            border-top: 1px solid rgba(255,255,255,0.07); font-size: 11px; color: #a0a0c0;
        }
        @media (max-width: 1024px) {
            .dashboard-grid, .charts-grid { grid-template-columns: 1fr; }
            body { padding: 14px; }
        }
    </style>
</head>
<body>
<div class="header">
    <div class="title-section">
        <h1><i class="fas fa-music" style="margin-right:8px;"></i>MusicRealm Analytics</h1>
        <p>Real-Time Music Recommendation Engine &nbsp;|&nbsp; ALS + Spark Structured Streaming + Kafka</p>
    </div>
    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-value" id="TotalUsers">-</div>
            <div class="stat-label">Active Listeners</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" id="TotalSongs">-</div>
            <div class="stat-label">Songs Analysed</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" id="AlertCount" style="color:#f59e0b;">0</div>
            <div class="stat-label">Active Alerts</div>
        </div>
        <div class="stat-card">
            <div class="live-badge">
                <i class="fas fa-circle" style="font-size:7px;"></i>
                <span>LIVE STREAMING</span>
            </div>
        </div>
    </div>
</div>

<!-- Top 4 panels -->
<div class="dashboard-grid">
    <div class="card">
        <div class="card-header">
            <h2><i class="fas fa-chart-line"></i> Trending Songs</h2>
            <span class="badge">Real-Time</span>
        </div>
        <div class="card-body" id="TrendingContent">
            <div class="empty-state"><i class="fas fa-music"></i><p>Waiting for streaming data…</p></div>
        </div>
    </div>
    <div class="card">
        <div class="card-header">
            <h2><i class="fas fa-bell"></i> Intelligence Alerts</h2>
            <span class="badge">Active Monitoring</span>
        </div>
        <div class="card-body" id="AlertsContent">
            <div class="empty-state"><i class="fas fa-check-circle"></i><p>All systems normal</p></div>
        </div>
    </div>
    <div class="card">
        <div class="card-header">
            <h2><i class="fas fa-headphones"></i> Personalised Picks</h2>
            <span class="badge">ALS + Live Rerank</span>
        </div>
        <div class="card-body" id="RecsContent">
            <div class="empty-state"><i class="fas fa-user-astronaut"></i><p>Loading recommendations…</p></div>
        </div>
    </div>
    <div class="card">
        <div class="card-header">
            <h2><i class="fas fa-users"></i> Listener Activity</h2>
            <span class="badge">30 s Windows</span>
        </div>
        <div class="card-body" id="UserActivityContent">
            <div class="empty-state"><i class="fas fa-user-friends"></i><p>Waiting for user activity…</p></div>
        </div>
    </div>
</div>

<!-- Matplotlib Charts -->
<div class="charts-grid">
    <div class="card">
        <div class="card-header">
            <h2><i class="fas fa-bar-chart"></i> Engagement Bar Chart</h2>
            <span class="badge">matplotlib</span>
        </div>
        <div class="chart-body">
            <div id="TrendingChartWrap">
                <div class="empty-state" style="padding:20px;"><i class="fas fa-spinner fa-spin"></i><p>Generating chart…</p></div>
            </div>
        </div>
    </div>
    <div class="card">
        <div class="card-header">
            <h2><i class="fas fa-th"></i> Activity Heatmap</h2>
            <span class="badge">matplotlib</span>
        </div>
        <div class="chart-body">
            <div id="HeatmapChartWrap">
                <div class="empty-state" style="padding:20px;"><i class="fas fa-spinner fa-spin"></i><p>Generating heatmap…</p></div>
            </div>
        </div>
    </div>
</div>

<div class="footer">
    <span>© 2024 MusicRealm | Real-Time Recommendation System | DSAI 427 Mini Project 3</span>
    <span id="last-updated" style="margin-left:14px;">Updated: --</span>
</div>

<script>
    function fmt(n) {
        if (n >= 1e6) return (n/1e6).toFixed(1)+'M';
        if (n >= 1e3) return (n/1e3).toFixed(1)+'K';
        return n;
    }
    function scoreClass(s) {
        return s >= 3 ? 'score-high' : s >= 1.5 ? 'score-medium' : 'score-low';
    }
    function pct(s) { return Math.min((s/5)*100,100)+'%'; }

    function updateStats() {
        fetch('/api/stats')
            .then(r => r.json())
            .then(d => {
                if (d.stats) {
                    document.getElementById('TotalUsers').innerText = fmt(d.stats.total_users||0);
                    document.getElementById('TotalSongs').innerText = fmt(d.stats.total_songs||0);
                }
                document.getElementById('AlertCount').innerText = (d.alerts||[]).length;

                if (d.trending && d.trending.length > 0) {
                    let h = '<table class="data-table"><thead><tr>'
                          + '<th>#</th><th>Song ID</th><th>Bar</th>'
                          + '<th>Plays</th><th>Avg Rating</th><th>Score</th>'
                          + '</tr></thead><tbody>';
                    d.trending.forEach((t,i) => {
                        const sc = scoreClass(t.engagement_score);
                        h += `<tr>
                            <td><span class="badge">${i+1}</span></td>
                            <td><strong>${t.song_id}</strong></td>
                            <td><div class="progress-bar"><div class="progress-fill" style="width:${pct(t.engagement_score)};"></div></div></td>
                            <td>${fmt(t.play_count)}</td>
                            <td>${t.avg_rating}</td>
                            <td class="${sc}"><strong>${t.engagement_score}</strong></td>
                        </tr>`;
                    });
                    h += '</tbody></table>';
                    document.getElementById('TrendingContent').innerHTML = h;
                } else {
                    document.getElementById('TrendingContent').innerHTML =
                        '<div class="empty-state"><i class="fas fa-music"></i><p>No trending data yet</p></div>';
                }

                if (d.alerts && d.alerts.length > 0) {
                    let h = '<div class="alert-container">';
                    d.alerts.forEach(a => {
                        let cls='alert-item', icon='fa-exclamation-triangle';
                        if (a.includes('HIGH RATING'))  { cls+=' rating';   icon='fa-star'; }
                        else if (a.includes('TRENDING')) { cls+=' trending'; icon='fa-fire'; }
                        else if (a.includes('COLD START')){ cls+=' coldstart'; icon='fa-rocket'; }
                        else if (a.includes('User'))     { cls+=' user-spike'; icon='fa-bolt'; }
                        h += `<div class="${cls}">
                            <div class="alert-icon"><i class="fas ${icon}"></i></div>
                            <div class="alert-text">${a}</div>
                            <div class="alert-time">Just now</div>
                        </div>`;
                    });
                    h += '</div>';
                    document.getElementById('AlertsContent').innerHTML = h;
                } else {
                    document.getElementById('AlertsContent').innerHTML =
                        '<div class="empty-state"><i class="fas fa-check-circle"></i><p>All systems normal</p></div>';
                }

                if (d.recs && d.recs.length > 0) {
                    let h = '<div class="recs-container">';
                    d.recs.forEach(r => {
                        h += `<div class="rec-user">
                            <div class="rec-user-header">
                                <span><i class="fas fa-user"></i> User ${r.user_id}</span>
                                <span class="badge">Top 5</span>
                            </div>
                            <div class="rec-items">`;
                        r.songs.forEach(s => {
                            h += `<span class="rec-item"><i class="fas fa-music" style="font-size:9px;"></i> ${s}</span>`;
                        });
                        h += '</div></div>';
                    });
                    h += '</div>';
                    document.getElementById('RecsContent').innerHTML = h;
                } else {
                    document.getElementById('RecsContent').innerHTML =
                        '<div class="empty-state"><i class="fas fa-user-astronaut"></i><p>Run Train_ALS_Music.py first</p></div>';
                }

                if (d.userActivity && d.userActivity.length > 0) {
                    let h = '';
                    d.userActivity.forEach(u => {
                        const pctLike = (u.like_ratio*100).toFixed(0);
                        const hasSpike = u.user_alert ? 'border-left:2px solid #a78bfa;padding-left:8px;' : '';
                        h += `<div class="user-row" style="${hasSpike}">
                            <div class="user-avatar">${String(u.user_id).slice(0,2)}</div>
                            <div style="flex:1;">
                                <div style="font-weight:600;font-size:13px;">User ${u.user_id}</div>
                                <div style="font-size:10px;color:#a0a0c0;">${u.play_count} plays &middot; ${u.avg_rating} avg rating</div>
                            </div>
                            <span class="badge" style="background:rgba(16,185,129,0.18);">&#9829; ${pctLike}%</span>
                        </div>`;
                    });
                    document.getElementById('UserActivityContent').innerHTML = h;
                } else {
                    document.getElementById('UserActivityContent').innerHTML =
                        '<div class="empty-state"><i class="fas fa-user-friends"></i><p>Waiting for user activity…</p></div>';
                }

                document.getElementById('last-updated').innerText =
                    'Updated: ' + new Date().toLocaleTimeString();
            })
            .catch(e => console.error('Stats fetch error:', e));
    }

    function updateCharts() {
        fetch('/api/charts')
            .then(r => r.json())
            .then(d => {
                const tw = document.getElementById('TrendingChartWrap');
                const hw = document.getElementById('HeatmapChartWrap');
                if (d.trending_chart) {
                    tw.innerHTML = `<img src="data:image/png;base64,${d.trending_chart}" alt="Trending chart">`;
                } else {
                    tw.innerHTML = '<div class="empty-state" style="padding:20px;"><i class="fas fa-music"></i><p>No data yet</p></div>';
                }
                if (d.heatmap_chart) {
                    hw.innerHTML = `<img src="data:image/png;base64,${d.heatmap_chart}" alt="Heatmap">`;
                } else {
                    hw.innerHTML = '<div class="empty-state" style="padding:20px;"><i class="fas fa-th"></i><p>No data yet</p></div>';
                }
            })
            .catch(e => console.error('Chart fetch error:', e));
    }

    // Initial load
    updateStats();
    updateCharts();
    // Refresh every 5 seconds
    setInterval(updateStats,  5000);
    setInterval(updateCharts, 5000);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route("/api/stats")
def stats():
    trending, alerts_list, recs, user_activity = [], [], [], []
    stats_data = {"total_users": 0, "total_songs": 0}

    #Streaming analytics
    try:
        path  = os.path.join(BASE, "Output", "Streaming_Analytics")
        files = glob.glob(os.path.join(path, "*.parquet"))
        if os.path.isdir(path) and files:
            df = pd.read_parquet(path)
            df = df.dropna(subset=["song_id", "engagement_score"])
            df = (df.sort_values("engagement_score", ascending=False)
                    .drop_duplicates(subset=["song_id"], keep="first")
                    .head(10))
            stats_data["total_songs"] = int(df["song_id"].nunique())
            for _, row in df.iterrows():
                trending.append({
                    "song_id":          str(row["song_id"]),
                    "avg_rating":       round(float(row["avg_rating"]), 2),
                    "play_count":       int(row["play_count"]),
                    "engagement_score": round(float(row["engagement_score"]), 2),
                })
                v = row.get("alert")
                if v is not None and pd.notna(v):
                    s = str(v).strip()
                    if s and s.lower() != "nan":
                        alerts_list.append(s)
    except Exception:
        pass

    try:
        path  = os.path.join(BASE, "Output", "User_Activity")
        files = glob.glob(os.path.join(path, "*.parquet"))
        if os.path.isdir(path) and files:
            adf = pd.read_parquet(path).head(12)
            for _, row in adf.iterrows():
                ua = {
                    "user_id":    str(row["user_id"]),
                    "play_count": int(row["user_play_count"]),
                    "avg_rating": round(float(row["user_avg_rating"]), 2),
                    "like_ratio": round(float(row["user_like_ratio"]), 2),
                    "user_alert": None,
                }
                if "user_alert" in row.index:
                    v = row.get("user_alert")
                    if v is not None and pd.notna(v):
                        s = str(v).strip()
                        if s and s.lower() != "nan":
                            ua["user_alert"] = s
                            alerts_list.append(s)
                user_activity.append(ua)
            stats_data["total_users"] = len(adf)
    except Exception:
        pass

    try:
        path  = os.path.join(BASE, "Output", "User_Recommendations")
        files = glob.glob(os.path.join(path, "*.parquet"))
        if os.path.isdir(path) and files:
            rdf = pd.read_parquet(path).head(6)
            if stats_data["total_users"] == 0:
                stats_data["total_users"] = len(rdf)
            for _, row in rdf.iterrows():
                songs = []
                if hasattr(row["recommendations"], "__iter__"):
                    for item in row["recommendations"]:
                        if isinstance(item, dict):
                            songs.append(str(item.get("song_id", item)))
                        else:
                            songs.append(str(getattr(item, "song_id", item)))
                recs.append({"user_id": str(row["user_id"]), "songs": songs[:5]})
    except Exception:
        pass

    seen = set()
    unique_alerts = []
    for a in alerts_list:
        if a not in seen:
            seen.add(a)
            unique_alerts.append(a)

    return jsonify({
        "trending":     trending,
        "alerts":       unique_alerts[:10],
        "recs":         recs,
        "userActivity": user_activity,
        "stats":        stats_data,
    })


@app.route("/api/charts")
def charts():
    result = {}

    try:
        path  = os.path.join(BASE, "Output", "Streaming_Analytics")
        files = glob.glob(os.path.join(path, "*.parquet"))
        if os.path.isdir(path) and files:
            df = pd.read_parquet(path)
            df = df.dropna(subset=["song_id", "engagement_score"])
            df = (df.sort_values("engagement_score", ascending=False)
                    .drop_duplicates(subset=["song_id"], keep="first")
                    .head(10))
            if len(df) > 0:
                result["trending_chart"] = make_trending_chart(df)
    except Exception:
        pass

    try:
        path  = os.path.join(BASE, "Output", "User_Activity")
        files = glob.glob(os.path.join(path, "*.parquet"))
        if os.path.isdir(path) and files:
            adf = pd.read_parquet(path).head(15)
            if len(adf) > 0:
                result["heatmap_chart"] = make_heatmap_chart(adf)
    except Exception:
        pass

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=False)
