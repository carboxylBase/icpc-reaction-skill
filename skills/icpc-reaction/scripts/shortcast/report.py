"""A self-contained review page beside each job's local media files."""

from __future__ import annotations

import re
from html import escape
from pathlib import Path
from urllib.parse import quote

_MODES = {
    "prepare": ("准备预览", "核对出场时间、角色编号和参考图，再开始生成。"),
    "replay": ("历史回放", "右侧为已有素材，仅用于验证审片流程。本次没有重新生成。"),
    "import": ("导入结果", "对比导入的片段与驱动原片。"),
    "render": ("本次生成", "对比本次模型输出与驱动原片。"),
}
_STRATEGIES = {"auto": "自动", "single": "单参考", "manual": "手动", "first_visible": "首次可见"}
_REASONS = {
    "early_entry": ("提前入场", "编号出现前，画面已出现新的目标色块。"),
    "unexpected": ("意外出场", "当前没有可见编号，但出现了新的目标色块。"),
    "misplaced": ("疑似错位", "目标颜色集中在编号区域以外。"),
    "missing": ("疑似缺失", "编号区域内的目标颜色不足。"),
    "face_like": ("疑似真人脸", "编号区域内出现类似正面人脸的结构，请对照原片。"),
}


def _text(value):
    return escape(str(value), quote=True)


def _range(start, end):
    return f"第 {start} 帧" if end == start + 1 else f"第 {start}–{end - 1} 帧"


def _jump(frame, label):
    return f'<button class="jump" data-jump="{int(frame)}">{_text(label)}</button>'


def _video(path, label):
    return f"""<figure>
        <figcaption>{_text(label)}<a href="{path}" target="_blank" rel="noopener">打开视频 ↗</a></figcaption>
        <video src="{path}" aria-label="{_text(label)}" muted playsinline preload="auto"></video>
    </figure>"""


def _track(actor, total):
    name = _text(actor["id"])
    color = str(actor.get("color", ""))
    color = color if re.fullmatch(r"#[0-9a-fA-F]{6}", color) else "#82929a"
    slot = {"red": "红", "green": "绿", "blue": "蓝"}.get(actor["slot"], "未知")
    intervals = []
    for start, end in actor["visible"]:
        start, end = int(start), int(end)
        intervals.append(
            f'<button data-jump="{start}" title="{name} · {_range(start, end)}" '
            f'aria-label="{name} · {_range(start, end)}" '
            f'style="left:{start / total:.4%};width:{(end - start) / total:.4%}"></button>'
        )
    best = int(actor["candidate"])
    return f"""<div class="track" style="--actor:{color}">
        <span class="identity"><i></i><b>{name}</b><small>{slot}色编号</small></span>
        <div class="bar">{"".join(intervals)}</div>
        {_jump(best, f"候选帧 {best}")}
    </div>"""


def _flag(flag):
    start, end = int(flag["start"]), int(flag["end"])
    reason = flag["reason"]
    title, note = _REASONS.get(reason, (reason, "请检查这段画面。"))
    return f"""<button class="flag" data-jump="{start}" data-end="{end}">
        <strong>{_text(title)}</strong><b>{_text(flag["actor"])}</b>
        <span>{_text(note)}</span><em>{_range(start, end)} ↗</em>
    </button>"""


def _asset(filename, label):
    # Generated references are direct children of files/, even on Windows.
    name = str(filename)
    if not name.lower().endswith(".png") or any(c in name for c in "/\\:"):
        raise ValueError("参考图必须是 files 目录内的 PNG 文件名")
    url = "files/" + quote(name, safe="")
    return f"""<a href="{url}" target="_blank" rel="noopener">
        <img src="{url}" alt="{label}"><span>{label} ↗</span></a>"""


def _window(number, window, total):
    rows = []
    start = int(window["start"])
    end = min(total, start + int(window["length"]))
    for i, ref in enumerate(window["refs"]):
        placements = [
            _jump(pose["frame"], f"{actor} · 第 {int(pose['frame'])} 帧")
            for actor, pose in ref.get("placement", {}).items()
            if "frame" in pose
        ]
        title = "主参考" if i == 0 else "补充参考"
        for actor, width in ref.get("matte_fixes", {}).items():
            placements.append(f"<span>{_text(actor)} 参考图修边 {int(width)} 像素</span>")
        rows.append(f"""<div class="pair">
            <div>{_asset(ref["image"], title)}{_asset(ref["mask"], "编号图")}</div>
            <footer>{"".join(placements)}</footer>
        </div>""")
    return f"""<article><h3>窗口 {number} {_jump(start, _range(start, end))}
        <small>重叠 {int(window["overlap"])} 帧</small></h3>
        <div class="pairs">{"".join(rows)}</div>
        <details><summary>查看生成提示词</summary><p>{_text(window["prompt"])}</p></details>
    </article>"""


def write_report(folder: Path, manifest: dict, result: dict | None = None) -> None:
    """Write only review.html. Frame ranges shown to viewers include both ends."""
    frames, fps = int(manifest["frames"]), int(manifest["fps"])
    offset = int(manifest["source"]["start"])
    mode = result.get("mode", "") if result is not None else "prepare"
    title, hint = _MODES.get(mode, ("结果审阅", "请核实结果来源。"))
    strategy = manifest["strategy"]
    strategy = _text(_STRATEGIES.get(strategy, strategy))
    if manifest.get("entry_split"):
        strategy = "按入场时间分窗"
    warnings = [*manifest.get("warnings", []), *(result or {}).get("warnings", [])]
    notes = "".join(f"<li>{_text(w)}</li>" for w in dict.fromkeys(warnings))
    if notes:
        notes = f"<aside><strong>注意事项</strong><ul>{notes}</ul></aside>"
    link = ""
    if (folder / "final.mp4").is_file():
        link = '<a class="final" href="final.mp4" target="_blank" rel="noopener">查看合成片 ↗</a>'
    videos = _video("files/drive.mp4", "驱动原片")
    if (folder / "tracks.mp4").is_file():
        if result is None:
            videos += _video("tracks.mp4", "跟踪预览 · 颜色代表编号")
        else:
            link += ' <a href="tracks.mp4" target="_blank" rel="noopener">查看跟踪 ↗</a>'
    review = ""
    if result is not None:
        videos += _video("result.mp4", title)
        flags = result["flags"]
        rows = "".join(_flag(f) for f in flags)
        if flags:
            status = f"{len(flags)} 个区间待复核"
        elif not result.get("first_visible", manifest["actors"]):
            status = "没有可检查的角色颜色"
        else:
            status = "自动筛查未发现异常"
        screened = (
            "已筛查目标区域内的疑似真人脸。"
            if result.get("face_screened")
            else "本次未进行人脸筛查。"
        )
        review = f"""<section><h2>逐帧检查 <small>{status}</small></h2>
            {rows}<p>按目标颜色和编号位置筛查。{screened}请目检动作、遮挡和脸部细节。连续帧可能重复触发。</p>
        </section>"""
    tracks = "".join(_track(a, frames) for a in manifest["actors"])
    windows = "".join(_window(i, w, frames) for i, w in enumerate(manifest["windows"], 1))
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · {_text(folder.name)} · Shortcast</title>
<style>{_CSS}</style></head>
<body><main data-count="{frames}" data-fps="{fps}" data-offset="{offset}">
<header><span class="brand"><i></i> Shortcast</span><span>{_text(folder.name)}</span>{link}</header>
<div class="heading"><h1>角色替换审片 <span class="mode {_text(mode)}">{title}</span></h1>
<span class="stats">{frames / fps:.2f} 秒 · {frames} 帧 · {fps} fps</span></div>
<p>{hint}</p>
<div class="player">
    <div class="screens">{videos}</div>
    <div class="controls">
        <button id="play">▶ 播放</button>
        <button id="prev" aria-label="上一帧" title="上一帧（←）">−1</button>
        <button id="next" aria-label="下一帧" title="下一帧（→）">+1</button>
        <output id="counter"></output><span id="source"></span>
    </div>
    <input type="range" aria-label="片内帧号" min="0" max="{frames - 1}" value="0" step="1">
    <p id="error" role="alert" hidden></p>
</div>
<div class="tip">帧号从 0 开始，区间含首尾。空格播放或暂停，左右键逐帧查看。点击色条或告警可跳转。</div>
{notes}{review}
<section><h2>角色出场 <small>色条表示编号可见区间</small></h2>{tracks}</section>
<section><h2>参考图与编号 <small>{strategy}选择 · {len(manifest["windows"])} 个窗口</small></h2>
{windows}</section>
</main><script>{_JS}</script></body></html>"""
    (folder / "review.html").write_text(page, encoding="utf-8")


_CSS = """
:root{--ink:#192d31;--sub:#56696a;--line:#d7dfdc;--accent:#00695c;--warn:#934716}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f5f7f5;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;
    font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{width:min(1160px,94%);margin:auto;padding-bottom:64px}
header,.heading,h1,h2,h3,.controls,.identity,figcaption,footer{display:flex;align-items:center;gap:12px}
header{min-height:64px;border-bottom:1px solid var(--line);font-size:14px;color:var(--sub)}
.brand{font-weight:750;color:var(--ink);font-size:18px;white-space:nowrap}
.brand i{display:inline-block;width:19px;height:15px;background:linear-gradient(90deg,#008f78 44%,transparent 44% 56%,#254348 56%);border-radius:3px}
.final{margin-left:auto;white-space:nowrap}
a,.jump{color:var(--accent);text-decoration:none}
a:hover,.jump:hover{text-decoration:underline;text-underline-offset:4px}
button,summary,input{cursor:pointer;font:inherit;color:inherit}
button{padding:0;background:none;border:none}
:focus-visible{outline:3px solid #399fce;outline-offset:3px}
.heading,h1,h2,h3,footer{flex-wrap:wrap}
.heading{margin-top:24px;justify-content:space-between;gap:0}
h1,h2,h3,p,figure,ul{margin:0}
h1{font-size:clamp(22px,3.6vw,30px);letter-spacing:-.03em}
h2{font-size:20px;margin-bottom:12px}
h3{font-size:16px;margin-bottom:14px}
small,.stats,.tip,p{color:var(--sub);font-size:14px;font-weight:400}
.mode{padding:3px 10px;background:#dcefe7;color:var(--accent);font-size:13px;letter-spacing:.04em;border-radius:5px}
.replay,aside{background:#fff0d5;color:var(--warn)}
.player{background:#142224;color:white;border-radius:13px;margin:16px 0 8px;padding:0 16px 12px;scroll-margin-top:8px}
.screens,.pairs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,405px),1fr));column-gap:14px}
figcaption{justify-content:space-between;padding:10px 0;font-weight:600;font-size:14px}
figcaption a{font-size:13px;color:#bdd3d0;font-weight:400}
video{display:block;background:#090f10;width:100%;max-height:58vh;object-fit:contain;border-radius:5px;cursor:pointer}
.controls{margin:14px 0 6px;gap:8px;font-size:14px;flex-wrap:wrap}
.controls button{border-radius:6px;background:#2f4245;min-width:42px;padding:7px 10px;font-weight:600}
#play{background:#93f2cf;color:#113c35;min-width:86px}
.controls button:hover{filter:brightness(1.18)}
#counter{margin-left:6px}
#source{margin-left:auto;color:#b8ceca}
input[type=range]{display:block;width:100%;height:26px;margin:0;accent-color:#93f2cf}
#error{color:#ffcd87}
.tip,footer,.jump{font-size:13px}
aside{border-left:3px solid #c87526;margin-top:16px;padding:10px 20px}
ul{padding-left:20px}
section{margin-top:28px}
.flag{display:grid;grid-template-columns:7em minmax(6em,1fr) 3fr auto;align-items:center;gap:10px;
    width:100%;text-align:left;padding:13px 15px;background:white;border-bottom:1px solid var(--line)}
.flag strong{color:var(--warn)}
.flag span{color:var(--sub);font-size:14px}
.flag em{color:var(--accent);font-style:normal}
.flag:hover,.flag.here{background:#fff3dd}
.flag.here{box-shadow:inset 3px 0 #c87526}
section p{margin-top:8px}
.track{display:grid;grid-template-columns:minmax(160px,21%) 1fr 100px;gap:12px;align-items:center;padding:9px 0}
.identity{gap:8px}
.identity i{width:13px;height:13px;flex-shrink:0;border-radius:50%;background:var(--actor);box-shadow:inset 0 0 0 1px #0002}
.identity small{white-space:nowrap}
.bar{height:16px;position:relative;background:#e1e6e4;border-radius:4px}
.bar button{position:absolute;top:0;bottom:0;background:var(--actor);min-width:2px;box-shadow:inset 0 0 0 1px #0002;border-radius:4px}
.bar button:hover{filter:brightness(.85)}
.bar:after{content:"";position:absolute;left:var(--head,0);top:-4px;bottom:-4px;width:2px;background:#17292d;
    box-shadow:0 0 0 1px white;pointer-events:none}
article{background:white;border:1px solid var(--line);border-radius:11px;padding:18px;margin-top:12px}
.pair>div{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.pair a{font-size:13px;color:var(--sub)}
.pair img{width:100%;display:block;border-radius:5px;margin-bottom:4px}
footer{gap:10px;margin:6px 0 12px}
details{border-top:1px solid var(--line);padding-top:10px;color:var(--sub);font-size:14px}
details p{white-space:pre-wrap}
@media(max-width:900px){video{max-height:32vh}.player{padding:0 10px 10px}}
@media(max-width:640px){
    header{min-height:54px;gap:8px;font-size:12px}.brand{font-size:15px}
    .heading{margin-top:16px}.stats,.tip,small,p{font-size:13px}
    #source{display:none}#counter{font-size:12px;margin:0}
    .controls{gap:5px}.controls button{padding:6px;min-width:34px}#play{min-width:72px}
    .flag{grid-template-columns:1fr 1fr auto;gap:6px;font-size:13px;padding:11px}
    .flag span{grid-row:2;grid-column:1/-1;font-size:13px}
    .track{grid-template-columns:1fr auto}.bar{grid-column:1/-1;grid-row:2}
    article{padding:12px}
}
"""


_JS = """
const $ = selector => document.querySelector(selector);
const page = $('main'), slider = $('input'), play = $('#play');
const videos = [...document.querySelectorAll('video')];
const master = videos[videos.length-1], drive = videos[0];
const flags = document.querySelectorAll('.flag');
const fps = Number(page.dataset.fps), count = Number(page.dataset.count);
let current = 0, playing = false, animation, run = 0;

function show(frame) {
    current = frame;
    slider.value = frame;
    $('#counter').textContent = '第 ' + frame + ' 帧 · ' + (frame/fps).toFixed(2) + ' 秒';
    $('#source').textContent = '原片采样帧 ' + (Number(page.dataset.offset)+frame) + ' · ' + fps + ' fps';
    page.style.setProperty('--head', (100*(frame+.5)/count) + '%');
    for (const row of flags) {
        row.classList.toggle('here', frame >= +row.dataset.jump && frame < +row.dataset.end);
    }
}

function seek(frame) {
    ++run;
    playing = false;
    cancelAnimationFrame(animation);
    play.textContent = '▶ 播放';
    show(Math.max(0, Math.min(frame, count-1)));
    for (const video of videos) {
        video.pause();
        // Seek inside the frame, avoiding rounding onto the previous sample.
        video.currentTime = (current+.25)/fps;
    }
}

function tick() {
    if (!playing) return;
    const frame = Math.floor(master.currentTime*fps);
    if (frame >= count || master.ended) return seek(count-1);
    if (frame !== current) show(frame);
    if (!drive.seeking && Math.abs(drive.currentTime-master.currentTime) > .65/fps) {
        drive.currentTime = master.currentTime;
    }
    animation = requestAnimationFrame(tick);
}

function failed() {
    seek(current);
    $('#error').textContent = '视频无法播放。请确认媒体文件与本页保持原有目录结构，或点击“打开视频”单独查看。';
    $('#error').hidden = false;
}

async function toggle() {
    if (playing) return seek(current);
    if (current === count-1) seek(0);
    const session = ++run;
    playing = true;
    play.textContent = 'Ⅱ 暂停';
    $('#error').hidden = true;
    try {
        await Promise.all(videos.map(video => video.play()));
        if (session === run) tick();
    } catch {
        if (session === run) failed();
    }
}

show(0);
play.onclick = toggle;
$('#prev').onclick = () => seek(current-1);
$('#next').onclick = () => seek(current+1);
slider.oninput = () => seek(Number(slider.value));
for (const video of videos) {
    video.onclick = toggle;
    video.onerror = failed;
    if (video.error) failed();
}
document.addEventListener('visibilitychange', () => {
    if (document.hidden && playing) seek(current);
});
document.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.code === 'Space') {
        if (event.target.closest('button,summary,a')) return;
        event.preventDefault();
        toggle();
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
        event.preventDefault();
        seek(current + (event.key === 'ArrowLeft' ? -1 : 1));
    }
});
for (const button of document.querySelectorAll('[data-jump]')) {
    button.onclick = () => {
        seek(+button.dataset.jump);
        slider.focus({preventScroll:true});
        $('.player').scrollIntoView({block:'nearest'});
    };
}
"""
