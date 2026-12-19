"""Автономный HTML для просмотра результатов без запущенных контейнеров."""
from html import escape
from pathlib import Path


def n(x, digits=3):
    return f'{x:.{digits}f}'.replace('.', ',')


def pct(x):
    return n(x*100, 1) + ' %'


def table(headers, rows, highlight=None):
    th = ''.join(f'<th>{h}</th>' for h in headers)
    tr = ''
    for i, row in enumerate(rows):
        cols = ''.join(f'<td>{val}</td>' for val in row)
        attr = ' class="focus"' if i == highlight else ''
        tr += f'<tr{attr}>{cols}</tr>'
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def scale(value):
    return (f'<div class="scale"><span style="width:{value*100:.3f}%"></span></div>'
            f'<strong>{n(value)}</strong>')


def page(title, intro, body, conclusion):
    return f'<h1>{title}</h1><p>{intro}</p>{body}<aside>{conclusion}</aside>'


def export(path, label, title, pages, source):
    nav = ''.join(f'<a href="#{key}">{text}</a>' for key, text, html in pages)
    parts = ''.join(f'<section id="{key}">{html}</section>' for key, text, html in pages)
    result = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>_TITLE_</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#142d40;background:#f7f9fa;font-family:"Segoe UI",Arial,sans-serif;
 font-size:clamp(16px,1.52vw,22px);font-variant-numeric:tabular-nums}
header{background:#102e40;color:white}main,.shell{width:min(92%,1240px);margin:auto}
.top{display:flex;align-items:baseline;gap:22px;padding:24px 0 17px;flex-wrap:wrap}
b{font-weight:650}header b{font-size:1.13em;letter-spacing:-.3px}header span{font-size:.77em;color:#a6e5d7}
nav{display:flex;gap:clamp(14px,3vw,48px);overflow:auto;font-weight:600;font-size:.88em}
a{color:#11665f;text-underline-offset:.2em}nav a{text-decoration:none;white-space:nowrap;color:#c3d6e0;
 border-bottom:4px solid transparent;padding:8px 0 14px}nav a.on,nav a:hover{color:white;border-color:#66d5ba}
h1{font-size:clamp(28px,3.2vw,48px);letter-spacing:-.035em;margin:28px 0 8px;line-height:1.18}
p{margin:0 0 22px;line-height:1.47;color:#385364}
.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;text-align:right;background:white}
td,th{padding:13px 15px;border-bottom:1px solid #d6e1e4}
th{font-size:.81em;background:#e6edf1;color:#385364;font-weight:600}
td:first-child,th:first-child{text-align:left}td:first-child{font-weight:550}
.focus{background:#dbf4eb;color:#094b41}
aside{font-size:1em;font-weight:500;line-height:1.5;margin:22px 0 12px;border-left:4px solid #168172;padding:2px 0 2px 17px}
.scale{width:min(17vw,235px);display:inline-block;margin-right:15px;background:#dce7ea;height:.68em}
.scale span{display:block;background:#188478;height:100%}strong{font-weight:650}
footer{display:flex;justify-content:space-between;font-size:.72em;gap:15px;color:#516875;
 border-top:1px solid #cad7da;margin:24px 0 0;padding:14px 0 18px}
code{font-size:.9em}pre{padding:18px 22px;background:#173649;color:#e3faf7;white-space:pre-wrap;
 line-height:1.55;font: .9em/1.5 Consolas, monospace;overflow-wrap:anywhere}
@media(max-width:720px){.top{gap:4px;padding-top:14px}header span{width:100%}
td,th{padding:10px}.scale{display:none}footer{display:block}}
@media print{section[hidden]{display:block!important}section{break-before:page}nav,footer{display:none}}
</style><header><div class="shell"><div class="top"><b>_TITLE_</b><span>_LABEL_</span></div>
<nav>_NAV_</nav></div></header><main>_PARTS_<footer><span>_SOURCE_</span><span>Переключение разделов клавишами ← и →</span></footer></main>
<script>
const links=[...document.querySelectorAll('nav a')], sections=[...document.querySelectorAll('section')];
function show(){let pos=Math.max(0,links.findIndex(a=>a.hash===location.hash));
sections.forEach((s,i)=>{s.hidden=i!==pos;links[i].classList.toggle('on',i===pos)});
window.scrollTo(0,0)}
window.addEventListener('hashchange',show);show();
window.addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
const i=links.findIndex(a=>a.classList.contains('on'));links[(i+(e.key==='ArrowRight'?1:-1)+links.length)%links.length].click()})
</script></html>"""
    for key, value in {'TITLE': escape(title), 'LABEL': escape(label), 'NAV': nav,
                       'PARTS': parts, 'SOURCE': source}.items():
        result = result.replace('_' + key + '_', value)
    Path(path).write_text(result, encoding='utf8')
