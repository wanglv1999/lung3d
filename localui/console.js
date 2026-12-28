'use strict';

const $ = (id) => document.getElementById(id);
const HDR = { 'X-Lung3D': '1' };
const LS_KEY = 'lung3d.console.params.v1';

let ENV = null;
let ES = null;
let lastSeq = 0;
let browserTarget = null;   // {inputId, kind}
let browserCur = '';
let browserSel = null;
let stateTimer = null;

/* ---------------- 参数记忆 ---------------- */
const FIELDS = ['inp', 'out', 'device', 'score', 'lesion', 'vessel', 'model'];
const CHECKS = ['fast', 'no_nodules', 'lobes', 'lobe_fine', 'vessel_refine', 'upload_pack', 'ggo_faint'];

function saveParams() {
  const o = {};
  FIELDS.forEach((k) => { const el = $(k); if (el) o[k] = el.value; });
  CHECKS.forEach((k) => { const el = $(k); if (el) o[k] = el.checked; });
  try { localStorage.setItem(LS_KEY, JSON.stringify(o)); } catch (e) {}
}

function loadParams() {
  let o = null;
  try { o = JSON.parse(localStorage.getItem(LS_KEY) || 'null'); } catch (e) {}
  if (!o) return;
  // 2026-12-28 敏感模式改为默认开启：旧版本存下的 false 只迁移一次，之后仍可手动关
  if (o.ggo_faint === false) {
    try {
      if (!localStorage.getItem('lung3d.ggo_faint.default_on')) {
        o.ggo_faint = true;
        localStorage.setItem('lung3d.ggo_faint.default_on', '1');
      }
    } catch (e) { o.ggo_faint = true; }
  }
  FIELDS.forEach((k) => { if (o[k] !== undefined && $(k)) $(k).value = o[k]; });
  CHECKS.forEach((k) => { if (o[k] !== undefined && $(k)) $(k).checked = !!o[k]; });
}

/* ---------------- 日志 ---------------- */
function clean(s) {
  return String(s)
    .replace(/\x1b\[[0-9;]*[A-Za-z]/g, '')
    .replace(/\r/g, '')
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g, '');
}

function classify(line) {
  if (/^!!!/.test(line)) return 'err';
  if (/WARN|警告|失败|Error|Traceback/.test(line)) return 'warn';
  if (/^>>>|^---|^==========/.test(line)) return 'sys';
  return '';
}

function appendLog(text) {
  const el = $('log');
  const line = clean(text);
  if (!line) return;
  const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
  const span = document.createElement('span');
  const cls = classify(line);
  if (cls) span.className = cls;
  span.textContent = line + '\n';
  el.appendChild(span);
  if ($('autoScroll').checked && nearBottom) el.scrollTop = el.scrollHeight;
}

/* ---------------- SSE ---------------- */
function openStream() {
  closeStream();
  ES = new EventSource('/api/stream?from=' + lastSeq);
  ES.onmessage = (ev) => {
    let it;
    try { it = JSON.parse(ev.data); } catch (e) { return; }
    if (it.n) lastSeq = it.n;
    appendLog(it.s);
  };
  ES.addEventListener('end', () => { closeStream(); refreshState(); });
  ES.onerror = () => { closeStream(); };
}

function closeStream() {
  if (ES) { try { ES.close(); } catch (e) {} ES = null; }
}

/* ---------------- 状态 ---------------- */
function setRunning(on) {
  $('start').disabled = on;
  $('stop').disabled = !on;
  $('forceStop').disabled = !on;
  ['inp', 'out', 'device', 'score', 'lesion', 'vessel', 'model', ...CHECKS].forEach((k) => {
    if ($(k)) $(k).disabled = on;
  });
}

function setPill(kind, text) {
  const p = $('statePill');
  p.className = 'pill ' + kind;
  p.textContent = text;
}

function refreshState() {
  fetch('/api/state').then((r) => r.json()).then((st) => {
    const running = !!st.running;
    setRunning(running);

    const [i, total] = st.progress || [0, 0];
    const pct = total > 0 ? Math.min(100, (i / total) * 100) : 0;
    const bar = $('bar');
    bar.style.width = pct + '%';

    if (running) {
      setPill('running', '运行中');
      bar.className = 'bar-fill';
      $('statusText').textContent = total
        ? '正在处理第 ' + Math.min(i + 1, total) + ' 个病例…'
        : '正在初始化…';
      $('progressText').textContent = total ? i + ' / ' + total + ' 个病例' : '';
    } else if (st.result) {
      const ok = st.result.ok || 0;
      const failed = st.result.failed || 0;
      const bad = st.result.crashed || failed > 0;
      setPill(bad ? 'err' : 'done', bad ? '已结束（有失败）' : '已完成');
      bar.className = 'bar-fill ' + (bad ? 'err' : 'done');
      bar.style.width = ok ? '100%' : pct + '%';
      $('statusText').textContent = '完成：成功 ' + ok + ' 例' + (failed ? '，失败 ' + failed + ' 例' : '');
      $('progressText').textContent = total ? ok + ' / ' + total : '';
      $('openOut').disabled = !st.output;
      $('viewFirst').disabled = !(ok > 0 && st.output);
    } else {
      setPill('idle', '空闲');
      $('statusText').textContent = '就绪。选好输入路径即可开始。';
      $('progressText').textContent = '';
    }
  }).catch(() => {});
}

function startPolling() {
  if (stateTimer) return;
  stateTimer = setInterval(refreshState, 1500);
}

/* ---------------- 目录浏览 ---------------- */
function openBrowser(targetId, kind) {
  browserTarget = { id: targetId, kind: kind || 'dir' };
  browserSel = null;
  const cur = $(targetId).value.trim();
  $('browsePickFile').classList.add('hidden');
  $('browser').classList.remove('hidden');
  browseTo(cur || '');
}

function closeBrowser() {
  $('browser').classList.add('hidden');
  browserTarget = null;
}

function browseTo(path) {
  fetch('/api/browse?path=' + encodeURIComponent(path))
    .then((r) => r.json())
    .then((d) => {
      if (d.error) { toast(d.error); return; }
      browserCur = d.path || '';
      browserSel = null;
      $('browsePath').textContent = browserCur || '此电脑';
      const list = $('browseList');
      list.innerHTML = '';
      (d.dirs || []).forEach((it) => {
        const li = document.createElement('li');
        li.innerHTML = '<span class="ico">▸</span>';
        const t = document.createElement('span');
        t.textContent = it.name;
        li.appendChild(t);
        li.onclick = () => browseTo(it.path);
        list.appendChild(li);
      });
      (d.files || []).forEach((it) => {
        const li = document.createElement('li');
        li.innerHTML = '<span class="ico">·</span>';
        const t = document.createElement('span');
        t.textContent = it.name;
        li.appendChild(t);
        li.onclick = () => {
          [...list.children].forEach((c) => c.classList.remove('sel'));
          li.classList.add('sel');
          browserSel = it.path;
          $('browsePickFile').classList.remove('hidden');
        };
        list.appendChild(li);
      });
      $('browseUp').disabled = !d.parent;
      $('browseUp').onclick = () => d.parent && browseTo(d.parent);
    })
    .catch(() => toast('读取目录失败'));
}

/* ---------------- 动作 ---------------- */
function startRun() {
  const body = {
    input: $('inp').value.trim(),
    output: $('out').value.trim(),
    device: $('device').value,
    fast: $('fast').checked,
    no_nodules: $('no_nodules').checked,
    nodule_score: parseFloat($('score').value) || 0.3,
    nodule_model: $('model').value.trim(),
    lobes: $('lobes').checked,
    lobes_fast: !$('lobe_fine').checked,
    vessel_refine: $('vessel_refine').checked,
    vessel_min_d: parseFloat($('vessel').value) || 3.0,
    upload_pack: $('upload_pack').checked,
    ggo_faint: $('ggo_faint').checked,
    lesion_min_mm: parseFloat($('lesion').value) || 4.0,
  };
  if (!body.input) { toast('请先填输入路径'); $('inp').focus(); return; }

  saveParams();
  $('log').innerHTML = '';
  lastSeq = 0;

  fetch('/api/start', {
    method: 'POST',
    headers: { ...HDR, 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).then(async (r) => {
    const d = await r.json().catch(() => ({}));
    if (!r.ok) { toast(d.error || ('启动失败 ' + r.status)); return; }
    setRunning(true);
    setPill('running', '运行中');
    if (d.output) $('out').value = d.output;
    lastSeq = typeof d.from === 'number' ? d.from : 0;
    openStream();
    refreshState();
  }).catch(() => toast('启动失败：控制台连接异常'));
}

function stopRun(force) {
  fetch(force ? '/api/force-stop' : '/api/stop', { method: 'POST', headers: HDR })
    .then((r) => r.json())
    .then(() => toast(force ? '已强制结束' : '已请求停止，当前病例跑完后停止'))
    .catch(() => toast('停止请求失败'));
}

function openFolder() {
  const p = $('out').value.trim();
  if (!p) { toast('还没有输出目录'); return; }
  fetch('/api/open-folder', {
    method: 'POST',
    headers: { ...HDR, 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: p }),
  }).then((r) => r.json()).then((d) => { if (d.error) toast(d.error); });
}

function viewResult() {
  const p = $('out').value.trim();
  if (!p) { toast('还没有输出目录'); return; }
  $('viewFirst').disabled = true;
  $('viewFirst').textContent = '正在生成…';
  toast('首次查看需要生成三维缓存，约 1 分钟');
  fetch('/api/view', {
    method: 'POST',
    headers: { ...HDR, 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: p }),
  }).then(async (r) => {
    const d = await r.json().catch(() => ({}));
    if (d.url) window.open(d.url, '_blank');
    else toast(d.error || '打开失败');
  }).catch(() => toast('打开失败'))
    .finally(() => {
      $('viewFirst').disabled = false;
      $('viewFirst').textContent = '网页查看结果';
    });
}

let toastTimer = null;
function toast(msg) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.remove('hidden');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add('hidden'), 4200);
}

/* ---------------- 绑定 ---------------- */
document.querySelectorAll('[data-browse]').forEach((b) => {
  b.onclick = () => openBrowser(b.dataset.browse, b.dataset.kind);
});
$('browseClose').onclick = closeBrowser;
$('browsePick').onclick = () => {
  if (!browserTarget) return;
  $(browserTarget.id).value = browserCur;
  saveParams();
  closeBrowser();
};
$('browsePickFile').onclick = () => {
  if (!browserTarget || !browserSel) return;
  $(browserTarget.id).value = browserSel;
  saveParams();
  closeBrowser();
};
$('browser').addEventListener('click', (e) => {
  if (e.target === $('browser')) closeBrowser();
});

$('start').onclick = startRun;
$('stop').onclick = () => stopRun(false);
$('forceStop').onclick = () => stopRun(true);
$('openOut').onclick = openFolder;
$('viewFirst').onclick = viewResult;
$('clearLog').onclick = () => { $('log').innerHTML = ''; };

FIELDS.forEach((k) => $(k) && ($(k).onchange = saveParams));
CHECKS.forEach((k) => $(k) && ($(k).onchange = saveParams));

/* 肺叶精细模型跟随肺叶开关联动，避免误解 */
$('lobes').onchange = () => {
  $('lobe_fine').disabled = !$('lobes').checked || $('lobes').disabled;
  saveParams();
};
$('lobes').onchange();

loadParams();
refreshState();
startPolling();
