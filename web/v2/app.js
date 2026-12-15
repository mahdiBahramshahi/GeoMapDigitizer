'use strict';

const el = id => document.getElementById(id);
const corners = [];
const samples = [];
const cornerIds = ['TL', 'TR', 'BR', 'BL'];
const cornerNames = ['بالا چپ', 'بالا راست', 'پایین راست', 'پایین چپ'];
const number = value => value.toLocaleString('fa');
const historyKey = 'autogeoref_v2_history';
const jobPattern = /^[a-f0-9]{32}$/;
let localUrl = '', jobId = '', tool = '', firstCorner = null;
let revision = 0, pollTimer = 0, review = null, view = 'input';
let jobs = [];
try { jobs = JSON.parse(localStorage.getItem(historyKey) || '[]'); } catch { jobs = []; }

function showHistory() {
  const select = el('history');
  select.replaceChildren(new Option('انتخاب اجرا…', ''));
  for (const job of jobs) select.add(new Option(job.title, job.id));
  select.value = jobId;
  select.hidden = el('historyLabel').hidden = !jobs.length;
}
function showImage(url) {
  el('empty').hidden = true;
  el('sheet').hidden = false;
  if (el('scan').getAttribute('src') !== url) el('scan').src = url;
}
function setTip(text) { el('tip').textContent = text; }
function setError(text) { el('msg').textContent = text; }
function visibleFace(face) {
  const unit = review.units.get(face.unit);
  return view === 'pending' ? unit.pending : unit.visible;
}

function redraw() {
  const img = el('scan'), canvas = el('marks');
  if (!img.clientWidth || !img.clientHeight) return;
  const scale = Math.min(window.devicePixelRatio || 1, 3200 / Math.max(img.clientWidth, img.clientHeight));
  canvas.width = Math.max(1, Math.round(img.clientWidth * scale));
  canvas.height = Math.max(1, Math.round(img.clientHeight * scale));
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  if (view === 'input') {
    ctx.lineWidth = 2 * scale;
    ctx.strokeStyle = ctx.fillStyle = '#bf3626';
    ctx.font = `bold ${14 * scale}px sans-serif`;
    ctx.direction = 'ltr';
    ctx.beginPath();
    corners.forEach(([x, y], i) => {
      if (i) ctx.lineTo(x * w, y * h);
      else ctx.moveTo(x * w, y * h);
    });
    if (corners.length === 4) ctx.closePath();
    ctx.stroke();
    corners.forEach(([x, y], i) => {
      ctx.fillRect(x*w - 3, y*h - 3, 6, 6);
      ctx.fillText(cornerIds[i], x*w + 5, y*h - 4);
    });
    ctx.strokeStyle = '#007b61';
    for (const {box: [l, t, r, b]} of samples) ctx.strokeRect(l*w, t*h, (r-l)*w, (b-t)*h);
    if (firstCorner) ctx.fillRect(firstCorner[0]*w - 3, firstCorner[1]*h - 3, 6, 6);
    return;
  }
  if (!review || view === 'source') return;
  ctx.scale(w / review.width, h / review.height);
  ctx.lineWidth = (view === 'formations' ? 0.8 : 1.15) * review.width / img.clientWidth;
  ctx.lineJoin = 'round';
  ctx.strokeStyle = view === 'contacts' ? '#a20a69' : '#3d3730';
  for (const face of review.faces) {
    const unit = review.units.get(face.unit);
    if (!visibleFace(face)) continue;
    if (view === 'formations') {
      ctx.fillStyle = unit.color;
      ctx.fill(face.path, 'evenodd');
    } else if (view === 'pending') {
      ctx.fillStyle = 'rgba(255, 180, 0, .35)';
      ctx.strokeStyle = '#9b2046';
      ctx.fill(face.path, 'evenodd');
    }
    ctx.stroke(face.path);
  }
}
function loadGeometry(data) {
  const units = new Map(data.units.map(unit => [unit.id, {...unit, visible: true,
    pending: unit.code === 'REVIEW' && unit.name === 'نیازمند بازبینی'}]));
  const faces = data.faces.map(({unit, status, candidates, rings}) => {
    const path = new Path2D();
    for (const ring of rings) {
      path.moveTo(...ring[0]);
      for (let i = 1; i < ring.length; i++) path.lineTo(...ring[i]);
      path.closePath();
    }
    return {unit, status, candidates, path};
  });
  review = {width: data.width, height: data.height, units, faces};
  const list = el('unitList');
  list.replaceChildren();
  for (const unit of units.values()) {
    const label = document.createElement('label'), check = document.createElement('input');
    const swatch = document.createElement('i'), name = document.createElement('small');
    check.type = 'checkbox'; check.checked = true;
    check.onchange = () => { unit.visible = check.checked; redraw(); };
    swatch.style.backgroundColor = unit.color;
    name.textContent = unit.name;
    label.append(check, swatch, document.createTextNode(unit.code), name);
    list.append(label);
  }
  el('layers').hidden = false;
}
function showResult(mode) {
  view = mode;
  tool = ''; firstCorner = null;
  el('cancelPick').hidden = true;
  el('stage').style.cursor = mode === 'source' ? 'default' : 'pointer';
  const base = '/api/v2/jobs/' + jobId;
  showImage(base + '/' + (review ? 'source' : mode));
  el('scan').classList.toggle('paper', Boolean(review && mode === 'formations'));
  for (const b of el('modes').children) b.setAttribute('aria-pressed', String(b.dataset.mode === mode));
  const tips = {contacts: 'خط بنفش، مرز پلیگون روی اسکن است.', formations: 'روی یک پلیگون بزنید تا مشخصات آن را ببینید.', source: 'اسکن زمین‌مرجع همین اجرا'};
  el('layers').hidden = !review || mode === 'pending' || mode === 'source';
  setTip(mode === 'pending' ? 'روی ناحیه‌های مشخص‌شده بزنید تا علت و کدهای پیشنهادی را ببینید.' : tips[mode]);
  redraw();
}
function editMode(mode = '') {
  tool = mode; firstCorner = null; view = 'input';
  el('scan').classList.remove('paper');
  el('modes').hidden = true;
  el('cancelPick').hidden = !mode;
  el('stage').style.cursor = mode ? 'crosshair' : 'default';
  el('pickFrame').classList.toggle('on', mode === 'frame');
  el('pickSample').classList.toggle('on', mode === 'sample');
  if (localUrl) showImage(localUrl);
  updateEditor();
}
function updateEditor() {
  el('cornersNote').textContent = corners.length ? `${number(corners.length)} از ۴ گوشه انتخاب شده` : '';
  if (tool === 'frame') setTip(`گوشهٔ ${cornerNames[corners.length]} را بزنید.`);
  else if (tool === 'sample') setTip(firstCorner ? 'گوشهٔ مقابل نمونه را بزنید.' : 'گوشهٔ اول نمونه را بزنید.');
  else setTip('برای دیدن جزئیات، بزرگ‌نمایی را تغییر دهید.');
  const list = el('sampleList'); list.replaceChildren();
  samples.forEach((s, i) => {
    const li = document.createElement('li'), remove = document.createElement('button');
    remove.type = 'button'; remove.textContent = 'حذف';
    remove.onclick = () => { samples.splice(i, 1); updateEditor(); };
    li.append(s.code, remove); list.append(li);
  });
  redraw();
}
el('sheet').onclick = event => {
  const rect = el('sheet').getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width, y = (event.clientY - rect.top) / rect.height;
  if (view !== 'input') {
    if (!review || view === 'source') return;
    const ctx = el('marks').getContext('2d');
    ctx.save(); ctx.resetTransform();
    const face = review.faces.find(f => visibleFace(f) && ctx.isPointInPath(f.path, x * review.width, y * review.height, 'evenodd'));
    ctx.restore();
    if (!face) return setTip('در این نقطه پلیگون فعالی دیده نمی‌شود.');
    const u = review.units.get(face.unit);
    const parts = [u.code, u.name];
    const reasons = {similar_swatches: 'رنگ چند واحد نزدیک است', poor_color_match: 'رنگ داخل پلیگون با راهنما تطابق کافی ندارد',
      conflicting_codes: 'در پلیگون چند کد متفاوت خوانده شده است', source_code: 'کد چاپی روی شیت', source_pattern: 'الگوی چاپی راهنما',
      plain_fill: 'رنگ سازگار با نمونهٔ ساده و بدون نقش تکراری', mixed_evidence: 'ترکیب چند نوع شاهد'};
    if (reasons[face.status]) parts.push(reasons[face.status]);
    if (face.candidates) parts.push('کدهای پیشنهادی ' + face.candidates);
    setTip(parts.filter(Boolean).join(' · '));
    return;
  }
  if (!tool || !localUrl) return;
  if (tool === 'frame') {
    corners.push([x, y]);
    if (corners.length === 4) editMode();
  } else if (!firstCorner) firstCorner = [x, y];
  else {
    const [a, b] = firstCorner;
    if (a === x || b === y) return setError('نمونه باید مساحت داشته باشد.');
    samples.push({code: el('unitCode').value.trim(), name: el('unitName').value.trim(), box: [Math.min(x,a), Math.min(y,b), Math.max(x,a), Math.max(y,b)]});
    el('unitCode').value = el('unitName').value = '';
    editMode();
  }
  updateEditor();
};
el('pickFrame').onclick = () => {
  if (!localUrl) return setError('ابتدا نقشه را انتخاب کنید.');
  if (corners.length === 4) corners.length = 0;
  setError(''); editMode('frame'); el('stage').scrollIntoView({block: 'nearest'});
};
el('undoFrame').onclick = () => { corners.pop(); editMode(corners.length ? 'frame' : ''); };
el('pickSample').onclick = () => {
  if (!localUrl || !el('unitCode').value.trim()) return setError('ابتدا نقشه و کد سازند را انتخاب کنید.');
  setError(''); editMode('sample'); el('stage').scrollIntoView({block: 'nearest'});
};
el('cancelPick').onclick = () => editMode();
el('zoom').oninput = () => { el('sheet').style.width = el('zoom').value + '%'; redraw(); };
el('scan').onload = redraw;
window.addEventListener('resize', redraw);
for (const b of el('modes').children) b.onclick = () => showResult(b.dataset.mode);

function resetResult() {
  clearTimeout(pollTimer);
  review = null; jobId = ''; revision++;
  el('stats').textContent = el('log').textContent = '';
  el('modes').hidden = el('results').hidden = el('layers').hidden = el('pending').hidden = true;
  el('progress').hidden = true; el('start').disabled = false;
  setError('');
}
el('image').onchange = async () => {
  resetResult();
  const change = revision, file = el('image').files[0];
  history.replaceState(null, '', location.pathname);
  localStorage.removeItem('contact_job');
  if (localUrl) URL.revokeObjectURL(localUrl);
  localUrl = ''; corners.length = samples.length = 0;
  el('profile').value = el('georef').value = '';
  el('empty').hidden = false; el('sheet').hidden = true;
  editMode(); showHistory();
  if (!file) return;
  try {
    if (/\.tiff?$/i.test(file.name)) {
      const form = new FormData(); form.append('image', file);
      const r = await fetch('/api/v2/preview', {method: 'POST', body: form});
      if (!r.ok) throw Error('پیش‌نمایش TIFF خوانده نشد.');
      const blob = await r.blob();
      if (revision !== change) return;
      localUrl = URL.createObjectURL(blob);
    } else localUrl = URL.createObjectURL(file);
    showImage(localUrl);
  } catch (e) { if (revision === change) setError(e.message); }
};
function controls() {
  if (corners.length && corners.length !== 4) throw Error('برای زمین‌مرجع دستی هر چهار گوشه را مشخص کنید.');
  if (tool === 'sample') throw Error('انتخاب نمونهٔ رنگ را کامل کنید.');
  const options = {samples, crs: el('crs').value.trim()};
  if (corners.length) {
    if (el('georef').files.length) throw Error('فایل ژئورفرنس یا قاب دستی را انتخاب کنید.');
    const bounds = {};
    for (const key of ['west', 'east', 'south', 'north']) {
      if (!el(key).value) throw Error('مختصات هر چهار ضلع قاب را وارد کنید.');
      bounds[key] = Number(el(key).value);
    }
    if (!(bounds.west < bounds.east && bounds.south < bounds.north)) throw Error('ترتیب مختصات اضلاع درست نیست.');
    options.frame = {corners: Object.fromEntries(cornerIds.map((key,i) => [key, corners[i]])), bounds, crs: options.crs};
  }
  if (samples.length && el('profile').files.length) throw Error('نمونه‌های رنگ یا پروفایل JSON را انتخاب کنید.');
  return options;
}
async function poll(id) {
  const base = '/api/v2/jobs/' + id;
  try {
    const r = await fetch(base), data = await r.json();
    if (id !== jobId) return;
    if (!r.ok) throw Error(data.error);
    el('progress').hidden = false; el('log').textContent = data.log || '';
    const statuses = {queued: 'در صف اجرا', running: 'در حال پردازش…', failed: 'پردازش متوقف شد.', completed: 'خروجی ذخیره شد.'};
    el('status').textContent = statuses[data.status];
    if (data.status === 'failed') throw Error((data.log || '').trim().split('\n').at(-1));
    if (data.status !== 'completed') { pollTimer = setTimeout(() => poll(id), 1300); return; }
    if (!data.archive) throw Error('فایل خروجی این اجرا پیدا نشد.');
    el('archive').href = base + '/archive'; el('quality').href = base + '/quality';
    el('results').hidden = false;
    const [quality, response] = await Promise.all([fetch(base + '/quality').then(res => res.json()), fetch(base + '/review')]);
    const geometry = response.ok ? await response.json() : null;
    if (id !== jobId) return;
    if (geometry) loadGeometry(geometry);
    el('stats').textContent = `${number(quality.polygons)} پلیگون · ${number(quality.interior_rings)} حلقهٔ داخلی`;
    if (geometry) {
      const pending = review.faces.filter(f => review.units.get(f.unit).pending).length;
      el('pending').hidden = !pending;
      if (pending) el('stats').textContent += ` · ${number(pending)} پلیگون نیازمند بازبینی`;
      if (pending && Number.isFinite(quality.review_fraction_grid_area)) {
        const share = quality.review_fraction_grid_area.toLocaleString('fa', {style: 'percent', maximumSignificantDigits: 3});
        el('stats').textContent += ` (${share} از سطح تصویر)`;
      }
    }
    if (quality.legend_method === 'unnamed_color_groups') el('status').textContent = 'خروجی با شناسه‌های رنگی موقت ذخیره شد.';
    el('modes').hidden = false; el('start').disabled = false; showResult('contacts');
  } catch (e) { if (id === jobId) { setError(e.message); el('start').disabled = false; } }
}
function selectJob(id) {
  resetResult(); jobId = id; showHistory();
  localStorage.setItem('contact_job', id);
  history.replaceState(null, '', '#' + id);
  poll(id);
}
el('history').onchange = () => { if (jobPattern.test(el('history').value)) selectJob(el('history').value); };
el('job').onsubmit = async event => {
  event.preventDefault();
  let options;
  try { options = controls(); } catch (e) { setError(e.message); return; }
  const form = new FormData(event.target), name = el('image').files[0].name;
  form.append('options', JSON.stringify(options));
  resetResult(); const change = revision;
  el('start').disabled = true; el('progress').hidden = false;
  el('status').textContent = 'در حال ارسال فایل…'; editMode();
  try {
    const r = await fetch('/api/v2/jobs', {method: 'POST', body: form}), d = await r.json();
    if (revision !== change) return;
    if (!r.ok) throw Error(d.error);
    jobs.unshift({id: d.job_id, title: name + ' · ' + new Date().toLocaleString('fa', {dateStyle: 'short', timeStyle: 'short'})});
    localStorage.setItem(historyKey, JSON.stringify(jobs));
    selectJob(d.job_id); el('start').disabled = true;
  } catch (e) { if (revision === change) { setError(e.message); el('start').disabled = false; } }
};
showHistory();
const last = location.hash.slice(1) || localStorage.getItem('contact_job');
if (jobPattern.test(last)) selectJob(last);
