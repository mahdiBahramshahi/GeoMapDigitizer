'use strict';

const el = id => document.getElementById(id);
const corners = [];
const samples = [];
const cornerIds = ['TL', 'TR', 'BR', 'BL'];
const cornerNames = ['بالا چپ', 'بالا راست', 'پایین راست', 'پایین چپ'];
const number = value => value.toLocaleString('fa');
const v3 = location.pathname.replace(/\/$/, '') === '/v3';
const api = v3 ? '/api/v3' : '/api/v2';
const lastKey = v3 ? 'contact_job_v3' : 'contact_job';
const historyKey = v3 ? 'autogeoref_v3_history' : 'autogeoref_v2_history';
if (v3) {
  document.title = 'کارگاه دیجیت نقشه | نسخهٔ ۳';
  el('edition').textContent = 'نسخهٔ ۳ · تشخیص راهنما و ارزیابی با مدل محلی';
  el('switchVersion').href = '/v2';
  el('switchVersion').textContent = 'نسخهٔ ۲';
  el('methodHint').textContent = 'اسکن کامل با راهنمای رنگی را انتخاب کنید. مدل روی همین دستگاه از نمونه‌های نقشه یاد می‌گیرد.';
  el('legendHint').textContent = 'برای تشخیص خودکار این بخش را خالی بگذارید. برای تعیین دستی همهٔ کلاس‌ها، دو گوشهٔ هر نمونه را انتخاب کنید یا فایل راهنمای همین اسکن را بدهید. نمونه‌های دستی جایگزین کل راهنما می‌شوند.';
  el('quality').textContent = 'دانلود گزارش JSON';
  el('quality').download = 'quality.json';
  el('quality').removeAttribute('target');
  el('sample').hidden = false;
}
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
function isPending(face) {
  return v3 ? Boolean(face.candidates) : review.units.get(face.unit).pending;
}
function visibleFace(face) {
  const unit = review.units.get(face.unit);
  return view === 'pending' ? isPending(face) : unit.visible;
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
  const base = api + '/jobs/' + jobId;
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
    if (v3 && Number.isFinite(u.tolerance)) {
      parts.push('آستانهٔ رنگ ΔE₀₀ ' + u.tolerance.toLocaleString('fa', {maximumFractionDigits: 2}));
    }
    const reasons = {model_disagreement: 'پیشنهاد مدل محلی با تشخیص رنگ متفاوت است', similar_swatches: 'رنگ چند واحد نزدیک است', poor_color_match: 'رنگ داخل پلیگون با راهنما تطابق کافی ندارد',
      conflicting_codes: 'در پلیگون چند کد متفاوت خوانده شده است', source_code: 'کد چاپی روی شیت', source_pattern: 'الگوی چاپی راهنما',
      texture_consensus: 'بافت تکرارشونده در داخل محدوده، انتخاب این کلاس را تأیید کرد',
      unconfirmed_swatch: 'وجود این نمونهٔ راهنما در محدوده هنوز تأیید نشده است',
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
  el('editLegend').hidden = el('evaluation').hidden = true;
  el('progress').hidden = true; el('start').disabled = false;
  setError('');
}
el('sample').onclick = async () => {
  const change = revision;
  el('sample').disabled = true;
  try {
    const response = await fetch('/v3/sample.jpg');
    if (!response.ok) throw Error('اسکن نمونه پیدا نشد. یک نقشه انتخاب کنید.');
    const file = new File([await response.blob()], 'minab.jpg', {type: 'image/jpeg'});
    if (revision !== change) return;
    setFile('image', file);
    await el('image').onchange();
    setTip('نمونه آماده است. روی «زمین‌مرجع و دیجیت کن» بزنید.');
  } catch (e) { setError(e.message); }
  finally { el('sample').disabled = false; }
};
el('image').onchange = async () => {
  resetResult();
  const change = revision, file = el('image').files[0];
  el('sample').hidden = !v3 || Boolean(file);
  history.replaceState(null, '', location.pathname);
  localStorage.removeItem(lastKey);
  if (localUrl) URL.revokeObjectURL(localUrl);
  localUrl = ''; corners.length = samples.length = 0;
  el('profile').value = el('georef').value = '';
  el('empty').hidden = false; el('sheet').hidden = true;
  editMode(); showHistory();
  if (!file) return;
  try {
    if (/\.tiff?$/i.test(file.name)) {
      const form = new FormData(); form.append('image', file);
      const r = await fetch(api + '/preview', {method: 'POST', body: form});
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
  const base = api + '/jobs/' + id;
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
      const pending = review.faces.filter(isPending).length;
      el('pending').hidden = !pending;
      if (pending) el('stats').textContent += ` · ${number(pending)} پلیگون نیازمند بازبینی`;
      if (pending && Number.isFinite(quality.review_fraction_grid_area)) {
        const share = quality.review_fraction_grid_area.toLocaleString('fa', {style: 'percent', maximumSignificantDigits: 3});
        el('stats').textContent += ` (${share} از سطح تصویر)`;
      }
    }
    if (v3 && quality.local_model) {
      const model = quality.local_model;
      el('swatches').href = base + '/swatches';
      el('legend').href = base + '/legend';
      el('swatches').hidden = el('legend').hidden = el('evaluation').hidden = false;
      el('evaluation').open = true;
      const verified = quality.gpkg_coverage_valid && quality.shapefile_coverage_valid &&
        quality.gpkg_footprint_matches_grid && quality.shapefile_footprint_matches_grid;
      el('geometryReport').textContent = verified ? 'پوشش هندسی هر دو فایل GIS با محدودهٔ اسکن تطابق دارد.' : 'پوشش هندسی را بررسی کنید.';
      const fidelity = quality.color_fidelity;
      el('colorReport').textContent = fidelity ?
        `میانهٔ اختلاف رنگ با اسکن ${fidelity.median_delta_e00.toLocaleString('fa', {maximumFractionDigits: 2})} است. عدد کمتر یعنی شباهت رنگ بیشتر.` : '';
      if (Number.isFinite(fidelity?.fraction_above_10)) {
        const share = fidelity.fraction_above_10.toLocaleString('fa', {style: 'percent', maximumFractionDigits: 1});
        el('colorReport').textContent += ` اختلاف رنگ در ${share} از نمونه‌ها بیشتر از ۱۰ است. این شاخص فقط شباهت رنگ را می‌سنجد.`;
      }
      el('status').textContent = `${number(quality.used_classes)} کلاس در نقشه از ${number(quality.legend_classes)} نمونهٔ راهنما`;
      const evaluator = model.network ? 'شبکهٔ عصبی و درخت‌های تصمیم' : 'مدل محلی ExtraTrees';
      el('modelReport').textContent = `${evaluator} داخل ${number(model.evaluated_faces)} محدوده از ${number(model.faces)} محدوده را پیش از ادغام بررسی ${model.network ? 'کردند' : 'کرد'}. `;
      if (quality.detected_swatches || quality.legend_method === 'detected_legend_swatches') {
        el('editLegend').hidden = false;
        if (model.print_alignment?.length) {
          el('modelReport').textContent += 'تغییر رنگ چاپ بین راهنما و نقشه با بخش‌های جداگانهٔ همین اسکن سنجیده و اعمال شد. ';
        }
        el('modelReport').textContent += 'شناسه‌های L موقت‌اند. تصویر نمونه‌ها را با راهنمای اصلی مقایسه کنید.';
      } else if (model.calibrated_classes) {
        el('editLegend').hidden = false;
        el('modelReport').textContent += `برای ${number(model.calibrated_classes)} کلاس، رنگ و بافت از نمونه‌های داخل همین اسکن یاد گرفته شد. برای دیدن آستانهٔ رنگ هر کلاس، روی محدوده بزنید.`;
      }
    }
    if (quality.legend_method === 'unnamed_color_groups') el('status').textContent = 'خروجی با شناسه‌های رنگی موقت ذخیره شد.';
    el('modes').hidden = false; el('start').disabled = false; showResult('contacts');
  } catch (e) { if (id === jobId) { setError(e.message); el('start').disabled = false; } }
}
function selectJob(id) {
  resetResult(); jobId = id; showHistory();
  localStorage.setItem(lastKey, id);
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
    const r = await fetch(api + '/jobs', {method: 'POST', body: form}), d = await r.json();
    if (revision !== change) return;
    if (!r.ok) throw Error(d.error);
    jobs.unshift({id: d.job_id, title: name + ' · ' + new Date().toLocaleString('fa', {dateStyle: 'short', timeStyle: 'short'})});
    localStorage.setItem(historyKey, JSON.stringify(jobs));
    selectJob(d.job_id); el('start').disabled = true;
  } catch (e) { if (revision === change) { setError(e.message); el('start').disabled = false; } }
};
showHistory();
const last = location.hash.slice(1) || localStorage.getItem(lastKey);
if (jobPattern.test(last)) selectJob(last);

function setFile(id, file) {
  const selection = new DataTransfer();
  selection.items.add(file);
  el(id).files = selection.files;
}

async function sameScan(file, digest) {
  if (!file) return false;
  const bytes = await crypto.subtle.digest('SHA-256', await file.arrayBuffer());
  return Array.from(new Uint8Array(bytes), x => x.toString(16).padStart(2, '0')).join('') === digest;
}

el('closeGuide').onclick = () => el('guideEditor').close();
el('editLegend').onclick = async () => {
  const id = jobId, base = api + '/jobs/' + id;
  const dialog = el('guideEditor'), rows = el('guideRows');
  el('editLegend').disabled = true;
  try {
    const response = await fetch(base + '/legend');
    if (!response.ok) throw Error('راهنما باز نشد.');
    const guide = await response.json();
    const digest = guide.source.image_sha256;
    const ready = await sameScan(el('image').files[0], digest);
    if (id !== jobId) return;
    el('originalFile').value = el('guideError').textContent = '';
    el('originalLabel').hidden = ready;
    el('originalFile').required = !ready;
    rows.replaceChildren();
    // Display the exact source crop used in the exported swatch sheet.
    const cols = Math.min(guide.entries.length, 6);
    const controls = guide.entries.map((entry, i) => {
      const row = document.createElement('div'), crop = document.createElement('span');
      row.className = 'guideRow';
      crop.className = 'guideCrop';
      crop.style.backgroundImage = 'url(' + base + '/swatches)';
      crop.style.backgroundPosition = '-' + (i % cols * 154 + 8) + 'px -' + (Math.floor(i / cols) * 104 + 6) + 'px';
      const keep = document.createElement('input'), code = document.createElement('input');
      keep.type = 'checkbox'; keep.checked = true;
      keep.setAttribute('aria-label', 'استفاده از نمونهٔ ' + number(i+1));
      code.dir = 'auto'; code.required = true; code.value = entry.code_raw;
      code.setAttribute('aria-label', 'کد نمونهٔ ' + number(i+1));
      keep.onchange = () => { code.disabled = !keep.checked; };
      row.append(keep, crop, code);
      rows.append(row);
      return {entry, keep, code};
    });
    el('guideForm').onsubmit = async event => {
      event.preventDefault();
      el('rerun').disabled = true;
      try {
        const entries = controls.filter(c => c.keep.checked).map(({entry, code}) =>
          ({...entry, code_raw: code.value.trim(), code_latex: code.value.trim()}));
        if (!entries.length || entries.some(e => !e.code_raw)) throw Error('دست‌کم یک نمونه نگه دارید و کدهای خالی را وارد کنید.');
        if (new Set(entries.map(e => e.code_raw)).size !== entries.length)
          throw Error('کد تکراری است. نمونهٔ اضافه را بردارید یا کد را تغییر دهید.');
        if (!ready) {
          const file = el('originalFile').files[0];
          if (!await sameScan(file, digest)) throw Error('این تصویر با اسکن اصلی اجرا یکسان نیست.');
          if (!dialog.open || id !== jobId) return;
          setFile('image', file);
          await el('image').onchange();
        }
        const profile = new File([JSON.stringify({...guide, entries})], 'legend-edited.json', {type: 'application/json'});
        setFile('profile', profile);
        samples.length = 0;
        dialog.close();
        el('job').requestSubmit();
      } catch (e) { el('guideError').textContent = e.message; }
      finally { el('rerun').disabled = false; }
    };
    dialog.showModal();
    rows.scrollTop = 0;
  } catch (e) { if (id === jobId) setError(e.message); }
  finally { el('editLegend').disabled = false; }
};
