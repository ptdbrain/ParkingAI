'use strict';
const $ = selector => document.querySelector(selector);
const labels = {occupied:'Đang đỗ', vehicle_present:'Có xe, chưa rõ biển', wrong_parking:'Đỗ sai', unauthorized:'Chưa đăng ký', empty:'Trống', rented:'Đã thuê', purchased:'Đã mua', available:'Chưa bán/thuê', active:'Hiệu lực', expired:'Hết hạn', unknown:'Chưa xác định', scheduled:'Chưa đến hạn', cancelled:'Đã hủy'};
const money = value => new Intl.NumberFormat('vi-VN').format(value || 0) + ' đ';
const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const dt = value => value ? new Date(value).toLocaleString('vi-VN') : '—';
let state = {spots:[], sessions:[], invoices:[]}, editing = null, report = null;
let loading = false, reloadRequested = false;
function authHeaders() { const key = sessionStorage.getItem('parking-api-key'); return key ? {'X-API-Key':key} : {}; }
async function api(path, body, method = 'POST') {
  const options = body === undefined ? {headers:authHeaders()} : {method, headers:{...authHeaders(),'Content-Type':'application/json'}, body:JSON.stringify(body)};
  const response = await fetch(path, options);
  if (response.status === 204) return null;
  const data = await response.json();
  if (response.status === 401) { if(options.headers['X-API-Key']===authHeaders()['X-API-Key'])clearOperationalData(); throw new Error('Nhập khóa truy cập API rồi nhấn Kết nối.'); }
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}
function clearOperationalData() {
  window.OCRReview?.clear();window.ParkingSystem?.clear();
  for(const id of ['metrics','map','spot-list','contracts','alerts','sessions','contract-invoices','invoice-detail','daily','monthly','revenue','camera-list','history','vehicle-insights'])$('#'+id).replaceChildren();
  for(const url of previewUrls.values())URL.revokeObjectURL(url);
  previewUrls.clear();
  $('#system-status').textContent='Chưa xác thực';
}
function notice(text, bad = false) { $('#message').textContent = text; $('#message').className = bad ? 'error' : 'success'; }
async function action(fn) { const key=sessionStorage.getItem('parking-api-key'); try { await fn(); await load(); } catch (error) { if(key===sessionStorage.getItem('parking-api-key'))notice(error.message, true); } }
function button(text, fn, secondary = false) { const el = document.createElement('button'); el.type = 'button'; el.textContent = text; if (secondary) el.className = 'secondary'; el.onclick = () => action(fn); return el; }
function table(target, headers, rows) {
  const root = $(target); root.replaceChildren();
  if (!rows.length) { root.textContent = 'Chưa có dữ liệu.'; return; }
  const el = document.createElement('table'); el.innerHTML = `<thead><tr>${headers.map(h=>`<th>${escape(h)}</th>`).join('')}</tr></thead>`;
  const body = document.createElement('tbody');
  rows.forEach(row=>{const tr=document.createElement('tr'); row.forEach(value=>{const td=document.createElement('td'); if(value instanceof Node) td.append(value); else td.textContent=value??'—'; tr.append(td);}); body.append(tr);});
  el.append(body); root.append(el);
}
function controls(...buttons) { const el = document.createElement('div'); el.className='actions'; el.append(...buttons); return el; }
async function load() {
  if (loading) { reloadRequested = true; return; }
  loading = true;
  try {
  state = await api('/parking/dashboard');
  const s=state.summary;
  $('#metrics').innerHTML = [['Tổng vị trí',s.total_spots],['Chưa bán/thuê',s.available_spots],['Đã gán xe',s.assigned_spots],['Phiên đang mở',s.active_sessions],['Cảnh báo chưa xử lý',s.unresolved_alerts]].map(([k,v])=>`<div class="metric"><span>${k}</span><strong class="metric-value">${v}</strong></div>`).join('');
  renderMap(); renderContracts(); renderSessions();window.ParkingSystem?.renderDepartures(state.departures||[]);
  const selected=$('#contract-spot').value;
  $('#contract-spot').innerHTML=state.spots.map(s=>`<option value="${escape(s.spot_id)}">${escape(s.name)}</option>`).join('');
  if (selected) $('#contract-spot').value=selected;
  const alerts=$('#alert-history').checked ? await api('/parking/alerts') : state.alerts;
  $('#alerts').replaceChildren();
  alerts.forEach(a=>{const el=document.createElement('div'); el.className='alert'; const text=document.createElement('p'); text.textContent=`${a.spot_id}: ${a.plate} · ${a.message} · ${dt(a.created_at)}`; el.append(text); if(!a.resolved) el.append(button('Đã xử lý',()=>api(`/parking/alerts/${a.id}/resolve`,{}),true)); else el.append('Đã xử lý'); $('#alerts').append(el);});
  if(!alerts.length) $('#alerts').textContent='Không có cảnh báo.';
  const regionSpot = $('#camera-region-spot').value;
  $('#camera-region-spot').replaceChildren(...state.spots.map(s=>{const option=document.createElement('option');option.value=s.spot_id;option.textContent=s.name;return option;}));
  if (regionSpot) $('#camera-region-spot').value=regionSpot;
  const config = await api('/runtime');
  $('#seed').hidden = !config.demo_enabled;
  $('#intelligence-status').textContent = config.enrichment_enabled ? `Re-ID: ${config.reid_weights_found?'đã có model':'chưa có model'} · VLM: ${config.vlm_model}` : 'Phân tích ngoại hình đã tắt trong cấu hình.';
  document.querySelectorAll('.simulation-button').forEach(b=>b.hidden=!config.demo_enabled);
  const health = await api('/health');
  $('#system-status').textContent = health.models_loaded ? 'Máy chủ kết nối · AI đã tải' : 'Máy chủ kết nối · AI chưa tải';
  await Promise.all([loadReport(), loadCameras(), loadHistory(), loadInsights()]); tick();
  } finally { loading = false; if (reloadRequested) { reloadRequested = false; await load(); } }
}
function editSpot(spot) { editing=spot.spot_id; const f=$('#spot-form'); f.elements.spot_id.value=spot.spot_id; f.elements.spot_id.readOnly=true; f.elements.name.value=spot.name; f.elements.bbox.value=[spot.x1,spot.y1,spot.x2,spot.y2].join(','); f.elements.hourly_rate.value=spot.hourly_rate; }
function renderMap() {
  $('#map').setAttribute('viewBox', `0 0 ${Math.max(600,...state.spots.map(s=>s.x2+40))} ${Math.max(340,...state.spots.map(s=>s.y2+40))}`);
  $('#map').innerHTML='<rect width="2000" height="1200" fill="#f1f5f9"/>';
  $('#spot-list').replaceChildren();
  state.spots.forEach(s=>{
    const g=document.createElementNS('http://www.w3.org/2000/svg','g');
    const color=['unknown','vehicle_present'].includes(s.status)?'#ffe7aa':s.status==='occupied'?'#a8ecd1':['wrong_parking','unauthorized'].includes(s.status)?'#ffc8ce':'#dce5ef';
    g.innerHTML=`<rect x="${s.x1}" y="${s.y1}" width="${s.x2-s.x1}" height="${s.y2-s.y1}" fill="${color}" stroke="#586985" stroke-width="2" rx="8"/><text x="${s.x1+8}" y="${s.y1+28}" font-size="20">${escape(s.name)}</text><text x="${s.x1+8}" y="${s.y1+52}" font-size="15">${escape(labels[s.ownership_status])}</text>`;
    g.onclick=()=>{if(!$('#draw-mode').checked) editSpot(s);}; $('#map').append(g);
    const card=document.createElement('article'); card.className=`spot-card ${s.status}`;
    card.innerHTML=`<div class="spot-head"><strong>${escape(s.name)}</strong><span class="status">${labels[s.status]}</span></div><p>${labels[s.ownership_status]} · ${money(s.hourly_rate)}/giờ</p><div class="spot-info">${escape(s.assigned_plate||'Chưa gán xe')} · ${escape(s.vehicle_make||'')}<br>Nhìn thấy: ${escape(s.detected_plate||'—')}<br>Cập nhật: ${dt(s.observed_at)}</div>`;
    if(s.session) { const timer=document.createElement('p'); timer.className='timer'; timer.dataset.started=s.session.started_at; timer.dataset.rate=s.session.hourly_rate; card.append(timer); }
    card.append(controls(button('Đúng xe',()=>simulate(s.spot_id,s.assigned_plate),true),button('Đỗ sai',()=>simulate(s.spot_id,'51X99999'),true),button('Checkout',()=>checkout(s.spot_id),true),button('Sửa vùng',()=>editSpot(s),true)));
    card.querySelectorAll('button').forEach((b,i)=>{if(i<2)b.classList.add('simulation-button');});
    $('#spot-list').append(card);
  });
}
async function simulate(spot_id,plate) { await api('/parking/demo/observe',{spot_id,plate}); notice('Đã cập nhật mô phỏng.'); }
async function checkout(id) { const s=await api(`/parking/spots/${encodeURIComponent(id)}/checkout`,{}); notice(`Đã checkout, phí ${money(s.amount)}. Thanh toán ở tab Phiên đỗ & hóa đơn.`); }
function renderContracts() {
  table('#contracts',['Vị trí / khách hàng','Xe','Thời hạn','Phí tháng','Trạng thái','Thao tác'],state.contracts.map(c=>[
    `${c.spot_id} · ${c.customer_name}`,`${c.plate} · ${c.vehicle_make}`,`${c.start_date} → ${c.end_date||'Không thời hạn'}`,money(c.monthly_rate), labels[c.status], controls(...(!c.active?[]:[
      button('Gia hạn',async()=>{const end_date=prompt('Ngày hết hạn mới (YYYY-MM-DD)',c.end_date); if(end_date) await api(`/parking/contracts/${c.id}/renew`,{end_date});},true),
      button('Hủy',async()=>{if(confirm('Hủy hợp đồng và bỏ gán xe?')) await api(`/parking/contracts/${c.id}/cancel`,{});},true),
      button('Lập phí tháng',async()=>{const period=prompt('Tháng thu phí (YYYY-MM)',new Date().toISOString().slice(0,7)); if(period) await api(`/parking/contracts/${c.id}/invoice`,{period});},true)
    ]))]));
  $('#contracts').querySelectorAll('tbody tr').forEach((row,index)=>{
    if(state.contracts[index].contract_type !== 'rental') {
      const buttons=row.querySelectorAll('button');
      if(buttons[0]) buttons[0].disabled=true;
      if(buttons[2]) buttons[2].disabled=true;
    }
  });
}
function renderSessions() {
  table('#sessions',['Phiên / vị trí','Biển số','Vào','Ra','Phí','Thanh toán','Thao tác'],state.sessions.map(s=>{
    const inv=state.invoices.find(i=>i.id===s.id);
    return [s.id+' / '+s.spot_id,s.plate,dt(s.started_at),dt(s.ended_at),money(s.amount),inv?inv.payment_status:'Đang đỗ', controls(...(s.ended_at?[
      button('Hóa đơn',()=>showInvoice(s.id),true),...(!inv?.payment ? [button('Thu tiền',()=>paySession(s.id),true)] : [])
    ]:[button('Checkout',()=>checkout(s.spot_id),true)]))];
  }));
  table('#contract-invoices',['Số HĐ','Khách / vị trí','Tháng','Số tiền','Đã thu','Thao tác'],state.contract_invoices.map(i=>[
    'RENT-'+i.id,`${i.customer_name} / ${i.spot_id}`,i.period,money(i.amount),dt(i.paid_at),i.paid_at?'Đã thanh toán':button('Thu phí tháng',async()=>{const payment_method=prompt('cash / bank_transfer / card','cash');if(payment_method) await api(`/parking/contract-invoices/${i.id}/pay`,{payment_method});},true)]));
}
async function paySession(session_id) { const payment_method=prompt('cash / bank_transfer / card','cash'); if(payment_method) {await api('/parking/payments',{session_id,payment_method}); notice('Đã ghi nhận thanh toán.');} }
async function showInvoice(id) { const inv=await api(`/parking/invoices/${id}`); $('#invoice-detail').innerHTML=`<h3>${escape(inv.invoice_number)}</h3><p>Vị trí: ${escape(inv.spot_id)} · Xe: ${escape(inv.plate)}</p><p>Vào: ${dt(inv.started_at)} · Ra: ${dt(inv.ended_at)}</p><p>Thời lượng: ${inv.duration_seconds} giây</p><h3>Tổng: ${money(inv.amount)}</h3><p>Thanh toán: ${inv.payment_status==='paid'?'Đã thu':'Chưa thu'}</p><p>Ngày thu: ${dt(inv.payment?.paid_at)}</p>`; }
async function loadReport() { const args=new URLSearchParams(); const f=$('#report-form'); for(const name of ['start_date','end_date']) if(f.elements[name].value) args.set(name,f.elements[name].value); report=await api('/parking/reports/revenue?'+args); $('#revenue').textContent=`${money(report.paid_amount)} · ${report.payments} khoản đã thu (giờ Việt Nam)`; table('#daily',['Ngày','Đã thu'],report.daily.map(x=>[x.date,money(x.amount)])); table('#monthly',['Tháng','Đã thu'],report.monthly.map(x=>[x.month,money(x.amount)])); }
function tick() { document.querySelectorAll('.timer').forEach(el=>{const sec=Math.max(0,Math.floor((Date.now()-new Date(el.dataset.started))/1000)); el.textContent=`${Math.floor(sec/3600)}h ${Math.floor(sec%3600/60)}m ${sec%60}s · Tạm tính ${money(Math.ceil(Math.max(sec,1)/3600)*Number(el.dataset.rate))}`;}); }
$('#spot-form').onsubmit=e=>{e.preventDefault();action(async()=>{const v=Object.fromEntries(new FormData(e.target));v.bbox=v.bbox.split(',').map(Number);v.hourly_rate=Number(v.hourly_rate);if(v.bbox.length!==4||!v.bbox.every(Number.isInteger)) throw Error('Nhập 4 tọa độ nguyên, ngăn bằng dấu phẩy.');await api(editing?`/parking/spots/${encodeURIComponent(editing)}`:'/parking/spots',v,editing?'PUT':'POST');notice('Đã lưu vùng đỗ.');});};
$('#new-spot').onclick=()=>{editing=null;$('#spot-form').reset();$('#spot-form').elements.spot_id.readOnly=false;};
$('#contract-form').onsubmit=e=>{e.preventDefault();action(async()=>{const v=Object.fromEntries(new FormData(e.target));for(const k of ['monthly_rate','deposit'])v[k]=Number(v[k]||0);v.end_date=v.end_date||null;await api('/parking/contracts',v);e.target.reset();notice('Đã lưu hợp đồng.');});};
$('#seed').onclick=()=>action(async()=>{await api('/parking/demo/seed',{});notice('Đã tạo dữ liệu mẫu (không ghi đè dữ liệu hiện có).');});
$('#refresh').onclick=()=>action(async()=>{}); $('#alert-history').onchange=()=>action(async()=>{});
$('#report-form').onsubmit=e=>{e.preventDefault();loadReport().catch(e=>notice(e.message,true));};
$('#export-report').onclick=()=>{if(!report)return;const blob=new Blob(['\ufeffNgày,Doanh thu VND\n'+report.daily.map(r=>`${r.date},${r.amount}`).join('\n')],{type:'text/csv;charset=utf-8'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='doanh-thu.csv';a.click();URL.revokeObjectURL(url);};
$('#print-invoice').onclick=()=>window.print();
document.querySelectorAll('#tabs button').forEach(b=>{b.setAttribute('aria-controls',b.dataset.tab);b.setAttribute('aria-pressed',String(b.dataset.tab==='map-view'));});
$('#tabs').onclick=e=>{if(!e.target.dataset.tab)return;document.querySelectorAll('.view').forEach(v=>v.hidden=v.id!==e.target.dataset.tab);document.querySelectorAll('#tabs button').forEach(b=>b.setAttribute('aria-pressed',String(b===e.target)));if(e.target.dataset.tab==='ocr-review-view')window.OCRReview?.load().catch(e=>notice(e.message,true));if(e.target.dataset.tab==='system-view')window.ParkingSystem?.load().catch(e=>notice(e.message,true));};
let drag=null, preview=null;
function point(e) { const p=$('#map').createSVGPoint();p.x=e.clientX;p.y=e.clientY;return p.matrixTransform($('#map').getScreenCTM().inverse()); }
$('#map').onpointerdown=e=>{if(!$('#draw-mode').checked)return;drag=point(e);$('#map').setPointerCapture(e.pointerId);preview=document.createElementNS('http://www.w3.org/2000/svg','rect');preview.setAttribute('fill','#38ba8a55');$('#map').append(preview);};
$('#map').onpointermove=e=>{if(!drag)return;const p=point(e);for(const [k,v] of Object.entries({x:Math.min(p.x,drag.x),y:Math.min(p.y,drag.y),width:Math.abs(p.x-drag.x),height:Math.abs(p.y-drag.y)}))preview.setAttribute(k,v);};
$('#map').onpointerup=e=>{if(!drag)return;const p=point(e);const bbox=[Math.min(p.x,drag.x),Math.min(p.y,drag.y),Math.max(p.x,drag.x),Math.max(p.y,drag.y)].map(Math.round);drag=null;$('#new-spot').click();$('#spot-form').elements.bbox.value=bbox.join(',');notice('Đã vẽ vùng; điền mã và tên rồi Lưu vị trí.');};
setInterval(tick,1000); setInterval(()=>{if(!drag)load().catch(e=>notice(e.message,true));},10000);
// Camera calibration uses normalized rectangles so resizing a source preserves its regions.
let cameraRegions=[], calibrationImage=null, calibrationDrag=null;
const cameraStates={stopped:'Đã dừng',connecting:'Đang kết nối',running:'Đang chạy',reconnecting:'Đang kết nối lại',error:'Lỗi',ended:'Hết video',stopping:'Đang dừng'};
const previewUrls=new Map();
function drawCalibration(selection=null) {
  const c=$('#calibration'),ctx=c.getContext('2d'); if(!ctx)return;
  ctx.clearRect(0,0,c.width,c.height);ctx.fillStyle='#e9eef7';ctx.fillRect(0,0,c.width,c.height);
  if(calibrationImage)ctx.drawImage(calibrationImage,0,0,c.width,c.height);
  for(const r of [...cameraRegions,...(selection?[selection]:[])]) {
    if(r.polygon){ctx.beginPath();r.polygon.forEach(([x,y],i)=>i?ctx.lineTo(x*c.width,y*c.height):ctx.moveTo(x*c.width,y*c.height));ctx.closePath();ctx.strokeStyle='#20b981';ctx.stroke();continue;}
    const [x1,y1,x2,y2]=r.bbox;ctx.strokeStyle='#20b981';ctx.lineWidth=3;
    ctx.strokeRect(x1*c.width,y1*c.height,(x2-x1)*c.width,(y2-y1)*c.height);
    ctx.fillStyle='#20b981';ctx.font='16px sans-serif';ctx.fillText(r.spot_id,x1*c.width+4,y1*c.height+18);
  }
}
function renderRegions() {
  $('#camera-regions').replaceChildren();
  cameraRegions.forEach((r,i)=>{const row=document.createElement('div');row.className='actions region-row';const text=document.createElement('span');text.textContent=r.spot_id+' · vùng '+(i+1);row.append(text,button('Bỏ vùng',()=>{cameraRegions.splice(i,1);renderRegions();},true));$('#camera-regions').append(row);});
  drawCalibration();
}
function setCalibrationImage(url) {
  return new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>{calibrationImage=img;const c=$('#calibration');c.width=Math.min(960,img.naturalWidth);c.height=Math.max(1,Math.round(img.naturalHeight*c.width/img.naturalWidth));drawCalibration();resolve();};img.onerror=()=>reject(Error('Không đọc được ảnh tham chiếu.'));img.src=url;});
}
async function snapshotUrl(id) {
  const response=await fetch(`/cameras/${encodeURIComponent(id)}/snapshot`,{headers:authHeaders(),cache:'no-store'});
  if(response.status===404)return null;
  if(!response.ok)throw Error('Không tải được ảnh camera.');
  return URL.createObjectURL(await response.blob());
}
function editCamera(c) {
  const f=$('#camera-form');f.elements.camera_id.value=c.camera_id;f.elements.camera_id.readOnly=true;f.elements.name.value=c.name;
  f.elements.source_type.value=c.source_type;f.elements.source.value='';f.elements.autostart.checked=c.autostart;
  cameraRegions=c.regions.map(r=>({spot_id:r.spot_id,...(r.polygon?{polygon:r.polygon.map(p=>[...p])}:{bbox:[...r.bbox]})}));calibrationImage=null;renderRegions();
}
async function loadCameras() {
  const cameras=await api('/cameras');
  const root=$('#camera-list');root.replaceChildren();
  const retained=new Set();
  for(const c of cameras) {
    retained.add(c.camera_id);
    const card=document.createElement('article');card.className='camera-card';
    const title=document.createElement('h3');title.textContent=c.name+' · '+(cameraStates[c.state]||c.state);
    const status=document.createElement('p');status.textContent=`${c.processed_frames} khung đã xử lý · ${dt(c.last_frame_at)}`;
    card.append(title,status);
    const tracking=document.createElement('p');
    tracking.textContent=c.tracking?.session_id
      ? `Tracking: ${c.tracking.visible_count} xe đang thấy · ${c.tracking.active_count-c.tracking.visible_count} tạm mất dấu · ${c.tracking.total_created} ID đã tạo${c.state==='running'&&!c.tracking.detector_available?' · Detector xe chưa sẵn sàng':''}`
      : 'ID và quỹ đạo sẽ hiển thị trên ảnh khi detector xe hoạt động.';
    card.append(tracking);
    if(c.archive_errors){const warning=document.createElement("p");warning.className="error";warning.textContent="Lịch sử tracking có lỗi ghi hoặc thiếu dữ liệu. Kiểm tra Sức khỏe hệ thống.";card.append(warning);}
    if(c.last_error){const error=document.createElement('p');error.className='error';error.textContent=c.last_error;card.append(error);}
    const url=await snapshotUrl(c.camera_id);
    if(previewUrls.has(c.camera_id))URL.revokeObjectURL(previewUrls.get(c.camera_id));
    previewUrls.delete(c.camera_id);
    if(url){previewUrls.set(c.camera_id,url);const img=document.createElement('img');img.src=url;img.alt='Camera '+c.name;card.append(img);}
    card.append(controls(button('Chạy',()=>api(`/cameras/${encodeURIComponent(c.camera_id)}/start`,{})),button('Dừng',()=>api(`/cameras/${encodeURIComponent(c.camera_id)}/stop`,{}),true),button('Hiệu chỉnh',async()=>{editCamera(c);if(url)await setCalibrationImage(url);},true),button('Xóa',async()=>{if(confirm('Dừng và xóa cấu hình camera?'))await api(`/cameras/${encodeURIComponent(c.camera_id)}`,{},'DELETE');},true)));
    root.append(card);
  }
  for(const [id,url] of previewUrls)if(!retained.has(id)){URL.revokeObjectURL(url);previewUrls.delete(id);}
  if(!cameras.length)root.textContent='Chưa có camera. Thêm nguồn video/camera để tracking; vẽ vùng nếu cần quản lý chỗ đỗ.';
}
async function loadHistory() {
  const plate=$('#history-form').elements.plate.value;
  const rows=await api('/parking/observations?'+new URLSearchParams({plate,limit:'100'}));
  table('#history',['Thời điểm','Camera','Vị trí','Biển số','Trạng thái','OCR'],rows.map(r=>[dt(r.observed_at),r.source_id||'Ảnh / mô phỏng',r.spot_id,r.plate,labels[r.status]||r.status,r.ocr_confidence==null?'—':(r.ocr_confidence*100).toFixed(1)+'%']));
}
$('#access-form').onsubmit=e=>{e.preventDefault();const key=$('#api-key').value.trim();if(key)sessionStorage.setItem('parking-api-key',key);else sessionStorage.removeItem('parking-api-key');$('#api-key').value='';action(async()=>notice('Đã cập nhật khóa kết nối.'));};
$('#logout').onclick=()=>{sessionStorage.removeItem('parking-api-key');$('#api-key').value='';clearOperationalData();notice('Đã xóa khóa truy cập.');};
$('#check-ai').onclick=()=>action(async()=>{await api('/ready');notice('AI và cơ sở dữ liệu đã sẵn sàng.');});
$('#new-camera').onclick=()=>{$('#camera-form').reset();$('#camera-form').elements.camera_id.readOnly=false;cameraRegions=[];calibrationImage=null;renderRegions();};
$('#calibration-image').onchange=async e=>{const file=e.target.files[0];if(!file)return;const url=URL.createObjectURL(file);try{await setCalibrationImage(url);}catch(error){notice(error.message,true);}finally{URL.revokeObjectURL(url);}};
function calibrationPoint(e){const r=$('#calibration').getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))];}
$('#calibration').onpointerdown=e=>{if(!calibrationImage){notice('Chọn ảnh tham chiếu hoặc hiệu chỉnh từ camera đang chạy.',true);return;}calibrationDrag=calibrationPoint(e);$('#calibration').setPointerCapture(e.pointerId);};
$('#calibration').onpointermove=e=>{if(!calibrationDrag)return;const [x,y]=calibrationPoint(e),[a,b]=calibrationDrag;drawCalibration({spot_id:$('#camera-region-spot').value,bbox:[Math.min(a,x),Math.min(b,y),Math.max(a,x),Math.max(b,y)]});};
$('#calibration').onpointerup=e=>{if(!calibrationDrag)return;const [x,y]=calibrationPoint(e),[a,b]=calibrationDrag;calibrationDrag=null;const spot_id=$('#camera-region-spot').value;if(!spot_id||Math.abs(x-a)<.005||Math.abs(y-b)<.005)return;cameraRegions=cameraRegions.filter(r=>r.spot_id!==spot_id);cameraRegions.push({spot_id,bbox:[Math.min(a,x),Math.min(b,y),Math.max(a,x),Math.max(b,y)]});renderRegions();};
$('#calibration').onpointercancel=()=>{calibrationDrag=null;drawCalibration();};
$('#camera-form').onsubmit=e=>{e.preventDefault();action(async()=>{const f=e.target;const body={camera_id:f.elements.camera_id.value,name:f.elements.name.value,source_type:f.elements.source_type.value,source:f.elements.source.value||null,autostart:f.elements.autostart.checked,regions:cameraRegions};await api('/cameras',body);f.elements.source.value='';notice('Đã lưu camera. Nhấn Chạy để bắt đầu nhận diện.');});};

async function loadInsights() {
  const plate=$('#history-form').elements.plate.value;
  const rows=await api('/parking/vehicles/insights?'+new URLSearchParams({plate,limit:'100'}));
  table('#vehicle-insights',['Thời điểm / vị trí','Biển số OCR','Mô tả AI','Xe tương tự (gợi ý)','Kết quả'],rows.map(r=>[
    dt(r.observed_at)+' / '+(r.spot_id||'Ảnh tải lên'),r.plate||'Chưa xác định',
    r.attributes ? [r.attributes.vehicle_type,r.attributes.make,r.attributes.model,r.attributes.color,r.attributes.description].filter(Boolean).join(' · ') : 'Chưa có mô tả',
    (r.matches||[]).map(m=>`${m.plate||'Xe chưa rõ biển'} / ${m.camera_id||'Ảnh'} · ${(m.similarity*100).toFixed(1)}% tương đồng`).join('; ')||'Không có đối chiếu',
    [r.status, r.latency_ms+' ms',Object.entries(r.errors||{}).map(([k,v])=>k+': '+v).join('; ')].filter(Boolean).join(' · ')
  ]));
}
$('#whole-frame-region').onclick=()=>{const spot_id=$('#camera-region-spot').value;if(!spot_id){notice('Tạo vị trí trên bản đồ trước.',true);return;}cameraRegions=cameraRegions.filter(r=>r.spot_id!==spot_id);cameraRegions.push({spot_id,bbox:[0,0,1,1]});renderRegions();};
$('#analyze-form').onsubmit=async e=>{e.preventDefault();const file=$('#vehicle-image').files[0];if(!file)return;const submit=e.target.querySelector('button');submit.disabled=true;try{const response=await fetch('/parking/vehicles/analyze',{method:'POST',headers:{...authHeaders(),'Content-Type':'application/octet-stream'},body:file});const result=await response.json();if(!response.ok)throw Error(result.detail||'Phân tích thất bại.');await loadInsights();notice(result.status==='complete'?'Đã phân tích ảnh xe.':'Đã lưu kết quả; xem trạng thái Re-ID/VLM trong bảng.');}catch(error){notice(error.message,true);}finally{submit.disabled=false;}};
$('#history-form').onsubmit=e=>{e.preventDefault();Promise.all([loadHistory(),loadInsights()]).catch(e=>notice(e.message,true));};
const startupKey=sessionStorage.getItem('parking-api-key');
window.ParkingUI={api,authHeaders,notice,table,reload:()=>action(async()=>{})};
load().catch(e=>{if(startupKey===sessionStorage.getItem('parking-api-key'))notice(e.message,true);});

let refreshingCameras=false;
setInterval(async()=>{if($('#cameras-view').hidden||loading||refreshingCameras)return;refreshingCameras=true;try{await loadCameras();}catch(error){notice(error.message,true);}finally{refreshingCameras=false;}},2000);

// Convex polygon input shares the existing calibration and serialization workflow.
let polygonDraft=[];
const rectangleDown=$('#calibration').onpointerdown;
$('#calibration').onpointerdown=e=>{
  if($('#region-shape').value!=='polygon')return rectangleDown(e);
  if(!calibrationImage)return notice('Chọn ảnh tham chiếu trước.',true);
  if(polygonDraft.length>=8)return notice('Tối đa 8 đỉnh.',true);
  polygonDraft.push(calibrationPoint(e));drawCalibration({spot_id:'draft',polygon:polygonDraft});
};
$('#polygon-undo').onclick=()=>{polygonDraft.pop();drawCalibration(polygonDraft.length?{spot_id:'draft',polygon:polygonDraft}:null);};
$('#polygon-finish').onclick=()=>{
  const spot_id=$('#camera-region-spot').value,p=polygonDraft;
  if(!spot_id||p.length<3)return notice('Chọn vị trí và ít nhất 3 đỉnh.',true);
  const cross=p.map((a,i)=>{const b=p[(i+1)%p.length],c=p[(i+2)%p.length];return (b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]);});
  if(!cross.every(v=>v>0)&&!cross.every(v=>v<0))return notice('Vùng phải lồi, không tự cắt và có diện tích.',true);
  cameraRegions=cameraRegions.filter(r=>r.spot_id!==spot_id);cameraRegions.push({spot_id,polygon:p.map(v=>[...v])});polygonDraft=[];renderRegions();
};
$('#new-camera').addEventListener('click',()=>{polygonDraft=[];});
$('#region-shape').onchange=()=>{polygonDraft=[];drawCalibration();};
