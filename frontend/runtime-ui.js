'use strict';
(()=>{
  const ui=window.ParkingUI,$=s=>document.querySelector(s),dt=v=>v?new Date(v).toLocaleString('vi-VN'):'—';
  let selected=null,busy=false,generation=0;
  function clear(){generation++;selected=null;$('#departure-form').hidden=true;$('#departure-form').reset();for(const id of ['departure-list','system-overview','system-warnings','system-cameras','system-queue','system-last-analysis','system-status-detail'])$('#'+id).replaceChildren();}
  function renderDepartures(rows){
    $('#departure-list').replaceChildren();
    if(selected&&!rows.some(r=>r.id===selected.id)){selected=null;$('#departure-form').hidden=true;}
    if(!rows.length)$('#departure-list').textContent='Không có phiên cần xác nhận xe ra.';
    for(const row of rows){const item=document.createElement('p'),button=document.createElement('button');button.type='button';button.className='secondary';button.textContent='Kiểm tra';item.append(`${row.spot_id} · ${row.plate} · xác nhận vắng lúc ${dt(row.detected_at)} `);button.onclick=()=>{selected=row;$('#departure-form').hidden=false;$('#departure-selected').textContent=`${row.spot_id} · ${row.plate} · giờ xác nhận vắng: ${dt(row.detected_at)}`;$('#departure-ended').value='';$('#departure-note').value='';$('#departure-confirmed').checked=false;};item.append(button);$('#departure-list').append(item);}
  }
  async function resolve(action){
    if(!selected)return;if(!$('#departure-form').reportValidity())return;
    $('#departure-approve').disabled=$('#departure-dismiss').disabled=true;
    try{
      const ended=$('#departure-ended').value;
      await ui.api(`/parking/departures/${selected.id}/resolve`,{action,reviewed_by:$('#departure-reviewer').value,note:$('#departure-note').value,ended_at:ended?new Date(ended).toISOString():null,confirmed:$('#departure-confirmed').checked});
      selected=null;$('#departure-form').hidden=true;ui.notice(action==='confirm'?'Đã xác nhận xe ra và chốt phí. Thanh toán là bước riêng.':'Đã giữ phiên mở.');await ui.reload();
    }catch(error){ui.notice(error.message,true);await ui.reload();}finally{$('#departure-approve').disabled=$('#departure-dismiss').disabled=false;}
  }
  $('#departure-form').onsubmit=e=>{e.preventDefault();resolve('confirm');};
  $('#departure-dismiss').onclick=()=>resolve('dismiss');
  async function load(){
    if(busy)return;busy=true;const token=generation;
    try{
      const data=await ui.api('/parking/system/health');if(token!==generation)return;
      $('#system-status-detail').textContent=`${data.status==='ok'?'Đang hoạt động':'Cần kiểm tra'} · cập nhật ${dt(data.observed_at)} · chạy ${Math.round(data.uptime_seconds)} giây`;
      $('#system-overview').replaceChildren();
      for(const [title,value] of [['RAM tiến trình',data.process.rss_mib+' MiB'],['CPU tiến trình',data.process.cpu_percent+'%'],['Database',data.database_ready?'Sẵn sàng':'Lỗi'],['Nhận diện',data.models.loaded?'Đã nạp model':'Chưa nạp model']]){
        const item=document.createElement('article');item.className='metric';const label=document.createElement('span');label.className='metric-label';label.textContent=title;const number=document.createElement('strong');number.className='metric-value';number.textContent=value;item.append(label,number);$('#system-overview').append(item);
      }
      $('#system-warnings').replaceChildren();for(const warning of data.warnings){const item=document.createElement('p');item.className='error';item.textContent=warning;$('#system-warnings').append(item);}
      ui.table('#system-cameras',['Camera','Trạng thái','Frame đã xử lý','Tuổi frame','Lỗi'],data.cameras.map(c=>[c.name,c.stale?'Ảnh cập nhật chậm':c.state,c.processed_frames,c.frame_age_seconds===null?'—':c.frame_age_seconds+' giây',c.last_error||'—']));
      const names={accepted:'Đã nhận',suppressed:'Đã bỏ ảnh lặp / đang chờ',queue_full:'Lần đầy hàng đợi',processed:'Đã xử lý',failed:'Lỗi đã ghi nhận',pending:'Đang chờ hoặc xử lý',queued:'Đang xếp hàng'};
      ui.table('#system-queue',['Chỉ số','Số lượng'],Object.entries(data.enrichment).map(([key,value])=>[names[key]||key,value]));
      $('#system-last-analysis').textContent=data.last_analysis?`Phân tích gần nhất: ${data.last_analysis.status} · ${dt(data.last_analysis.observed_at)} · lỗi: ${Object.keys(data.last_analysis.errors||{}).join(', ')||'không'}. Đây là kết quả gần nhất đã ghi nhận.`:'Chưa có phân tích ngoại hình. Trạng thái này chưa kiểm tra kết nối trực tiếp đến VLM.';
    }finally{busy=false;}
  }
  $('#system-reload').onclick=()=>load().catch(e=>ui.notice(e.message,true));
  setInterval(()=>{if(!$('#system-view').hidden)load().catch(e=>ui.notice(e.message,true));},5000);
  window.ParkingSystem={load,clear,renderDepartures};
})();
