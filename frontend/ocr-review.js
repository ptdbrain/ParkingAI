'use strict';
(()=>{
  const ui=window.ParkingUI, $=selector=>document.querySelector(selector);
  let items=[], selected=null, offset=0, total=0, generation=0, saving=false, ready=false;
  const urls=new Map();
  const filters=()=>new URLSearchParams({split:$('#ocr-split').value,status:$('#ocr-filter').value,limit:50,offset});
  function clearImages(){for(const url of urls.values())URL.revokeObjectURL(url);urls.clear();for(const view of ['crop','original']){$('#ocr-'+view).hidden=true;$('#ocr-'+view).removeAttribute('src');$('#ocr-'+view+'-link').removeAttribute('href');}}
  function clear(){generation++;ready=false;clearImages();items=[];selected=null;$('#ocr-samples').replaceChildren();$('#ocr-audit').replaceChildren();$('#ocr-label-form').reset();for(const id of ['ocr-source','ocr-prediction','ocr-summary','ocr-page'])$('#'+id).textContent='';$('#ocr-save').disabled=true;}
  async function show(sample){
    const token=++generation;selected=sample;ready=false;clearImages();$('#ocr-save').disabled=true;
    $('#ocr-text').value=sample.text||'';$('#ocr-status').value=sample.status==='pending'?'reviewed':sample.status;
    $('#ocr-note').value=sample.note||'';$('#ocr-confirmed').checked=false;updateStatus();
    $('#ocr-source').textContent=`${sample.source} · ${sample.dataset} · ${sample.split} · phiên bản ${sample.revision}`;
    const p=sample.prediction;
    $('#ocr-prediction').textContent=p?`Gợi ý OCR: ${p.text||'(rỗng)'} · confidence ${p.confidence.toFixed(3)}. Nhãn đúng do người duyệt nhập.`:'Chưa có dự đoán OCR cho ảnh này.';
    for(const button of $('#ocr-samples').children)button.setAttribute('aria-pressed',String(button.dataset.id===sample.sample_id));
    try{
      await Promise.all(['crop','original'].map(async view=>{
        const response=await fetch(`/parking/ocr/samples/${encodeURIComponent(sample.sample_id)}/image?view=${view}`,{headers:ui.authHeaders()});
        if(!response.ok){
          const problem=typeof response.json==='function'?await response.json().catch(()=>null):null;
          if(typeof problem?.detail==='string'&&problem.detail.includes('checksum changed'))throw Error('Ảnh đã bị thay đổi hoặc hỏng. Hãy khôi phục ảnh gốc trước khi duyệt nhãn.');
          throw Error('Không tải được ảnh; kiểm tra lại kết nối và quyền truy cập.');
        }
        const blob=await response.blob();if(token!==generation)return;
        const url=URL.createObjectURL(blob);urls.set(view,url);$('#ocr-'+view).src=url;$('#ocr-'+view).hidden=false;$('#ocr-'+view+'-link').href=url;
      }));
      const history=await ui.api(`/parking/ocr/samples/${encodeURIComponent(sample.sample_id)}/history`);
      if(token!==generation)return;
      $('#ocr-audit').replaceChildren();
      if(!history.length)$('#ocr-audit').textContent='Chưa có nhãn đã duyệt.';
      for(const h of history){const row=document.createElement('p');row.textContent=`#${h.revision} · ${h.reviewed_by} · ${h.status}: ${h.text||'—'} · ${h.note||''}`;$('#ocr-audit').append(row);}
      ready=true;$('#ocr-save').disabled=false;
    }catch(error){if(token===generation)ui.notice(error.message,true);}
  }
  async function load(){
    const token=++generation;ready=false;clearImages();selected=null;$('#ocr-save').disabled=true;
    const [data,summary]=await Promise.all([ui.api('/parking/ocr/samples?'+filters()),ui.api('/parking/ocr/summary')]);
    if(token!==generation)return;
    items=data.items;total=data.total;
    if(!items.length&&offset>0){offset=Math.max(0,offset-50);return load();}
    const counts=summary.splits[$('#ocr-split').value];
    $('#ocr-summary').textContent=`Tổng ${Object.values(counts).reduce((a,b)=>a+b,0)} ảnh biển · ${counts.pending} chờ duyệt · ${counts.reviewed} đã đọc được · ${counts.unreadable} không đọc được`;
    $('#ocr-samples').replaceChildren();
    for(const sample of items){const button=document.createElement('button');button.type='button';button.className='secondary';button.dataset.id=sample.sample_id;button.textContent=`${sample.source} · ${sample.status}`;button.onclick=()=>{if(!saving)show(sample);};$('#ocr-samples').append(button);}
    $('#ocr-prev-page').disabled=offset===0;$('#ocr-next-page').disabled=offset+50>=total;
    $('#ocr-page').textContent=total?`${offset+1}–${Math.min(offset+items.length,total)} / ${total}`:'Chưa có ảnh trong bộ lọc này. Hãy nhập dữ liệu bằng script chuẩn bị nhãn.';
    if(items.length)await show(items[0]);
    else{$('#ocr-source').textContent='';$('#ocr-prediction').textContent='';$('#ocr-audit').replaceChildren();$('#ocr-text').value='';}
  }
  function updateStatus(){const readable=$('#ocr-status').value==='reviewed';$('#ocr-text').disabled=!readable;$('#ocr-text').required=readable;if(!readable)$('#ocr-text').value='';}
  $('#ocr-status').onchange=updateStatus;
  $('#ocr-label-form').onsubmit=async event=>{
    event.preventDefault();if(!selected||saving)return;saving=true;$('#ocr-save').disabled=true;
    try{
      await ui.api(`/parking/ocr/samples/${encodeURIComponent(selected.sample_id)}/label`,{
        status:$('#ocr-status').value,text:$('#ocr-status').value==='reviewed'?$('#ocr-text').value:null,
        reviewed_by:$('#ocr-reviewer').value,note:$('#ocr-note').value,revision:selected.revision,confirmed:$('#ocr-confirmed').checked,
      },'PUT');
      ui.notice('Đã lưu nhãn và người duyệt.');await load();
    }catch(error){ui.notice(error.message,true);}finally{saving=false;$('#ocr-save').disabled=!selected||!ready;}
  };
  async function download(format){
    const response=await fetch('/parking/ocr/export?'+new URLSearchParams({split:$('#ocr-split').value,format}),{headers:ui.authHeaders()});
    if(!response.ok)throw Error('Không xuất được nhãn.');
    const url=URL.createObjectURL(await response.blob()),a=document.createElement('a');a.href=url;a.download=`ocr-${$('#ocr-split').value}.${format}`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  for(const id of ['ocr-split','ocr-filter'])$('#'+id).onchange=()=>{if(!saving){offset=0;load().catch(e=>ui.notice(e.message,true));}};
  $('#ocr-reload').onclick=()=>load().catch(e=>ui.notice(e.message,true));
  $('#ocr-prev-page').onclick=()=>{offset=Math.max(0,offset-50);load().catch(e=>ui.notice(e.message,true));};
  $('#ocr-next-page').onclick=()=>{offset+=50;load().catch(e=>ui.notice(e.message,true));};
  $('#ocr-export-json').onclick=()=>download('json').catch(e=>ui.notice(e.message,true));
  $('#ocr-export-csv').onclick=()=>download('csv').catch(e=>ui.notice(e.message,true));
  window.OCRReview={load,clear};
})();
