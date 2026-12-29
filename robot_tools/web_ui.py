"""HTML/CSS/JS dashboard served by live_view.py (no external dependencies)."""

INDEX_HTML = r'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoRace 2026 — пульт</title>
<style>
:root{--bg:#0e1116;--card:#161b23;--card2:#1c232d;--line:#2b3440;--text:#e6edf3;--muted:#8b98a8;
--green:#22c55e;--green2:#16a34a;--red:#ef4444;--red2:#b91c1c;--cyan:#22d3ee;--amber:#f59e0b;--blue:#60a5fa;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:"Segoe UI",Roboto,Arial,sans-serif;font-size:14px}
header{display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:10px 16px;background:#12171e;border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}
.brand{font-size:18px;font-weight:700;letter-spacing:.2px;display:flex;align-items:center;gap:8px}
.brand .sub{font-size:12px;font-weight:400;color:var(--muted)}
.dot{width:10px;height:10px;border-radius:50%;background:#64748b;display:inline-block}
.dot.on{background:var(--green);box-shadow:0 0 10px var(--green)}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.btn{border:0;border-radius:8px;padding:10px 20px;font-size:16px;font-weight:700;cursor:pointer;color:#fff;transition:filter .15s,opacity .15s}
.btn:hover{filter:brightness(1.1)} .btn:disabled{opacity:.4;cursor:not-allowed;filter:none}
.btn.start{background:var(--green2);min-width:130px}
.btn.stop{background:var(--red2);min-width:130px}
.btn.ghost{background:transparent;border:1px solid var(--line);color:var(--muted);font-size:12px;padding:7px 10px;font-weight:500}
.chk{display:flex;align-items:center;gap:6px;color:var(--text);user-select:none;cursor:pointer;white-space:nowrap}
.chk input{width:18px;height:18px;accent-color:var(--green);cursor:pointer}
.runbadge{margin-left:auto;display:flex;align-items:center;gap:10px;background:#0d131a;border:1px solid var(--line);border-radius:8px;padding:6px 12px;font-variant-numeric:tabular-nums}
#runState{font-weight:700;color:var(--muted)} #runState.running{color:var(--green)} #runState.recording{color:var(--red)}
#runTimer{font-size:16px;font-weight:600} #runId{font-size:11px;color:var(--muted)}
.msg{padding:6px 16px;min-height:30px;font-size:13px;color:var(--muted);background:#10151c;border-bottom:1px solid var(--line)}
.msg.err{color:#fecaca;background:#3b1111}
main{display:grid;grid-template-columns:minmax(0,1fr) 350px;gap:12px;padding:12px;align-items:start}
.left{display:flex;flex-direction:column;gap:12px;min-width:0}
.right{display:flex;flex-direction:column;gap:12px;min-width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;min-width:0}
.cardTitle{font-size:12px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted);margin-bottom:7px;display:flex;align-items:center;justify-content:space-between;gap:8px}
.cardTitle.small{margin-top:10px}
.videoWrap{background:#000;border-radius:8px;overflow:hidden;display:flex;justify-content:center}
#frame{width:100%;max-width:860px;height:auto;display:block}
#debug{width:100%;max-width:860px;height:auto;display:block;border-radius:8px;background:#000}
.bigState{font-size:30px;font-weight:800;letter-spacing:.5px;color:var(--cyan);line-height:1.1}
.bigState.held{color:var(--amber)} .bigState.done{color:var(--green)} .bigState.idle{color:var(--muted)}
.apRow{margin-top:4px;font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
.tiles{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.tile{background:var(--card2);border-radius:8px;padding:7px 9px;min-width:0}
.tl{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.4px}
.tv{font-size:19px;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tv.small{font-size:13px;font-weight:500}
.kv{display:grid;grid-template-columns:1fr 1fr;gap:5px 10px;font-size:13px;font-variant-numeric:tabular-nums}
.kv span{color:var(--muted)} .kv b{font-weight:600;float:right}
.obsList{display:flex;flex-direction:column;gap:5px;max-height:190px;overflow:auto}
.obsItem{background:var(--card2);border-left:3px solid var(--amber);border-radius:5px;padding:5px 8px;font-size:12px;font-variant-numeric:tabular-nums}
.obsItem.wide{border-left-color:#64748b} .obsItem.near{border-left-color:var(--red)}
.legend{font-size:11px;color:var(--muted);display:flex;align-items:center;gap:8px;text-transform:none;letter-spacing:0}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:3px;vertical-align:middle}
.lSpeed{background:var(--cyan)} .lCmd{background:var(--amber)} .lE{background:var(--cyan)} .lPsi{background:#c084fc}
canvas{width:100%;height:auto;display:block;background:#0f141b;border-radius:7px}
.lowerRow{display:grid;grid-template-columns:1fr 1.15fr;gap:12px}
.events{height:220px;overflow:auto;font-family:ui-monospace,Consolas,monospace;font-size:12px;line-height:1.45;color:#cbd5e1}
.evLine{padding:1px 0;border-bottom:1px solid #1d2530;white-space:pre-wrap;word-break:break-word}
.evTime{color:var(--muted);margin-right:6px}
.muted{color:var(--muted);font-size:11px;font-weight:400;text-transform:none;letter-spacing:0}
footer{color:#64748b;font-size:11px;padding:6px 16px 14px;text-align:center}
@media(max-width:1000px){main{grid-template-columns:1fr}.lowerRow{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot" id="liveDot"></span> AutoRace 2026 <span class="sub">пульт оператора</span></div>
  <div class="controls">
    <button id="btnStart" class="btn start">▶ СТАРТ</button>
    <button id="btnStop" class="btn stop">■ СТОП</button>
    <label class="chk" title="Поднята: mission ждёт зелёный свет. Снята: старт сразу."><input type="checkbox" id="useLight"> учитывать светофор</label>
    <button id="btnDisarm" class="btn ghost" title="Hold + disable control + disarm">disarm</button>
  </div>
  <div class="runbadge"><span id="runState">IDLE</span><span id="runTimer">0.0 с</span><span id="runId"></span></div>
</header>
<div id="msg" class="msg">готов</div>
<main>
  <div class="left">
    <section class="card">
      <div class="cardTitle">камера · разметка <span class="muted" id="frameHint"></span></div>
      <div class="videoWrap"><img id="frame" src="frame.jpg" alt="camera"></div>
      <div class="cardTitle small">perception debug (BEV + camera)</div>
      <img id="debug" src="debug.jpg" alt="debug">
    </section>
    <div class="lowerRow">
      <section class="card">
        <div class="cardTitle">скорость / команда <span class="legend"><i class="lSpeed"></i>скорость <i class="lCmd"></i>команда</span></div>
        <canvas id="chSpeed" width="620" height="150"></canvas>
      </section>
      <section class="card">
        <div class="cardTitle">полоса: e (м) и psi (рад) <span class="legend"><i class="lE"></i>e <i class="lPsi"></i>psi</span></div>
        <canvas id="chLane" width="620" height="150"></canvas>
      </section>
    </div>
    <div class="lowerRow">
      <section class="card">
        <div class="cardTitle">след одометрии <span class="muted" id="mapInfo"></span></div>
        <canvas id="chMap" width="360" height="220"></canvas>
      </section>
      <section class="card">
        <div class="cardTitle">события <span class="muted" id="lastRunLink"></span></div>
        <div id="events" class="events"></div>
      </section>
    </div>
  </div>
  <aside class="right">
    <section class="card">
      <div class="bigState idle" id="missionState">—</div>
      <div class="apRow" id="apRow">AP —</div>
      <div class="tiles">
        <div class="tile"><div class="tl">скорость</div><div class="tv" id="tSpeed">—</div></div>
        <div class="tile"><div class="tl">команда</div><div class="tv" id="tCmd">—</div></div>
        <div class="tile"><div class="tl">одометрия</div><div class="tv small" id="tOdom">—</div></div>
        <div class="tile"><div class="tl">светофор</div><div class="tv small" id="tLight">—</div></div>
      </div>
    </section>
    <section class="card"><div class="cardTitle">полоса</div><div class="kv" id="laneKv"></div></section>
    <section class="card"><div class="cardTitle">ориентиры</div><div class="kv" id="landKv"></div></section>
    <section class="card"><div class="cardTitle">препятствия <span class="muted" id="obsCount"></span></div><div id="obsList" class="obsList"></div></section>
  </aside>
</main>
<footer>live_view · AutoRace 2026 · запись идёт только во время прогона</footer>
<script>
const $=id=>document.getElementById(id);
let S=null, busy=false, lastEv='';
const useLight=$('useLight');
useLight.checked = localStorage.getItem('autorace.use_light') !== '0';
useLight.addEventListener('change', ()=>localStorage.setItem('autorace.use_light', useLight.checked?'1':'0'));

function fmt(v, nd=2, unit=''){ if(v===null||v===undefined||Number.isNaN(Number(v))) return '—'; return Number(v).toFixed(nd)+unit; }
function esc(s){ return String(s).replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function showMsg(text, err){ const m=$('msg'); m.textContent=text||''; m.className='msg'+(err?' err':''); }

function setText(id, text){ const e=$(id); if(e && e.textContent!==text) e.textContent=text; }
function setKv(id, pairs){
  const e=$(id); let html='';
  for(const [k,v] of pairs) html += '<div><span>'+esc(k)+'</span><b>'+esc(v)+'</b></div>';
  if(e) e.innerHTML=html;
}
function render(j){
  if(!j) return;
  S=j;
  const ctl=j.control||{}, ap=j.ap||{}, od=j.odom||{}, cmd=j.cmd||{};
  // run badge / buttons
  setText('runState', (ctl.state||'idle').toUpperCase());
  const rs=$('runState'); rs.className = ctl.state==='running'?'running':(ctl.recording?'recording':'');
  setText('runTimer', fmt(ctl.elapsed,1,' с'));
  setText('runId', ctl.run_id||'');
  const msg = j.error || ctl.message || j.message || '';
  showMsg(msg, !!(j.error || ctl.state==='error'));
  const bsy = busy || ['starting','stopping'].includes(ctl.state);
  $('btnStart').disabled = bsy || ['running','stopping'].includes(ctl.state);
  $('btnStop').disabled = bsy;
  $('btnDisarm').disabled = bsy;
  $('liveDot').classList.toggle('on', ctl.recording || ctl.state==='running');
  // status
  const st = j.mission||'—';
  const se=$('missionState'); se.textContent=st;
  se.className='bigState ' + (st==='HELD'?'held':(st==='DONE'?'done':(st==='IDLE'||st===''?'idle':'')));
  const apTxt = ap.mode===undefined||ap.mode===null ? 'AP —' :
    'AP mode='+ap.mode+'  armed='+(ap.armed?'1':'0')+'  flying='+(ap.flying?'1':'0')+'  failsafe='+((ap.failsafe||[]).join(',')||'—');
  setText('apRow', apTxt);
  const sp = (od.vx!==undefined && od.vx!==null) ? Math.hypot(od.vx||0, od.vy||0) : null;
  setText('tSpeed', fmt(sp,2,' м/с'));
  setText('tCmd', fmt(cmd.v,2,' / ')+fmt(cmd.w,2));
  setText('tOdom', fmt(od.x,2,' , ')+fmt(od.y,2));
  const li = j.light||{};
  const lnames={1:'красный',2:'жёлтый',3:'зелёный'};
  setText('tLight', li.state ? (lnames[li.state]||('state '+li.state))+' '+fmt(li.conf,2) : '—');
  // lane
  const ln=j.lane||{};
  setKv('laneKv',[
    ['valid', ln.valid?'да':'нет'], ['conf', fmt(ln.conf,2)],
    ['e', fmt(ln.e,2,' м')], ['psi', fmt(ln.psi,2)],
    ['kappa', fmt(ln.kappa,2)], ['width', fmt(ln.width,2,' м')],
    ['okL/okR', (ln.okL?'1':'0')+' / '+(ln.okR?'1':'0')], ['quality', fmt(ln.quality,2)]
  ]);
  // landmarks
  const lm=j.landmarks||{};
  const lmfmt=v=> (v!==null && v!==undefined && v>0) ? fmt(v,2,' м') : '—';
  setKv('landKv',[
    ['stop', lmfmt(lm.stop)], ['check', lmfmt(lm.check)],
    ['brake', lmfmt(lm.brake)], ['blue', lmfmt(lm.blue)],
    ['shield', lmfmt(lm.shield)], ['gap', lm.gap>=0.5?'есть':'—']
  ]);
  // obstacles
  const obs=j.obstacles||[];
  setText('obsCount', obs.length?('('+obs.length+')'):'');
  let oh='';
  for(const o of obs.slice(0,8)){
    let cls = o.kind==='BLOCK'?'':(o.kind==='NEAR'?' near':' wide');
    oh += '<div class="obsItem'+cls+'">'+esc(o.kind)+'  d='+fmt(o.range,2,' м')+
          '  b='+fmt(o.bearing_deg,0,'°')+'  w='+fmt(o.width,2,' м')+
          (o.span!==null&&o.span!==undefined?('  span='+fmt(o.span,2,' м')):'')+
          '  n='+(o.points||0)+'</div>';
  }
  if(!oh) oh='<div class="muted">коридор чист</div>';
  const ol=$('obsList'); if(ol) ol.innerHTML=oh;
  // events
  const evs=j.events||[];
  const evText=evs.map(e=>'<div class="evLine"><span class="evTime">'+esc(e.t_str||'')+'</span>'+esc(e.text||'')+'</div>').join('');
  if(evText!==lastEv){ $('events').innerHTML=evText; lastEv=evText; const el=$('events'); el.scrollTop=el.scrollHeight; }
  if(ctl.last_run && ctl.last_run.run_id){
    setText('lastRunLink', 'последний: '+ctl.last_run.run_id+(ctl.last_run.summary?'  (summary.txt)':''));
  }
  // charts / map
  drawSpeed(j.history||[]);
  drawLane(j.history||[]);
  drawMap(j.trail||[], od);
}

function drawAxes(ctx, w, h, pad, ymin, ymax, t0, t1){
  ctx.clearRect(0,0,w,h);
  ctx.strokeStyle='#26303c'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(pad.l,pad.t); ctx.lineTo(pad.l,h-pad.b); ctx.lineTo(w-pad.r,h-pad.b); ctx.stroke();
  if(ymin<0 && ymax>0){
    const y0=h-pad.b-(0-ymin)/(ymax-ymin)*(h-pad.t-pad.b);
    ctx.strokeStyle='#3a4654'; ctx.setLineDash([4,4]);
    ctx.beginPath(); ctx.moveTo(pad.l,y0); ctx.lineTo(w-pad.r,y0); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.fillStyle='#6b7a8c'; ctx.font='10px sans-serif'; ctx.textAlign='left';
  ctx.fillText(ymax.toFixed(2), 4, pad.t+9);
  ctx.fillText(ymin.toFixed(2), 4, h-pad.b-2);
}
function drawSeries(ctx, hist, key, color, ymin, ymax, tmin, tmax, pad, w, h){
  ctx.strokeStyle=color; ctx.lineWidth=1.8; ctx.beginPath();
  let moved=false;
  for(const p of hist){
    const v=p[key];
    if(v===null||v===undefined||!Number.isFinite(Number(v))) continue;
    const x=pad.l+(p.t-tmin)/Math.max(1e-6,tmax-tmin)*(w-pad.l-pad.r);
    const y=h-pad.b-(Math.min(ymax,Math.max(ymin,Number(v)))-ymin)/Math.max(1e-6,ymax-ymin)*(h-pad.t-pad.b);
    if(!moved){ ctx.moveTo(x,y); moved=true; } else ctx.lineTo(x,y);
  }
  ctx.stroke();
}
function chartRange(hist, keys, defMin, defMax){
  let mn=defMin, mx=defMax;
  for(const p of hist){ for(const k of keys){ const v=Number(p[k]); if(Number.isFinite(v)){ mn=Math.min(mn,v); mx=Math.max(mx,v); } } }
  if(mx-mn<0.15){ const mid=(mx+mn)/2; mn=mid-0.08; mx=mid+0.08; }
  const m=0.12*(mx-mn); return [mn-m,mx+m];
}
function lastWindow(hist){ if(!hist.length) return [0,1]; const t1=hist[hist.length-1].t; return [t1-60,t1]; }
function drawSpeed(hist){
  const c=$('chSpeed'); if(!c) return; const ctx=c.getContext('2d'), w=c.width, h=c.height, pad={l:34,r:8,t:8,b:18};
  const [t0,t1]=lastWindow(hist); const [mn,mx]=chartRange(hist,['v','cmd'],0,0.35);
  drawAxes(ctx,w,h,pad,mn,mx,t0,t1);
  drawSeries(ctx,hist,'cmd','#f59e0b',mn,mx,t0,t1,pad,w,h);
  drawSeries(ctx,hist,'v','#22d3ee',mn,mx,t0,t1,pad,w,h);
}
function drawLane(hist){
  const c=$('chLane'); if(!c) return; const ctx=c.getContext('2d'), w=c.width, h=c.height, pad={l:34,r:8,t:8,b:18};
  const [t0,t1]=lastWindow(hist); const [mn,mx]=chartRange(hist,['e','psi'],-0.3,0.3);
  drawAxes(ctx,w,h,pad,mn,mx,t0,t1);
  drawSeries(ctx,hist,'e','#22d3ee',mn,mx,t0,t1,pad,w,h);
  drawSeries(ctx,hist,'psi','#c084fc',mn,mx,t0,t1,pad,w,h);
}
function drawMap(trail, od){
  const c=$('chMap'); if(!c) return; const ctx=c.getContext('2d'), w=c.width, h=c.height, pad=14;
  ctx.clearRect(0,0,w,h);
  if(!trail || trail.length<2){ ctx.fillStyle='#6b7a8c'; ctx.font='12px sans-serif'; ctx.fillText('нет данных одометрии', 16, 28); setText('mapInfo',''); return; }
  let minx=Infinity,maxx=-Infinity,miny=Infinity,maxy=-Infinity;
  for(const p of trail){ const [x,y]=p; if(x<minx)minx=x; if(x>maxx)maxx=x; if(y<miny)miny=y; if(y>maxy)maxy=y; }
  // include current position
  if(od && od.x!==null && od.x!==undefined){ minx=Math.min(minx,od.x); maxx=Math.max(maxx,od.x); miny=Math.min(miny,od.y); maxy=Math.max(maxy,od.y); }
  let dx=maxx-minx, dy=maxy-miny; if(dx<0.3){ const m=(minx+maxx)/2; minx=m-0.15; maxx=m+0.15; dx=0.3; }
  if(dy<0.3){ const m=(miny+maxy)/2; miny=m-0.15; maxy=m+0.15; dy=0.3; }
  const scale=Math.min((w-2*pad)/dx,(h-2*pad)/dy);
  const ox=(w-dx*scale)/2 - minx*scale, oy=(h-dy*scale)/2 + maxy*scale; // invert y
  const tx=x=>ox+x*scale, ty=y=>oy-y*scale;
  ctx.strokeStyle='#16202b'; ctx.lineWidth=1;
  for(let i=0;i<=4;i++){ const x=pad+i*(w-2*pad)/4; const y=pad+i*(h-2*pad)/4;
    ctx.beginPath(); ctx.moveTo(x,pad); ctx.lineTo(x,h-pad); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad,y); ctx.lineTo(w-pad,y); ctx.stroke(); }
  ctx.strokeStyle='#22d3ee'; ctx.lineWidth=2.2; ctx.beginPath();
  trail.forEach((p,i)=>{ const x=tx(p[0]), y=ty(p[1]); if(i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
  ctx.stroke();
  // start
  const s0=trail[0]; ctx.fillStyle='#94a3b8'; ctx.beginPath(); ctx.arc(tx(s0[0]),ty(s0[1]),3,0,7); ctx.fill();
  // current
  if(od && od.x!==null && od.x!==undefined){
    const cx=tx(od.x), cy=ty(od.y);
    ctx.fillStyle='#22c55e'; ctx.beginPath(); ctx.arc(cx,cy,5,0,7); ctx.fill();
    const yaw=Number(od.yaw)||0; const len=16;
    ctx.strokeStyle='#22c55e'; ctx.lineWidth=2; ctx.beginPath(); ctx.moveTo(cx,cy);
    ctx.lineTo(cx+Math.cos(yaw)*len, cy-Math.sin(yaw)*len); ctx.stroke();
  }
  setText('mapInfo','x '+fmt(od.x,1)+' y '+fmt(od.y,1));
}

async function api(path, body){
  if(busy) return;
  busy=true; updateButtons();
  showMsg('...', false);
  try{
    const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
    const j=await r.json();
    if(j.status) render(j.status); else if(j.control) render(j);
    if(j.error) showMsg(j.error, true);
  }catch(e){ showMsg('HTTP ошибка: '+e, true); }
  finally{ busy=false; updateButtons(); }
}
function updateButtons(){
  const ctl=(S&&S.control)||{};
  const bsy=busy || ['starting','stopping'].includes(ctl.state);
  $('btnStart').disabled = bsy || ['running','stopping'].includes(ctl.state);
  $('btnStop').disabled = bsy;
  $('btnDisarm').disabled = bsy;
}
$('btnStart').addEventListener('click', ()=>api('/api/start',{respect_light:useLight.checked}));
$('btnStop').addEventListener('click', ()=>api('/api/stop',{}));
$('btnDisarm').addEventListener('click', ()=>api('/api/disarm',{}));

async function poll(){
  try{
    const r=await fetch('/api/status?t='+Date.now());
    const j=await r.json();
    render(j);
  }catch(e){ $('liveDot').classList.remove('on'); }
}
function refreshFrames(){
  const t=Date.now();
  $('frame').src='frame.jpg?t='+t;
  if(t - (refreshFrames.lastDebug||0) > 500){ refreshFrames.lastDebug=t; $('debug').src='debug.jpg?t='+t; }
}
setInterval(poll, 300);
setInterval(refreshFrames, 300);
poll();
</script>
</body>
</html>
'''
