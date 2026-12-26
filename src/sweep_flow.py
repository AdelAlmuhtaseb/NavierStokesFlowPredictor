"""Angle-of-attack sweep: particles moving through the model's STEADY prediction at each angle.

This is a sequence of separate steady states, not flow evolving in time.
"""
from __future__ import annotations

import base64
import json

import numpy as np

SCALE = 1000.0  # fields are sent to the browser as 16-bit integers (value * SCALE)


def sweep_html(angles, fields: np.ndarray, mask: np.ndarray, inlet_speed: float, lift=None) -> str:
    """Self-contained HTML for the sweep.

    angles: n angles in degrees; fields: (n, 3, G, G) [u/U, v/U, Cp]; mask: (G, G), 1 = airfoil;
    lift: n lift coefficients, or None to hide the lift curve.
    """
    packed = np.clip(np.nan_to_num(np.asarray(fields, dtype=np.float64)) * SCALE, -32767, 32767).astype("<i2")
    data = {
        "n": len(angles),
        "g": int(mask.shape[0]),
        "angles": [float(a) for a in angles],
        "lift": None if lift is None else [round(float(c), 4) for c in lift],
        "speed": float(inlet_speed),
        "mask": (np.asarray(mask) > 0.5).astype(int).ravel().tolist(),
        "fields": base64.b64encode(packed.tobytes()).decode(),
    }
    return _TEMPLATE.replace("__DATA__", json.dumps(data)).replace("__SCALE__", str(SCALE))


_TEMPLATE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{margin:0;font-family:sans-serif;color:#132238;background:#fff}
.wrap{max-width:640px;margin:0 auto;padding:6px}
.row{display:flex;gap:10px;align-items:center;margin:6px 0;flex-wrap:wrap}
.stage{position:relative;width:100%;aspect-ratio:1/1;background:#0F2A4A}
canvas{position:absolute;inset:0;width:100%;height:100%}
#chart{position:static;height:auto}
input[type=range]{flex:1;min-width:160px}
button{padding:5px 12px;border:1px solid #D5DDE6;background:#fff;border-radius:5px;cursor:pointer}
.small{font-size:12px;color:#52647A}
</style></head><body><div class="wrap">
<div class="row"><button id="play">Pause</button><input id="angle" type="range" min="0" step="1" value="0">
<button id="view">Show pressure</button></div>
<div class="row"><strong id="read"></strong></div>
<div class="stage"><canvas id="field" width="640" height="640"></canvas><canvas id="dots" width="640" height="640"></canvas></div>
<div class="small" id="key"></div>
<canvas id="chart" width="640" height="200"></canvas>
<div class="small">Each angle is a separate steady prediction by your models. This is not flow evolving in time.</div>
</div><script>
const D=__DATA__,G=D.g,SZ=640,$=id=>document.getElementById(id);
const raw=Uint8Array.from(atob(D.fields),c=>c.charCodeAt(0)),all=new Int16Array(raw.buffer);
const F=(k,ch)=>all.subarray((k*3+ch)*G*G,(k*3+ch+1)*G*G);
let k=0,view='speed',playing=true,dir=1,last=0;
const fc=$('field').getContext('2d'),dc=$('dots').getContext('2d'),cc=$('chart').getContext('2d');
const off=document.createElement('canvas');off.width=off.height=G;const oc=off.getContext('2d');
const STOPS={speed:[[12,20,60],[30,90,170],[40,170,170],[240,220,90],[255,250,230]],
 cp:[[40,70,190],[170,200,240],[245,245,245],[240,160,110],[180,30,40]]};
const RANGE={speed:[0,1.8],cp:[-3,1]};
function colour(t){const s=STOPS[view];t=Math.max(0,Math.min(.9999,t))*(s.length-1);const i=Math.floor(t),f=t-i;
 return s[i].map((v,j)=>v+(s[i+1][j]-v)*f);}
function paint(){const u=F(k,0),v=F(k,1),p=F(k,2),img=oc.createImageData(G,G),[lo,hi]=RANGE[view];
 for(let j=0;j<G;j++)for(let i=0;i<G;i++){const c=j*G+i,r=((G-1-j)*G+i)*4;
  const val=view==='speed'?Math.hypot(u[c],v[c])/__SCALE__:p[c]/__SCALE__;
  const rgb=D.mask[c]?[244,247,251]:colour((val-lo)/(hi-lo));
  img.data[r]=rgb[0];img.data[r+1]=rgb[1];img.data[r+2]=rgb[2];img.data[r+3]=255;}
 oc.putImageData(img,0,0);fc.drawImage(off,0,0,SZ,SZ);}
function chart(){if(!D.lift){$('chart').style.display='none';return;}
 const a0=D.angles[0],a1=D.angles[D.n-1],lo=Math.min(0,...D.lift),hi=Math.max(0.1,...D.lift);
 const X=a=>40+(a-a0)/(a1-a0)*580,Y=c=>170-(c-lo)/(hi-lo)*150;
 cc.clearRect(0,0,640,200);cc.strokeStyle='#D5DDE6';cc.lineWidth=1;cc.beginPath();cc.moveTo(40,Y(0));cc.lineTo(620,Y(0));cc.stroke();
 cc.strokeStyle='#1B54C4';cc.lineWidth=2;cc.beginPath();D.lift.forEach((c,i)=>i?cc.lineTo(X(D.angles[i]),Y(c)):cc.moveTo(X(D.angles[i]),Y(c)));cc.stroke();
 cc.fillStyle='#C23B4E';cc.beginPath();cc.arc(X(D.angles[k]),Y(D.lift[k]),6,0,7);cc.fill();
 cc.fillStyle='#52647A';cc.font='13px sans-serif';cc.fillText('Cl',8,20);cc.fillText(hi.toFixed(2),4,36);cc.fillText(lo.toFixed(2),4,170);
 cc.fillText(a0+'°',40,192);cc.fillText(a1+'°',595,192);cc.fillText('angle of attack',280,192);}
function show(i){k=i;$('angle').value=i;paint();chart();
 $('read').textContent='Angle of attack '+D.angles[k].toFixed(1)+'°  ·  '+D.speed+' m/s'+(D.lift?'  ·  Cl '+D.lift[k].toFixed(2):'');
 $('key').textContent=view==='speed'?'Colour: speed / inlet speed, from 0 (dark) to 1.8 (light)':'Colour: pressure coefficient, from -3 (blue) to 1 (red)';}
// particles
const N=1200,px=new Float32Array(N),py=new Float32Array(N),age=new Float32Array(N);
function seed(i){px[i]=Math.random()*(G-1);py[i]=Math.random()*(G-1);age[i]=40+Math.random()*80;}
for(let i=0;i<N;i++)seed(i);
function samp(A,x,y){const i=Math.floor(x),j=Math.floor(y),fx=x-i,fy=y-j,c=j*G+i;
 return (A[c]*(1-fx)*(1-fy)+A[c+1]*fx*(1-fy)+A[c+G]*(1-fx)*fy+A[c+G+1]*fx*fy)/__SCALE__;}
function move(){const u=F(k,0),v=F(k,1),step=(G-1)/2*0.008,s=SZ/(G-1);
 dc.globalCompositeOperation='destination-out';dc.fillStyle='rgba(0,0,0,.15)';dc.fillRect(0,0,SZ,SZ);
 dc.globalCompositeOperation='source-over';dc.strokeStyle='rgba(255,255,255,.8)';dc.lineWidth=1.2;dc.beginPath();
 for(let i=0;i<N;i++){const x=px[i],y=py[i],nx=x+samp(u,x,y)*step,ny=y+samp(v,x,y)*step;
  if(--age[i]<0||nx<0||ny<0||nx>=G-1||ny>=G-1||D.mask[Math.round(ny)*G+Math.round(nx)]){seed(i);continue;}
  dc.moveTo(x*s,SZ-y*s);dc.lineTo(nx*s,SZ-ny*s);px[i]=nx;py[i]=ny;}
 dc.stroke();}
function frame(t){if(playing&&t-last>450){last=t;if(k+dir>D.n-1||k+dir<0)dir=-dir;show(k+dir);}move();requestAnimationFrame(frame);}
$('angle').max=D.n-1;
$('angle').oninput=e=>{playing=false;$('play').textContent='Play';show(+e.target.value);};
$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'Pause':'Play';};
$('view').onclick=()=>{view=view==='speed'?'cp':'speed';$('view').textContent=view==='speed'?'Show pressure':'Show speed';show(k);};
show(0);requestAnimationFrame(frame);
</script></body></html>"""
