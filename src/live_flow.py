"""Live, in-browser airflow animation for the Streamlit app.

Two modes share one canvas:
  1. Steady prediction: the (3, 64, 64) field [u/U, v/U, Cp] from the app's own PyTorch prediction
     (your .pt checkpoint). Particles move through that frozen field.
  2. Time-dependent flow: a real Navier-Stokes solver (lattice Boltzmann, D2Q9/BGK) runs live in the
     browser on the uploaded silhouette, starting from rest-to-flow, so vortices form and shed.
     This mode does NOT use the .pt model: the model is steady and has no notion of time.
"""
from __future__ import annotations

import json

import numpy as np
from scipy import ndimage

SOLVER_GRID = 160  # lattice nodes per side; the domain is x in [-0.5, 1.5], y in [-1, 1] (chord = 1)

_TEMPLATE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:#0b1622;color:#cfe0f3;font:13px system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:640px;margin:0 auto;padding:6px}
.stage{position:relative;width:100%;aspect-ratio:1;background:#0b1622;border-radius:10px;overflow:hidden;border:1px solid #294258}
canvas{position:absolute;inset:0;width:100%;height:100%}
.tag{position:absolute;left:8px;top:6px;font-size:11px;background:rgba(0,0,0,.55);padding:2px 8px;border-radius:6px}
.row{display:flex;gap:6px;margin-top:8px}
button{flex:1;padding:7px;border:1px solid #294258;background:#12202e;color:#cfe0f3;border-radius:8px;font:inherit;cursor:pointer}
button.on{background:#3b82d6;color:#fff;border-color:#3b82d6}
.leg{height:9px;border-radius:5px;margin-top:8px}.lg{display:flex;justify-content:space-between;font-size:11px;color:#8aa3bd}
#info{font-size:11.5px;color:#8aa3bd;margin-top:8px;line-height:1.4}
</style></head><body><div class="wrap">
<div class="row" style="margin-top:2px"><button id="m1" class="on">Steady prediction (your .pt)</button><button id="m2">Time-dependent (solver)</button></div>
<div class="stage" style="margin-top:8px"><canvas id="cf" width="640" height="640"></canvas><canvas id="ct" width="640" height="640"></canvas><canvas id="cb" width="640" height="640"></canvas>
<div class="tag" id="tag"></div></div>
<div class="leg" id="leg"></div><div class="lg"><span id="l0"></span><span id="l1"></span></div>
<div class="row"><button id="bS" class="on">Speed</button><button id="bP">Pressure (Cp)</button><button id="bX">Pause</button><button id="bR">Restart</button></div>
<div id="info"></div>
</div><script>
const D=__DATA__,G=D.g,SZ=640,S=D.n,NN=S*S,$=id=>document.getElementById(id);
const U=Float32Array.from(D.u),V=Float32Array.from(D.v),CP=Float32Array.from(D.cp),M=Float32Array.from(D.m),MH=Uint8Array.from(D.h);
const fc=$('cf').getContext('2d'),tc=$('ct').getContext('2d'),bc=$('cb').getContext('2d');
let mode='steady',view='speed',paused=false,sMax=1.2,cMin=-1;
for(let k=0;k<G*G;k++)if(!M[k]){sMax=Math.max(sMax,Math.hypot(U[k],V[k]));cMin=Math.min(cMin,CP[k]);}
sMax=Math.min(2.5,sMax);cMin=Math.max(-3,cMin);
const STOPS={speed:[[0,[12,20,60]],[.35,[30,90,170]],[.6,[40,170,170]],[.8,[240,220,90]],[1,[255,250,230]]],
 cp:[[0,[40,70,190]],[.45,[170,200,240]],[.6,[245,245,245]],[.8,[240,160,110]],[1,[180,30,40]]],
 vort:[[0,[20,90,220]],[.5,[245,245,245]],[1,[210,40,40]]]};
function cmap(k,t){const s=STOPS[k];t=Math.max(0,Math.min(1,t));for(let i=1;i<s.length;i++)if(t<=s[i][0]){const a=s[i-1],b=s[i],f=(t-a[0])/(b[0]-a[0]);return a[1].map((v,j)=>v+(b[1][j]-v)*f);}return s[s.length-1][1];}
function range(){return mode==='steady'?(view==='speed'?[0,sMax]:[cMin,1]):(view==='speed'?[0,1.8]:[-6,6]);}
function paint(n,val,solid){const id=oc.createImageData(n,n),[lo,hi]=range();
 for(let j=0;j<n;j++)for(let i=0;i<n;i++){const k=j*n+i,r=(n-1-j)*n+i;let c=solid&&solid[k]?[11,22,34]:cmap(view,(val(k)-lo)/(hi-lo));
  id.data[4*r]=c[0];id.data[4*r+1]=c[1];id.data[4*r+2]=c[2];id.data[4*r+3]=255;}
 off.width=off.height=n;oc.putImageData(id,0,0);fc.imageSmoothingEnabled=true;fc.drawImage(off,0,0,SZ,SZ);}
const off=document.createElement('canvas'),oc=off.getContext('2d');
function legend(){const[lo,hi]=range();$('leg').style.background='linear-gradient(90deg,'+STOPS[view].map(s=>'rgb('+s[1].join(',')+') '+s[0]*100+'%').join(',')+')';
 $('l0').textContent=view==='speed'?'0   speed |V|/U∞':view==='cp'?lo.toFixed(1)+'  Cp':'−6   vorticity (clockwise)';$('l1').textContent=view==='speed'?hi.toFixed(1):view==='cp'?'+1':'+6 (counter-clockwise)';}
function drawBody(m,n){bc.clearRect(0,0,SZ,SZ);const id=oc.createImageData(n,n);for(let j=0;j<n;j++)for(let i=0;i<n;i++)if(m[j*n+i]){const r=(n-1-j)*n+i;
 id.data[4*r]=244;id.data[4*r+1]=247;id.data[4*r+2]=251;id.data[4*r+3]=255;}
 const b=document.createElement('canvas');b.width=b.height=n;b.getContext('2d').putImageData(id,0,0);bc.imageSmoothingEnabled=true;bc.drawImage(b,0,0,SZ,SZ);}
function samp(A,n,x,y){const gx=(x+.5)/2*(n-1),gy=(y+1)/2*(n-1),i=Math.floor(gx),j=Math.floor(gy);if(i<0||j<0||i>=n-1||j>=n-1)return NaN;
 const fx=gx-i,fy=gy-j,k=j*n+i;return A[k]*(1-fx)*(1-fy)+A[k+1]*fx*(1-fy)+A[k+n]*(1-fx)*fy+A[k+n+1]*fx*fy;}
// ---------- lattice Boltzmann solver (D2Q9, BGK, full-way bounce-back on the silhouette) ----------
const UL=0.1,CH=(S-1)/2,CX=[0,1,0,-1,0,1,-1,-1,1],CY=[0,0,1,0,-1,1,1,-1,-1],OPP=[0,3,4,1,2,7,8,5,6],WT=[4/9,1/9,1/9,1/9,1/9,1/36,1/36,1/36,1/36];
let RE=D.re,TAU=3*UL*CH/RE+.5,steps=0,spf=6;
const al=D.alpha*Math.PI/180,UIN=[UL*Math.cos(al),UL*Math.sin(al)];
let f=new Float32Array(9*NN),g=new Float32Array(9*NN),ux=new Float32Array(NN),uy=new Float32Array(NN),wz=new Float32Array(NN);
const FE=[];for(let i=0;i<9;i++){const cu=3*(CX[i]*UIN[0]+CY[i]*UIN[1]);FE.push(WT[i]*(1+cu+.5*cu*cu-1.5*(UIN[0]**2+UIN[1]**2)));}
function lbmInit(){for(let i=0;i<9;i++)f.fill(FE[i],i*NN,(i+1)*NN);ux.fill(UIN[0]);uy.fill(UIN[1]);wz.fill(0);steps=0;}
function lbmStep(){const om=1/TAU;
 for(let k=0;k<NN;k++){
  if(MH[k]){for(let i=0;i<9;i++)g[i*NN+k]=f[OPP[i]*NN+k];ux[k]=0;uy[k]=0;continue;}
  const f0=f[k],f1=f[NN+k],f2=f[2*NN+k],f3=f[3*NN+k],f4=f[4*NN+k],f5=f[5*NN+k],f6=f[6*NN+k],f7=f[7*NN+k],f8=f[8*NN+k];
  const r=f0+f1+f2+f3+f4+f5+f6+f7+f8,u=(f1-f3+f5-f6-f7+f8)/r,v=(f2-f4+f5+f6-f7-f8)/r;ux[k]=u;uy[k]=v;
  const us=1.5*(u*u+v*v),r1=r/9,r2=r/36;let cu;
  g[k]=f0*(1-om)+om*4*r1*(1-us);
  cu=3*u;g[NN+k]=f1*(1-om)+om*r1*(1+cu+.5*cu*cu-us);cu=-3*u;g[3*NN+k]=f3*(1-om)+om*r1*(1+cu+.5*cu*cu-us);
  cu=3*v;g[2*NN+k]=f2*(1-om)+om*r1*(1+cu+.5*cu*cu-us);cu=-3*v;g[4*NN+k]=f4*(1-om)+om*r1*(1+cu+.5*cu*cu-us);
  cu=3*(u+v);g[5*NN+k]=f5*(1-om)+om*r2*(1+cu+.5*cu*cu-us);cu=3*(-u+v);g[6*NN+k]=f6*(1-om)+om*r2*(1+cu+.5*cu*cu-us);
  cu=3*(-u-v);g[7*NN+k]=f7*(1-om)+om*r2*(1+cu+.5*cu*cu-us);cu=3*(u-v);g[8*NN+k]=f8*(1-om)+om*r2*(1+cu+.5*cu*cu-us);}
 for(let i=0;i<9;i++){const cx=CX[i],cy=CY[i],o=i*NN;
  for(let j=0;j<S;j++){const sy=j-cy;if(sy<0||sy>=S)continue;const x0=cx>0?1:0,x1=cx<0?S-1:S;
   for(let x=x0;x<x1;x++)f[o+j*S+x]=g[o+sy*S+x-cx];}}
 for(let j=0;j<S;j++){for(let i=0;i<9;i++){f[i*NN+j*S]=FE[i];f[i*NN+j*S+S-1]=f[i*NN+j*S+S-2];}}
 for(let x=0;x<S;x++)for(let i=0;i<9;i++){f[i*NN+x]=FE[i];f[i*NN+(S-1)*S+x]=FE[i];}
 steps++;}
function lbmSane(){for(let k=0;k<NN;k+=97)if(!(Math.abs(ux[k])<.6)||!(Math.abs(uy[k])<.6))return false;return true;}
function vorticity(){for(let j=1;j<S-1;j++)for(let i=1;i<S-1;i++){const k=j*S+i;wz[k]=MH[k]?0:((uy[k+1]-uy[k-1])-(ux[k+S]-ux[k-S]))/2*CH/UL;}}
// ---------- particles ----------
const N=2200,px=new Float32Array(N),py=new Float32Array(N);
function seed(i,any){px[i]=any?-.5+Math.random()*2:-.5+Math.random()*.03;py[i]=(Math.random()*2-1)*.75;}
for(let i=0;i<N;i++)seed(i,true);
function advect(AU,AV,mk,n,step){tc.globalCompositeOperation='destination-out';tc.fillStyle='rgba(0,0,0,.10)';tc.fillRect(0,0,SZ,SZ);
 tc.globalCompositeOperation='source-over';tc.strokeStyle='rgba(255,255,255,.75)';tc.lineWidth=1.2;tc.beginPath();
 for(let i=0;i<N;i++){const x=px[i],y=py[i],u=samp(AU,n,x,y),v=samp(AV,n,x,y);
  if(!(u===u)||!(v===v)||x>1.5){seed(i,false);continue;}
  const nx=x+u*step,ny=y+v*step,ci=Math.round((nx+.5)/2*(n-1)),cj=Math.round((ny+1)/2*(n-1));
  if(ci<0||cj<0||ci>=n||cj>=n||mk[cj*n+ci]){seed(i,false);continue;}
  tc.moveTo((x+.5)/2*SZ,(1-y)/2*SZ);tc.lineTo((nx+.5)/2*SZ,(1-ny)/2*SZ);px[i]=nx;py[i]=ny;}
 tc.stroke();}
let note='';
function frame(){requestAnimationFrame(frame);if(paused)return;
 if(mode==='steady'){advect(U,V,M,G,.011);return;}
 const t0=performance.now();for(let s=0;s<spf;s++)lbmStep();
 if(!lbmSane()){note='The solver became unstable for this shape; restarting.';$('info').textContent=info();lbmInit();return;}
 const dt=performance.now()-t0;if(dt>20&&spf>2)spf--;else if(dt<9&&spf<24)spf++;
 if(view==='vort'){vorticity();paint(S,k=>wz[k],MH);}else paint(S,k=>Math.hypot(ux[k],uy[k])/UL,MH);
 advect(ux,uy,MH,S,spf*2/(S-1));
 $('tag').textContent='Time-dependent solver · α = '+D.alpha.toFixed(1)+'° · t = '+(steps*UL/CH).toFixed(2)+' chord-lengths of flow';}
function info(){return mode==='steady'?'The colors are the prediction of your .pt checkpoint (one steady snapshot). The particles only follow that frozen field, so nothing evolves over time.'
 :'A real Navier–Stokes solver (lattice Boltzmann) runs live on your uploaded shape at Re ≈ '+RE+', starting from a uniform flow. Watch the starting vortex, then separation and shedding. This mode does not use the .pt model, and Re ≈ '+RE+' is far below the Reynolds numbers the model was trained on. '+note;}
function setView(v){view=v;$('bS').classList.toggle('on',v==='speed');$('bP').classList.toggle('on',v!=='speed');legend();redraw();}
function redraw(){if(mode==='steady')paint(G,k=>view==='speed'?Math.hypot(U[k],V[k]):CP[k],M);else if(steps>0){if(view==='vort'){vorticity();paint(S,k=>wz[k],MH);}else paint(S,k=>Math.hypot(ux[k],uy[k])/UL,MH);}}
function setMode(m){mode=m;note='';$('m1').classList.toggle('on',m==='steady');$('m2').classList.toggle('on',m==='time');
 $('bP').textContent=m==='steady'?'Pressure (Cp)':'Vorticity';view='speed';$('bS').classList.add('on');$('bP').classList.remove('on');
 tc.clearRect(0,0,SZ,SZ);for(let i=0;i<N;i++)seed(i,true);paused=false;$('bX').textContent='Pause';
 if(m==='steady'){drawBody(M,G);$('tag').textContent='Predicted by your checkpoint · '+D.label;}else{drawBody(MH,S);lbmInit();$('tag').textContent='Time-dependent solver · starting…';}
 legend();$('info').textContent=info();if(m==='steady')redraw();}
$('m1').onclick=()=>setMode('steady');$('m2').onclick=()=>setMode('time');
$('bS').onclick=()=>setView('speed');$('bP').onclick=()=>setView(mode==='steady'?'cp':'vort');
$('bX').onclick=()=>{paused=!paused;$('bX').textContent=paused?'Play':'Pause';};
$('bR').onclick=()=>{tc.clearRect(0,0,SZ,SZ);for(let i=0;i<N;i++)seed(i,true);if(mode==='time'){note='';lbmInit();$('info').textContent=info();}};
setMode('steady');requestAnimationFrame(frame);
</script></body></html>"""


def solver_mask(component: np.ndarray | None, mask64: np.ndarray, n: int = SOLVER_GRID) -> np.ndarray:
    """Silhouette on the solver grid, framed exactly like the model grid (x in [-0.5,1.5], y in [-1,1])."""
    if component is None or not np.any(component):
        idx = np.rint(np.linspace(0, mask64.shape[0] - 1, n)).astype(int)
        return (np.asarray(mask64)[np.ix_(idx, idx)] > 0.5).astype(np.uint8)
    rows, cols = np.where(component > 0)
    x0, x1, y0, y1 = int(cols.min()), int(cols.max()), int(rows.min()), int(rows.max())
    chord = float(x1 - x0)
    xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, n), np.linspace(-1.0, 1.0, n), indexing="xy")
    sampled = ndimage.map_coordinates(
        component.astype(np.float32), [(y0 + y1) / 2.0 - yy * chord, x0 + xx * chord], order=0, mode="constant", cval=0.0
    )
    return (sampled > 0.5).astype(np.uint8)


def live_flow_html(
    fields: np.ndarray,
    mask: np.ndarray,
    alpha_deg: float,
    inlet_speed: float,
    component: np.ndarray | None = None,
    reynolds: float = 400.0,
) -> str:
    """Self-contained HTML page with the steady (.pt) view and the time-dependent solver view.

    fields: (3, G, G) [u/U, v/U, Cp] from predict(); mask: (G, G) body mask (1 = airfoil);
    component: the full-resolution silhouette (used so the solver sees the exact uploaded shape).
    Row j of every grid is y = -1 + 2j/(n-1); column i is x = -0.5 + 2i/(n-1).
    """
    clean = lambda a: np.round(np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 4)
    hires = solver_mask(component, np.asarray(mask))
    data = {
        "u": clean(fields[0]).ravel().tolist(),
        "v": clean(fields[1]).ravel().tolist(),
        "cp": clean(fields[2]).ravel().tolist(),
        "m": (np.asarray(mask) > 0.5).astype(int).ravel().tolist(),
        "h": hires.ravel().tolist(),
        "n": int(hires.shape[0]),
        "g": int(np.asarray(mask).shape[0]),
        "alpha": float(alpha_deg),
        "re": float(reynolds),
        "label": f"α = {alpha_deg:.1f}° · {inlet_speed:g} m/s",
    }
    return _TEMPLATE.replace("__DATA__", json.dumps(data))
