"""Pre-train brains with the exact simulation code inside index.html.

Runs one independent evolution per Web Worker in headless Chrome, scores every run
on exams with held-out seeds, and writes the best hunters and the best prey back
into index.html. Also writes tools/results.json.

    python tools/train.py --runs 18 --minutes 90
"""
import argparse, json, os, re, time
from cdp import Chrome

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "..", "index.html")

# appended to the simulation source inside each training worker
TRAINER = r"""
;onmessage=e=>{
  const {seed,minutes,marks}=e.data, w=new World(1100,820,DEF,seed);
  for(let i=0;i<16;i++)w.spawn(0,newBrain(w.R));
  for(let i=0;i<110;i++)w.spawn(1,newBrain(w.R));
  const snaps=[], R=rng(seed+1);
  const take=min=>{
    const pick=k=>{ // half living (oldest / most successful), half hall of fame
      const live=w.ag[k].slice().sort((a,b)=>k?b.age-a.age:b.kills/(b.age+300)-a.kills/(a.age+300)).map(a=>a.w);
      const hall=w.hall[k].map(x=>x.w), out=live.slice(0,12).concat(hall.slice(0,12));
      return out.length?out:live;
    };
    snaps.push({min,hunters:pick(0),prey:pick(1),gen:[0,1].map(k=>Math.round(w.ag[k].reduce((t,a)=>t+a.gen,0)/w.ag[k].length))});
  };
  take(0);
  for(let s=1;s<=minutes*60*FPS;s++){
    w.step();w.fx.length=0;
    if(marks.includes(s/(60*FPS))){take(s/(60*FPS));postMessage({progress:s/(60*FPS)})}
  }
  postMessage({snaps});
};
"""

PAGE = r"""
window.runs={};window.prog={};
window.train=(src,n,minutes,marks,base)=>{
  const url=URL.createObjectURL(new Blob([src],{type:'text/javascript'}));
  for(let i=0;i<n;i++){const w=new Worker(url);
    w.onmessage=e=>{if(e.data.snaps){runs[i]=e.data.snaps;w.terminate()}else prog[i]=e.data.progress};
    w.onerror=e=>{runs[i]={error:e.message}};
    w.postMessage({seed:base+i*101,minutes,marks});}
};
"""

# exams, run in the page with the same source
EVAL = r"""
const RAWP=untrained(98765), RAWH=untrained(56789).slice(0,8);
const avg=(n,f)=>{let t=0;for(let i=0;i<n;i++)t+=f(i);return t/n};
const pickN=(list,n,seed)=>sample(list,n,rng(seed));
window.catchRate=(h,p,n,base)=>avg(n,i=>exam(h&&pickN(h,8,base+i),p&&pickN(p,48,base+i),base+i,30));
window.lasts=c=>48*60/(8*Math.max(c,0.05));
window.RAWP=RAWP;window.RAWH=RAWH;
window.quant=list=>{const q=new Uint8Array(list.length*NW);let i=0;for(const w of list)for(const v of w)q[i++]=Math.round(Math.max(-4,Math.min(4,v))*31.75)&255;
  let s='';for(const b of q)s+=String.fromCharCode(b);return btoa(s)};
window.dequant=s=>{const b=atob(s),out=[];for(let i=0;i<b.length;i+=NW){const w=new Float32Array(NW);for(let j=0;j<NW;j++){let q=b.charCodeAt(i+j);w[j]=(q>127?q-256:q)/31.75}out.push(w)}return out};
window.NW=NW;
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--minutes", type=int, default=90, help="simulated minutes per run")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    html = open(INDEX, encoding="utf-8").read()
    sim = re.search(r'<script type="text/js-worker" id="sim">(.*?)</script>', html, re.S).group(1)
    marks = sorted({m for m in (2, 5, 15, 30, 60, args.minutes) if m <= args.minutes})

    c = Chrome()
    try:
        c.js(PAGE)
        start = time.time()
        c.js(f"train({json.dumps(sim + TRAINER)},{args.runs},{args.minutes},{json.dumps(marks)},{args.seed})")
        while c.js("Object.keys(runs).length") < args.runs:
            time.sleep(20)
            print(f"{time.time()-start:6.0f} s  sim-minutes reached: {c.js('Object.values(prog)')}", flush=True)
        wall = time.time() - start
        c.js(f"(0,eval)({json.dumps(sim + EVAL)})")

        # choose the champions on one set of seeds, report them on a different set
        scores = c.js("""Object.keys(runs).map(i=>{const s=runs[i].at(-1);
            return {i:+i,hunt:catchRate(s.hunters,RAWP,6,1000),esc:lasts(catchRate(null,s.prey,6,2000))}})""")
        bh = max(scores, key=lambda s: s["hunt"])["i"]
        bp = max(scores, key=lambda s: s["esc"])["i"]
        c.js(f"window.H=dequant(quant(runs[{bh}].at(-1).hunters));window.P=dequant(quant(runs[{bp}].at(-1).prey))")

        curve = c.js("""runs[0].map((_,t)=>{const all=Object.values(runs).map(r=>r[t]);
            const h=all.map((s,i)=>catchRate(s.hunters,RAWP,4,3000)), e=all.map(s=>lasts(catchRate(null,s.prey,4,4000)));
            const m=a=>a.reduce((x,y)=>x+y,0)/a.length;
            return {min:all[0].min,gen:all[0].gen,hunt:m(h),huntMin:Math.min(...h),huntMax:Math.max(...h),esc:m(e),escMin:Math.min(...e),escMax:Math.max(...e)}})""")
        final = c.js("""({hunt0:catchRate(RAWH,RAWP,20,5000),hunt1:catchRate(H,RAWP,20,5000),
            esc0:lasts(catchRate(null,RAWP,20,6000)),esc1:lasts(catchRate(null,P,20,6000))})""")
        # old-versus-new matrix inside each run: catches per hunter per minute
        matrix = c.js("""(()=>{const T=runs[0].map(s=>s.min),n=Object.keys(runs).length;
            const M=T.map((_,a)=>T.map((_,b)=>{let t=0;for(const r of Object.values(runs))t+=catchRate(r[a].hunters,r[b].prey,2,7000);return t/n}));
            return {minutes:T,catches:M}})()""")
        # champions against each other and against the other side's untrained brains
        cross = c.js("""({newHunters_newPrey:catchRate(H,P,20,8000),oldHunters_newPrey:catchRate(RAWH,P,20,8000),
            newHunters_oldPrey:catchRate(H,RAWP,20,8000),oldHunters_oldPrey:catchRate(RAWH,RAWP,20,8000)})""")
        gen = c.js(f"Math.round((runs[{bh}].at(-1).gen[0]+runs[{bp}].at(-1).gen[1])/2)")
        data = {"gen": gen, "minutes": args.minutes, "scores": {
            "hunt0": f"{final['hunt0']:.1f}", "hunt1": f"{final['hunt1']:.1f}",
            "esc0": f"{final['esc0']:.0f}", "esc1": f"{final['esc1']:.0f}"}}
        data["hunters"] = c.js("quant(H)")
        data["prey"] = c.js("quant(P)")
    finally:
        c.close()

    html = open(INDEX, encoding="utf-8").read()  # re-read: keep edits made while training
    html = re.sub(r"/\*PRETRAINED\*/.*?/\*END\*/", lambda _: "/*PRETRAINED*/" + json.dumps(data) + "/*END*/", html, flags=re.S)
    open(INDEX, "w", encoding="utf-8").write(html)
    out = {"runs": args.runs, "sim_minutes": args.minutes, "wall_seconds": round(wall), "best_hunter_run": bh,
           "best_prey_run": bp, "per_run": scores, "curve": curve, "champions": final, "matrix": matrix, "cross": cross}
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_run"}, indent=1))


if __name__ == "__main__":
    main()
