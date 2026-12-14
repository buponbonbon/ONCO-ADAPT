
function cert(a,b,lo,hi,margin){
 // z = shared foreground, x = A-only, y = B-only, w = outside both
 const x=lo[1],y=hi[2];
 let f=Infinity;
 for(const z of [lo[0],hi[0]]) for(const w of [lo[3],hi[3]]){
  const g=z+x+y+w;
  f=Math.min(f,2*((b+g)*(z+x)-(a+g)*(z+y))-margin*(a+g)*(b+g));
 }
 return f>1e-11;
}
function independent(a,b,L,U,m){
 const s=arr=>arr.reduce((p,c)=>p+c,0);
 return 2*(L[0]+L[1])/(a+s(U))-2*(U[0]+U[2])/(b+s(L))>m+1e-11;
}
function compare(){
 let seed=183709, d=(n)=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return Math.floor(seed/2**32*n)};
 let stats={rectangles:0,nonzero_margin_trials:0,pass:0,independent_pass:0,mismatches:0};
 for(let k=0;k<10000;k++){
  const cap=[d(8)+1,d(9),d(9),d(10)];
  const L=cap.map(v=>d(v+1));const U=cap.map((v,i)=>L[i]+d(v+1-L[i]));
  const a=cap[0]+cap[1],b=cap[0]+cap[2],m=[0,.025,.05,.1][d(4)];
  const ff=cert(a,b,L,U,m);
  let truth=Infinity;
  for(let z=L[0];z<=U[0];z++)for(let x=L[1];x<=U[1];x++)for(let y=L[2];y<=U[2];y++)for(let w=L[3];w<=U[3];w++){
   const g=z+x+y+w;
   truth=Math.min(truth,2*(z+x)/(a+g)-2*(z+y)/(b+g));
  }
  const ref=truth>m+1e-11;
  stats.rectangles++;stats.nonzero_margin_trials+=(m>0);stats.pass+=ff;stats.independent_pass+=independent(a,b,L,U,m);stats.mismatches+=(ref!==ff);
 }
 return stats;
}

console.log(JSON.stringify(compare(),null,2));
