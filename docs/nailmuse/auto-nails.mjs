/* NailMuse: compact, on-device instance extraction from segmentation logits.
 * A small U-Net trained on the CC0 nails-segmentation-dataset. No photo upload. */
let engine;
const N=192;
async function load(){
 if(!engine) engine=(async()=>{
  const ort=await import('./vendor/ort.wasm.min.mjs');
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths=new URL('./vendor/',import.meta.url).href;
  const session=await ort.InferenceSession.create(new URL('./nail-segment.onnx',import.meta.url).href,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  return {ort,session};
 })().catch(e=>{engine=null;throw e});
 return engine;
}
function hull(p){
 const a=p.slice().sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
 const cross=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]);
 let l=[],u=[];
 for(const v of a){while(l.length>1&&cross(l.at(-2),l.at(-1),v)<=0)l.pop();l.push(v)}
 for(const v of a.reverse()){while(u.length>1&&cross(u.at(-2),u.at(-1),v)<=0)u.pop();u.push(v)}
 return l.slice(0,-1).concat(u.slice(0,-1));
}
const sigmoid=x=>1/(1+Math.exp(-x));
function parts(logits,threshold){
 const visited=new Uint8Array(N*N),out=[],queue=new Int32Array(N*N);
 for(let i=0;i<logits.length;i++){
  if(visited[i]||logits[i]<threshold)continue;
  let head=0,tail=1;queue[0]=i;visited[i]=1;
  let sx=0,sy=0,sum=0,points=[];
  while(head<tail){
   const q=queue[head++],x=q%N,y=q/N|0;points.push([x+.5,y+.5]);sx+=x+.5;sy+=y+.5;sum+=sigmoid(logits[q]);
   for(const [dx,dy] of [[-1,0],[1,0],[0,-1],[0,1]]){
    const X=x+dx,Y=y+dy,j=Y*N+X;
    if(X>=0&&X<N&&Y>=0&&Y<N&&!visited[j]&&logits[j]>=threshold){visited[j]=1;queue[tail++]=j}
   }
  }
  if(tail<36||tail>1500)continue;
  const cx=sx/tail,cy=sy/tail;let xx=0,xy=0,yy=0;
  for(const [x,y] of points){const a=x-cx,b=y-cy;xx+=a*a;xy+=a*b;yy+=b*b}
  const theta=.5*Math.atan2(2*xy,xx-yy),ux=Math.cos(theta),uy=Math.sin(theta);
  let lo=Infinity,hi=-Infinity,left=Infinity,right=-Infinity;
  for(const [x,y] of points){const a=(x-cx)*ux+(y-cy)*uy,b=-(x-cx)*uy+(y-cy)*ux;lo=Math.min(lo,a);hi=Math.max(hi,a);left=Math.min(left,b);right=Math.max(right,b)}
  const length=hi-lo+1,width=right-left+1,aspect=length/width,fill=tail/(length*width),conf=sum/tail;
  if(aspect<1.02||aspect>4.8||fill<.42||width<4||length<7||conf<.72)continue;
  const poly=hull(points);
  if(poly.length<4)continue;
  out.push({cx,cy,ux,uy,lo,hi,width,conf,area:tail,poly});
 }
 return out.sort((a,b)=>b.conf-a.conf||b.area-a.area);
}
function toMarks(parts,image,rgba){
 const sx=image.width/N,sy=image.height/N;
 const skin=(x,y)=>{x=Math.round(x);y=Math.round(y);if(x<0||x>=N||y<0||y>=N)return 0;const i=(y*N+x)*4,r=rgba[i],g=rgba[i+1],b=rgba[i+2];return r>65&&r>g+8&&r>b+13?Math.min(1,(r-g)/35+.2):0};
 const avg=(x,y,u,v,d)=>{let sum=0;for(let a=1;a<=4;a++)for(let b=-1;b<=1;b++)sum+=skin(x+u*d*a/4-v*b*2,y+v*d*a/4+u*b*2);return sum};
 return parts.map(p=>{
  let {cx,cy,ux,uy,lo,hi,width,poly}=p;
  let a=[cx+ux*lo,cy+uy*lo],b=[cx+ux*hi,cy+uy*hi];
  const ra=avg(...a,-ux,-uy,width*1.2),rb=avg(...b,ux,uy,width*1.2);
  if(rb>ra+.5)[a,b]=[b,a];
  // The model contour is used as the alpha boundary. PCA is only the texture direction.
  a=[a[0]*sx,a[1]*sy];b=[b[0]*sx,b[1]*sy];
  const scale=Math.hypot(uy*sx,ux*sy),w=width*scale;
  const path='M'+poly.map(([x,y])=>(x*sx).toFixed(1)+' '+(y*sy).toFixed(1)).join('L')+'Z';
  return [a[0],a[1],b[0],b[1],w,path];
 });
}
export async function detectNails(image){
 const {ort,session}=await load(),c=document.createElement('canvas');
 c.width=c.height=N;const ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(image,0,0,N,N);
 const rgba=ctx.getImageData(0,0,N,N).data,values=new Float32Array(3*N*N);
 for(let i=0;i<N*N;i++)for(let ch=0;ch<3;ch++)values[ch*N*N+i]=rgba[i*4+ch]/255;
 const result=await session.run({image:new ort.Tensor('float32',values,[1,3,N,N])});
 const logits=result.logits.data;
 // A high confidence filter avoids pretending that arbitrary regions are nails.
 let found=parts(logits,2.2);
 if(found.length<3){let relaxed=parts(logits,1.4);if(relaxed.length>found.length&&relaxed.length<=5)found=relaxed;}
 if(found.length>5){
  // More than five believable instances usually means two hands or false positives.
  // Don't silently guess which hand the user intends.
  return {marks:[],count:found.length,reason:'检测到过多区域，请只拍一只手，或使用手动模式'};
 }
 if(found.length<3)return {marks:[],count:found.length,reason:'没有可靠识别到至少三枚指甲，请换清晰手背照片或手动定位'};
 found.sort((a,b)=>a.cx-b.cx||a.cy-b.cy);
 return {marks:toMarks(found,image,rgba),count:found.length,confidence:found.map(p=>p.conf),reason:''};
}
