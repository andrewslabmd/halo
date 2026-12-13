'use strict';
const $ = id => document.getElementById(id);
const el = (tag,txt,klass) => {const a=document.createElement(tag); if(txt!==undefined)a.textContent=txt;if(klass)a.className=klass;return a};
const link=(name,url)=>{let a=el('a',name);a.href=url;return a};
const fmt=a=>Array.isArray(a)?(typeof a[0]==='string'?a.join(', '):JSON.stringify(a)):String(a);
const {cases:records,training,tasks,pairs,comparisons,statistics:stats}=studyData;
const cases=studyData.featured.map(n=>records.find(c=>c.n===n));
const names=['Ministral 3B','MedMinistral 3B','Target'];
const src=c=>'images/'+c.file;
function showPanel(id){
 const dialog=$(id);
 dialog.showModal();dialog.scrollTop=0;
}
for(const dialog of document.querySelectorAll('.sheet')){
 const close=el('button','Close ×','dismiss');close.type='button';
 close.onclick=()=>dialog.close();dialog.prepend(close);
 dialog.onclick=e=>{
  if(e.target!==dialog)return;
  const r=dialog.getBoundingClientRect();
  if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();
 };
}
for(const b of document.querySelectorAll('[data-panel]'))b.onclick=()=>showPanel(b.dataset.panel);
const highlights=[{"id": "cfcafa5ffbcfc18ac9f7161a3813415037f485f558658d903237c91bedb30a82", "file": "cholect50-cfcafa5f.png", "dataset": "cholect50", "source": "https://github.com/CAMMA-public/cholect50/blob/master/docs/README-Downloads.md", "terms": "CC BY-NC-SA 4.0", "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/", "credit": "Nwoye et al. \u00b7 CAMMA, CholecT50 (VID75, frame 695)", "correct": ["tuned"], "question": "Which instrument tip is marked by the box in this laparoscopic cholecystectomy frame?", "tuned": "grasper", "opus": "hook", "astra": "clip applier", "base": "Babcock clamp"}];
function entries(c, featured=false) {
 const dl=el('dl');
 const keys=featured?['tuned','opus','astra','base']:c.kind==='location'?['tuned','base','ref']:['tuned','base'];
 const labels=featured?[names[1],'Claude Opus 5.5','GPT-6 Astra',names[0]]:[names[1],names[0],names[2]];
 for(const [i,key] of keys.entries()){
  const row=el('div'),dd=el('dd'),answer=fmt(c[key]);
  row.append(el('dt',labels[i]),dd);
  if(c.kind==='location'){
   const idx=['base','tuned','ref'].indexOf(key);
   const label=el('label'),check=el('input');check.type='checkbox';check.checked=true;
   check.onchange=()=>$('boxes').children[idx].style.display=check.checked?'':'none';
   label.append(check,' ',i===2?'Target box':Math.round(100*c[key+'IOU'])+'% overlap');
   label.style.borderBottom='3px solid '+colors[idx];dd.append(label);
  }else if(answer.length>180){
   const more=el('button','Read full answer ↗','textlink');
   more.onclick=()=>{$('answerTitle').textContent=labels[i];$('longAnswer').textContent=answer;showPanel('fullAnswer')};
   dd.append(more);
  }else dd.textContent=answer;
  if((featured?c.correct:['tuned']).includes(key)){
   const check=el('span','✓','correct');
   check.setAttribute('role','img');check.setAttribute('aria-label','Correct');
   dd.append(check);
  }
  dl.append(row);
 }
 return dl;
}
const colors=['#ff7368','#169ac8','#dfb500'];
const boxScores=stats.box.count;
$('boxlead').textContent='We asked four models to identify what was inside a marked region across '+stats.box.n+' biomedical images.';
for (const [label,i] of [['MedMinistral 3B',1],['Claude Opus 5.5',2],['GPT-6 Astra',3],['Ministral 3B',0]]) {
 const row=el('div'),track=el('span'),bar=el('i');
 bar.style.width=(boxScores[i]*100/stats.box.n)+'%';track.append(bar);
 row.append(el('strong',label),track,el('b',boxScores[i]+' / '+stats.box.n));$('boxchart').append(row);
}
for(const c of highlights){
 const fig=el('figure',undefined,'pair'),photo=el('img'),title=el('div',undefined,'pairtitle');
 photo.src=src(c);photo.alt=c.question;
 const a=el('button','Inspect image ↗','textlink');a.onclick=()=>{
  $('detail').replaceChildren(photo.cloneNode(true));$('expanded').showModal();
 };
 title.append(el('span',c.dataset.toUpperCase()),a);
 fig.append(photo,title,el('h3',c.question),entries(c,true));$('duo').append(fig);
}
$('trainq').textContent=training[0].q;$('traina').textContent=training[0].answer;
const steps=[...document.querySelectorAll('.steps button')];
function stage(i){
 steps.forEach((b,k)=>b.setAttribute('aria-pressed',String(i===k)));
 const on=i!==0;
 $('trace').src='images/'+(on?'annotated':'fundus')+'-'+training[0].pos+'.jpg';
 $('trace').alt=on?'Optic cup outlined in yellow':'Unmarked training photograph';
 $('description').hidden=i===2;$('pair').hidden=i!==2;
 $('stepTitle').textContent=on?'The optic cup':'A photograph of the retina';
 $('stepText').textContent=on?'We traced the outline in yellow and used the name of the structure as the answer.':'The source dataset includes a separate annotation marking the optic cup.';
}
steps.forEach((button,i)=>button.onclick=()=>stage(i));stage(2);
let pos=0;
const thumbs=[];
for(const [i,c] of cases.entries()){
 const b=el('button'),image=el('img');b.type='button';image.alt=c.title;image.src=src(c);b.title=c.title;
 b.append(image);b.onclick=()=>selectCase(i);$('examples').append(b);thumbs.push(b);
 const task={598:'Identify a blood cell',1360:'Describe skin features',402:'Identify retinal disease',170:'Identify a dental finding',960:'Identify fetal anatomy',216:'Describe a retinal OCT',144:'Name an eye structure',456:'Locate emphysema'}[c.n];
 b.title=task;$('pick').add(new Option(task,String(i)));$('sample').add(new Option(c.title,String(i)));
}
function selectCase(i) {
 pos=(i+cases.length)%cases.length;
 const c=cases[pos];
 $('pick').value=String(pos);
 thumbs.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===pos)));
 $('counter').textContent=(pos+1)+' / '+cases.length;
 $('input').src=src(c);$('input').alt=c.title+' · '+c.dataset;
 $('meta').textContent=c.dataset.toUpperCase();
 $('question').textContent=c.question;$('answers').replaceChildren(...entries(c).children);

 $('source').replaceChildren(link(c.dataset,c.source),' · '+c.credit+' · '+c.terms);

 $('boxes').replaceChildren();
 if(c.kind==='location'){
  $('boxes').setAttribute('viewBox','0 0 '+c.size.join(' '));
  ['base','tuned','ref'].forEach((key,index)=>{
   const color=colors[index];
   const group=document.createElementNS('http://www.w3.org/2000/svg','g');
   const regions=Array.isArray(c[key][0])?c[key]:[c[key]];
   for(const coords of regions){
   const box=document.createElementNS('http://www.w3.org/2000/svg','rect');

   ['x','y','width','height'].forEach((a,j)=>box.setAttribute(a,coords[j]));
   box.setAttribute('fill','none');box.setAttribute('stroke',color);box.setAttribute('stroke-width','1.8');
   if(index===2)box.setAttribute('stroke-dasharray','4 2');
   group.append(box);
   }
   $('boxes').append(group);
  });
 }
}
$('pick').onchange=e=>selectCase(Number(e.target.value));
$('prev').onclick=()=>selectCase(pos-1);$('next').onclick=()=>selectCase(pos+1);
$('cases').onkeydown=e=>{if(e.target.tagName==='SELECT'||$('expanded').open)return;
 if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();selectCase(pos+(e.key==='ArrowLeft'?-1:1));}};
for(const [id,n] of Object.entries({viewcase:402}))$(id).onclick=()=>selectCase(cases.findIndex(c=>c.n===n));
$('zoom').onclick=()=>{const nodes=[$('input'),$('boxes')].map(a=>a.cloneNode(true));nodes.forEach(a=>a.removeAttribute('id'));$('detail').replaceChildren(...nodes);$('expanded').showModal()};
$('close').onclick=()=>$('expanded').close();
selectCase(0);
const avg=(name,k)=>pairs.reduce((s,p)=>s+p[name][k],0)/pairs.length;
const rows=['base','trained'].map((n,i)=>({label:names[i],score:avg(n,'score'),task:avg(n,'task'),context:avg(n,'context')})).concat(comparisons);
const num=x=>Number(x).toFixed(2);
for(let t of tasks){
 const button=el('div',undefined,'row');button.append(el('strong',t.label));
 for(const name of ['base','trained']){
  const track=el('span',undefined,'track'),fill=el('i');fill.style.width=t[name+'Pct']+'%';
  track.append(fill,el('b',num(t[name+'Pct'])+'%'));button.append(track);
 }
 $('bars').append(button);
}
for(const r of [...rows].sort((a,b)=>b.score-a.score)){
 const tr=el('tr');if(r===rows[1])tr.className='ours';
 tr.append(el('th',r.label),el('td',num(r.task)+'%'),el('td',num(r.context)+'%'),el('td',num(r.score)));$('models').append(tr);
}
const sourceLinks=studyData.links;
const links={'Model weights':sourceLinks['MedMinistral-3B adapter'],'Training dataset':sourceLinks['Training dataset'],'Evaluation dataset':sourceLinks['Evaluation dataset'],'Code':sourceLinks['Code and run guide'],'Benchmark results':'results.json'};
for(const a of [$('cite'),$('download')]){
 const url=a.getAttribute('href');
 if(!url.startsWith('https'))a.download=url;
}
for(const [text,url] of Object.entries(links)){
 const a=link(text,url);a.append(el('span',url.startsWith('https')?'↗':'↓'));if(!url.startsWith('https'))a.download=url;$('materials').append(a);
}
for(const c of new Map([...highlights,...cases].map(c=>[c.dataset,c])).values()){
 const li=el('li');li.append(link(c.dataset,c.source),' · '+c.credit+' · ',highlights.includes(c)?link(c.terms,c.license):c.terms);$('credits').append(li);
}
let localImage,uploadURL,busy=false,example=null,loaded=false;
const form=$('composer'),askBox=$('ask'),output=$('answer'),statusLine=$('status');
function report(message,percent){
 statusLine.textContent=message;
 $('loadnote').hidden=loaded||!!message||!!output.textContent;
 $('privacy').hidden=!localImage||!!message||!!output.textContent;
 if(Number.isFinite(percent))$('meter').value=percent;
}
askBox.addEventListener('input',resetDemo);
function resetDemo(){
 $('prediction')?.remove();
 example=null;
 output.replaceChildren();report('');delete statusLine.dataset.error;
}
const samples=cases.map((c,i)=>{
 const button=el('button'),img=el('img');
 img.alt=c.title;img.src=src(c);button.title=c.title;
 button.append(img);button.onclick=()=>selectDemo(i);
 $('samples').append(button);return button;
});
function markSample(i){
 $('sample').value=String(i);
 samples.forEach((button,n)=>button.setAttribute('aria-pressed',String(n===i)));
}
function selectDemo(i){
 if(busy)return;
 resetDemo();$('privacy').hidden=true;localImage=null;if(uploadURL)URL.revokeObjectURL(uploadURL);
 const c=cases[i];$('upload').value='';markSample(i);$('preview').src=src(c);$('preview').alt=c.title;
 askBox.value=c.question;example=c;report('');
}
$('trycase').onclick=()=>{if(!busy)selectDemo(pos)};
$('sample').onchange=e=>selectDemo(Number(e.target.value));
$('upload').onchange=e=>{
 const f=e.target.files[0];if(!f)return;
 if(f.size>10485760||!['image/jpeg','image/png','image/webp'].includes(f.type)){
  statusLine.dataset.error='';report('Choose a JPEG, PNG or WebP up to 10 MB.');e.target.value='';return;
 }
 resetDemo();
 if(uploadURL)URL.revokeObjectURL(uploadURL);
 $('privacy').hidden=false;localImage=f;uploadURL=URL.createObjectURL(f);$('preview').src=uploadURL;$('preview').alt='Your image';markSample(-1);
 $('sample').selectedIndex=-1;
 askBox.value='';report('');askBox.focus();
};
selectDemo(0);
for(const a of document.querySelectorAll('a[href="#demo"]')){
 a.addEventListener('click',e=>{
  if(e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;
  e.preventDefault();
  if(location.protocol!=='about:'&&location.hash!=='#demo')history.pushState(null,'','#demo');
  $('demo').scrollIntoView({behavior:'instant'});
  if(!busy&&matchMedia('(pointer:fine)').matches)askBox.focus({preventScroll:true});
 });
}
function drawPrediction(value,c){
 const boxes=Array.isArray(value[0])?value:[value];
 if(!boxes.length||!boxes.every(b=>Array.isArray(b)&&b.length===4&&b.every(Number.isFinite)&&b[2]>0&&b[3]>0))return;
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
 svg.id='prediction';svg.setAttribute('viewBox','0 0 '+c.size.join(' '));
 svg.setAttribute('aria-hidden','true');
 boxes.forEach(([x,y,w,h])=>{
  const rect=document.createElementNS(svg.namespaceURI,'rect');
  for(const [k,v] of Object.entries({x,y,width:w,height:h}))rect.setAttribute(k,v);
  svg.append(rect);

 });
 $('preview').after(svg);
 return boxes.length===1?'Marked in blue on the image.':'Marked with blue boxes on the image.';
}
function displayAnswer(text,question,task){
 if(/\bjson\b/i.test(question))return text;
 const clean=text.trim().replace(/^```(?:json)?\s*|\s*```$/gi,'');
 const match=clean.match(/(?:^|\n)\s*(\{\s*"answer"\s*:[\s\S]*\})\s*$/);
 if(!match)return text;
 try{
  const value=JSON.parse(match[1]).answer;
  if(value===null||value===undefined)return text;
  if(task?.kind==='location'&&Array.isArray(value)){
   const caption=drawPrediction(value,task);
   if(caption)return caption;
  }
  const rendered=Array.isArray(value)&&value.every(v=>typeof v==='string')?value.join(', '):fmt(value);
  if(task&&rendered)return rendered;
  const prefix=clean.slice(0,match.index).trim();
  return prefix&&prefix!==rendered?prefix+'\n\n'+rendered:rendered||text;
 }catch{return text}
}
askBox.onkeydown=e=>{
 if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&matchMedia('(pointer:fine)').matches){
  e.preventDefault();form.requestSubmit();
 }
};
form.noValidate=true;
form.onsubmit=async e=>{
 e.preventDefault();
 if(busy)return;
 const question=askBox.value;
 delete statusLine.dataset.error;
 if(!question.trim()){report('Enter a question first.');askBox.focus();return}
 if(location.protocol==='file:'){report('Open the live demo in a browser to ask your question.');return}
 $('prediction')?.remove();
 busy=true;
 const controls=[$('run'),askBox,$('upload'),$('sample'),...samples];
 controls.forEach(x=>x.disabled=true);
 $('privacy').hidden=true;
 output.replaceChildren();$('meter').removeAttribute('value');$('meter').hidden=false;
 try{
  report('Preparing MedMinistral…');
  const {ask}=await import('./browser/demo.js');
  const c=localImage?null:cases[Number($('sample').value)];
  const benchmark=c && c===example && question===c.question;
  const image=localImage||await fetch(src(c)).then(r=>{if(!r.ok)throw Error('Could not open the selected image.');return r.blob()});
  const options=(location.hostname.endsWith('.hf.space')||document.querySelector('meta[name=local-graph]'))?{adapterURL:new URL('./browser/decoder-6250.onnx',document.baseURI).href}:{};
  if(benchmark)options.benchmarkSystem=studyData.system;
  const answer=await ask(image,benchmark?c.prompt:question,report,options);
  output.textContent=displayAnswer(answer,question,benchmark?c:null);
  output.scrollTop=0;loaded=true;report('');
 }catch(error){

  statusLine.dataset.error='';
  report(error.message||'Could not read the image. Try again.');
  if(error.code==='MODEL_ACCESS'&&!location.hostname.endsWith('.hf.space')){
   const a=link('Open the demo on Hugging Face ↗','https://huggingface.co/spaces/andrewslabmd/MedMinistral');
   a.target='_blank';a.rel='noopener noreferrer';statusLine.append(' ',a);
  }
 }finally{
  busy=false;controls.forEach(x=>x.disabled=false);
  $('meter').hidden=true;
  if(matchMedia('(pointer:fine)').matches&&document.activeElement===document.body&&form.getBoundingClientRect().top<innerHeight)askBox.focus({preventScroll:true});
 }
};
