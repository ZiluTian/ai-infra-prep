const $=s=>document.querySelector(s),d=$('dialog'),store=localStorage,id=+document.body.dataset.page,marks=new Set(JSON.parse(store.marks||'[]'))
document.body.classList.toggle('dark',store.theme==='dark')
$('#theme').onclick=()=>store.theme=document.body.classList.toggle('dark')?'dark':'light'
document.querySelectorAll('[data-id]').forEach(b=>{
const i=+b.dataset.id,update=()=>b.setAttribute('aria-pressed',marks.has(i))
update()
b.onclick=()=>{if(marks.has(i))marks.delete(i);else marks.add(i);store.marks=JSON.stringify([...marks]);update()}
})
function openPanel(saved){
const input=d.querySelector('input'),r=$('#results')
d.querySelector('strong').textContent=saved?'我的收藏':'搜索全书'
input.hidden=saved;input.value=''
input.oninput=()=>{
r.replaceChildren()
books.forEach((b,i)=>{
let pos=b.md.toLowerCase().indexOf(input.value.toLowerCase())
if(saved?!marks.has(i):pos<0)return
let a=document.createElement('a');a.href=b.url;a.textContent=b.num+'  '+b.title
if(input.value){let s=document.createElement('span');s.textContent=b.md.slice(Math.max(0,pos-24),pos+65);a.append(s)}
r.append(a)
})
if(!r.children.length)r.textContent=saved?'点击章节旁的书签即可收藏。':'未找到相关内容'
}
input.oninput();d.showModal();if(!saved)input.focus()
}
$('#search').onclick=()=>openPanel(false)
$('#saved').onclick=()=>openPanel(true)
onkeydown=e=>{if(e.key==='/'&&!d.open){e.preventDefault();openPanel(false)}}
if(id>=0){
store.last=id
if(location.hash==='#resume')scrollTo(0,Number(store['pos'+id]||0))
addEventListener('pagehide',()=>store['pos'+id]=scrollY)
}else{
if(books[store.last]){$('#start').href=books[store.last].url+'#resume';$('#start').lastChild.textContent='继续阅读'}
let links=[...document.querySelectorAll('aside a')]
onscroll=()=>{let n=0;links.forEach((a,i)=>{if($(a.hash).getBoundingClientRect().top<130)n=i});links.forEach((a,i)=>a.classList.toggle('active',i===n))}
onscroll()
}
