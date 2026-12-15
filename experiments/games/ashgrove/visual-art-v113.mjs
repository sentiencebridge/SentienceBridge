// Original deterministic procedural visual assets, no network dependencies.
export function makeArt(T){
 let seed=411;const rnd=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
 const tex=(kind)=>{
  const c=document.createElement('canvas');c.width=c.height=256;const g=c.getContext('2d');
  const pal=kind==='grass'?['#48523a','#60664a','#323d2f','#77734d']:kind==='path'?['#877659','#9a896b','#645642','#b3a181']:['#5a6262','#404848','#747a75','#303737'];
  g.fillStyle=pal[0];g.fillRect(0,0,256,256);
  for(let i=0;i<6500;i++){let x=rnd()*256,y=rnd()*256;g.globalAlpha=.15+rnd()*.45;g.fillStyle=pal[Math.floor(rnd()*pal.length)];g.fillRect(x,y,1+rnd()*9,1+rnd()*4)}
  g.globalAlpha=1;
  if(kind==='stone'){g.strokeStyle='#303632';g.lineWidth=2;for(let y=0;y<256;y+=32){g.beginPath();g.moveTo(0,y);g.lineTo(256,y);g.stroke();for(let x=(y%64?16:0);x<256;x+=40){g.beginPath();g.moveTo(x,y);g.lineTo(x,y+32);g.stroke()}}}
  const t=new T.CanvasTexture(c);t.colorSpace=T.SRGBColorSpace;t.wrapS=t.wrapT=T.RepeatWrapping;t.repeat.set(kind==='grass'?18:kind==='path'?2:1,kind==='grass'?18:kind==='path'?18:1);return t;
 };
 const grass=tex('grass'),path=tex('path'),stone=tex('stone');
 const shadowCanvas=document.createElement('canvas');shadowCanvas.width=shadowCanvas.height=64;const g=shadowCanvas.getContext('2d'),gradient=g.createRadialGradient(32,32,1,32,32,31);gradient.addColorStop(0,'rgba(0,0,0,.58)');gradient.addColorStop(1,'rgba(0,0,0,0)');g.fillStyle=gradient;g.fillRect(0,0,64,64);const shadowMap=new T.CanvasTexture(shadowCanvas);
 function shadow(group,r){const o=new T.Mesh(new T.PlaneGeometry(r*2,r*2),new T.MeshBasicMaterial({map:shadowMap,transparent:true,depthWrite:false,opacity:.85,polygonOffset:true,polygonOffsetFactor:-1}));o.rotation.x=-Math.PI/2;o.position.y=.025;group.add(o);return o}
 function foliage(scene){
  const group=new T.Group();scene.add(group);
  const dummy=new T.Object3D(),colors=[0x5d7041,0x85844b,0x354d33,0x829064,0x706843];
  const geo=new T.ConeGeometry(.046,.25,3);const batch=new T.InstancedMesh(geo,new T.MeshStandardMaterial({roughness:1,flatShading:true}),1800);
  for(let i=0;i<1800;i++){const cluster=Math.floor(i/12);let x=Math.sin(cluster*12.9898)*26+(rnd()-.5)*3.8,z=Math.sin(cluster*78.233)*26+(rnd()-.5)*3.8;if(Math.abs(x)<3)x+=(x<0?-4:4);if(Math.hypot(x-5,z-4)<2.3)x+=3;if(Math.abs(x+4)<2.5&&Math.abs(z+3)<2.5)x-=3;const k=.45+rnd()*1.3;dummy.position.set(x,.14*k,z);dummy.rotation.set((rnd()-.5)*.35,rnd()*6.28,(rnd()-.5)*.35);dummy.scale.set(k,k,k);dummy.updateMatrix();batch.setMatrixAt(i,dummy.matrix);batch.setColorAt(i,new T.Color(colors[i%colors.length]))}
  batch.instanceMatrix.needsUpdate=true;group.add(batch);
  const pebbles=new T.InstancedMesh(new T.DodecahedronGeometry(.12,0),new T.MeshStandardMaterial({color:0x9a927f,roughness:1,flatShading:true}),300);
  for(let i=0;i<300;i++){dummy.position.set((rnd()-.5)*5,.055,(rnd()-.5)*58);dummy.rotation.set(rnd(),rnd()*6,0);dummy.scale.setScalar(.5+rnd());dummy.updateMatrix();pebbles.setMatrixAt(i,dummy.matrix)}group.add(pebbles);
  return group;
 }
 // Bake only opaque, untextured static mesh children, preserving shadow planes.
 function bake(group){
  const parts=group.children.filter(m=>m.isMesh&&!m.material.transparent&&!m.material.map&&m.material.color&&m.geometry.attributes.normal);
  if(parts.length<2)return;
  const positions=[],normals=[],colors=[];
  for(const m of parts){
   m.updateMatrix();const g=m.geometry.index?m.geometry.toNonIndexed():m.geometry.clone();g.applyMatrix4(m.matrix);
   const p=g.attributes.position.array,n=g.attributes.normal.array,c=m.material.color;
   for(let i=0;i<p.length;i++){positions.push(p[i]);normals.push(n[i]);}
   for(let i=0;i<p.length/3;i++)colors.push(c.r,c.g,c.b);
   g.dispose();group.remove(m);m.geometry.dispose();m.material.dispose();
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(positions,3));g.setAttribute('normal',new T.Float32BufferAttribute(normals,3));g.setAttribute('color',new T.Float32BufferAttribute(colors,3));g.computeBoundingSphere();
  group.add(new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness:.9,flatShading:true})));
 }
 return {grass,path,stone,shadow,foliage,bake};
}
