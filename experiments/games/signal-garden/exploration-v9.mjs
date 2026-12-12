// Optional limited visibility, deterministic and independent of game state.
export function visible(pos,size=9,radius=2){if(!Number.isInteger(size)||size<1||size>32||!Number.isInteger(pos)||pos<0||pos>=size*size||!Number.isInteger(radius)||radius<0||radius>size)throw Error('Invalid visibility');const x=pos%size,y=Math.floor(pos/size),out=[];for(let i=0;i<size*size;i++)if(Math.abs(i%size-x)+Math.abs(Math.floor(i/size)-y)<=radius)out.push(i);return out;}
export function reveal(seen,pos){return new Set([...seen,...visible(pos)]);}
