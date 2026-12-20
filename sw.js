// App shell works offline; the model is cached by the worker itself.
const C='side-a-4',A=['./','index.html','manifest.webmanifest','icon.png','engine/asr-worker.js','engine/ort.mjs','engine/ort-wasm-simd-threaded.mjs','engine/ort-wasm-simd-threaded.wasm'];
self.addEventListener('install',e=>e.waitUntil(caches.open(C).then(c=>c.addAll(A)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith('side-a-')&&!x.startsWith('side-a-asr')&&x!==C).map(x=>caches.delete(x)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==location.origin||/\.bin$|tokens/.test(u.pathname))return;if(e.request.mode==='navigate')e.respondWith(fetch(e.request.url,{cache:'no-cache'}).catch(()=>caches.match('index.html')));else e.respondWith(caches.match(e.request).then(r=>r||fetch(e.request)))});
