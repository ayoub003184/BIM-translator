const CACHE_NAME = "bimt-browser-demo-v10";
const LOCAL_ASSETS = [
  "./",
  "./index.html",
  "./styles.css",
  "./app.js",
  "./bimt_logo_v2.png",
  "./label_map.json",
  "./preprocessing.json",
  "./data/bim_translations.json",
  "./model/model.json",
  "./model/group1-shard1of2.bin",
  "./model/group1-shard2of2.bin",
];

self.addEventListener("install", event => {
  event.waitUntil(caches.open(CACHE_NAME).then(cache => cache.addAll(LOCAL_ASSETS)));
  self.skipWaiting();
});

self.addEventListener("activate", event => {
  event.waitUntil(caches.keys().then(keys => Promise.all(
    keys.filter(key => key !== CACHE_NAME).map(key => caches.delete(key))
  )).then(() => self.clients.matchAll({ type: "window" }))
    .then(clients => clients.forEach(client => client.navigate(client.url))));
  self.clients.claim();
});

self.addEventListener("fetch", event => {
  if (event.request.method !== "GET" || !event.request.url.startsWith(self.location.origin)) return;
  event.respondWith(caches.match(event.request).then(cached => cached || fetch(event.request)));
});
