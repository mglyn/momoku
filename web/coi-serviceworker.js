// SPDX-License-Identifier: GPL-3.0-only
// Minimal Cross-Origin Isolation Service Worker for static hosts (e.g. GitHub Pages).
// Adds COOP/COEP headers to same-origin responses so browsers enable SharedArrayBuffer
// for multi-threaded WebAssembly, while failing gracefully to single-threaded WASM if blocked.

if (typeof window === "undefined") {
  self.addEventListener("install", () => self.skipWaiting());
  self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

  self.addEventListener("fetch", (event) => {
    const req = event.request;
    if (req.cache === "only-if-cached" && req.mode !== "same-origin") {
      return;
    }
    const url = new URL(req.url);
    if (url.origin !== self.location.origin) {
      return;
    }

    // Always revalidate HTML navigations (ETag / 304) so mobile Safari never stays pinned
    // to a stale index.html referencing an older cache-busted app.js after a Pages deploy.
    const fetchPromise =
      req.mode === "navigate"
        ? fetch(req.url, { cache: "no-cache", credentials: "same-origin" }).catch(() => fetch(req))
        : fetch(req);

    event.respondWith(
      fetchPromise
        .then((response) => {
          if (response.status === 0) return response;
          const headers = new Headers(response.headers);
          headers.set("Cross-Origin-Embedder-Policy", "require-corp");
          headers.set("Cross-Origin-Opener-Policy", "same-origin");
          headers.set("Cross-Origin-Resource-Policy", "same-origin");
          return new Response(response.body, {
            status: response.status,
            statusText: response.statusText,
            headers,
          });
        })
        .catch((err) => {
          console.error("[coi-sw] fetch error:", err);
          return Response.error();
        })
    );
  });
} else {
  (function registerCoiServiceWorker() {
    if (window.crossOriginIsolated) return;
    if (!("serviceWorker" in navigator)) return;
    if (!window.isSecureContext) return;
    // Allow opting out via ?coi=0 for debugging single-thread fallback.
    if (new URLSearchParams(window.location.search).get("coi") === "0") return;

    const RELOAD_KEY = "momoku-coi-reloaded";
    navigator.serviceWorker
      .register("./coi-serviceworker.js")
      .then((reg) => {
        const triggerReload = () => {
          if (!window.crossOriginIsolated && sessionStorage.getItem(RELOAD_KEY) !== "1") {
            sessionStorage.setItem(RELOAD_KEY, "1");
            window.location.reload();
          }
        };
        if (reg.active && !navigator.serviceWorker.controller) {
          triggerReload();
        }
        reg.addEventListener("updatefound", () => {
          const worker = reg.installing;
          if (!worker) return;
          worker.addEventListener("statechange", () => {
            if (worker.state === "activated") {
              triggerReload();
            }
          });
        });
      })
      .catch(() => {
        // Ignore: app automatically falls back to single-threaded WASM.
      });
  })();
}
