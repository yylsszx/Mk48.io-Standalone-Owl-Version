// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Single-player websocket shim.
//
// The mk48 client speaks the exact same bincode protocol as the native multiplayer server.
// Instead of opening a real websocket to a game server, this shim:
//   1. replaces window.WebSocket with a fake implementation,
//   2. loads the standalone game simulation (compiled Rust -> wasm) from /standalone.js,
//   3. forwards every binary frame the client "sends" into the simulation and delivers the
//      simulation's outgoing frames back through onmessage,
//   4. drives the simulation in real time with requestAnimationFrame.
//
// Result: the unmodified game client runs a full single-player game in the browser.

(function () {
  'use strict';

  var TICK_HZ = 10; // matches common::ticks::Ticks (GenTicks<10>)
  var MAX_DT = 0.5; // clamp per-frame catch-up to half a second

  var liveSockets = [];
  var pendingSockets = [];
  var game = null; // StandaloneGame instance

  function toBytes(data) {
    if (data instanceof ArrayBuffer) return new Uint8Array(data);
    if (ArrayBuffer.isView(data)) {
      return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    }
    return null;
  }

  function FakeWebSocket(url, protocols) {
    if (!(this instanceof FakeWebSocket)) return new FakeWebSocket(url, protocols);
    this.url = url;
    this.protocols = protocols;
    this.readyState = 0; // CONNECTING
    this.binaryType = 'blob';
    this.bufferedAmount = 0;
    this.extensions = '';
    this.protocol = 'binary';
    this.onopen = null;
    this.onclose = null;
    this.onerror = null;
    this.onmessage = null;
    this._sendQueue = [];
    this._opening = false;
    liveSockets.push(this);
    if (!game) pendingSockets.push(this);
    else scheduleOpen(this, game);
  }

  /// Never open synchronously: the game client assigns its onopen/onmessage handlers right
  /// after constructing the websocket, so opening must wait at least one tick of the event
  /// loop or the client stays in CONNECTING forever.
  function scheduleOpen(sock, target) {
    if (sock._opening || sock.readyState !== 0) return;
    sock._opening = true;
    setTimeout(function () {
      sock._opening = false;
      if (sock.readyState === 0 && target) sock._open(target);
    }, 0);
  }

  FakeWebSocket.CONNECTING = 0;
  FakeWebSocket.OPEN = 1;
  FakeWebSocket.CLOSING = 2;
  FakeWebSocket.CLOSED = 3;

  FakeWebSocket.prototype.send = function (data) {
    if (this.readyState !== 1) {
      this._sendQueue.push(data);
      return;
    }
    var bytes = toBytes(data);
    if (!bytes) {
      console.warn('[standalone] dropping non-binary frame', typeof data);
      return;
    }
    try {
      this._game.request(bytes);
    } catch (e) {
      console.error('[standalone] request failed', e);
    }
  };

  FakeWebSocket.prototype.close = function () {
    if (this.readyState === 3) return;
    this.readyState = 3;
    var i = liveSockets.indexOf(this);
    if (i >= 0) liveSockets.splice(i, 1);
    // Deliberately never fires onclose: single-player cannot "lose connection".
  };

  FakeWebSocket.prototype._open = function (g) {
    var sock = this;
    sock._game = g;
    sock.readyState = 1;
    // Deliver any frames the client sent while we were still loading.
    var queue = sock._sendQueue;
    sock._sendQueue = [];
    for (var i = 0; i < queue.length; i++) sock.send(queue[i]);
    if (sock.onopen) {
      sock.onopen({ type: 'open', target: sock });
    }
    sock._pump();
  };

  FakeWebSocket.prototype._pump = function () {
    var sock = this;
    var game_ = sock._game;
    var msg;
    var guard = 0;
    while ((msg = game_.poll()) !== undefined && msg !== null && guard++ < 10000) {
      // wasm-bindgen hands us a Uint8Array view into wasm memory; copy it into a fresh
      // ArrayBuffer so the game client can bincode-decode exactly these bytes.
      var bytes = new Uint8Array(msg);
      if (sock.onmessage) {
        sock.onmessage({ type: 'message', data: bytes.buffer, target: sock });
      }
    }
  };

  function pumpAll() {
    for (var i = 0; i < liveSockets.length; i++) {
      if (liveSockets[i].readyState === 1) liveSockets[i]._pump();
    }
  }

  function tick(now) {
    if (game) {
      var dt = Math.min((now - tick.last) / 1000, MAX_DT);
      tick.last = now;
      try {
        // Adjustable battle speed (panel buttons / ?speed= / localStorage).
        game.advance(dt * battleSpeed());
        pumpAll();
      } catch (e) {
        console.error('[standalone] simulation error', e);
      }
    }
    requestAnimationFrame(tick);
  }
  tick.last = performance.now();

  function battleSpeed() {
    var speed = window.__mk48Speed;
    return typeof speed === 'number' && speed > 0 ? speed : 1;
  }

  function boot(bots) {
    import('/standalone.js')
      .then(function (mod) {
        return mod.default().then(function () {
          return mod;
        });
      })
      .then(function (mod) {
        game = new mod.StandaloneGame(bots);
        // Expose for tooling/AI bridges. Note: module-level wasm-bindgen functions live on
        // the module (snake_case names), not on the StandaloneGame instance.
        window.__mk48Sim = game;
        window.__mk48SimApi = {
          setBotMode: mod.set_bot_mode,
          botMode: mod.bot_mode,
          checkpointGeneration: mod.nn_checkpoint_generation,
          warPhase: mod.war_phase,
          warPhaseName: mod.war_phase_name,
        };
        window.__mk48SimTickHz = TICK_HZ;
        var queued = pendingSockets;
        pendingSockets = [];
        for (var i = 0; i < queued.length; i++) scheduleOpen(queued[i], game);
        console.log('[standalone] simulation ready (' + bots + ' bots)');
        requestAnimationFrame(tick);
      })
      .catch(function (e) {
        console.error('[standalone] failed to load simulation', e);
      });
  }

  // Replace the global WebSocket before the game client boots.
  var RealWebSocket = window.WebSocket;
  window.WebSocket = FakeWebSocket;
  window.__mk48RealWebSocket = RealWebSocket; // kept for debugging/AI bridges

  var bots = 64;
  var speed = 1;
  try {
    var params = new URLSearchParams(window.location.search);
    var q = parseInt(params.get('bots'), 10);
    if (Number.isFinite(q) && q > 0) bots = Math.min(q, 128);
    var s = parseFloat(params.get('speed'));
    if (Number.isFinite(s) && s > 0) speed = Math.min(s, 4);
    else {
      var saved = parseFloat(localStorage.getItem('__mk48_speed'));
      if (Number.isFinite(saved) && saved > 0) speed = Math.min(saved, 4);
    }
  } catch (e) {
    /* ignore */
  }
  window.__mk48Speed = speed;

  boot(bots);
})();
