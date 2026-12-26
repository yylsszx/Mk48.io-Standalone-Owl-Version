// SPDX-License-Identifier: AGPL-3.0-or-later
//
// AI bridge & panel for the standalone mk48 build.
//
// - Panel (bottom-right): pick who steers YOUR ship — manual / RL network / LLM / local
//   open-source model — and switch the enemy fleet between neural and classic AI.
// - window.__mk48Ai: polled by the Rust client (ai_pilot.rs):
//     .mode          -> 'manual' | 'nn' | 'llm' | 'local-model'
//     .request(prompt, useLocal)  -> starts an async decision
//     .take()        -> latest decision letter ('A'-'H') or null
// - LLM mode talks to any OpenAI-compatible /chat/completions endpoint (endpoint + key + model
//   configured in the panel, stored only in this browser's localStorage).
// - Local model mode lazily downloads SmolLM2-135M-Instruct (ONNX int4, ~110 MB) from
//   HuggingFace and runs it in-browser via transformers.js.

(function () {
  'use strict';

  var LS_KEY = '__mk48_ai_config_v1';
  var DEFAULT_SCRIPT = [
    '// Your captain script: runs ~2x/second with the situation below.',
    '// Return an intent letter:',
    '//   A engage  B kite  C retreat  D open water  E collect',
    '//   F dive    G surface H defend',
    '// ...or an object for direct control:',
    '//   {steerToBearing: 123, throttle: 0.9, fire: true, submerge: false}',
    '// o = {heading, speed, maxSpeed, health, weaponsReady, isSub, submerged,',
    '//      borderDist, enemies: [{bearing, dist, level, health}],',
    '//      coins: [{bearing, dist}], terrain: [8 land-ray distances in hull lengths]}',
    'function captain(o) {',
    '  if (o.borderDist < 500) return \'D\';',
    '  if (o.terrain.some(function (t) { return t < 2; })) return \'D\';',
    '  var e = o.enemies && o.enemies[0];',
    '  if (o.health < 0.3 && e && e.dist < 1200) return o.isSub ? \'F\' : \'C\';',
    '  if (e) {',
    '    if (e.dist < 500) return \'B\';',
    '    if (e.dist > 1100) return \'A\';',
    '    return o.weaponsReady > 0 ? \'H\' : \'B\';',
    '  }',
    '  if (o.coins && o.coins.length) return \'E\';',
    '  return \'H\';',
    '}',
  ].join('\n');
  var DEFAULTS = {
    mode: 'manual',
    endpoint: 'https://api.openai.com/v1',
    apiKey: '',
    model: 'gpt-4o-mini',
    enemyNeural: true,
    script: DEFAULT_SCRIPT,
  };
  var config = load();
  if (typeof config.script !== 'string' || !config.script.trim()) {
    config.script = DEFAULT_SCRIPT;
  }

  // Compile the user script once; recompiled when applied from the panel.
  var scriptFn = null;
  var scriptError = null;

  function compileScript(code) {
    try {
      // eslint-disable-next-line no-new-func
      var fn = new Function('obs', '"use strict";\n' + code + '\nreturn captain(obs);');
      // Smoke-test with a minimal but complete observation.
      fn({
        heading: 0, speed: 0, maxSpeed: 10, health: 1, weaponsReady: 0,
        isSub: false, submerged: false, borderDist: 1000,
        enemies: [], coins: [], terrain: [6, 6, 6, 6, 6, 6, 6, 6],
      });
      scriptFn = fn;
      scriptError = null;
      return true;
    } catch (e) {
      scriptFn = null;
      scriptError = e.message;
      return false;
    }
  }
  compileScript(config.script);

  function load() {
    try {
      var raw = localStorage.getItem(LS_KEY);
      if (raw) return Object.assign({}, DEFAULTS, JSON.parse(raw));
    } catch (e) { /* ignore */ }
    return Object.assign({}, DEFAULTS);
  }

  function save() {
    try { localStorage.setItem(LS_KEY, JSON.stringify(config)); } catch (e) { /* ignore */ }
  }

  // ---------------------------------------------------------------- bridge api
  var latest = null; // latest decision letter

  window.__mk48Ai = {
    get mode() { return config.mode; },
    request: function (prompt, useLocal) {
      if (useLocal) localDecide(prompt);
      else llmDecide(prompt);
    },
    script: function (obsJson) {
      if (!scriptFn) { latest = ''; return; }
      try {
        var obs = JSON.parse(obsJson);
        var out = scriptFn(obs);
        if (out === undefined || out === null) { latest = ''; return; }
        latest = typeof out === 'string' ? out : JSON.stringify(out);
        if (statusEls.script) statusEls.script.textContent = 'script: ' + latest;
      } catch (e) {
        latest = '';
        if (statusEls.script) statusEls.script.textContent = 'script error: ' + e.message;
      }
    },
    take: function () {
      var value = latest;
      latest = ''; // empty => the pilot consumes it and retries next cycle
      return value;
    },
  };

  function firstLetter(text) {
    if (typeof text !== 'string') return null;
    var match = text.toUpperCase().match(/\b([A-H])\b/);
    if (match) return match[1];
    match = text.toUpperCase().match(/([A-H])/);
    return match ? match[1] : null;
  }

  // ---------------------------------------------------------------- LLM mode
  var llmBusy = false;

  function llmDecide(prompt) {
    if (llmBusy) return;
    llmBusy = true;
    setStatus('llm', 'asking ' + config.model + '…');
    fetch(config.endpoint.replace(/\/+$/, '') + '/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer ' + config.apiKey,
      },
      body: JSON.stringify({
        model: config.model,
        messages: [{ role: 'user', content: prompt }],
        max_tokens: 8,
        temperature: 0.2,
      }),
    })
      .then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
      })
      .then(function (data) {
        var content =
          (data.choices && data.choices[0] && data.choices[0].message &&
            data.choices[0].message.content) ||
          '';
        latest = firstLetter(content);
        setStatus('llm', latest ? 'LLM chose ' + latest : 'LLM reply unrecognized');
      })
      .catch(function (e) {
        latest = ''; // empty => the pilot consumes it and retries next cycle
        setStatus('llm', 'LLM error: ' + e.message);
      })
      .then(function () { llmBusy = false; });
  }

  // ---------------------------------------------------------------- local model
  var localPipe = null;
  var localLoading = false;
  // Official transformers.js ONNX export of SmolLM2-135M-Instruct (Apache-2.0).
  var LOCAL_MODEL = 'onnx-community/SmolLM2-135M-Instruct-ONNX-GQA';

  function ensureLocalModel() {
    if (localPipe || localLoading) return localPipe ? Promise.resolve(localPipe) : null;
    localLoading = true;
    setStatus('local', 'downloading model…');
    return import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5')
      .then(function (mod) {
        mod.env.allowLocalModels = false;
        return mod.pipeline('text-generation', LOCAL_MODEL, {
          dtype: 'q8',
          progress_callback: function (p) {
            if (p && p.status === 'progress' && p.total) {
              var pct = Math.round((p.loaded / p.total) * 100);
              if (pct % 10 === 0) setStatus('local', 'loading model ' + pct + '%');
            }
          },
        });
      })
      .then(function (pipe) {
        localPipe = pipe;
        localLoading = false;
        setStatus('local', 'model ready (in-browser)');
        return pipe;
      })
      .catch(function (e) {
        localLoading = false;
        setStatus('local', 'model failed: ' + e.message);
        return null;
      });
  }

  function localDecide(prompt) {
    ensureLocalModel().then(function (pipe) {
      if (!pipe) { latest = ''; return; } // empty => retry next cycle
      pipe([{ role: 'user', content: prompt }], { max_new_tokens: 6, do_sample: false })
        .then(function (out) {
          var text = '';
          try {
            if (Array.isArray(out) && out[0]) {
              var gen = out[0].generated_text;
              if (typeof gen === 'string') text = gen;
              else if (Array.isArray(gen)) text = gen[gen.length - 1].content || '';
            }
          } catch (e) { /* ignore */ }
          latest = firstLetter(text);
          setStatus('local', latest ? 'model chose ' + latest : 'model reply unrecognized');
        })
        .catch(function (e) {
          latest = ''; // empty => the pilot consumes it and retries next cycle
          setStatus('local', 'model error: ' + e.message);
        });
    });
  }

  // ---------------------------------------------------------------- panel
  var panel = null;
  var statusEls = {};

  function setStatus(which, text) {
    if (statusEls[which]) statusEls[which].textContent = text;
  }

  function applyEnemyMode() {
    var api = window.__mk48SimApi;
    if (api && typeof api.setBotMode === 'function') {
      api.setBotMode(config.enemyNeural ? 0 : 1);
    }
  }

  function mountWarBanner() {
    if (document.getElementById('mk48-war-banner')) return;
    var style = document.createElement('style');
    style.textContent =
      '#mk48-war-banner{position:fixed;top:10px;left:50%;transform:translateX(-50%);z-index:9990;' +
      'background:rgba(6,22,42,.85);color:#ffd27a;border:1px solid #7a4a1a;border-radius:8px;' +
      'padding:4px 16px;font:700 13px sans-serif;letter-spacing:1px;pointer-events:none;white-space:nowrap}' +
      '#mk48-war-banner.phase3{color:#ff7a6a;border-color:#a0342a;animation:mk48war 1.2s infinite alternate}' +
      '@keyframes mk48war{from{box-shadow:0 0 4px rgba(255,80,40,.4)}to{box-shadow:0 0 14px rgba(255,80,40,.85)}}';
    document.head.appendChild(style);
    var banner = document.createElement('div');
    banner.id = 'mk48-war-banner';
    banner.textContent = '\u2694 WAR PHASE 0 \u2014 PATROL BOATS';
    document.documentElement.appendChild(banner);
    var lastPhase = -1;
    setInterval(function () {
      var api = window.__mk48SimApi;
      if (!api || typeof api.warPhase !== 'function') return;
      var phase = api.warPhase();
      if (phase === lastPhase) return;
      lastPhase = phase;
      var name = api.warPhaseName ? api.warPhaseName() : '';
      banner.textContent = '\u2694 WAR PHASE ' + phase + ' \u2014 ' + name;
      banner.className = phase >= 3 ? 'phase3' : '';
    }, 1000);
  }

  function mountPanel() {
    // Mount on <html> (not <body>): the game's yew renderer clears the body when it mounts,
    // which would remove a body-level panel.
    var root = document.documentElement;
    if (document.getElementById('mk48-ai-btn')) return;
    var button = document.getElementById('mk48-ai-btn');
    var panel = document.getElementById('mk48-ai-panel');
    if (!button) {
      button = document.createElement('button');
      button.id = 'mk48-ai-btn';
      button.textContent = '🤖 AI';
      root.appendChild(button);
    }
    if (!panel) {
      panel = document.createElement('div');
      panel.id = 'mk48-ai-panel';
      root.appendChild(panel);
    }
    fillPanel(button, panel);
  }

  function fillPanel(button, panel) {
    var style = document.createElement('style');
    style.textContent =
      '#mk48-ai-btn{position:fixed;right:12px;bottom:12px;z-index:9990;background:#0a2a52;color:#cfe6ff;' +
      'border:1px solid #2a5a9a;border-radius:8px;padding:6px 12px;font:600 14px sans-serif;cursor:pointer}' +
      '#mk48-ai-panel{position:fixed;right:12px;bottom:52px;z-index:9991;background:rgba(6,22,42,.96);color:#e8f2ff;' +
      'border:1px solid #2a5a9a;border-radius:10px;padding:14px;width:300px;font:13px sans-serif;display:none}' +
      '#mk48-ai-panel.open{display:block}' +
      '#mk48-ai-panel h4{margin:2px 0 8px;font-size:14px}' +
      '#mk48-ai-panel .row{margin:6px 0}' +
      '#mk48-ai-panel select,#mk48-ai-panel input{width:100%;box-sizing:border-box;background:#0a2a52;color:#e8f2ff;' +
      'border:1px solid #2a5a9a;border-radius:4px;padding:4px 6px;font:12px sans-serif}' +
      '#mk48-ai-panel .status{margin-top:4px;font-size:11px;color:#8fb6dd;min-height:14px}' +
      '#mk48-ai-panel .hint{font-size:11px;color:#7ea6cc}' +
      '#mk48-ai-panel label{display:block;margin:4px 0 2px;font-size:12px;color:#bcd8f5}';
    document.head.appendChild(style);

    button.textContent = '🤖 AI';
    button.onclick = function () { panel.classList.toggle('open'); };

    panel.innerHTML =
      '<h4>Your pilot</h4>' +
      '<div class="row"><select id="mk48-ai-mode">' +
      '  <option value="manual">Manual (you steer)</option>' +
      '  <option value="nn">RL neural network</option>' +
      '  <option value="script">Script (editable)</option>' +
      '  <option value="llm">LLM (API endpoint)</option>' +
      '  <option value="local-model">Local open-source model</option>' +
      '</select></div>' +
      '<h4>Pilot script</h4>' +
      '<div class="row hint">JavaScript, runs ~2x/s. Return an intent letter (A engage, B kite,' +
      ' C retreat, D open water, E collect, F dive, G surface, H defend) or' +
      ' {steerToBearing, throttle, fire, submerge}.</div>' +
      '<textarea id="mk48-ai-script" rows="12" style="width:100%;box-sizing:border-box;' +
      'background:#061626;color:#cfe6ff;border:1px solid #2a5a9a;border-radius:4px;' +
      'font:11px monospace;padding:6px"></textarea>' +
      '<div class="row"><button id="mk48-ai-script-apply" style="width:48%;background:#0a2a52;' +
      'color:#cfe6ff;border:1px solid #2a5a9a;border-radius:4px;padding:5px;cursor:pointer">' +
      'Apply script</button><button id="mk48-ai-script-reset" style="width:48%;background:#0a2a52;' +
      'color:#cfe6ff;border:1px solid #2a5a9a;border-radius:4px;padding:5px;cursor:pointer">' +
      'Reset default</button></div>' +
      '<div class="status" id="mk48-ai-script-status"></div>' +
      '<h4>LLM settings</h4>' +
      '<label>Endpoint (OpenAI-compatible)</label>' +
      '<input id="mk48-ai-endpoint" placeholder="https://api.openai.com/v1">' +
      '<label>API key (stays in this browser)</label>' +
      '<input id="mk48-ai-key" type="password" placeholder="sk-…">' +
      '<label>Model</label>' +
      '<input id="mk48-ai-model" placeholder="gpt-4o-mini">' +
      '<div class="status" id="mk48-ai-llm-status"></div>' +
      '<h4>Local model (SmolLM2-135M)</h4>' +
      '<div class="row hint">Downloads ~140&nbsp;MB on first use, then runs fully offline in this tab.</div>' +
      '<button id="mk48-ai-load-local" style="width:100%;background:#0a2a52;color:#cfe6ff;border:1px solid #2a5a9a;' +
      'border-radius:4px;padding:5px;cursor:pointer">Preload local model</button>' +
      '<div class="status" id="mk48-ai-local-status">not loaded</div>' +
      '<h4>Battle speed</h4>' +      '<div class="row"><button class="mk48-ai-speed" data-speed="0.5" style="width:23%;background:#0a2a52;color:#cfe6ff;border:1px solid #2a5a9a;border-radius:4px;padding:5px;cursor:pointer">0.5\u00d7</button>' +      '<button class="mk48-ai-speed" data-speed="1" style="width:23%;background:#0a2a52;color:#cfe6ff;border:1px solid #2a5a9a;border-radius:4px;padding:5px;cursor:pointer">1\u00d7</button>' +      '<button class="mk48-ai-speed" data-speed="2" style="width:23%;background:#0a2a52;color:#cfe6ff;border:1px solid #2a5a9a;border-radius:4px;padding:5px;cursor:pointer">2\u00d7</button>' +      '<button class="mk48-ai-speed" data-speed="3" style="width:23%;background:#0a2a52;color:#cfe6ff;border:1px solid #2a5a9a;border-radius:4px;padding:5px;cursor:pointer">3\u00d7</button></div>' +      '<h4>Enemy fleet</h4>' +
      '<div class="row"><select id="mk48-ai-enemy">' +
      '  <option value="neural">Neural networks (self-learning)</option>' +
      '  <option value="classic">Classic mk48 AI</option>' +
      '</select></div>';

    var modeSel = panel.querySelector('#mk48-ai-mode');
    var enemySel = panel.querySelector('#mk48-ai-enemy');
    var endpointInput = panel.querySelector('#mk48-ai-endpoint');
    var keyInput = panel.querySelector('#mk48-ai-key');
    var modelInput = panel.querySelector('#mk48-ai-model');
    var scriptInput = panel.querySelector('#mk48-ai-script');
    statusEls.llm = panel.querySelector('#mk48-ai-llm-status');
    statusEls.local = panel.querySelector('#mk48-ai-local-status');
    statusEls.script = panel.querySelector('#mk48-ai-script-status');

    modeSel.value = config.mode;
    enemySel.value = config.enemyNeural ? 'neural' : 'classic';
    endpointInput.value = config.endpoint;
    keyInput.value = config.apiKey;
    modelInput.value = config.model;
    scriptInput.value = config.script;

    modeSel.onchange = function () { config.mode = modeSel.value; save(); };
    enemySel.onchange = function () {
      config.enemyNeural = enemySel.value === 'neural';
      save();
      applyEnemyMode();
    };
    endpointInput.onchange = function () { config.endpoint = endpointInput.value.trim() || DEFAULTS.endpoint; save(); };
    keyInput.onchange = function () { config.apiKey = keyInput.value.trim(); save(); };
    modelInput.onchange = function () { config.model = modelInput.value.trim() || DEFAULTS.model; save(); };

    panel.querySelector('#mk48-ai-script-apply').onclick = function () {
      var code = scriptInput.value;
      if (compileScript(code)) {
        config.script = code;
        save();
        statusEls.script.textContent = scriptError ? '' : 'script applied';
      } else {
        statusEls.script.textContent = 'script error: ' + scriptError;
      }
    };
    panel.querySelector('#mk48-ai-script-reset').onclick = function () {
      scriptInput.value = DEFAULT_SCRIPT;
      compileScript(DEFAULT_SCRIPT);
      config.script = DEFAULT_SCRIPT;
      save();
      statusEls.script.textContent = 'script reset to default captain';
    };
    statusEls.script.textContent = scriptFn ? 'script ready' : 'script error: ' + scriptError;
    panel.querySelector('#mk48-ai-load-local').onclick = function () { ensureLocalModel(); };

    function markSpeedButtons() {
      var current = window.__mk48Speed || 1;
      panel.querySelectorAll('.mk48-ai-speed').forEach(function (button) {
        var active = Math.abs(parseFloat(button.dataset.speed) - current) < 0.01;
        button.style.borderColor = active ? '#ff9c3f' : '#2a5a9a';
        button.style.fontWeight = active ? '700' : '400';
      });
    }
    panel.querySelectorAll('.mk48-ai-speed').forEach(function (button) {
      button.onclick = function () {
        var speed = parseFloat(button.dataset.speed);
        window.__mk48Speed = speed;
        try { localStorage.setItem('__mk48_speed', String(speed)); } catch (e) { /* ignore */ }
        markSpeedButtons();
      };
    });
    markSpeedButtons();

    // Once the simulation is ready, apply the remembered enemy fleet mode.
    function pollSim() {
      if (window.__mk48Sim) { applyEnemyMode(); return; }
      setTimeout(pollSim, 500);
    }
    pollSim();
  }

  // Build the panel once the DOM is ready, and re-mount defensively (the game's renderer
  // manages <body>, so the panel lives on <html> and re-attaches if ever removed).
  function start() {
    mountPanel();
    mountWarBanner();
    var reattach = setInterval(function () {
      if (document.getElementById('mk48-ai-btn')) {
        clearInterval(reattach);
        return;
      }
      mountPanel();
    }, 1000);
    // Stop re-attaching after a minute no matter what.
    setTimeout(function () { clearInterval(reattach); }, 60000);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
