// "Tap to compose": rhythm in, animal calls out. Each tap = one AI-generated call (a different variant each time),
// placed exactly on the tapped beat over real field ambience. Web Audio only; nothing is generated live.
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var M = null, ctx = null, buffers = {}, species = null, taps = [], picks = [], bedIdx = 0, dist = "near";
  var recording = false, t0 = 0, stopTimer = null, playing = [], phTimer = null;
  var LEAD = 0.5, TAIL = 1.2, MAX_TAPS = 12, MAX_LEN = 10;
  var PRESETS = {
    "roe-deer": [["1 bark", [0]], ["3 barks, calm", [0, 2, 4]], ["6 barks, urgent", [0, .8, 1.6, 2.4, 3.2, 4]]],
    "grey-wolf": [["1 howl", [0]], ["2 howls", [0, 3.5]], ["chorus", [0, 1.2, 2.1, 3.4]]],
    "canada-goose": [["2 honks", [0, .6]], ["honk series", [0, .45, .9, 1.35, 1.8, 2.6, 3.05]], ["alarm burst", [0, .3, .6, .9, 1.2]]],
    "hooded-crow": [["1 caw", [0]], ["3 caws", [0, .9, 1.8]], ["5 fast caws", [0, .55, 1.1, 1.65, 2.2]]]
  };

  function ac() {
    if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state === "suspended") ctx.resume();
    return ctx;
  }
  function load(file) {
    if (buffers[file]) return Promise.resolve(buffers[file]);
    return fetch("compose/" + file).then(function (r) { return r.arrayBuffer(); })
      .then(function (ab) { return new Promise(function (res, rej) { ac().decodeAudioData(ab, res, rej); }); })
      .then(function (b) { buffers[file] = b; return b; });
  }
  function S() { return M[species]; }
  function status(t) { $("cmp-status").textContent = t; }
  function randPick(prev) {
    var n = S().grains.length, k;
    do { k = Math.floor(Math.random() * n); } while (n > 1 && k === prev);
    return k;
  }
  function total() {
    if (!taps.length) return 3;
    var last = taps[taps.length - 1] + S().grains[picks[picks.length - 1]].dur;
    return Math.max(3, LEAD + last + TAIL);
  }
  function bedGain() {  // background RMS so that peak-to-floor ~ the real per-species level (grains peak ~ -1 dBFS)
    var target = S().real_p2f_db;
    return (0.89 * 0.5 * Math.pow(10, -(target - 3) / 20)) / 0.1;
  }

  // build the mix into any (realtime or offline) context
  function graph(c, dest, startAt) {
    var nodes = [], T = total(), sp = S();
    var comp = c.createDynamicsCompressor(); comp.threshold.value = -6; comp.ratio.value = 8; comp.connect(dest);
    var bed = buffers[sp.beds[bedIdx].file];
    if (bed) {
      var bs = c.createBufferSource(); bs.buffer = bed; bs.loop = true;
      var bg = c.createGain(); bg.gain.setValueAtTime(0, startAt);
      bg.gain.linearRampToValueAtTime(bedGain(), startAt + 0.3);
      bg.gain.setValueAtTime(bedGain(), startAt + T - 0.4); bg.gain.linearRampToValueAtTime(0, startAt + T);
      bs.connect(bg); bg.connect(comp); bs.start(startAt); bs.stop(startAt + T + 0.05); nodes.push(bs);
    }
    var callBus = c.createGain(), last = callBus;
    if (dist === "far") {
      callBus.gain.value = 0.35;
      var lp = c.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 2500;
      callBus.connect(lp); last = lp;
    }
    last.connect(comp);
    taps.forEach(function (t, i) {
      var b = buffers[sp.grains[picks[i]].file];
      if (!b) return;
      var s = c.createBufferSource(); s.buffer = b;
      var g = c.createGain(); g.gain.value = 0.85 + Math.random() * 0.3;  // small natural level variation
      s.connect(g); g.connect(callBus); s.start(startAt + LEAD + t); nodes.push(s);
    });
    return nodes;
  }

  function stop() {
    playing.forEach(function (n) { try { n.stop(); } catch (e) {} });
    playing = []; clearInterval(phTimer);
    var ph = document.querySelector("#cmp-timeline .ph"); if (ph) ph.style.display = "none";
  }
  function play() {
    if (!taps.length) return;
    stop();
    var c = ac(), at = c.currentTime + 0.05, T = total();
    playing = graph(c, c.destination, at);
    var ph = document.querySelector("#cmp-timeline .ph");
    if (ph) {
      ph.style.display = "block";
      phTimer = setInterval(function () {
        var x = (c.currentTime - at) / T;
        if (x > 1) { clearInterval(phTimer); ph.style.display = "none"; return; }
        ph.style.left = Math.max(0, x * 100) + "%";
      }, 30);
    }
  }

  function drawTimeline() {
    var el = $("cmp-timeline");
    if (!taps.length) { el.innerHTML = '<div class="tl-empty">your rhythm appears here</div>'; return; }
    var T = total(), sp = S(), html = "";
    taps.forEach(function (t, i) {
      var d = sp.grains[picks[i]].dur;
      html += '<div class="ev" style="left:' + ((LEAD + t) / T * 100).toFixed(2) + "%;width:" + Math.max(0.6, d / T * 100).toFixed(2) + '%"></div>';
    });
    el.innerHTML = html + '<div class="ph"></div>';
  }
  function updateScore() {
    var name = S().label.split(" · ");
    if (!taps.length) { $("cmp-tags").textContent = "tap a rhythm to see the score"; return; }
    var gaps = taps.slice(1).map(function (t, i) { return t - taps[i]; });
    var mean = gaps.length ? gaps.reduce(function (a, b) { return a + b; }, 0) / gaps.length : 0;
    $("cmp-tags").textContent = name[0].toLowerCase() + " | " + name[1] + " | count: " + taps.length +
      (gaps.length ? " | rhythm: " + taps.map(function (t) { return t.toFixed(2); }).join(", ") + " s | mean gap: " + mean.toFixed(2) + " s" : "") +
      " | distance: " + dist;
  }
  function setReady(on) {
    $("cmp-play").disabled = !on; $("cmp-reroll").disabled = !on;
    var dl = $("cmp-dl"); dl.setAttribute("aria-disabled", String(!on));
    if (!on) dl.removeAttribute("href");
  }
  function refresh() { drawTimeline(); updateScore(); setReady(taps.length > 0); if (taps.length) makeDownload(); }

  function finishRecording() {
    recording = false; clearTimeout(stopTimer);
    $("cmp-tap-hint").textContent = "tap again to record a new rhythm";
    status(taps.length + " call" + (taps.length > 1 ? "s" : "") + " recorded. Playing it back with real field ambience…");
    refresh(); play();
  }
  function tap() {
    if (!species) return;
    var c = ac(), now = c.currentTime, sp = S();
    if (!recording) { stop(); recording = true; t0 = now; taps = []; picks = []; }
    var t = now - t0;
    if (t > MAX_LEN || taps.length >= MAX_TAPS) { finishRecording(); return; }
    taps.push(t); picks.push(randPick(picks[picks.length - 1]));
    var b = buffers[sp.grains[picks[picks.length - 1]].file];  // live feedback: the call plays as you tap
    if (b) { var s = c.createBufferSource(); s.buffer = b; var g = c.createGain(); g.gain.value = dist === "far" ? 0.35 : 0.9; s.connect(g); g.connect(c.destination); s.start(); }
    var pad = $("cmp-tap"); pad.classList.add("hit"); setTimeout(function () { pad.classList.remove("hit"); }, 90);
    $("cmp-tap-hint").textContent = "recording… " + taps.length + " (stops 1.5 s after your last tap)";
    drawTimeline(); updateScore();
    clearTimeout(stopTimer); stopTimer = setTimeout(finishRecording, 1500);
  }

  function wav(buf) {  // 16-bit PCM mono WAV
    var d = buf.getChannelData(0), n = d.length, ab = new ArrayBuffer(44 + n * 2), v = new DataView(ab), sr = buf.sampleRate;
    function w(o, s) { for (var i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); }
    w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
    for (var i = 0; i < n; i++) { var x = Math.max(-1, Math.min(1, d[i])); v.setInt16(44 + i * 2, x < 0 ? x * 0x8000 : x * 0x7fff, true); }
    return new Blob([ab], { type: "audio/wav" });
  }
  var dlUrl = null;
  function makeDownload() {
    var OAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!OAC) return;
    var T = total(), sr = 22050, oc = new OAC(1, Math.ceil(T * sr), sr);
    graph(oc, oc.destination, 0);
    var p = oc.startRendering();
    var done = function (buf) {
      if (dlUrl) URL.revokeObjectURL(dlUrl);
      dlUrl = URL.createObjectURL(wav(buf));
      var a = $("cmp-dl"); a.href = dlUrl;
      a.download = "SYNTHETIC_tapped_" + species + "_" + taps.length + "calls_" + dist + ".wav";
    };
    if (p && p.then) p.then(done); else oc.oncomplete = function (e) { done(e.renderedBuffer); };
  }

  function selectSpecies(slug) {
    stop(); species = slug; taps = []; picks = []; bedIdx = Math.floor(Math.random() * M[slug].beds.length);
    Array.prototype.forEach.call(document.querySelectorAll("#cmp-species button"), function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.v === slug));
    });
    var pr = $("cmp-presets"); pr.innerHTML = "";
    (PRESETS[slug] || []).forEach(function (p) {
      var b = document.createElement("button"); b.type = "button"; b.textContent = p[0];
      b.onclick = function () {
        ac(); recording = false; clearTimeout(stopTimer);
        taps = p[1].slice(); picks = []; taps.forEach(function () { picks.push(randPick(picks[picks.length - 1])); });
        status("Preset \"" + p[0] + "\": " + taps.length + " calls. Playing…"); refresh(); play();
      };
      pr.appendChild(b);
    });
    var sp = M[slug];
    $("cmp-credits").textContent = "Real ambience for " + sp.label.split(" · ")[0].toLowerCase() + ": " +
      sp.beds.map(function (b) { return b.attribution + " (" + b.license.toUpperCase() + ")"; }).join("; ") + ", via iNaturalist.";
    refresh();
    status("Loading " + sp.label.split(" · ")[0].toLowerCase() + " calls…");
    Promise.all(sp.grains.map(function (g) { return load(g.file); }).concat(sp.beds.map(function (b) { return load(b.file); })))
      .then(function () { status("Ready: tap a rhythm or pick a preset."); })
      .catch(function () { status("Could not load the sounds. Please reload the page."); });
  }

  function init() {
    if (!$("cmp-tap")) return;
    fetch("compose/compose.json").then(function (r) { return r.json(); }).then(function (m) {
      M = m;
      var seg = $("cmp-species");
      Object.keys(M).forEach(function (slug) {
        var b = document.createElement("button"); b.type = "button"; b.dataset.v = slug;
        b.textContent = M[slug].label.split(" · ")[0]; b.setAttribute("aria-pressed", "false");
        b.onclick = function () { ac(); selectSpecies(slug); };
        seg.appendChild(b);
      });
      selectSpecies(Object.keys(M)[0]);
    });
    $("cmp-tap").addEventListener("pointerdown", function (e) { e.preventDefault(); tap(); });
    document.addEventListener("keydown", function (e) {
      var panel = $("tab-compose");
      if (e.code === "Space" && panel && (panel.classList.contains("active") || !document.documentElement.classList.contains("js"))
          && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) { e.preventDefault(); tap(); }  // space = tap on this tab
    });
    $("cmp-play").onclick = play;
    $("cmp-reroll").onclick = function () {
      var np = []; taps.forEach(function () { np.push(randPick(np.length ? np[np.length - 1] : -1)); }); picks = np;
      bedIdx = (bedIdx + 1) % S().beds.length; status("New variants, same rhythm."); refresh(); play();
    };
    $("cmp-clear").onclick = function () { stop(); recording = false; taps = []; picks = []; $("cmp-tap-hint").textContent = "tap here or press space · each tap = one call"; status(""); refresh(); };
    Array.prototype.forEach.call(document.querySelectorAll("#cmp-dist button"), function (b) {
      b.onclick = function () {
        dist = b.dataset.v;
        Array.prototype.forEach.call(document.querySelectorAll("#cmp-dist button"), function (x) { x.setAttribute("aria-pressed", String(x === b)); });
        refresh(); if (taps.length) play();
      };
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
