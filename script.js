(function () {
  "use strict";
  var REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var IS_TOUCH = window.matchMedia("(hover: none)").matches;

  /* =========================================================
     THREE.JS — layered neural network with flowing data signals
     nodes = neurons (violet), lines = connections (cyan-ish),
     moving points = live data (amber) traveling input -> output
     ========================================================= */
  var canvas = document.getElementById("scene");
  var renderer, scene, camera, net;
  var layerObjs = [], linesMat, sigGeo, sigMat, sigPts;
  var nodePos = [];           // nodePos[layer] = array of THREE.Vector3
  var signals = [];           // {path:[Vec3...], t, speed}
  var SIG_COUNT = 0;
  var clock = new THREE.Clock();
  var mouse = { x: 0, y: 0, tx: 0, ty: 0 };
  var params = { camZ: 7.2, rotY: 0, sigSpeed: 0.55, canvasOpacity: 1 };
  var running = true;

  // layer config: input -> hidden -> hidden -> hidden -> output
  var LAYERS = [
    { x: -3.4, count: 6,  color: [0.54, 0.43, 1.0] },  // violet (input)
    { x: -1.7, count: 9,  color: [0.49, 0.55, 1.0] },
    { x:  0.0, count: 9,  color: [0.42, 0.72, 1.0] },
    { x:  1.7, count: 7,  color: [0.35, 0.84, 1.0] },  // cyan-ish
    { x:  3.4, count: 4,  color: [1.0,  0.72, 0.42] }  // amber (output)
  ];

  function makeDot(inner, outer) {
    var c = document.createElement("canvas"); c.width = c.height = 64;
    var g = c.getContext("2d");
    var grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0, inner); grad.addColorStop(0.35, outer);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = grad; g.beginPath(); g.arc(32, 32, 32, 0, Math.PI * 2); g.fill();
    var tex = new THREE.CanvasTexture(c); return tex;
  }

  function initThree() {
    if (!canvas.getContext) return false;
    try { renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true }); }
    catch (e) { return false; }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);

    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.z = params.camZ;

    net = new THREE.Group();
    scene.add(net);

    var nodeTex = makeDot("rgba(255,255,255,0.95)", "rgba(150,130,255,0.65)");
    var sigTex  = makeDot("rgba(255,240,220,1)", "rgba(255,160,70,0.75)");

    // build nodes per layer
    var spanY = 4.2;
    for (var li = 0; li < LAYERS.length; li++) {
      var L = LAYERS[li];
      var arr = [];
      var positions = new Float32Array(L.count * 3);
      var colors = new Float32Array(L.count * 3);
      for (var i = 0; i < L.count; i++) {
        var y = L.count === 1 ? 0 : (i / (L.count - 1) - 0.5) * spanY;
        y += (Math.random() - 0.5) * 0.25;
        var z = (Math.random() - 0.5) * 1.1;
        arr.push(new THREE.Vector3(L.x, y, z));
        positions[i*3] = L.x; positions[i*3+1] = y; positions[i*3+2] = z;
        colors[i*3] = L.color[0]; colors[i*3+1] = L.color[1]; colors[i*3+2] = L.color[2];
      }
      nodePos.push(arr);
      var g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      var m = new THREE.PointsMaterial({
        size: 0.22, map: nodeTex, vertexColors: true, transparent: true, opacity: 0.95,
        blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true
      });
      var pts = new THREE.Points(g, m);
      net.add(pts);
      layerObjs.push(pts);
    }

    // build connections (consecutive layers, fully connected)
    var linePos = [];
    for (var a = 0; a < nodePos.length - 1; a++) {
      for (var p = 0; p < nodePos[a].length; p++) {
        for (var q = 0; q < nodePos[a+1].length; q++) {
          var A = nodePos[a][p], B = nodePos[a+1][q];
          linePos.push(A.x, A.y, A.z, B.x, B.y, B.z);
        }
      }
    }
    var lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(linePos), 3));
    linesMat = new THREE.LineBasicMaterial({ color: 0x5f7cff, transparent: true, opacity: 0.13 });
    var lines = new THREE.LineSegments(lg, linesMat);
    net.add(lines);

    // build data signals travelling along random full paths
    SIG_COUNT = IS_TOUCH ? 26 : 55;
    var sigArr = new Float32Array(SIG_COUNT * 3);
    for (var s = 0; s < SIG_COUNT; s++) {
      signals.push(makeSignal(Math.random() * (LAYERS.length - 1)));
      var pos0 = sampleSignal(signals[s]);
      sigArr[s*3] = pos0.x; sigArr[s*3+1] = pos0.y; sigArr[s*3+2] = pos0.z;
    }
    sigGeo = new THREE.BufferGeometry();
    sigGeo.setAttribute("position", new THREE.BufferAttribute(sigArr, 3));
    sigMat = new THREE.PointsMaterial({
      size: 0.16, map: sigTex, color: 0xffb060, transparent: true, opacity: 0.95,
      blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true
    });
    sigPts = new THREE.Points(sigGeo, sigMat);
    net.add(sigPts);

    applyScale();
    window.addEventListener("resize", onResize);
    if (!IS_TOUCH) {
      window.addEventListener("mousemove", function (e) {
        mouse.tx = (e.clientX / window.innerWidth) * 2 - 1;
        mouse.ty = (e.clientY / window.innerHeight) * 2 - 1;
      });
    }
    document.addEventListener("visibilitychange", function () {
      running = !document.hidden;
      if (running && !REDUCED) { clock.getDelta(); tick(); }
    });
    return true;
  }

  function makeSignal(startT) {
    var path = [];
    for (var l = 0; l < LAYERS.length; l++) {
      var layer = nodePos[l];
      path.push(layer[(Math.random() * layer.length) | 0]);
    }
    return { path: path, t: startT, speed: 0.4 + Math.random() * 0.5 };
  }
  function sampleSignal(sig) {
    var maxSeg = LAYERS.length - 1;
    var t = sig.t; if (t > maxSeg) t = maxSeg;
    var seg = Math.floor(t); if (seg >= maxSeg) seg = maxSeg - 1;
    var local = t - seg;
    var A = sig.path[seg], B = sig.path[seg + 1];
    return new THREE.Vector3(
      A.x + (B.x - A.x) * local,
      A.y + (B.y - A.y) * local,
      A.z + (B.z - A.z) * local
    );
  }

  function applyScale() {
    if (!net) return;
    var s = Math.min(1, window.innerWidth / 1150);
    s = Math.max(0.62, s);
    net.scale.setScalar(s);
    net.position.x = window.innerWidth > 900 ? 0.45 : 0;
  }
  function onResize() {
    if (!renderer) return;
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    applyScale();
  }

  function tick() {
    if (!running) return;
    var dt = Math.min(clock.getDelta(), 0.05);
    var t = clock.elapsedTime;

    mouse.x += (mouse.tx - mouse.x) * 0.05;
    mouse.y += (mouse.ty - mouse.y) * 0.05;

    // update signals
    var maxSeg = LAYERS.length - 1;
    var arr = sigGeo.attributes.position.array;
    for (var s = 0; s < signals.length; s++) {
      var sig = signals[s];
      sig.t += dt * sig.speed * params.sigSpeed * 3.0;
      if (sig.t >= maxSeg) {
        var ns = makeSignal(0);
        signals[s] = ns; sig = ns;
      }
      var p = sampleSignal(sig);
      arr[s*3] = p.x; arr[s*3+1] = p.y; arr[s*3+2] = p.z;
    }
    sigGeo.attributes.position.needsUpdate = true;

    if (net) {
      net.rotation.y = params.rotY + mouse.x * 0.25 + Math.sin(t * 0.15) * 0.04;
      net.rotation.x = mouse.y * 0.12;
    }
    if (camera) {
      camera.position.x += (mouse.x * 0.5 - camera.position.x) * 0.05;
      camera.position.y += (-mouse.y * 0.35 - camera.position.y) * 0.05;
      camera.position.z += (params.camZ - camera.position.z) * 0.05;
      camera.lookAt(net ? net.position.x * 0.4 : 0, 0, 0);
    }
    if (canvas) canvas.style.opacity = params.canvasOpacity;

    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }

  function renderStaticFrame() {
    layerObjs.forEach(function (o) { o.material.opacity = 0.95; });
    if (linesMat) linesMat.opacity = 0.12;
    if (sigMat) sigMat.opacity = 0.9;
    if (renderer) renderer.render(scene, camera);
  }

  /* =========================================================
     GSAP — intro, scroll choreography
     ========================================================= */
  function splitHeadline() {
    document.querySelectorAll(".hero h1 .ch-line").forEach(function (line) {
      var text = line.textContent; line.textContent = "";
      var frag = document.createDocumentFragment();
      for (var i = 0; i < text.length; i++) {
        var sp = document.createElement("span");
        sp.className = "ch";
        sp.textContent = text[i] === " " ? " " : text[i];
        frag.appendChild(sp);
      }
      line.appendChild(frag);
    });
  }

  function runIntro(webglOK) {
    var chars = document.querySelectorAll(".hero h1 .ch");
    var hasST = (typeof ScrollTrigger !== "undefined");

    if (REDUCED) {
      gsap.set([".bracket", ".hud", ".hud-r"], { opacity: 1 });
      gsap.set(chars, { yPercent: 0, opacity: 1 });
      gsap.set(".hero-portrait", { opacity: 1 });
      if (webglOK) renderStaticFrame();
      revealSetup(true, hasST);
      return;
    }

    gsap.set(chars, { yPercent: 115 });
    gsap.set([".hero .tag", ".hero .role", ".hero .lead", ".hero .cta-row"], { opacity: 0, y: 20 });
    gsap.set(".hero-portrait", { opacity: 1 });
    gsap.set(".scroll-cue", { opacity: 0 });

    var tl = gsap.timeline();

    if (webglOK && layerObjs.length) {
      layerObjs.forEach(function (o, i) {
        tl.to(o.material, { opacity: 0.95, duration: 0.5, ease: "power2.out" }, i === 0 ? 0 : "-=0.35");
      });
      tl.to(linesMat, { opacity: 0.13, duration: 0.9, ease: "power2.out" }, "-=0.4")
        .to(sigMat, { opacity: 0.95, duration: 0.9, ease: "power2.out" }, "-=0.6");
    }

    tl.to(".bracket", { opacity: 1, duration: 0.5, stagger: 0.06 }, 0)
      .to(".hero .tag", { opacity: 1, y: 0, duration: 0.5 }, 0.1)
      .fromTo(".hero-portrait", { opacity: 0, y: 20 }, { opacity: 1, y: 0, duration: 0.9, ease: "power2.out" }, 0.2)
      .to(chars, { yPercent: 0, duration: 0.9, ease: "power4.out", stagger: 0.03 }, 0.25)
      .to(".hero .role", { opacity: 1, y: 0, duration: 0.6 }, 0.4)
      .to(".hero .lead", { opacity: 1, y: 0, duration: 0.6 }, 0.5)
      .to(".hero .cta-row", { opacity: 1, y: 0, duration: 0.6 }, 0.6)
      .to([".hud", ".hud-r"], { opacity: 1, duration: 0.6 }, 0.6)
      .to(".scroll-cue", { opacity: 1, duration: 0.6 }, 0.7);

    revealSetup(false, hasST);
  }

  function revealSetup(instant, hasST) {
    var items = gsap.utils.toArray(".reveal");
    if (instant || !hasST) {
      items.forEach(function (el) { gsap.set(el, { opacity: 1, y: 0 }); });
      return;
    }
    items.forEach(function (el) {
      gsap.to(el, { opacity: 1, y: 0, duration: 0.9, ease: "power3.out",
        scrollTrigger: { trigger: el, start: "top 88%" } });
    });

    if (!net) return;
    gsap.to(params, { rotY: 0.5, camZ: 8.4, ease: "none",
      scrollTrigger: { trigger: "#skills", start: "top bottom", end: "bottom top", scrub: 1 } });
    gsap.to(params, { sigSpeed: 1.4, ease: "none",
      scrollTrigger: { trigger: "#work", start: "top bottom", end: "bottom center", scrub: 1 } });

    var sectors = [
      { id: "#about",   label: "MODULE 01 / PROFILE" },
      { id: "#skills",  label: "MODULE 02 / SKILLS" },
      { id: "#work",    label: "MODULE 03 / PROJECTS" },
      { id: "#edu",     label: "MODULE 04 / EDUCATION" },
      { id: "#contact", label: "MODULE 05 / CONTACT" }
    ];
    var sectorEl = document.getElementById("hud-sector");
    var navLinks = document.querySelectorAll("nav a");
    sectors.forEach(function (sec) {
      ScrollTrigger.create({ trigger: sec.id, start: "top center", end: "bottom center",
        onToggle: function (self) { 
          if (self.isActive) {
            if (sectorEl) sectorEl.textContent = sec.label;
            navLinks.forEach(function(link) {
              if (link.getAttribute("href") === sec.id) {
                link.classList.add("active");
                link.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
              } else {
                link.classList.remove("active");
              }
            });
          }
        } 
      });
    });
  }

  function initInView() {
    var pipes = document.querySelectorAll("[data-pipe]");
    var prog = document.querySelector("[data-progress] i");
    var progLabel = document.querySelector("[data-progress-label]");

    var start = new Date(2024, 1, 1).getTime();
    var end = new Date(2028, 1, 1).getTime();
    var now = Date.now();
    var pct = Math.max(0, Math.min(1, (now - start) / (end - start)));
    var pctTxt = Math.round(pct * 100);

    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
          if (en.isIntersecting) {
            if (en.target.hasAttribute("data-pipe")) en.target.classList.add("in");
            if (en.target.hasAttribute("data-progress")) {
              if (prog) prog.style.width = pctTxt + "%";
              if (progLabel) progLabel.textContent = "Degree progress · ~" + pctTxt + "% complete";
            }
            io.unobserve(en.target);
          }
        });
      }, { threshold: 0.35 });
      pipes.forEach(function (p) { io.observe(p); });
      var pe = document.querySelector("[data-progress]");
      if (pe) io.observe(pe);
    } else {
      pipes.forEach(function (p) { p.classList.add("in"); });
      if (prog) prog.style.width = pctTxt + "%";
      if (progLabel) progLabel.textContent = "Degree progress · ~" + pctTxt + "% complete";
    }
  }

  function hudLive() {
    var sc = document.getElementById("hud-scroll");
    var hx = document.getElementById("hud-x");
    var hy = document.getElementById("hud-y");
    function pad(n){ n = Math.round(n); return (n<10?"00":n<100?"0":"") + n; }
    window.addEventListener("scroll", function () {
      var h = document.documentElement;
      var max = h.scrollHeight - h.clientHeight;
      if (sc) sc.textContent = pad(max > 0 ? (h.scrollTop / max) * 100 : 0) + "%";
      var fade = Math.min(1, h.scrollTop / (window.innerHeight * 0.7));
      params.canvasOpacity = 1 - 0.86 * fade;
      if (canvas && REDUCED) canvas.style.opacity = params.canvasOpacity;
    }, { passive: true });
    if (!IS_TOUCH) {
      window.addEventListener("mousemove", function (e) {
        if (hx) hx.textContent = "x" + pad((e.clientX / window.innerWidth) * 999);
        if (hy) hy.textContent = "y" + pad((e.clientY / window.innerHeight) * 999);
      });
    }
  }

  function tiltCards() {
    if (REDUCED || IS_TOUCH) return;
    document.querySelectorAll("[data-tilt]").forEach(function (card) {
      var sheen = card.querySelector(".sheen");
      card.addEventListener("mousemove", function (e) {
        var r = card.getBoundingClientRect();
        var px = (e.clientX - r.left) / r.width, py = (e.clientY - r.top) / r.height;
        card.style.transform = "perspective(900px) rotateX(" + ((0.5 - py) * 8) + "deg) rotateY(" + ((px - 0.5) * 8) + "deg) translateY(-4px)";
        if (sheen) { sheen.style.setProperty("--mx", (px*100)+"%"); sheen.style.setProperty("--my", (py*100)+"%"); }
      });
      card.addEventListener("mouseleave", function () {
        card.style.transform = "perspective(900px) rotateX(0) rotateY(0) translateY(0)";
      });
    });
  }

  function heroParallax() {
    if (REDUCED || IS_TOUCH) return;
    var p = document.querySelector(".hero-portrait");
    if (!p) return;
    var tx = 0, ty = 0, cx = 0, cy = 0;
    window.addEventListener("mousemove", function (e) {
      tx = ((e.clientX / window.innerWidth) - 0.5) * -26;
      ty = ((e.clientY / window.innerHeight) - 0.5) * -14;
    });
    (function loop() {
      cx += (tx - cx) * 0.06; cy += (ty - cy) * 0.06;
      p.style.transform = "translate(" + cx.toFixed(2) + "px," + cy.toFixed(2) + "px)";
      requestAnimationFrame(loop);
    })();
  }

  /* ---- BOOT ---- */
  document.getElementById("year").textContent = new Date().getFullYear();
  splitHeadline();

  window.addEventListener("load", function () {
    hudLive();
    tiltCards();
    heroParallax();
    initInView();
    var ok = initThree();
    if (ok && !REDUCED) tick();
    if (ok && REDUCED) renderStaticFrame();
    if (typeof gsap !== "undefined") {
      if (typeof ScrollTrigger !== "undefined") gsap.registerPlugin(ScrollTrigger);
      runIntro(ok);
    } else {
      document.querySelectorAll(".reveal").forEach(function(el){ el.style.opacity=1; el.style.transform="none"; });
      document.querySelectorAll(".bracket,.hud,.hud-r").forEach(function(el){ el.style.opacity=1; });
      if (canvas) canvas.style.opacity = 0.14;
    }
  });
})();
