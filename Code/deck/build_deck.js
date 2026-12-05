// Builds Files/deck/what_did_the_fox_say.pptx (10 slides, 16:9 at 10 x 5.625 in, Google Slides native size)
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const RDS = require("react-dom/server");
const sharp = require("sharp");
const gi = require("react-icons/gi");
const fa = require("react-icons/fa");
const tb = require("react-icons/tb");
const md = require("react-icons/md");
const { applyTheme } = require(process.env.SKILL_DIR + "/scripts/apply_theme.js");

const SCR = path.resolve(__dirname, "..");
const A = SCR + "/assets/";
const OUT = process.env.OUT_PPTX;

const THEME = {
  name: "Fox Night",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "14231D", // ink
    lt1: "FFFFFF",
    dk2: "0E1B17", // night
    lt2: "EAF1ED", // mint-grey tint
    accent1: "E8962E", // amber (SYNTHETIC tags, highlights)
    accent2: "1F6B55", // forest (numbers, REAL tags)
    accent3: "A9C9BA", // sage light (secondary text on dark)
    accent4: "B5462F", // brick (limits, placeholders)
    accent5: "5F6E68", // muted grey (captions on light)
    accent6: "1E332B", // raised night (cards on dark)
    hlink: "1F6B55",
    folHlink: "5F6E68",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "What did the fox say?";
pres.subject = "Prompt-controllable animal calls for wildlife deterrence (Flox track C)";
pres.author = "Fixathon team";
const C = pres.SchemeColor;

// ---------- helpers ----------
async function icon(Comp, hex, size = 256) {
  const svg = RDS.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).resize(size, size).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
function iconCircle(slide, data, x, y, d, fill, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name + " circle" });
  const p = d * 0.22;
  slide.addImage({ data, x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, altText: name + " icon (decorative)", objectName: name + " icon" });
}
function kicker(slide, text, dark = false) {
  const w = text.length * 0.088 + 0.36;
  slide.addText(text, {
    x: 0.5, y: 0.3, w, h: 0.28, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.14,
    fill: { color: dark ? C.accent6 : C.background2 }, color: dark ? C.accent1 : C.accent2,
    fontSize: 9, bold: true, charSpacing: 1, align: "center", valign: "middle", margin: 0,
    objectName: "Criterion tag",
  });
}
function tag(slide, text, x, y, kind, opts = {}) {
  // kind: "synthetic" (amber) | "real" (forest)
  const syn = kind === "synthetic";
  const w = opts.w || text.length * 0.088 + 0.3;
  slide.addText(text, {
    x, y, w, h: opts.h || 0.26, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.13,
    fill: { color: syn ? C.accent1 : C.accent2 }, color: syn ? C.text1 : C.background1,
    fontSize: 9, bold: true, charSpacing: 1, align: "center", valign: "middle", margin: 0,
    objectName: (syn ? "SYNTHETIC" : "REAL") + " label",
  });
}
function title(slide, text) {
  slide.addText(text, { placeholder: "title" });
}

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "Title dark",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.72, w: 9.0, h: 0.8, fontSize: 44, bold: true, align: "left", color: C.background1, valign: "top", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: 0.5, y: 1.48, w: 9.0, h: 0.4, fontSize: 18, align: "left", color: C.accent3, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content light",
  background: { color: C.background1 },
  margin: [0.5, 0.5, 0.5, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.68, w: 9.0, h: 0.6, fontSize: 28, bold: true, align: "left", color: C.text1, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.22, w: 0.5, h: 0.25, fontSize: 10, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "Closing dark",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.68, w: 9.0, h: 0.6, fontSize: 28, bold: true, align: "left", color: C.background1, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.0, y: 5.22, w: 0.5, h: 0.25, fontSize: 10, color: C.accent3, align: "right" },
});

(async () => {
  const I = {
    car: await icon(fa.FaCarCrash, HEX.lt1),
    deer: await icon(gi.GiDeer, HEX.lt1),
    repeat: await icon(tb.TbRepeat, HEX.lt1),
    random: await icon(fa.FaRandom, HEX.lt1),
    sliders: await icon(fa.FaSlidersH, HEX.lt1),
    chart: await icon(fa.FaChartLine, HEX.lt1),
    copyoff: await icon(tb.TbCopyOff, HEX.lt1),
    finger: await icon(fa.FaFingerprint, HEX.lt1),
    boar: await icon(gi.GiBoar, HEX.lt1),
    db: await icon(fa.FaDatabase, HEX.lt1),
    chip: await icon(fa.FaMicrochip, HEX.lt1),
    warn: await icon(fa.FaExclamationTriangle, HEX.lt1),
    shield: await icon(fa.FaShieldAlt, HEX.lt1),
    moon: await icon(fa.FaMoon, HEX.lt1),
    hearing: await icon(md.MdHearing, HEX.lt1),
    github: await icon(fa.FaGithub, HEX.dk1),
    tags: await icon(fa.FaTags, HEX.dk1),
    headphones: await icon(fa.FaHeadphones, HEX.dk1),
    users: await icon(fa.FaPaw, HEX.dk1),
  };

  // ======================= 1. TITLE =======================
  pres.addSection({ title: "Intro" });
  let s = pres.addSlide({ masterName: "Title dark", sectionTitle: "Intro" });
  kicker(s, "NORRSKEN FIXATHON 2026  ·  PHYSICAL AI  ·  FLOX TRACK C", true);
  s.addText("What did the fox say?", { placeholder: "title" });
  s.addText("Prompt-controllable, never-repeating animal calls for wildlife deterrence", { placeholder: "subtitle" });
  s.addText([
    { text: "prompt  ", options: { color: C.accent3, bold: true, fontFace: "Arial", fontSize: 10 } },
    { text: "roe deer | alarm bark | count: 5 | interval: 2.0 s | distance: near", options: { color: C.accent1, fontFace: "Courier New", fontSize: 12, bold: true } },
  ], { x: 0.5, y: 2.02, w: 9.0, h: 0.34, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, fill: { color: C.accent6 }, valign: "middle", margin: [10, 10, 0, 0], isTextBox: true, objectName: "Prompt" });
  s.addImage({ path: A + "title_spec.jpg", x: 0.5, y: 2.44, w: 9.0, h: 2.34, altText: "SYNTHETIC: spectrogram of a roe deer alarm-bark series generated by the fine-tuned model from the prompt above. Not a real recording.", objectName: "Synthetic spectrogram" });
  s.addText("[Team names & roles]", { x: 0.5, y: 4.9, w: 5.0, h: 0.32, fontSize: 14, bold: true, color: C.accent1, margin: 0, valign: "middle", isTextBox: true, objectName: "Team placeholder" });
  s.addText("Spectrogram: generated by our fine-tuned model, labelled SYNTHETIC", { x: 5.0, y: 4.9, w: 4.5, h: 0.32, fontSize: 10, color: C.accent3, align: "right", margin: 0, valign: "middle", isTextBox: true, objectName: "Caption" });
  s.addNotes("Title. The spectrogram is SYNTHETIC: generated by the fine-tuned TangoFlux model (epoch 10, seed 1) from a roe deer prompt asking for 5 alarm barks, 2.0 s apart, near. It is not a real recording. Replace [Team names & roles] before submitting.");

  // ======================= 2. PROBLEM =======================
  pres.addSection({ title: "Problem" });
  s = pres.addSlide({ masterName: "Content light", sectionTitle: "Problem" });
  kicker(s, "A  ·  PROBLEM");
  title(s, "Deer learn to ignore repeated sounds");
  // left: big stats
  iconCircle(s, I.car, 0.5, 1.6, 0.55, C.accent4, "Collision");
  s.addText("72,320", { x: 1.25, y: 1.48, w: 3.4, h: 0.8, fontSize: 54, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true, objectName: "Stat collisions" });
  s.addText("wildlife collisions on Swedish roads in 2025, about 200 a day", { x: 1.25, y: 2.28, w: 3.3, h: 0.55, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  iconCircle(s, I.deer, 0.5, 3.12, 0.55, C.accent4, "Deer");
  s.addText("69 %", { x: 1.25, y: 3.0, w: 3.4, h: 0.8, fontSize: 54, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true, objectName: "Stat roe deer" });
  s.addText("of them involve roe deer", { x: 1.25, y: 3.8, w: 3.3, h: 0.3, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  // right: habituation evidence
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.0, y: 1.5, w: 4.5, h: 2.75, rectRadius: 0.1, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Habituation card" });
  s.addText("Sound deterrents work at first, then animals habituate", { x: 5.25, y: 1.62, w: 4.1, h: 0.5, fontSize: 14, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  const hab = [
    ["10 nights", "Fallow deer stopped reacting to repeated roadside sounds"],
    ["6 weeks", "Elk and deer habituated to stationary deterrents"],
    ["Irregular", "exposure slows habituation (same study)"],
  ];
  hab.forEach(([k, v], i) => {
    const y = 2.2 + i * 0.66;
    s.addText(k, { x: 5.25, y, w: 1.25, h: 0.55, fontSize: 18, bold: true, color: C.accent4, margin: 0, valign: "top", isTextBox: true });
    s.addText(v, { x: 6.55, y: y + 0.02, w: 2.8, h: 0.55, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  s.addText("A fixed library of recordings is exactly what animals learn to ignore.", { x: 0.5, y: 4.42, w: 9.0, h: 0.46, fontSize: 16, bold: true, color: C.background1, fill: { color: C.accent2 }, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, align: "left", valign: "middle", margin: [14, 14, 0, 0], isTextBox: true, objectName: "Key message" });
  s.addText("Sources: NVR via TT (2026); Trafikanalys, Vägtrafikskador 2025; Ujvári et al. 2004, Wildlife Biology; PMC12243069 (2025); arXiv 2205.11514", { x: 0.5, y: 5.0, w: 8.3, h: 0.36, fontSize: 9, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Sources" });
  s.addNotes("Sources: NVR via TT 2026 https://via.tt.se/pressmeddelande/4558558/rekordmanga-viltolyckor-vildsvin-fortsatter-oka?lang=sv ; Trafikanalys, Vägtrafikskador 2025 https://www.trafa.se/globalassets/statistik/vagtrafik/vagtrafikskador/2025/vagtrafikskador-2025.pdf ; Ujvári et al. 2004 (fallow deer, 10 nights) https://bioone.org/journals/wildlife-biology/volume-10/issue-2/wlb.2004.011/ ; Elk and deer habituate to stationary deterrents, 2025 https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12243069/ ; Non-habituating configurable deterrent https://arxiv.org/pdf/2205.11514");

  // ======================= 3. INSIGHT =======================
  s = pres.addSlide({ masterName: "Content light", sectionTitle: "Problem" });
  kicker(s, "A → B  ·  INSIGHT");
  title(s, "Same meaning, a new sound every time");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 1.5, w: 5.2, h: 3.55, rectRadius: 0.1, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Schematic card" });
  const panelX = [0.75, 2.37, 3.99];
  const fixed = [[0.14, 0.72, 0.07], [0.42, 0.58, 0.07], [0.7, 0.66, 0.07]];
  const variants = [
    [[0.12, 0.66, 0.06], [0.38, 0.52, 0.08], [0.74, 0.7, 0.07]],
    [[0.2, 0.56, 0.08], [0.47, 0.74, 0.06], [0.76, 0.5, 0.07]],
    [[0.1, 0.62, 0.07], [0.5, 0.58, 0.07], [0.66, 0.78, 0.06]],
  ];
  function panel(x, y, bars, label, nm) {
    const W = 1.42, H = 0.7;
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: W, h: H, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: nm + " panel" });
    bars.forEach(([fx, fh, bw], j) => {
      const bh = H * fh;
      s.addShape(pres.shapes.RECTANGLE, { x: x + W * fx, y: y + H - bh - 0.05, w: bw, h: bh, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: nm + " bark " + (j + 1) });
    });
    s.addText(label, { x, y: y + H + 0.03, w: W, h: 0.22, fontSize: 10, color: C.accent5, align: "center", margin: 0, isTextBox: true });
  }
  s.addText([
    { text: "One fixed recording", options: { bold: true, color: C.text1 } },
    { text: "   →  deer habituate", options: { bold: true, color: C.accent4 } },
  ], { x: 0.75, y: 1.64, w: 4.8, h: 0.3, fontSize: 14, margin: 0, valign: "middle", isTextBox: true });
  panelX.forEach((x, i) => panel(x, 2.02, fixed, "night " + (i + 1), "Fixed n" + (i + 1)));
  s.addText([
    { text: "Generated variants", options: { bold: true, color: C.text1 } },
    { text: "   →  nothing fixed to learn", options: { bold: true, color: C.accent2 } },
  ], { x: 0.75, y: 3.14, w: 4.8, h: 0.3, fontSize: 14, margin: 0, valign: "middle", isTextBox: true });
  panelX.forEach((x, i) => panel(x, 3.52, variants[i], "night " + (i + 1), "Variant n" + (i + 1)));
  s.addText("Schematic, not measured data", { x: 0.75, y: 4.62, w: 4.7, h: 0.25, fontSize: 10, italic: true, color: C.accent5, margin: 0, isTextBox: true });
  const ins = [
    [I.random, "Endless variants", "of the species' own signal, never the same clip twice"],
    [I.sliders, "Steerable by prompt", "how many calls, how fast, how near"],
    [I.chart, "Measured, not assumed", "Flox's question: can a prompt reliably steer the sound?"],
  ];
  ins.forEach(([ic, h, d], i) => {
    const y = 1.55 + i * 1.18;
    iconCircle(s, ic, 5.95, y, 0.5, C.accent2, h);
    s.addText(h, { x: 6.6, y: y - 0.02, w: 2.9, h: 0.32, fontSize: 15, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
    s.addText(d, { x: 6.6, y: y + 0.32, w: 2.9, h: 0.7, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  s.addNotes("The insight: a generative model can produce endless variants of the same signal, steerable by prompt. The bar panels are a schematic, not data.");

  // ======================= 4. HOW IT WORKS =======================
  pres.addSection({ title: "Solution & AI" });
  s = pres.addSlide({ masterName: "Content light", sectionTitle: "Solution & AI" });
  kicker(s, "B  ·  SOLUTION & AI");
  title(s, "How it works: tags, not words");
  const steps = [
    ["Open field recordings", "iNaturalist, 3 species, ~100 min"],
    ["Call detection", "energy-based segments"],
    ["Species filter", "independent BioLingual check"],
    ["Score-tag captions", "derived from the audio itself"],
    ["Fine-tune TangoFlux", "text-to-audio flow model"],
    ["Prompt → new variant", "every file labelled SYNTHETIC"],
  ];
  steps.forEach(([h, d], i) => {
    const x = 0.5 + i * 1.524, y = 1.5;
    const hi = i === 3 || i === 4;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.38, h: 1.32, rectRadius: 0.08, fill: { color: hi ? C.accent2 : C.background2 }, line: { color: hi ? C.accent2 : C.background2 }, objectName: "Step " + (i + 1) });
    s.addText(String(i + 1), { x: x + 0.12, y: y + 0.12, w: 0.3, h: 0.3, shape: pres.shapes.OVAL, fill: { color: C.accent1 }, color: C.text1, fontSize: 11, bold: true, align: "center", valign: "middle", margin: 0, objectName: "Step number " + (i + 1) });
    s.addText(h, { x: x + 0.12, y: y + 0.5, w: 1.18, h: 0.42, fontSize: 12, bold: true, color: hi ? C.background1 : C.text1, margin: 0, valign: "top", isTextBox: true });
    s.addText(d, { x: x + 0.12, y: y + 0.92, w: 1.18, h: 0.36, fontSize: 10, color: hi ? C.background2 : C.accent5, margin: 0, valign: "top", isTextBox: true });
  });
  s.addText("A caption is a score of the animal's own call events", { x: 0.5, y: 3.03, w: 9.0, h: 0.3, fontSize: 14, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  const pills = [["roe deer", "species"], ["alarm bark", "call type"], ["count: 3", "how many"], ["interval: 2.0 s", "how fast"], ["distance: near", "how near"]];
  let px = 0.5;
  pills.forEach(([t, lab], i) => {
    const w = t.length * 0.108 + 0.3;
    s.addText(t, { x: px, y: 3.4, w, h: 0.38, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.19, fill: { color: C.text2 }, color: C.accent1, fontFace: "Courier New", fontSize: 13, bold: true, align: "center", valign: "middle", margin: 0, objectName: "Tag " + lab });
    s.addText(lab, { x: px, y: 3.82, w, h: 0.22, fontSize: 10, color: C.accent5, align: "center", margin: 0, isTextBox: true });
    px += w;
    if (i < pills.length - 1) {
      s.addText("|", { x: px, y: 3.4, w: 0.2, h: 0.38, fontFace: "Courier New", fontSize: 14, bold: true, color: C.accent5, align: "center", valign: "middle", margin: 0, isTextBox: true });
      px += 0.2;
    }
  });
  // bottom: real recording + anthropocentric note
  tag(s, "REAL RECORDING", 0.5, 4.22, "real", { w: 1.55 });
  s.addText("iNaturalist roe deer · shaded = calls our detector found", { x: 2.2, y: 4.22, w: 3.5, h: 0.26, fontSize: 10, color: C.accent5, margin: 0, valign: "middle", isTextBox: true });
  s.addImage({ path: A + "real_row.png", x: 0.5, y: 4.55, w: 5.4, h: 5.4 * 114 / 1120, altText: "REAL field recording (iNaturalist, roe deer): spectrogram with detected calls shaded.", objectName: "Real spectrogram" });
  s.addText("No words or syllables. The units are the animal's own call events: how many, how fast, how near.", { x: 6.2, y: 4.22, w: 3.3, h: 0.9, fontSize: 14, bold: true, color: C.accent2, margin: 0, valign: "top", isTextBox: true, objectName: "Non-anthropocentric note" });
  s.addNotes("Pipeline: ~100 min (1,028 training clips, 99 min; val 126; test 66, split by iNaturalist observation) of open iNaturalist recordings of grey wolf, roe deer and red deer. Calls are detected with an energy detector, filtered with an independent zero-shot model (BioLingual), and captioned with score tags measured from the audio. TangoFlux (declare-lab), a text-to-audio flow model, is fine-tuned on these captions. The control representation is non-anthropocentric: call events, counts, timing and distance instead of words or syllables (the brief's 'tags, musical notes').");

  // ======================= 5. CONTROLLABILITY =======================
  s = pres.addSlide({ masterName: "Content light", sectionTitle: "Solution & AI" });
  kicker(s, "B  ·  CONTROLLABILITY");
  title(s, "Prompts now steer species and count");
  const imgW = 2.6, imgH = imgW * 446 / 548;
  s.addText("Zero-shot TangoFlux", { x: 0.5, y: 1.45, w: imgW, h: 0.28, fontSize: 13, bold: true, color: C.accent5, margin: 0, valign: "middle", isTextBox: true });
  s.addText("Fine-tuned (ours)", { x: 3.2, y: 1.45, w: imgW, h: 0.28, fontSize: 13, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true });
  s.addImage({ path: A + "ctrl_v0s_roe.png", x: 0.5, y: 1.76, w: imgW, h: imgH, altText: "SYNTHETIC audio, zero-shot model: requested vs detected roe deer bark count. Exact 26 %, within ±1 58 %.", objectName: "Count matrix zero-shot" });
  s.addImage({ path: A + "ctrl_v1e10s_roe.png", x: 3.2, y: 1.76, w: imgW, h: imgH, altText: "SYNTHETIC audio, fine-tuned model: requested vs detected roe deer bark count. Exact 35 %, within ±1 76 %.", objectName: "Count matrix fine-tuned" });
  s.addText("Roe deer prompts asking for 1–5 barks. Black line = requested count.", { x: 0.5, y: 3.96, w: 5.3, h: 0.24, fontSize: 10, color: C.accent5, margin: 0, valign: "middle", isTextBox: true });
  // right stats
  const RX = 6.15, RW = 3.35;
  s.addText("0 % → 56 %", { x: RX, y: 1.45, w: RW, h: 0.5, fontSize: 30, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true, objectName: "Stat species" });
  s.addText("heard as roe deer by an independent model (zero-shot sounded like a dog bark)", { x: RX, y: 1.96, w: RW, h: 0.42, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addText("58 % → 76 %", { x: RX, y: 2.48, w: RW, h: 0.5, fontSize: 30, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true, objectName: "Stat count" });
  s.addText("bark count within ±1 of the prompt", { x: RX, y: 2.99, w: RW, h: 0.24, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addText("−24 %", { x: RX, y: 3.4, w: 1.15, h: 0.42, fontSize: 20, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true, objectName: "Stat loss" });
  s.addText("validation loss on real audio (1.338 → 1.012)", { x: RX + 1.2, y: 3.4, w: 2.15, h: 0.42, fontSize: 11, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText("100 %", { x: RX, y: 3.9, w: 1.15, h: 0.42, fontSize: 20, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true, objectName: "Stat wolf" });
  s.addText("wolf prompts heard as wolf (zero-shot: 88 %)", { x: RX + 1.2, y: 3.9, w: 2.15, h: 0.42, fontSize: 11, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText([
    { text: "Not yet:  ", options: { bold: true, color: C.accent4 } },
    { text: "the interval (tempo) tag is not followed  ·  red deer is heard as roe deer (small data)", options: { color: C.text1 } },
  ], { x: 0.5, y: 4.42, w: 9.0, h: 0.38, fontSize: 13, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, fill: { color: C.background2 }, valign: "middle", margin: [12, 12, 0, 0], isTextBox: true, objectName: "Not yet" });
  s.addText("Seeded control grid: 24 prompts × 4 seeds = 96 clips per model (roe n = 72, about ±6 points; wolf n = 24). Counts from an energy detector.", { x: 0.5, y: 4.9, w: 8.3, h: 0.36, fontSize: 9, color: C.accent5, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("All numbers from Files/experiments.md leaderboard, final checkpoint ft1 epoch 10 vs zero-shot TangoFlux, seeded grids (ctrl_v0s, ctrl_v1e10s). Species = share of generated clips that BioLingual (independent zero-shot model) hears as the requested species. Count within ±1 = requested vs detected number of calls (energy detector). Validation loss = fixed-seed flow-matching loss on frames containing real audio. The count matrices are measured on SYNTHETIC audio.");

  // ======================= 6. REALISM =======================
  s = pres.addSlide({ masterName: "Content light", sectionTitle: "Solution & AI" });
  kicker(s, "B  ·  REALISM");
  title(s, "Generated calls moved closer to real");
  s.addText("Acoustic distance to real roe deer recordings", { x: 0.5, y: 1.45, w: 4.6, h: 0.3, fontSize: 15, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText("Fréchet distance on BioLingual embeddings, vs held-out real test clips. Lower = closer.", { x: 0.5, y: 1.77, w: 4.6, h: 0.42, fontSize: 11, color: C.accent5, margin: 0, valign: "top", isTextBox: true });
  s.addChart(pres.charts.BAR, [{ name: "Fréchet distance", labels: ["Zero-shot (SYNTHETIC)", "Fine-tuned (SYNTHETIC)", "Real vs real (reference)"], values: [1.02, 0.55, 0.27] }], {
    x: 0.4, y: 2.22, w: 4.7, h: 2.1, barDir: "bar", catAxisOrientation: "maxMin",
    chartColors: ["9AA6A1", HEX.accent2, HEX.accent3], barGapWidthPct: 45,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 12, dataLabelFontBold: true, dataLabelColor: C.text1, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: C.text1, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
    valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 1.25, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showLegend: false, showTitle: false,
  });
  s.addText("Wolf: 0.75 → 0.71 (real vs real 0.58)", { x: 0.5, y: 4.4, w: 4.6, h: 0.26, fontSize: 11, color: C.accent5, margin: 0, valign: "middle", isTextBox: true });
  // listening test card
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.4, y: 1.45, w: 4.1, h: 3.6, rectRadius: 0.1, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Listening test card" });
  iconCircle(s, I.hearing, 5.62, 1.62, 0.45, C.accent2, "Listening");
  s.addText("Listening test: can people tell?", { x: 6.2, y: 1.62, w: 3.2, h: 0.45, fontSize: 15, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText("[N listeners — result pending]", { x: 5.62, y: 2.2, w: 3.75, h: 0.4, fontSize: 18, bold: true, color: C.accent4, margin: 0, valign: "middle", isTextBox: true, objectName: "Placeholder listeners" });
  s.addText([
    { text: "Picked the real clip in real-vs-generated pairs (50 % = can't tell): ", options: { color: C.text1, breakLine: false } },
    { text: "[result pending]", options: { color: C.accent4, bold: true } },
  ], { x: 5.62, y: 2.68, w: 3.75, h: 0.62, fontSize: 13, margin: 0, valign: "top", isTextBox: true, objectName: "Placeholder pairs" });
  s.addText([
    { text: "Realism out of 5, zero-shot vs fine-tuned:", options: { color: C.text1, breakLine: true } },
    { text: "[result pending]", options: { color: C.accent4, bold: true } },
  ], { x: 5.62, y: 3.36, w: 3.75, h: 0.62, fontSize: 13, margin: 0, valign: "top", isTextBox: true, objectName: "Placeholder realism" });
  s.addImage({ path: "/Users/gawtamcr/Desktop/Hackathon/Fixathon/Files/figures/listening_test_qr.png", x: 8.47, y: 4.05, w: 0.85, h: 0.85, altText: "QR code to the listening test (temporary link)", objectName: "Listening test QR" });
  s.addText("Humans aren't deer: the animal test is the field trial.", { x: 5.62, y: 4.08, w: 2.75, h: 0.55, fontSize: 12, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true });
  s.addText("Try it (temporary link) →", { x: 5.62, y: 4.64, w: 2.75, h: 0.26, fontSize: 10, color: C.accent2, bold: true, margin: 0, valign: "middle", isTextBox: true, hyperlink: { url: "http://195.242.10.214:7860" } });
  s.addNotes("Fréchet distance between BioLingual embeddings of generated clips and held-out real test recordings (Files/experiments.md, variation table). Roe deer: zero-shot 1.02, fine-tuned 0.55; real train vs real test reference 0.27. Wolf: 0.75 vs 0.71, reference 0.58. Listening test results are PENDING: fill in N listeners, % picking the real clip with a 95 % CI, and realism scores. Flag the early 13-answer zero-shot-only session as a probable team test. Listening test link (temporary): http://195.242.10.214:7860");

  // ======================= 7. VARIATION =======================
  s = pres.addSlide({ masterName: "Content light", sectionTitle: "Solution & AI" });
  kicker(s, "B  ·  ANTI-HABITUATION");
  title(s, "Variation without losing identity");
  const cards = [
    [I.random, "Varied", "0.26 vs 0.39", "Variants of one prompt differ about 2/3 as much as two different real recordings do."],
    [I.copyoff, "Not copied", "3 %", "of roe deer clips flagged as near-copies of training audio (about 5 % expected). Wolf: 33 %, a copy risk."],
    [I.finger, "Still the species", "56 %", "of roe deer prompts heard as roe deer by BioLingual (wolf prompts: 100 %)."],
  ];
  cards.forEach(([ic, h, big, d], i) => {
    const x = 0.5 + i * 3.075, y = 1.5;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.85, h: 2.85, rectRadius: 0.1, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: h + " card" });
    iconCircle(s, ic, x + 0.25, y + 0.25, 0.55, C.accent2, h);
    s.addText(h, { x: x + 0.95, y: y + 0.25, w: 1.75, h: 0.55, fontSize: 16, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
    s.addText(big, { x: x + 0.25, y: y + 0.95, w: 2.45, h: 0.6, fontSize: 30, bold: true, color: C.accent2, margin: 0, valign: "middle", isTextBox: true, objectName: h + " stat" });
    s.addText(d, { x: x + 0.25, y: y + 1.62, w: 2.4, h: 1.1, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  s.addText("No fixed sound left to habituate to. Whether deer agree is the field-trial question.", { x: 0.5, y: 4.5, w: 9.0, h: 0.46, fontSize: 14, bold: true, color: C.background1, fill: { color: C.accent2 }, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, valign: "middle", margin: [14, 14, 0, 0], isTextBox: true, objectName: "Key message" });
  s.addText("Cosine distances between BioLingual embeddings · fine-tuned model, seeded grids · roe deer unless noted", { x: 0.5, y: 5.04, w: 8.3, h: 0.25, fontSize: 9, color: C.accent5, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("From Files/experiments.md variation table (fine-tuned v1e10s, roe deer): variation between seeds of one prompt 0.26 vs two random real recordings 0.39 (cosine distance of BioLingual embeddings). Nearest training clip: generated median 0.18 vs held-out real 0.16, so roe clips are no closer to training data than new real recordings. Copy flag (closer than p5 of real): roe 3 % (about 5 % expected), wolf 33 % (copy risk, only ~100 wolf training clips). Species from leaderboard: roe 56 %, wolf 100 %.");

  // ======================= 8. IMPACT =======================
  pres.addSection({ title: "Impact" });
  s = pres.addSlide({ masterName: "Content light", sectionTitle: "Impact" });
  kicker(s, "C  ·  IMPACT & PATH FORWARD");
  title(s, "Next: field trials with Flox");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 1.5, w: 5.1, h: 3.55, rectRadius: 0.1, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Trial card" });
  s.addText("Proposed field-trial protocol", { x: 0.75, y: 1.62, w: 4.8, h: 0.34, fontSize: 15, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  const conds = [["A", "One fixed real recording", false], ["B", "Rotating SYNTHETIC variants", true], ["C", "Control noise", false]];
  conds.forEach(([k, t, hi], i) => {
    const x = 0.75 + i * 1.55, y = 2.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.45, h: 1.15, rectRadius: 0.08, fill: { color: hi ? C.accent1 : C.background1 }, line: { color: hi ? C.accent1 : C.background1 }, objectName: "Condition " + k });
    s.addText(k, { x: x + 0.12, y: y + 0.1, w: 0.32, h: 0.32, shape: pres.shapes.OVAL, fill: { color: C.text2 }, color: C.background1, fontSize: 12, bold: true, align: "center", valign: "middle", margin: 0 });
    s.addText(t, { x: x + 0.12, y: y + 0.48, w: 1.25, h: 0.62, fontSize: 13, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  iconCircle(s, I.moon, 0.75, 3.48, 0.45, C.text2, "Nights");
  s.addText([
    { text: "Measure: ", options: { bold: true } },
    { text: "how the animals' response decays over repeated nights" },
  ], { x: 1.35, y: 3.43, w: 4.0, h: 0.55, fontSize: 14, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
  s.addText("Hypothesis to test: B keeps working longest.", { x: 0.75, y: 4.2, w: 4.6, h: 0.3, fontSize: 13, italic: true, color: C.accent2, bold: true, margin: 0, valign: "middle", isTextBox: true });
  s.addText("Under Flox's permits, with welfare monitoring.", { x: 0.75, y: 4.55, w: 4.6, h: 0.3, fontSize: 12, color: C.accent5, margin: 0, valign: "middle", isTextBox: true });
  const next = [
    [I.boar, "Flox's species", "Moose, wild boar and bears, from Flox's own recordings. Open data is thin: 19 moose recordings on iNaturalist."],
    [I.db, "Fill data gaps", "Controllable calls to augment detectors for rare call types. Always labelled synthetic."],
    [I.chip, "On the edge", "A small model or a pre-generated variant bank on Flox devices."],
  ];
  next.forEach(([ic, h, d], i) => {
    const y = [1.5, 2.75, 3.9][i];
    iconCircle(s, ic, 5.9, y, 0.5, C.accent2, h);
    s.addText(h, { x: 6.55, y: y - 0.02, w: 2.95, h: 0.3, fontSize: 15, bold: true, color: C.text1, margin: 0, valign: "top", isTextBox: true });
    s.addText(d, { x: 6.55, y: y + 0.3, w: 2.95, h: 0.85, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  s.addNotes("Path forward. The field trial compares a single fixed real recording, rotating generated variants and control noise, measuring response decay over repeated nights. The 'B keeps working longest' line is a hypothesis, not a result. Extension to Flox's species needs Flox's own recordings because open data is too thin (19 open moose recordings on iNaturalist).");

  // ======================= 9. LIMITS & RESPONSIBLE AI =======================
  s = pres.addSlide({ masterName: "Content light", sectionTitle: "Impact" });
  kicker(s, "LIMITS & RESPONSIBLE AI");
  title(s, "Honest limits and responsible use");
  const cols = [
    [I.warn, C.accent4, "What doesn't work yet", [
      [{ text: "Interval (tempo) tag not followed. Tempo words instead: " }, { text: "[result pending]", options: { bold: true, color: C.accent4 } }],
      [{ text: "Distance tag only weakly followed" }],
      [{ text: "Red deer heard as roe deer (75 vs 780 training clips)" }],
      [{ text: "Wolf: copy risk, 33 % of clips flagged" }],
      [{ text: "Counts come from an energy detector; listeners are humans, not deer" }],
    ]],
    [I.shield, C.accent2, "Responsible by design", [
      [{ text: "Every generated file is named SYNTHETIC_* and flagged in metadata, never presented as a real observation" }],
      [{ text: "Open-licensed data (CC0 / BY / BY-NC), credited; no-derivatives recordings excluded" }],
      [{ text: "Model license is non-commercial research, so a client trial is a research pilot" }],
      [{ text: "Playing alarm calls to wildlife is a welfare question: field trials only under Flox's permits, with monitoring" }],
    ]],
  ];
  cols.forEach(([ic, col, h, items], i) => {
    const x = 0.5 + i * 4.65, y = 1.45;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 4.35, h: 3.65, rectRadius: 0.1, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: h + " card" });
    iconCircle(s, ic, x + 0.22, y + 0.18, 0.45, col, h);
    s.addText(h, { x: x + 0.8, y: y + 0.18, w: 3.4, h: 0.45, fontSize: 16, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true });
    const runs = [];
    items.forEach((parts, j) => {
      parts.forEach((p, k) => {
        const o = Object.assign({ color: C.text1 }, p.options || {});
        if (k === 0) Object.assign(o, { bullet: true, paraSpaceAfter: 5 });
        if (k === parts.length - 1 && j < items.length - 1) o.breakLine = true;
        runs.push({ text: p.text, options: o });
      });
    });
    s.addText(runs, { x: x + 0.22, y: y + 0.78, w: 3.95, h: 2.8, fontSize: 13, margin: 0, valign: "top", isTextBox: true, objectName: h + " list" });
  });
  s.addNotes("Limits from Files/experiments.md: final model interval correlation −0.18 (not followed); composed clips with numeric interval captions did not teach tempo; run D (tempo words fast/medium/slow) result PENDING. Distance tag weakly followed. Red deer: 75 training clips vs 780 roe deer. Wolf copy flag 33 % from ~100 wolf training clips. Counts via an energy detector, which is unreliable for long wolf howls.");

  // ======================= 10. TEAM & LINKS =======================
  pres.addSection({ title: "Team" });
  s = pres.addSlide({ masterName: "Closing dark", sectionTitle: "Team" });
  kicker(s, "D  ·  TEAM & SUBMISSION", true);
  s.addText("Team, links and credits", { placeholder: "title" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 1.5, w: 3.6, h: 1.6, rectRadius: 0.1, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: "Team card" });
  s.addText("Team", { x: 0.75, y: 1.62, w: 3.1, h: 0.35, fontSize: 15, bold: true, color: C.background1, margin: 0, valign: "middle", isTextBox: true });
  s.addText("[Team names & roles]", { x: 0.75, y: 2.05, w: 3.1, h: 0.9, fontSize: 16, bold: true, color: C.accent1, margin: 0, valign: "top", isTextBox: true, objectName: "Team placeholder" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.4, y: 1.5, w: 5.1, h: 1.6, rectRadius: 0.1, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: "Links card" });
  const links = [
    [I.github, "Code", "github.com/gawtamcr/flox-fixathon", "https://github.com/gawtamcr/flox-fixathon"],
    [I.tags, "Samples", "huggingface.co/datasets/Gawtam/fixathon", "https://huggingface.co/datasets/Gawtam/fixathon"],
    [I.headphones, "Listening test", "195.242.10.214:7860 (temporary)", "http://195.242.10.214:7860"],
  ];
  links.forEach(([ic, lab, txt, url], i) => {
    const y = 1.65 + i * 0.47;
    iconCircle(s, ic, 4.62, y, 0.36, C.accent1, lab);
    s.addText([
      { text: lab + "  ", options: { bold: true, color: C.background1, fontSize: 11 } },
      { text: txt, options: { color: C.accent3, fontSize: 11, hyperlink: { url } } },
    ], { x: 5.12, y, w: 4.3, h: 0.36, margin: 0, valign: "middle", isTextBox: true, objectName: "Link " + lab });
  });
  s.addText("Credits", { x: 0.5, y: 3.35, w: 9.0, h: 0.3, fontSize: 14, bold: true, color: C.accent1, margin: 0, valign: "middle", isTextBox: true });
  s.addText([
    { text: "Recordings: ", options: { bold: true, color: C.background1, breakLine: false } },
    { text: "iNaturalist recordists (CC0 / BY / BY-NC), NPS Yellowstone Sound Library", options: { color: C.accent3, breakLine: true } },
    { text: "Model: ", options: { bold: true, color: C.background1 } },
    { text: "TangoFlux (declare-lab), Powered by Stability AI   ", options: { color: C.accent3 } },
    { text: "Evaluation: ", options: { bold: true, color: C.background1 } },
    { text: "BioLingual", options: { color: C.accent3, breakLine: true } },
    { text: "Inspired by ", options: { color: C.accent3 } },
    { text: "BeVo (arXiv 2610.16382)", options: { color: C.accent3 } },
  ], { x: 0.5, y: 3.68, w: 9.0, h: 0.8, fontSize: 12, margin: 0, valign: "top", paraSpaceAfter: 3, isTextBox: true, objectName: "Credits" });
  s.addText("All generated audio is labelled SYNTHETIC and never presented as a real observation.", { x: 0.5, y: 4.62, w: 9.0, h: 0.38, fontSize: 13, bold: true, color: C.text1, fill: { color: C.accent1 }, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, valign: "middle", margin: [14, 14, 0, 0], isTextBox: true, objectName: "Synthetic disclaimer" });
  s.addNotes("Replace [Team names & roles]. The listening test server link is temporary; it may be offline when the jury reviews the deck. Set all links to 'anyone with the link can view'.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
