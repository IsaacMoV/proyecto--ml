// Presentación oral de Sentinel (10 min) · estilo Val Periwinkle.
// Todas las cifras salen de results/ y de reports/reporte_tecnico.md (ejecución congelada del 15-nov-2026).
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");
const { applyTheme } = require("/Users/valentinacruz/.claude/skills/synced/4f28d0d3-a1c1-4ff7-a76e-8ca35da7ecb3_e446e94d-8e08-4017-a200-129c347ab368/pptx/scripts/apply_theme.js");

const OUT = process.argv[2] || path.join(__dirname, "Sentinel_presentacion.pptx");
const ROC = JSON.parse(fs.readFileSync(path.join(__dirname, "roc.json"), "utf8"));

const THEME = {
  name: "Val Periwinkle",
  headFontFace: "Roboto",
  bodyFontFace: "Fira Sans",
  colors: {
    dk1: "170D3A", lt1: "FFFFFF", dk2: "4A4566", lt2: "EBF0FD",
    accent1: "E46AAE", accent2: "8AA8FF", accent3: "A6E89C", accent4: "F3EC9C",
    accent5: "5B6FD6", accent6: "B9A7F5", hlink: "5B6FD6", folHlink: "B9A7F5",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "Sentinel: detección de intrusiones con UNSW-NB15";
pres.author = "Cruz Mendoza Valentina Ayelen; Monroy Villegas Isaac";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };

const C = pres.SchemeColor, HEX = THEME.colors;
const INK = C.text1, MUTED = C.text2, WHITE = C.background1, LIGHT = C.background2;
const PINK = C.accent1, PERI = C.accent2, GREEN = C.accent3, YELLOW = C.accent4, BLUE = C.accent5, LILAC = C.accent6;
const SCRIPT = "Pacifico", MONO = "Space Mono";
const BG_CONTENT = path.join(__dirname, "bg_content.png"), BG_HERO = path.join(__dirname, "bg_hero.png");

// ---------------------------------------------------------------- layouts
const VAL = "Valentina Cruz", ISAAC = "Isaac Monroy";
function contentLayout(name, speaker) {
  pres.defineSlideMaster({
    title: name,
    background: { path: BG_CONTENT },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.68, w: 8.8, h: 0.7,
        fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: INK, align: "left", valign: "middle", margin: 0 },
        text: "" } },
      { text: { text: `${speaker} · Sentinel · UNSW-NB15`, options: { x: 0.6, y: 5.2, w: 6, h: 0.25,
        fontFace: MONO, fontSize: 8, color: MUTED, margin: 0, valign: "middle" } } },
    ],
    slideNumber: { x: 8.9, y: 5.2, w: 0.5, h: 0.25, fontFace: MONO, fontSize: 8, color: MUTED, align: "right" },
  });
}
contentLayout("CONTENT_VAL", VAL);
contentLayout("CONTENT_ISAAC", ISAAC);
pres.defineSlideMaster({
  title: "HERO",
  background: { path: BG_HERO },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.15, w: 5.2, h: 2.1,
      fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: INK, align: "left", valign: "top", margin: 0 },
      text: "" } },
  ],
});

// ---------------------------------------------------------------- componentes
let n = 0; const id = (p) => `${p}-${++n}`;
const hardShadow = (offset = 3, angle = 45, opacity = 0.9) => ({ type: "outer", color: HEX.dk1, opacity, blur: 0, offset, angle });

function tag(slide, text, x = 0.6, y = 0.3) {
  const w = 0.35 + text.length * 0.075;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.26, rectRadius: 0.13,
    fill: { color: GREEN }, line: { color: INK, width: 0.75 }, shadow: hardShadow(2, 90, 0.85), objectName: id("tag") });
  slide.addText(text, { x, y, w, h: 0.26, fontFace: MONO, fontSize: 9, color: INK, align: "center", valign: "middle",
    margin: 0, isTextBox: true, objectName: id("tag-text") });
}

function title(slide, before, script, after = "", scriptColor = PINK) {
  const runs = [];
  if (before) runs.push({ text: before, options: {} });
  runs.push({ text: script, options: { fontFace: SCRIPT, bold: false, color: scriptColor, outline: { size: 0.75, color: INK } } });
  if (after) runs.push({ text: after, options: {} });
  slide.addText(runs, { placeholder: "title" });
}

function card(slide, x, y, w, h, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12,
    fill: { color: opts.fill || WHITE }, line: { color: INK, width: 1 },
    shadow: opts.shadow ? hardShadow() : undefined, objectName: id(opts.name || "card") });
}

function pill(slide, text, x, y, w, h = 0.36, fill = PINK, size = 11) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: h / 2,
    fill: { color: fill }, line: { color: INK, width: 1 }, shadow: hardShadow(2.5, 90, 0.85), objectName: id("pill") });
  slide.addText(text, { x, y, w, h, fontFace: MONO, fontSize: size, color: INK, align: "center", valign: "middle",
    margin: 0, isTextBox: true, objectName: id("pill-text") });
}

// Etiqueta verde montada sobre el borde superior de una tarjeta
function cardLabel(slide, text, x, y) {
  pill(slide, text, x, y - 0.15, 0.3 + text.length * 0.078, 0.29, GREEN, 9);
}

function txt(slide, text, o) {
  slide.addText(text, Object.assign({ fontSize: 14, color: INK, margin: 0, valign: "top", isTextBox: true, objectName: id("text") }, o));
}

function cells(slide, x, y, cols, rows, size, gap, on) {
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++)
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + c * (size + gap), y: y + r * (size + gap), w: size, h: size,
      rectRadius: size * 0.2, fill: { color: on[r * cols + c] || WHITE }, line: { color: INK, width: 0.5 }, objectName: id("cell") });
}

function arrow(slide, x, y, w) {
  slide.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color: INK, width: 1.25, endArrowType: "triangle" }, objectName: id("arrow") });
}

// Cifra grande + etiqueta, dentro de una tarjeta
function stat(slide, x, y, w, h, value, label, color = PINK, size = 30, opts = {}) {
  card(slide, x, y, w, h, opts);
  txt(slide, value, { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: size / 60, fontFace: THEME.headFontFace, bold: true,
    fontSize: size, color, valign: "middle", fit: "none" });
  txt(slide, label, { x: x + 0.15, y: y + 0.18 + size / 60, w: w - 0.3, h: h - 0.3 - size / 60, fontSize: 11, color: INK });
}

function badge(slide, num, x, y) { pill(slide, String(num), x, y, 0.36, 0.36, GREEN, 11); }

const chartBase = () => ({
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 9,
  valAxisLabelFontSize: 8, dataLabelFontSize: 8, dataLabelColor: HEX.dk1, titleFontSize: 11, titleColor: HEX.dk1,
  valGridLine: { color: "D9DFF5", size: 0.5 }, catGridLine: { style: "none" },
  catAxisLineColor: HEX.dk1, valAxisLineShow: false,
});

// ================================================================ 1. Portada
{
  const s = pres.addSlide({ masterName: "HERO" });
  tag(s, "// proyecto final · aprendizaje de máquina", 0.6, 0.6);
  s.addText([
    { text: "Sentinel", options: { fontSize: 66, breakLine: true } },
    { text: "intrusiones", options: { fontFace: SCRIPT, bold: false, fontSize: 50, color: PINK, outline: { size: 0.75, color: INK } } },
  ], { placeholder: "title" });
  txt(s, "[Detección de intrusiones en tráfico de red con UNSW-NB15]", { x: 0.6, y: 3.35, w: 5.4, h: 0.3, fontFace: MONO, fontSize: 10 });
  txt(s, "14 clasificadores, un mismo protocolo y una sola evaluación en prueba.", { x: 0.6, y: 3.72, w: 5.3, h: 0.55, fontSize: 15 });
  txt(s, "Cruz Mendoza Valentina Ayelen · Monroy Villegas Isaac\nAprendizaje de Máquina · Dra. Grissel Rodríguez Roldán",
    { x: 0.6, y: 4.45, w: 5.4, h: 0.55, fontSize: 11, color: MUTED, paraSpaceAfter: 3 });

  // Visual: cada celda es un flujo; rosa = ataque, periwinkle = normal, con borde grueso = falsa alarma
  card(s, 6.35, 0.9, 3.05, 3.1, { shadow: true });
  const pattern = "AANANAANNAAANAAANNANAANNAAAANANAANNAAN";
  const on = {};
  for (let i = 0; i < 36; i++) on[i] = pattern[i] === "A" ? PINK : PERI;
  on[9] = YELLOW; on[26] = YELLOW;
  cells(s, 6.6, 1.12, 6, 6, 0.34, 0.08, on);
  [["ataque", PINK], ["normal", PERI], ["falsa alarma", YELLOW]].forEach(([l, col], i) => {
    const lx = 6.55 + [0, 0.85, 1.7][i];
    cells(s, lx, 3.66, 1, 1, 0.14, 0, { 0: col });
    txt(s, l, { x: lx + 0.19, y: 3.62, w: 0.95, h: 0.22, fontFace: MONO, fontSize: 8, color: MUTED, valign: "middle" });
  });
  pill(s, "UNSW-NB15 · Moustafa y Slay, 2015", 6.35, 4.3, 3.05, 0.38, PINK, 9);
  s.addNotes(`[VALENTINA · 0:00–0:20]
Buenos días. Somos Valentina Cruz e Isaac Monroy y les presentamos Sentinel: un clasificador que distingue tráfico de red normal de ataques usando el dataset UNSW-NB15.
En diez minutos: contexto y datos (yo), preprocesamiento y modelos (Isaac), resultados (los dos) y conclusiones.`);
}

// ================================================================ 2. Problema
{
  const s = pres.addSlide({ masterName: "CONTENT_VAL" });
  tag(s, "// contexto");
  title(s, "Dos errores que cuestan ", "distinto");
  // flujo de decisión
  const steps = ["flujo de red", "modelo", "score s(x)", "s(x) ≥ t → alerta"];
  const ws = [1.7, 1.4, 1.6, 2.3];
  let x = 0.6;
  steps.forEach((t, i) => {
    pill(s, t, x, 1.65, ws[i], 0.38, i === 3 ? PINK : WHITE, 10);
    x += ws[i];
    if (i < 3) { arrow(s, x + 0.08, 1.84, 0.39); x += 0.55; }
  });
  // los dos errores
  const errs = [
    ["FN", "Ataque no detectado", "Un intruso pasa sin alerta. Es el riesgo de seguridad: lo que un IDS existe para evitar.", PINK],
    ["FP", "Falsa alarma", "Un analista revisa tráfico que era normal. Cuesta tiempo y, si se repite, la confianza en el sistema.", BLUE],
  ];
  errs.forEach(([code, head, body, col], i) => {
    const cx = 0.6 + i * 4.5;
    card(s, cx, 2.35, 4.3, 1.45);
    txt(s, code, { x: cx + 0.2, y: 2.5, w: 0.9, h: 0.6, fontFace: SCRIPT, fontSize: 30, color: col, outline: { size: 0.75, color: INK }, valign: "middle" });
    txt(s, head, { x: cx + 1.15, y: 2.5, w: 3.0, h: 0.35, fontFace: THEME.headFontFace, bold: true, fontSize: 16, valign: "middle" });
    txt(s, body, { x: cx + 1.15, y: 2.9, w: 3.0, h: 0.8, fontSize: 12, color: MUTED });
  });
  card(s, 0.6, 4.05, 8.8, 0.95, { fill: YELLOW, shadow: true });
  txt(s, [
    { text: "Pregunta de investigación. ", options: { bold: true } },
    { text: "¿Cómo influyen la familia de clasificador, el tratamiento del desbalance y el umbral de decisión en la detección de ataques y en la tasa de falsas alarmas?" },
  ], { x: 0.8, y: 4.15, w: 8.4, h: 0.75, fontSize: 13, valign: "middle" });
  s.addNotes(`[VALENTINA · 0:20–1:00]
Un sistema de detección de intrusiones mira cada flujo de red, le asigna un score y, si pasa un umbral t, lanza una alerta.
Tiene dos errores y no cuestan lo mismo: un ataque no detectado es un riesgo de seguridad; una falsa alarma le cuesta tiempo a quien la revisa.
Por eso no basta con la accuracy: medimos los dos errores por separado y vemos cómo cambian con el umbral.
Nuestra pregunta: ¿cómo influyen el tipo de clasificador, el desbalance y el umbral en esos dos errores?`);
}

// ================================================================ 3. Datos
{
  const s = pres.addSlide({ masterName: "CONTENT_VAL" });
  tag(s, "// datos");
  title(s, "UNSW-NB15: tráfico de ", "laboratorio");
  stat(s, 0.6, 1.6, 2.8, 1.15, "175,341", "registros de entrenamiento · 68.1 % ataques", PINK, 28);
  stat(s, 3.6, 1.6, 2.8, 1.15, "82,332", "registros de prueba oficial · 55.1 % ataques", BLUE, 28);
  stat(s, 6.6, 1.6, 2.8, 1.15, "42", "predictores: 39 numéricos y 3 categóricos", PINK, 28);

  card(s, 0.6, 3.05, 8.8, 1.95);
  cardLabel(s, "// diccionario de variables", 0.8, 3.05);
  const groups = [
    ["Básicas (15)", "proto service state dur spkts dpkts sbytes dbytes sttl dttl sloss dloss sload dload rate"],
    ["Contenido (8)", "swin dwin stcpb dtcpb smean dmean trans_depth response_body_len"],
    ["Tiempo (7)", "sjit djit sinpkt dinpkt tcprtt synack ackdat"],
    ["Conexiones (12)", "ct_srv_src ct_srv_dst ct_dst_ltm ct_src_ltm ct_state_ttl ct_dst_sport_ltm … is_ftp_login"],
  ];
  groups.forEach(([head, vars], i) => {
    const gx = 0.8 + i * 2.15;
    txt(s, head, { x: gx, y: 3.3, w: 2.0, h: 0.28, fontFace: THEME.headFontFace, bold: true, fontSize: 12 });
    txt(s, vars, { x: gx, y: 3.6, w: 2.0, h: 0.95, fontFace: MONO, fontSize: 8, color: MUTED });
  });
  txt(s, [
    { text: "Fuera de X: ", options: { bold: true } },
    { text: "label (objetivo), attack_cat (familia) e id: está ordenado por clase y solo él da AUC 0.95." },
  ], { x: 0.8, y: 4.6, w: 8.4, h: 0.3, fontSize: 11 });
  s.addNotes(`[VALENTINA · 1:00–2:00]
UNSW-NB15 lo generó UNSW Canberra en 2015: tráfico normal real mezclado con ataques sintéticos de nueve familias. Usamos las dos particiones oficiales sin modificarlas: 175,341 registros de entrenamiento y 82,332 de prueba.
Ojo con el balance: en entrenamiento los ataques son mayoría, 68 %; en prueba bajan a 55 %. La clase difícil aquí es la normal.
Hay 42 predictores, agrupados como en el diccionario oficial: básicas del flujo, contenido TCP/HTTP, tiempos y conteos de conexiones recientes.
Excluimos label, attack_cat e id. El id parece inocente, pero el archivo está ordenado por clase: por sí solo da un AUC de 0.95. Usarlo sería una fuga.
Le paso la palabra a Isaac.`);
}

// ================================================================ 4. EDA
{
  const s = pres.addSlide({ masterName: "CONTENT_ISAAC" });
  tag(s, "// eda y limpieza");
  title(s, "Lo que encontramos al ", "explorar", "", BLUE);
  const tiles = [
    ["0", "valores faltantes. El «-» de service (53.7 %) es una categoría documentada.", BLUE],
    ["10.1 %", "fuera de 1.5·IQR (variable mediana). Se conservan: el extremo puede ser el ataque.", PINK],
    ["14", "pares con |ρ| ≥ 0.95 (tcprtt ≈ synack ≈ ackdat): información redundante.", PINK],
    ["74,301", "filas con predictores repetidos; 229 grupos con etiqueta en conflicto.", BLUE],
  ];
  tiles.forEach(([v, l, col], i) => {
    const r = Math.floor(i / 2), c = i % 2;
    stat(s, 0.6 + c * 2.6, 1.6 + r * 1.75, 2.4, 1.55, v, l, col, 28);
  });
  card(s, 5.9, 1.6, 3.5, 3.4);
  s.addChart(pres.charts.BAR, [{
    name: "ρ de Spearman", labels: ["sttl", "ct_state_ttl", "dload", "dmean", "dbytes", "dpkts", "ct_dst_sport_ltm"],
    values: [0.732, 0.643, -0.625, -0.546, -0.490, -0.484, 0.430],
  }], Object.assign(chartBase(), {
    x: 6.0, y: 1.7, w: 3.3, h: 3.2, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [HEX.accent2],
    showTitle: true, title: "ρ de Spearman con la etiqueta", showValue: true, dataLabelFormatCode: "0.00",
    dataLabelPosition: "outEnd", valAxisMinVal: -1, valAxisMaxVal: 1, valAxisMajorUnit: 0.5, showLegend: false,
    barGapWidthPct: 60, catAxisLabelPos: "low",
  }));
  s.addNotes(`[ISAAC · 2:00–3:00]
La exploración la hicimos solo con datos de entrenamiento.
No hay faltantes: el guion en service es una categoría documentada ("servicio poco usado"), no un hueco.
Hay muchos valores atípicos: 14 variables con asimetría mayor que 10. No los eliminamos, porque en tráfico de red un valor extremo puede ser justo el ataque; para los modelos sensibles a la escala aplicamos log(1+x).
Hay variables casi duplicadas: 14 pares con correlación de Spearman de 0.95 o más. Eso importa al interpretar importancias.
Y lo más delicado: 74 mil filas repiten exactamente sus predictores. Si una copia cae en entrenamiento y otra en validación, la validación mide memoria. Por eso todas nuestras particiones se hacen por grupos.
A la derecha, las variables más asociadas con la etiqueta: sttl, el TTL de origen, es la más fuerte.`);
}

// ================================================================ 5. Preprocesamiento
{
  const s = pres.addSlide({ masterName: "CONTENT_ISAAC" });
  tag(s, "// preprocesamiento");
  title(s, "Un pipeline por modelo, ", "sin fugas");
  const box = (x, w, big, small, fill = WHITE) => {
    card(s, x, 1.6, w, 0.8, { fill });
    txt(s, big, { x: x + 0.12, y: 1.66, w: w - 0.24, h: 0.38, fontFace: THEME.headFontFace, bold: true, fontSize: 17, align: "center", valign: "middle" });
    txt(s, small, { x: x + 0.12, y: 2.04, w: w - 0.24, h: 0.28, fontFace: MONO, fontSize: 8, color: MUTED, align: "center" });
  };
  box(0.6, 1.9, "175,341", "CSV training");
  arrow(s, 2.55, 2.0, 0.5);
  box(3.1, 1.95, "140,273", "desarrollo · CV 5 folds");
  box(5.2, 1.95, "35,068", "validación · umbral");
  box(7.45, 1.95, "82,332", "prueba · una sola vez", YELLOW);

  const pipes = [
    ["escalados", "Logística, SGD, SVM, k-NN, MLP, NB", "mediana → log(1+x) → Z-score\n+ one-hot de categóricas"],
    ["árboles", "Árbol, RF, Extra Trees, boosting", "mediana + one-hot\nsin escalar"],
    ["histgb", "HistGradientBoosting", "categóricas nativas\nsin one-hot"],
  ];
  pipes.forEach(([lab, who, steps], i) => {
    const x = 0.6 + i * 3.0;
    card(s, x, 2.85, 2.8, 1.15);
    cardLabel(s, lab, x + 0.15, 2.85);
    txt(s, who, { x: x + 0.15, y: 3.0, w: 2.5, h: 0.3, fontSize: 11, bold: true });
    txt(s, steps, { x: x + 0.15, y: 3.32, w: 2.5, h: 0.6, fontFace: MONO, fontSize: 9, color: MUTED });
  });
  card(s, 0.6, 4.2, 8.8, 0.8, { fill: YELLOW, shadow: true });
  txt(s, [
    { text: "Tres fugas controladas: ", options: { bold: true } },
    { text: "por etiqueta (fuera id, label, attack_cat) · por transformación (todo se ajusta dentro del fold) · por duplicados (StratifiedGroupKFold)." },
  ], { x: 0.8, y: 4.27, w: 8.4, h: 0.66, fontSize: 12, valign: "middle" });
  s.addNotes(`[ISAAC · 3:00–4:00]
Partimos el CSV de entrenamiento en desarrollo, 80 %, y validación, 20 %: estratificado por familia de ataque y agrupado por predictores idénticos. La prueba oficial queda guardada y se usa una sola vez al final.
Cada familia de modelos recibe el preprocesamiento que necesita, siempre dentro de un Pipeline de scikit-learn: los sensibles a distancia (logística, SVM, k-NN, MLP) llevan log(1+x) y estandarización Z-score; los árboles no necesitan escalar; HistGradientBoosting usa las categóricas de forma nativa. proto tiene 133 categorías: las de menos de 20 apariciones se agrupan como "infrecuente".
Controlamos tres fugas: por etiqueta, por transformación —medias y desviaciones se aprenden solo con el fold de entrenamiento— y por duplicados.`);
}

// ================================================================ 6. Modelos y protocolo
{
  const s = pres.addSlide({ masterName: "CONTENT_ISAAC" });
  tag(s, "// modelos");
  title(s, "14 clasificadores, un mismo ", "protocolo");
  const models = ["Logística", "SGD", "SVM lineal", "k-NN", "Naive Bayes", "MLP", "Árbol", "Random Forest", "Extra Trees",
    "AdaBoost", "Grad. Boosting", "HistGB", "XGBoost", "LightGBM", "Dummy"];
  models.forEach((m, i) => {
    const r = Math.floor(i / 3), c = i % 3;
    const fill = m === "Grad. Boosting" ? PINK : m === "Dummy" ? LIGHT : WHITE;
    pill(s, m, 0.6 + c * 1.45, 1.7 + r * 0.5, 1.35, 0.34, fill, 9);
  });
  card(s, 0.6, 4.3, 4.25, 0.72, { shadow: true });
  const sub = (t) => ({ text: t, options: { subscript: true } });
  txt(s, [{ text: "F" }, sub("m"), { text: "(x) = F" }, sub("m−1"), { text: "(x) + η · h" }, sub("m"), { text: "(x)" }],
    { x: 0.7, y: 4.33, w: 4.05, h: 0.36, fontFace: "Fira Sans", fontSize: 17, align: "center", valign: "middle" });
  txt(s, "boosting: cada árbol corrige el error de los anteriores", { x: 0.7, y: 4.8, w: 4.05, h: 0.18, fontFace: MONO, fontSize: 7, color: MUTED, align: "center" });

  card(s, 5.1, 1.6, 4.3, 3.4);
  const steps = [
    ["Búsqueda aleatoria", "mismos 5 folds para todos · semilla 42"],
    ["Mejor configuración", "por Average Precision (AP) media"],
    ["Campeón en validación", "mayor AP; empate ≤ 0.001 → el más simple y rápido"],
    ["Umbral en validación", "el que maximiza el F1 de ataque"],
    ["Congelar y probar", "pipelines con hash; prueba una sola vez"],
  ];
  steps.forEach(([h, d], i) => {
    const y = 1.78 + i * 0.64;
    badge(s, i + 1, 5.3, y);
    txt(s, h, { x: 5.8, y: y - 0.04, w: 3.45, h: 0.25, fontSize: 13, bold: true });
    txt(s, d, { x: 5.8, y: y + 0.22, w: 3.45, h: 0.25, fontSize: 10, color: MUTED });
  });
  s.addNotes(`[ISAAC · 4:00–5:00]
Comparamos 14 clasificadores más un baseline que siempre predice la clase mayoritaria: lineales, k-NN, Naive Bayes, MLP, árboles y cinco variantes de boosting, incluidas XGBoost y LightGBM.
El protocolo es el mismo para todos:
1) búsqueda aleatoria de hiperparámetros con los mismos 5 folds y semilla 42;
2) la mejor configuración de cada modelo por Average Precision, que resume la curva precisión-recall;
3) el campeón se elige en validación; si hay empate práctico, gana el más simple y rápido;
4) el umbral también se fija en validación, maximizando el F1 de ataque;
5) todo se congela con su hash y se evalúa una sola vez en prueba.
La fórmula es la idea del boosting, que resultó ganador: cada árbol nuevo corrige el error de los anteriores. Valentina presenta los resultados.`);
}

// ================================================================ 7. Comparación en prueba
const TEST = [ // F1 macro y AP en prueba, umbral de validación (results/metrics_final.csv)
  ["XGBoost", 0.8696], ["LightGBM", 0.8687], ["Random Forest", 0.8677], ["Gradient Boosting", 0.8663], ["MLP", 0.8651],
  ["Extra Trees", 0.8595], ["HistGB", 0.8581], ["Árbol", 0.8498], ["k-NN", 0.8454], ["AdaBoost", 0.8326],
  ["SVM lineal", 0.8280], ["SGD", 0.8173], ["Logística", 0.8066], ["Naive Bayes", 0.7167], ["Dummy", 0.3551],
];
{
  const s = pres.addSlide({ masterName: "CONTENT_VAL" });
  tag(s, "// resultados");
  title(s, "Comparación en ", "prueba");
  card(s, 0.6, 1.6, 4.9, 3.25);
  const labels = TEST.map((r) => r[0]);
  s.addChart(pres.charts.BAR, [
    { name: "Campeón", labels, values: TEST.map((r) => (r[0] === "Gradient Boosting" ? r[1] : 0)) },
    { name: "Otros", labels, values: TEST.map((r) => (r[0] === "Gradient Boosting" ? 0 : r[1])) },
  ], Object.assign(chartBase(), {
    x: 0.7, y: 1.68, w: 4.7, h: 3.1, barDir: "bar", barGrouping: "stacked", catAxisOrientation: "maxMin",
    chartColors: [HEX.accent1, HEX.accent2], showTitle: true, title: "F1 macro en prueba (n = 82,332)",
    showValue: true, dataLabelFormatCode: "0.000;;;", dataLabelPosition: "inEnd", dataLabelFontSize: 7,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, showLegend: false, barGapWidthPct: 35, catAxisLabelFontSize: 8,
  }));
  card(s, 5.7, 1.6, 3.7, 3.25);
  s.addChart(pres.charts.SCATTER, [
    { name: "FPR", values: ROC.x },
    { name: "Gradient Boosting · 0.983", values: ROC.gb },
    { name: "Logística · 0.969", values: ROC.logreg },
    { name: "Naive Bayes · 0.879", values: ROC.gnb },
    { name: "Dummy · 0.500", values: ROC.dummy },
  ], Object.assign(chartBase(), {
    x: 5.8, y: 1.68, w: 3.5, h: 3.1, chartColors: [HEX.accent1, HEX.accent5, HEX.accent6, "A39FB8"],
    lineSize: 2, lineDataSymbol: "none", showTitle: true, title: "Curva ROC en prueba (AUC)",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, catAxisMinVal: 0, catAxisMaxVal: 1, catAxisMajorUnit: 0.25,
    showLegend: true, legendPos: "b", legendFontSize: 7, legendColor: HEX.dk1,
    showValAxisTitle: true, valAxisTitle: "recall (TPR)", showCatAxisTitle: true, catAxisTitle: "falsas alarmas (FPR)",
    valAxisTitleFontSize: 8, catAxisTitleFontSize: 8, valAxisTitleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", valAxisTitleColor: HEX.dk2, catAxisTitleColor: HEX.dk2,
    catAxisLabelFontSize: 8,
  }));
  txt(s, "Umbral elegido en validación para cada modelo. AP en validación cruzada: 0.9926–0.9969 en todos salvo Naive Bayes.",
    { x: 0.6, y: 4.92, w: 8.8, h: 0.22, fontFace: MONO, fontSize: 7.5, color: MUTED });
  s.addNotes(`[VALENTINA · 5:00–6:15]
Estos son los 15 modelos en la prueba oficial, cada uno con el umbral que eligió en validación.
Lo primero: casi todos ordenan muy bien. En validación cruzada, todos salvo Naive Bayes quedan entre 0.993 y 0.997 de AP. En prueba, los ensambles de árboles y el boosting quedan arriba, con F1 macro alrededor de 0.87; los lineales, alrededor de 0.81; Naive Bayes cae porque supone independencia entre variables muy correlacionadas; y el baseline, 0.36.
A la derecha, la curva ROC: el campeón (rosa) tiene AUC 0.983; la logística 0.969; Naive Bayes 0.879; el baseline es la diagonal.
Métricas completas de los 15 modelos —accuracy, precisión, recall, F1 macro y ponderado, AUC— en la tabla 4 del reporte.`);
}

// ================================================================ 8. Campeón
{
  const s = pres.addSlide({ masterName: "CONTENT_VAL" });
  tag(s, "// campeón");
  title(s, "Gradient ", "Boosting", " en prueba");
  const metrics = [["0.8725", "accuracy"], ["0.8185", "precisión (ataque)"], ["0.9873", "recall (ataque)"],
    ["0.8663", "F1 macro"], ["0.9829", "ROC-AUC"]];
  metrics.forEach(([v, l], i) => stat(s, 0.6 + i * 1.8, 1.6, 1.6, 1.05, v, l, i % 2 ? BLUE : PINK, 22));

  card(s, 0.6, 2.95, 4.5, 2.05);
  cardLabel(s, "// matriz normalizada", 0.75, 2.95);
  txt(s, "pred. normal", { x: 1.55, y: 3.2, w: 1.6, h: 0.22, fontFace: MONO, fontSize: 8, color: MUTED, align: "center" });
  txt(s, "pred. ataque", { x: 3.25, y: 3.2, w: 1.6, h: 0.22, fontFace: MONO, fontSize: 8, color: MUTED, align: "center" });
  const cm = [["73.2 %", "27,076", PERI], ["26.8 %", "9,924", WHITE], ["1.3 %", "576", WHITE], ["98.7 %", "44,756", PINK]];
  ["real normal", "real ataque"].forEach((r, i) =>
    txt(s, r, { x: 0.7, y: 3.47 + i * 0.75, w: 0.8, h: 0.65, fontFace: MONO, fontSize: 8, color: MUTED, valign: "middle" }));
  cm.forEach(([p, cnt, fill], i) => {
    const r = Math.floor(i / 2), c = i % 2, x = 1.55 + c * 1.7, y = 3.45 + r * 0.75;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 1.6, h: 0.68, rectRadius: 0.1, fill: { color: fill },
      line: { color: INK, width: 0.75 }, objectName: id("cm") });
    txt(s, [{ text: p, options: { fontFace: THEME.headFontFace, bold: true, fontSize: 17, breakLine: true } },
      { text: cnt, options: { fontFace: MONO, fontSize: 8, color: MUTED } }],
      { x, y: y + 0.06, w: 1.6, h: 0.58, align: "center", valign: "middle" });
  });

  card(s, 5.3, 2.95, 4.1, 2.05, { fill: LIGHT });
  cardLabel(s, "// por qué ganó", 5.45, 2.95);
  txt(s, [
    { text: "Cuatro modelos empataron en AP de validación (diferencia ≤ 0.001): HistGB, Random Forest, Extra Trees y Gradient Boosting.", options: { breakLine: true } },
    { text: "La regla fijada de antemano eligió el más rápido: 2.97 ms por 1,000 registros y 0.14 MB.", options: { breakLine: true } },
    { text: "Random Forest tuvo mejor AP en prueba (0.9883), pero no cambiamos: elegir con la prueba sería fuga.", options: { bold: true } },
  ], { x: 5.5, y: 3.2, w: 3.75, h: 1.7, fontSize: 11, paraSpaceAfter: 5 });
  s.addNotes(`[VALENTINA · 6:15–7:15]
El campeón es Gradient Boosting, con umbral 0.498. En la prueba oficial: accuracy 0.87, precisión 0.82, recall de ataque 0.987, F1 macro 0.866 y AUC 0.983.
La matriz normalizada lo explica: detecta el 98.7 % de los ataques —solo 576 se escapan de 45 mil— pero marca como ataque el 26.8 % del tráfico normal. El error dominante es la falsa alarma.
¿Por qué este modelo? Cuatro empataron en validación por menos de una milésima de AP, y la regla que fijamos antes de ver resultados elige el más rápido al predecir.
Random Forest sacó un AP un poco mejor en prueba, pero no cambiamos el campeón: hacerlo sería usar la prueba para decidir, y dejaría de ser una estimación independiente.
Isaac sigue con la comparación entre entrenamiento y prueba.`);
}

// ================================================================ 9. Entrenamiento vs prueba
{
  const s = pres.addSlide({ masterName: "CONTENT_ISAAC" });
  tag(s, "// entrenamiento vs prueba");
  title(s, "Del entrenamiento a la ", "prueba", "", BLUE);
  card(s, 0.6, 1.6, 5.6, 3.4);
  const labs = ["Grad. Boosting", "LightGBM", "XGBoost", "HistGB", "Random Forest", "Dummy"];
  s.addChart(pres.charts.BAR, [
    { name: "Entrenamiento", labels: labs, values: [0.9488, 0.9778, 0.9738, 0.9847, 0.9830, 0.4050] },
    { name: "Validación", labels: labs, values: [0.9432, 0.9506, 0.9493, 0.9488, 0.9471, 0.4050] },
    { name: "Prueba", labels: labs, values: [0.8663, 0.8687, 0.8696, 0.8581, 0.8677, 0.3551] },
  ], Object.assign(chartBase(), {
    x: 0.7, y: 1.68, w: 5.4, h: 3.25, barDir: "col", barGrouping: "clustered",
    chartColors: [HEX.accent2, HEX.accent5, HEX.accent1], showTitle: true, title: "F1 macro por conjunto",
    showValue: true, dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", dataLabelFontSize: 6,
    valAxisMinVal: 0, valAxisMaxVal: 1.1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "b",
    legendFontSize: 8, legendColor: HEX.dk1, barGapWidthPct: 50, catAxisLabelFontSize: 8,
  }));
  stat(s, 6.4, 1.6, 3.0, 1.55, "26.8 %", "falsas alarmas en prueba (10.4 % en validación): la prueba trae otro tráfico normal y 55.1 % de ataques, no 68.1 %.", PINK, 26);
  card(s, 6.4, 3.35, 3.0, 1.65, { fill: YELLOW, shadow: true });
  txt(s, [
    { text: "Sensibilidad. ", options: { bold: true } },
    { text: "8,541 filas de prueba (10.4 %) repiten los 42 predictores de una de entrenamiento. Sin ellas: F1 macro 0.8611 (vs 0.8663)." },
  ], { x: 6.55, y: 3.45, w: 2.7, h: 1.45, fontSize: 11, valign: "middle" });
  s.addNotes(`[ISAAC · 7:15–8:15]
Aquí está la tabla de entrenamiento contra prueba que pide el análisis. "Entrenamiento" es resustitución: el modelo evaluado sobre sus propios datos de ajuste.
Los ensambles más flexibles casi memorizan (0.98 en entrenamiento). El campeón es más modesto: 0.949 en entrenamiento, 0.943 en validación —casi no sobreajusta— y 0.866 en prueba.
Esa caída de validación a prueba no es solo sobreajuste: le pasa a todos los modelos, incluido el baseline. La prueba tiene otra mezcla de clases y otro tráfico normal; las falsas alarmas del campeón pasan de 10 % a 27 %.
Además, 10 % de las filas de prueba repiten exactamente predictores de entrenamiento. Al quitarlas, el F1 macro baja apenas de 0.866 a 0.861: la cifra oficial está poco inflada.
Las métricas completas de entrenamiento y prueba de los 15 modelos están en results/metrics_final.csv.`);
}

// ================================================================ 10. Hallazgos
{
  const s = pres.addSlide({ masterName: "CONTENT_ISAAC" });
  tag(s, "// hallazgos");
  title(s, "Umbral, variables y ", "familias");
  const cols = [
    ["desbalance", "+3 pp", "de especificidad con pesos de clase en LightGBM (0.916 → 0.946); el recall baja de 0.977 a 0.957.",
      "El AP no cambia: corregir el desbalance equivale a mover el umbral.", PINK],
    ["variables", "sttl", "domina: permutarla baja el AP 0.0999; la siguiente, smean, solo 0.0042.",
      "Con 20 de 42 variables el AP baja apenas 0.0003.", BLUE],
    ["familias", "91.5 %", "de recall en Fuzzers, la familia más difícil de detectar como ataque.",
      "Multiclase (10 clases): F1 macro 0.535; Analysis, Backdoor y DoS se confunden.", PINK],
  ];
  cols.forEach(([lab, big, body, foot, col], i) => {
    const x = 0.6 + i * 3.0;
    card(s, x, 1.75, 2.8, 3.25, { shadow: i === 0 });
    cardLabel(s, lab, x + 0.15, 1.75);
    txt(s, big, { x: x + 0.2, y: 1.98, w: 2.4, h: 0.65, fontFace: THEME.headFontFace, bold: true, fontSize: 34, color: col, valign: "middle" });
    txt(s, body, { x: x + 0.2, y: 2.72, w: 2.4, h: 1.15, fontSize: 12 });
    txt(s, foot, { x: x + 0.2, y: 3.95, w: 2.4, h: 0.9, fontSize: 11, color: MUTED });
  });
  s.addNotes(`[ISAAC · 8:15–9:00]
Tres hallazgos para responder la pregunta.
Desbalance: con pesos de clase, LightGBM gana 3 puntos de especificidad y pierde 2 de recall, pero el AP no se mueve. Corregir el desbalance no mejora el modelo, solo desplaza el punto de operación, igual que mover el umbral.
Variables: sttl, el TTL de origen, domina por mucho la importancia por permutación. Es un artefacto del laboratorio y podría no servir en otra red. Con 20 variables se conserva casi todo el desempeño, coherente con la redundancia que vimos.
Familias: la más difícil es Fuzzers. Y si en vez de "ataque sí/no" intentamos nombrar la familia, el F1 macro cae a 0.535: es un problema mucho más difícil.
Valentina cierra.`);
}

// ================================================================ 11. Cierre
{
  const s = pres.addSlide({ masterName: "HERO" });
  tag(s, "// en resumen", 0.6, 0.6);
  s.addText([
    { text: "Elegir el umbral importa más que elegir el " },
    { text: "modelo", options: { fontFace: SCRIPT, bold: false, color: PINK, outline: { size: 0.75, color: INK } } },
  ], { placeholder: "title" });
  const concl = [
    ["Resultado", "Gradient Boosting: recall 98.7 %, F1 macro 0.866 y AUC 0.983 en la prueba oficial."],
    ["Limitaciones", "Datos de 2015 y ataques sintéticos; las falsas alarmas suben de 10 % a 27 % fuera de validación."],
    ["Trabajo futuro", "Calibrar y fijar el umbral con costos reales; validar en otro dataset (CIC-IDS2017); probar SMOTENC."],
  ];
  concl.forEach(([h, b], i) => {
    const y = 0.75 + i * 1.3;
    card(s, 6.0, y, 3.4, 1.1, { shadow: i === 0 });
    txt(s, String(i + 1), { x: 6.12, y: y + 0.1, w: 0.45, h: 0.55, fontFace: SCRIPT, fontSize: 26, color: PINK, outline: { size: 0.75, color: INK }, valign: "middle" });
    txt(s, h, { x: 6.6, y: y + 0.1, w: 2.65, h: 0.28, fontSize: 13, bold: true });
    txt(s, b, { x: 6.6, y: y + 0.4, w: 2.65, h: 0.65, fontSize: 10, color: MUTED });
  });
  pill(s, "¿Preguntas? →", 0.6, 3.55, 2.2, 0.42, PINK, 12);
  txt(s, "Moustafa, N. y Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems. MilCIS, IEEE. doi:10.1109/MilCIS.2015.7348942\nCódigo: proyecto_final.py · Reporte: reports/reporte_tecnico.pdf",
    { x: 0.6, y: 4.7, w: 8.8, h: 0.5, fontFace: MONO, fontSize: 8, color: MUTED });
  s.addNotes(`[VALENTINA · 9:00–10:00]
Para cerrar, la respuesta a nuestra pregunta: los mejores modelos son casi indistinguibles en su capacidad de ordenar; lo que cambia el resultado es el umbral, es decir, cuántas falsas alarmas aceptamos a cambio de detectar más ataques.
Nuestro campeón, Gradient Boosting, detecta el 98.7 % de los ataques en la prueba oficial.
Las limitaciones: son datos de laboratorio de 2015, y el umbral elegido en validación no se traslada bien a la prueba, donde las falsas alarmas suben a 27 %.
Como trabajo futuro: calibrar las probabilidades y fijar el umbral con una matriz de costos, y probarlo en otro dataset.
Gracias. ¿Preguntas?`);
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("OK", OUT);
})();
