// Render spec.json (from build_report.py) into an academic-style .docx.
//   node render_report.js <spec.json> <out.docx>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  AlignmentType, HeadingLevel, LevelFormat, Header, Footer, PageNumber, ImageRun, TableOfContents, PageBreak,
  VerticalAlign,
} = require("docx");

const [specPath, outPath] = process.argv.slice(2);
const spec = JSON.parse(fs.readFileSync(specPath, "utf8"));

const BODY = "Cambria", SANS = "Calibri";
const NAVY = "1F3864", INK = "222222", GREY = "6B6B6B", RULE = "1F3864", HAIR = "D9DDE3", HEAD_BG = "EEF2F7";
const W = 9746; // A4 text width at 0.75" margins (DXA)

// ---- number tables and figures, then resolve {ref:id}
const num = {};
let nt = 0, nf = 0;
for (const b of spec) {
  if (b.t === "table") num[b.id] = `Table ${++nt}`;
  if (b.t === "img") num[b.id] = `Figure ${++nf}`;
}
const resolve = (s) => String(s).replace(/\{ref:([^}]+)\}/g, (_, id) => num[id] || "?");

// ---- inline markup: **bold**, *italic*
function runs(text, o = {}) {
  const out = [];
  resolve(text).split(/(\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/).forEach((s) => {
    if (!s) return;
    if (s.startsWith("**")) out.push(new TextRun({ ...o, text: s.slice(2, -2), bold: true }));
    else if (s.startsWith("*") && s.length > 2) out.push(new TextRun({ ...o, text: s.slice(1, -1), italics: true }));
    else out.push(new TextRun({ ...o, text: s }));
  });
  return out;
}
const body = (text, extra = {}) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 120, line: 276 }, ...extra,
  children: runs(text, { font: BODY, size: 22, color: INK }),
});

// ---- tables: caption above, horizontal rules only (booktabs style)
function table(b) {
  const n = b.head.length;
  const widths = b.widths || Array(n).fill(Math.floor(W / n));
  const bold = new Set((b.bold || []).map(([r, c]) => `${r},${c}`));
  const muted = new Set(b.muted || []);
  const leftCols = new Set([0]);
  if (b.head[1] === "Type") leftCols.add(1);
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const line = (size, color) => ({ style: BorderStyle.SINGLE, size, color });
  const last = b.rows.length - 1;

  const mk = (txt, ci, ri, isHead) => {
    const center = b.align === "num" && !leftCols.has(ci);
    return new TableCell({
      width: { size: widths[ci], type: WidthType.DXA },
      verticalAlign: VerticalAlign.CENTER,
      shading: isHead ? { type: ShadingType.CLEAR, color: "auto", fill: HEAD_BG } : undefined,
      borders: {
        left: none, right: none,
        top: isHead ? line(12, RULE) : (ri === 0 ? line(6, RULE) : line(2, HAIR)),
        bottom: isHead ? line(6, RULE) : (ri === last ? line(12, RULE) : line(2, HAIR)),
      },
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new Paragraph({
        keepNext: isHead || ri < last,  // keep the whole table on one page
        alignment: center ? AlignmentType.CENTER : AlignmentType.LEFT,
        children: runs(txt, {
          font: SANS, size: 19, color: isHead ? NAVY : (muted.has(ri) ? GREY : INK),
          bold: isHead || bold.has(`${ri},${ci}`), italics: !isHead && muted.has(ri),
        }),
      })],
    });
  };
  const cap = new Paragraph({
    keepNext: true, spacing: { before: 200, after: 80 },
    children: [new TextRun({ text: `${num[b.id]}. `, bold: true, font: SANS, size: 19, color: NAVY }),
               ...runs(b.caption, { font: SANS, size: 19, color: "444444" })],
  });
  const rows = [new TableRow({ tableHeader: true, children: b.head.map((h, i) => mk(h, i, -1, true)) })];
  b.rows.forEach((r, ri) => rows.push(new TableRow({ cantSplit: true, children: r.map((t, ci) => mk(t, ci, ri, false)) })));
  return [cap, new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths, rows }),
          new Paragraph({ spacing: { after: 160 }, children: [] })];
}

function image(b) {
  const buf = fs.readFileSync(b.path);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  let wpx = Math.round(b.w_in * 96), hpx = Math.round(wpx * h / w);
  const maxH = 8.3 * 96;
  if (hpx > maxH) { wpx = Math.round(wpx * maxH / hpx); hpx = Math.round(maxH); }
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 60 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: wpx, height: hpx },
        altText: { title: resolve(b.caption), description: resolve(b.caption), name: path.basename(b.path) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 220 }, indent: { left: 400, right: 400 },
      children: [new TextRun({ text: `${num[b.id]}. `, bold: true, font: SANS, size: 19, color: NAVY }),
                 ...runs(b.caption, { font: SANS, size: 19, color: "444444" })] }),
  ];
}

function cover(b) {
  const sp = (after) => new Paragraph({ spacing: { after }, children: [] });
  const lineField = (label) => new Paragraph({ spacing: { after: 160 }, children: [
    new TextRun({ text: `${label}  `, font: SANS, size: 22, color: GREY }),
    new TextRun({ text: "_______________________________________", font: SANS, size: 22, color: "AAAAAA" })] });
  return [
    sp(1800),
    new Paragraph({ spacing: { after: 100 }, children: [new TextRun({ text: b.course.toUpperCase(), font: SANS, size: 20, color: GREY, characterSpacing: 40 })] }),
    new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: b.title, font: SANS, size: 52, bold: true, color: NAVY })] }),
    new Paragraph({ spacing: { after: 300 }, border: { bottom: { style: BorderStyle.SINGLE, size: 12, color: NAVY, space: 12 } },
      children: [new TextRun({ text: b.subtitle, font: SANS, size: 28, color: "404040" })] }),
    sp(200),
    new Paragraph({ spacing: { after: 100 }, children: [new TextRun({ text: "Abstract", font: SANS, size: 22, bold: true, color: NAVY })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 600, line: 276 },
      children: runs(b.abstract, { font: BODY, size: 21, color: INK }) }),
    lineField("Submitted by:"),
    lineField("Submitted to:"),
    new Paragraph({ spacing: { before: 200 }, children: [new TextRun({ text: b.date, font: SANS, size: 22, color: GREY })] }),
    new Paragraph({ children: [new PageBreak()] }),
  ];
}

const children = [];
spec.forEach((b, idx) => {
  const nextIsImg = spec[idx + 1] && spec[idx + 1].t === "img";
  switch (b.t) {
    case "cover": children.push(...cover(b)); break;
    case "toc":
      children.push(new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: "Contents", font: SANS, size: 32, bold: true, color: NAVY })] }));
      children.push(new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }));
      break;
    case "pagebreak": children.push(new Paragraph({ children: [new PageBreak()] })); break;
    case "h1": children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(resolve(b.text))] })); break;
    case "h2": children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(resolve(b.text))] })); break;
    case "p": children.push(body(b.text, { keepNext: nextIsImg })); break;
    case "equation":
      children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 160 },
        children: [new TextRun({ text: b.text, font: "Cambria Math", size: 24, italics: true, color: INK })] }));
      break;
    case "bullets":
      b.items.forEach((it) => children.push(new Paragraph({ numbering: { reference: "bul", level: 0 },
        alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 276 },
        children: runs(it, { font: BODY, size: 22, color: INK }) })));
      children.push(new Paragraph({ spacing: { after: 60 }, children: [] }));
      break;
    case "callout":
      children.push(new Paragraph({ shading: { type: ShadingType.CLEAR, color: "auto", fill: "EEF4FB" },
        border: { left: { style: BorderStyle.SINGLE, size: 36, color: NAVY, space: 10 } },
        indent: { left: 200, right: 120 }, spacing: { before: 120, after: 0 }, keepNext: true,
        children: [new TextRun({ text: resolve(b.title), font: SANS, size: 24, bold: true, color: NAVY })] }));
      children.push(new Paragraph({ shading: { type: ShadingType.CLEAR, color: "auto", fill: "EEF4FB" },
        border: { left: { style: BorderStyle.SINGLE, size: 36, color: NAVY, space: 10 } },
        indent: { left: 200, right: 120 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 200, line: 276 },
        children: runs(b.text, { font: BODY, size: 22, color: INK }) }));
      break;
    case "table": children.push(...table(b)); break;
    case "img": children.push(...image(b)); break;
    case "refs":
      children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("References")] }));
      b.items.forEach((r) => children.push(new Paragraph({ indent: { left: 400, hanging: 400 }, spacing: { after: 90 },
        children: runs(r, { font: BODY, size: 20, color: INK }) })));
      break;
  }
});

const hdr = new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
  border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: HAIR, space: 4 } },
  children: [new TextRun({ text: "Underwater Image Restoration  ·  Course Project Report", font: SANS, size: 17, color: GREY })] })] });
const ftr = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
  new TextRun({ children: [PageNumber.CURRENT], font: SANS, size: 18, color: GREY })] })] });
const empty = new Header({ children: [new Paragraph({ children: [] })] });
const emptyF = new Footer({ children: [new Paragraph({ children: [] })] });

const doc = new Document({
  creator: "Course project", title: "Underwater Image Restoration with Deep Generative Models",
  styles: {
    default: { document: { run: { font: BODY, size: 22, color: INK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: SANS, size: 32, bold: true, color: NAVY },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, keepLines: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: SANS, size: 25, bold: true, color: "2E4A7D" },
        paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, keepLines: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 400, hanging: 260 } },
    run: { color: NAVY } } }] }] },
  sections: [{
    properties: { titlePage: true,
      page: { size: { width: 11906, height: 16838 }, margin: { top: 1200, bottom: 1080, left: 1080, right: 1080 } } },
    headers: { default: hdr, first: empty },
    footers: { default: ftr, first: emptyF },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(outPath, buf); console.log("written", outPath, `(${nt} tables, ${nf} figures)`); });
