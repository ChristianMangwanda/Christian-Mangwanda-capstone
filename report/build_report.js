const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  WidthType, AlignmentType, BorderStyle, ShadingType, HeadingLevel,
} = require("docx");

const ROOT = "/Users/christianmangwanda/Desktop/Capstone /report";
const FONT = "Calibri";
const MARGIN = 1152; // 0.8 in
const CONTENT = 12240 - 2 * MARGIN;

// ---------- helpers
const runs = (parts, base = {}) =>
  (Array.isArray(parts) ? parts : [parts]).map((p) =>
    typeof p === "string" ? new TextRun({ text: p, ...base }) : new TextRun({ ...base, ...p }));
const P = (parts, opts = {}) => new Paragraph({ children: runs(parts), spacing: { after: 120, line: 264 }, ...opts });
const H = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });

function figure(file, widthIn, caption) {
  const data = fs.readFileSync(path.join(ROOT, "figures", file));
  const w = data.readUInt32BE(16), h = data.readUInt32BE(20);
  const wpx = widthIn * 96;
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data, transformation: { width: wpx, height: (wpx * h) / w },
        altText: { title: file, name: file, description: caption.map((c) => (typeof c === "string" ? c : c.text)).join("") } })],
    }),
    new Paragraph({ spacing: { after: 180 }, children: runs(caption, { size: 18, color: "52514E" }) }),
  ];
}

// ---------- summary table
const line = { style: BorderStyle.SINGLE, size: 4, color: "C9C8C3" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const TW = [3000, 4636, 2300];
const tw = TW.reduce((a, b) => a + b, 0);
const cell = (text, j, { bold = false, fill, span } = {}) => new TableCell({
  columnSpan: span,
  width: { size: span ? tw : TW[j], type: WidthType.DXA },
  borders: { top: none, left: none, right: none, bottom: line },
  shading: fill ? { fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
  margins: { top: 12, bottom: 12, left: 100, right: 100 },
  children: [new Paragraph({ alignment: j === 2 && !span ? AlignmentType.RIGHT : AlignmentType.LEFT,
    children: runs(text, { size: 20, bold }) })],
});
const row = (a, b, c, bold = false) => new TableRow({ cantSplit: true, children: [cell(a, 0, { bold }), cell(b, 1, { bold }), cell(c, 2, { bold })] });
const group = (text) => new TableRow({ cantSplit: true, children: [cell(text, 0, { bold: true, fill: "EEF2F7", span: 3 })] });
const header = new TableRow({ tableHeader: true, cantSplit: true, children: [
  cell("Step", 0, { bold: true }), cell("What changed", 1, { bold: true }), cell("Test macro AUC", 2, { bold: true })] });

const summary = new Table({
  width: { size: tw, type: WidthType.DXA },
  columnWidths: TW,
  alignment: AlignmentType.CENTER,
  rows: [
    header,
    group("From-scratch CNN"),
    row("Baseline", "Five-block CNN, standard augmentation", "0.878 *"),
    row("Ablation", "Strong augmentation (tied best of 12 single changes)", "0.892 *"),
    row("Filters, longer training", "3 × 3 kept; up to 150 epochs", "0.915 *"),
    row("Architecture, five folds", "Uniform 3 × 3 filters, growing channels", "0.882"),
    row("Tuned CNN", "+ strong augmentation", "0.899"),
    row("Add-ons trained jointly", "DKA and/or mHC trained with the CNN from scratch", "0.884–0.894"),
    row("Fine-tuning control", "Saved CNN fine-tuned further, no add-ons", "0.904"),
    row("Best CNN", "DKA + mHC fine-tuned onto the saved CNN", "0.910", true),
    group("Pretrained ResNet50"),
    row("As it is", "ImageNet weights, all layers trained", "0.919"),
    row("Tuning round 1", "Stem and layer 1 frozen", "0.919"),
    row("Tuned ResNet50 (final model)", "+ strong augmentation", "0.924", true),
    row("Larger images (not chosen)", "384-pixel input; lower validation score", "0.926"),
    row("DKA fine-tuned", "Added to the tuned ResNet50", "0.926"),
    row("mHC fine-tuned", "Added to the tuned ResNet50", "0.911"),
    row("DKA + mHC fine-tuned", "Added to the tuned ResNet50", "0.919"),
    row("Fine-tuning control", "Same extra fine-tuning, no add-ons", "0.929"),
    row("Add-on tuning, two rounds", "Five further add-on versions", "0.909–0.924"),
  ],
});

// ---------- content
const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Multi-Label Retinal Disease Classification")] }),
  P([{ text: "Christian Mangwanda · Capstone project", color: "52514E" }], { spacing: { after: 200 } }),

  H("Project idea"),
  P("The aim of the project was a model that reads a retinal fundus photograph and flags five conditions at once. Because one image can show more than one condition, this is a multi-label task: the model gives a separate probability for each label instead of choosing a single class. A second aim was to test whether two recently published architecture ideas, the Dual-Kernel Adapter (DKA) and Manifold-Constrained Hyper-Connections (mHC), improve such a model."),
  P("The work was carried out in two stages. The first built a small convolutional neural network (CNN) from scratch and tuned it step by step, which showed how each training choice moves the result before working with a large pretrained network. The second moved to ResNet50, a much larger pretrained network, tuned it the same way, and tested DKA and mHC on both."),
  P("Every model was judged by its test macro AUC: the average of the five per-label AUCs, computed on images the model never saw during training or model selection. Each condition counts equally; 0.5 is chance and 1.0 is perfect."),

  H("Data"),
  P("The images come from MuReD, the Multi-Label Retinal Diseases dataset (Rodríguez et al., 2022; Mendeley Data, DOI 10.17632/pc4mb3h8hz.1). MuReD combines three public collections, ARIA, STARE and the training set of RFMiD, into 2,451 images, and its authors’ cleaning process keeps 2,208 images labeled with 20 conditions. This project kept the 1,489 images (1,230 from RFMiD, 150 from STARE, 109 from ARIA) that carry at least one of five target labels: diabetic retinopathy (DR, 495 images), normal (493), optic disc cupping (ODC, 263), media haze (MH, 169) and drusen (DN, 162)."),
  P("The images were split once into five fixed folds used by every model. Each fold has 1,044 training, 147 validation and 298 test images (148 and 297 in the fifth fold), every image is a test image exactly once, and images from the same ARIA patient always stay in the same split. Validation images were used for every choice, such as which epoch to keep; test images were used only to report scores. All images are 224 × 224 pixels."),

  H("Models"),
  P("The from-scratch CNN has five convolutional blocks. Each block applies two 3 × 3 convolutions, each followed by batch normalization and a ReLU activation, and then halves the image size with max-pooling. The number of channels grows from 32 in the first block to 256 in the last. Pooling, dropout (0.3) and a classifier with one output per label follow. With 2.36 million weights it trains in minutes, so one setting at a time could be changed and measured. ResNet50 is a 50-layer residual network with 23.5 million weights, pretrained on the 1.2 million natural images of ImageNet. Its general visual features, such as edges, textures and shapes, were expected to carry over to fundus photographs, leaving the small dataset less to teach. DKA is a small adapter placed on the 14 × 14 feature map near the end of each network. It runs a very large (51 × 51) and a small (5 × 5) filter side by side and adds their output back to its input. Retinal findings range from tiny lesions to patterns spread across the whole fundus, and the idea was that the large filter captures this wider context while the small one keeps fine detail. mHC widens the single skip connection of a residual block into four parallel streams of the feature vector, mixed by a learned matrix whose rows and columns each sum to one so that training stays stable. Here it sits after pooling, where the richer flow of information was expected to help the classifier combine features. Both add-ons start as an exact identity, so inserting them changes nothing until they are trained (Figure 1)."),
  ...figure("fig1_architectures.png", 5.8, [{ text: "Figure 1. ", bold: true }, "The two networks and where DKA and mHC are inserted (ch = channels). Grey stages are frozen in the tuned ResNet50."]),

  H("Experiments"),
  P("Early CNN experiments were screened on the first fold before the strongest options ran on all five. The baseline CNN, trained with standard augmentation (random horizontal flips and rotations of up to 10°), reached a test macro AUC of 0.878 on the first fold. An ablation study followed: 12 versions of the CNN, each changing exactly one setting (depth, width, batch normalization, dropout, class weighting, augmentation strength or learning rate), were compared with the baseline, each trained with three seeds. Strong augmentation, which adds vertical flips, rotations of up to 30°, random crops and color changes, tied with removing class weighting for the best validation score and was carried forward (test 0.892). A wider network, no batch normalization, a higher learning rate or one block fewer all made it worse."),
  P("Next, training was lengthened (up to 150 epochs, stopping after 30 without improvement, instead of 100 and 15) and filter sizes of 3 × 3, 5 × 5, 7 × 7 and a 7 × 7 first layer were compared. The original 3 × 3 filters stayed best and, with the longer training, reached 0.915 on the first fold. Without augmentation the network memorized the training images, while an even stronger level distorted them too much to learn from. A sweep over filter-size and channel schedules confirmed uniform 3 × 3 filters with growing channels. On all five folds this design scored 0.882, and strong augmentation raised it to 0.899: the tuned CNN."),
  P("DKA and mHC were first trained together with the CNN from scratch; no combination beat the tuned CNN. A second approach trained and saved the tuned CNN first, inserted the add-ons, and fine-tuned for up to 40 more epochs, with a higher learning rate for the new add-ons than for the trained CNN. DKA and mHC together then reached 0.910, better than the tuned CNN they started from on four of the five folds and the best CNN in the project. A control fine-tuned the same way without add-ons stayed at 0.904, so the gain came from the add-ons, not the extra training."),
  P("ResNet50 used its own standard settings; only the folds and test images were shared with the CNN. Untuned, it reached 0.919, already above every CNN, although it memorized the training data, passing a training AUC of 0.99 within 8 to 11 epochs. Tuning again changed one thing at a time, each on all five folds and chosen by validation score. Freezing the first two stages (the stem and layer 1) won the first round, and adding strong augmentation in the second raised the test score to 0.924. Larger 384-pixel images scored slightly higher on test (0.926) but lower on validation, so they were not chosen; test scores were never used to make choices."),
  P("Finally, DKA and mHC were fine-tuned onto the tuned ResNet50 with the same two-stage method. A control with the same extra fine-tuning but no add-ons scored 0.929, higher than any add-on version, so the add-ons gave nothing beyond further training. Two more tuning rounds (freezing the whole ResNet50, a narrower mHC, a lower add-on learning rate, starting from ImageNet weights) often raised the validation score but not the test score. Only DKA alone edged above the plain tuned ResNet50 (0.926 against 0.924, better on two of five folds), and all eight add-on versions scored below the control (Figure 2)."),
  ...figure("fig2_progress.png", 5.2, [{ text: "Figure 2. ", bold: true }, "Test macro AUC at each milestone (mean of the five folds unless marked). * First fold only. † Fine-tuned from a retrained tuned CNN that scored 0.904 rather than 0.899 (run-to-run variation), so the add-ons’ own gain is 0.006."]),

  H("Results"),
  P("The final model is the tuned ResNet50 (first two stages frozen, strong augmentation), with a test macro AUC of 0.924 (standard deviation 0.010 across folds). The best CNN, with DKA and mHC added by fine-tuning, reaches 0.910 (0.014), and ResNet50 scores higher on four of the five folds. Table 1 lists every step."),
  new Paragraph({ keepNext: true, spacing: { before: 60, after: 80 }, children: runs([{ text: "Table 1. ", bold: true }, "Every step of the project and its test macro AUC (mean of the five folds; * first fold only, the ablation row averaging three seeds)."], { size: 18, color: "52514E" }) }),
  summary,
  P("Three conclusions follow. Moving to the pretrained ResNet50 mattered most: even untuned, it beat every CNN. For the CNN, strong augmentation was the largest single improvement to the chosen design (0.882 to 0.899). The effect of DKA and mHC depended on the network: a gain of 0.006 on the CNN, no reliable gain on ResNet50. Two limitations apply: outside the ablation each configuration ran with one seed (42), though three seeds of the baseline differed by about 0.04; and choices rested on about 147 validation images per fold, so several changes raised validation but not test. Gaps under about 0.01 are ties.", { spacing: { before: 200, after: 120, line: 264 } }),
];

const doc = new Document({
  creator: "Christian Mangwanda",
  title: "Multi-Label Retinal Disease Classification",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 36, bold: true, color: "0B0B0B" }, paragraph: { spacing: { before: 0, after: 60 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "1F3A5F" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(ROOT, "Capstone_Project_Report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
