import {
  classifyStudyProvenance,
  type LayerMetricsRecord,
  type LeaderboardDataset,
  type LeaderboardEntry,
  type LoadedStudyData,
  type StudySummary,
} from '../types/atlas';

export const SHARE_CARD_WIDTH = 2400;
export const SHARE_CARD_HEIGHT = 1350;
export const MAX_LEADERBOARD_ROWS = 10;

export const SHARE_CARD_PALETTE = {
  paper: '#F6F3ED',
  plate: '#FFFFFF',
  paperInset: '#F9F7F2',
  ink: '#161614',
  inkSecondary: '#44403C',
  inkMuted: '#6F6A62',
  rule: '#D8D1C4',
  ruleSoft: '#E8E2D7',
  ckaNavy: '#1D4E89',
  msaVermilion: '#B93824',
  msaRibbon: 'rgba(185, 56, 36, 0.14)',
  gapFill: 'rgba(185, 56, 36, 0.08)',
  verifiedGreen: '#1C6B48',
  verifiedTint: 'rgba(28, 107, 72, 0.10)',
  ckaTint: 'rgba(29, 78, 137, 0.10)',
  msaTint: 'rgba(185, 56, 36, 0.10)',
} as const;

const SERIF_FONT = 'Georgia, "Times New Roman", serif';
const MONO_FONT = '"SF Mono", Menlo, ui-monospace, SFMono-Regular, monospace';
const ATLAS_URL_LABEL = 'manifolddiff-atlas.sashwat2212.workers.dev';

export interface LayoutRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const STUDY_CARD_LAYOUT = {
  plate: { x: 48, y: 48, w: 2304, h: 1254 },
  mainPanel: { x: 96, y: 336, w: 1416, h: 772 },
  telemetryColumn: { x: 1560, y: 336, w: 744, h: 404 },
  sparklineBox: { x: 1560, y: 764, w: 744, h: 344 },
  leaderboardStrip: { x: 96, y: 1126, w: 2208, h: 86 },
} as const satisfies Record<string, LayoutRect>;

export const LEADERBOARD_CARD_LAYOUT = {
  plate: { x: 48, y: 48, w: 2304, h: 1254 },
  correlationBar: { x: 96, y: 292, w: 2208, h: 112 },
  tablePanel: { x: 96, y: 432, w: 1260, h: 770 },
  scatterPanel: { x: 1388, y: 432, w: 916, h: 770 },
} as const satisfies Record<string, LayoutRect>;

export interface ShareCardKpi {
  label: string;
  value: string;
  note: string;
  dotColor: string;
}

export interface StudyLeaderboardStrip {
  variantLabel: string;
  metaLabel: string;
  metrics: Array<{ label: string; value: string; tone: 'neutral' | 'warn' | 'ok' }>;
}

export interface StudyShareCardViewModel {
  versionLabel: string;
  masthead: string;
  title: string;
  subtitle: string;
  provenanceBadge: string;
  provenanceColor: string;
  description: string;
  kpis: ShareCardKpi[];
  peakGapLayerLabel: string;
  peakGapValueLabel: string;
  layerCountLabel: string;
  leaderboardStrip: StudyLeaderboardStrip | null;
  footerLeft: string;
  footerRight: string;
}

export interface LeaderboardCorrelationCard {
  label: string;
  value: string;
  sublabel: string;
  highlight: boolean;
}

export interface LeaderboardRowViewModel {
  variant: string;
  family: 'quantization' | 'lineage';
  bits: string;
  vram: string;
  ppl: string;
  gsm8k: string;
  cka: string;
  peakDsr: string;
  gap: string;
  meanCkaRaw: number;
  peakDsrRaw: number;
  gsm8kRaw: number | null;
}

export interface LeaderboardShareCardViewModel {
  versionLabel: string;
  masthead: string;
  title: string;
  subtitle: string;
  correlations: LeaderboardCorrelationCard[];
  scatterMode: 'gsm8k' | 'cka_vs_msa';
  rows: LeaderboardRowViewModel[];
  overflowCount: number;
  footerLeft: string;
  footerRight: string;
}

export interface PlotPoint {
  x: number;
  y: number;
}

export interface FallbackCurveGeometry {
  ckaPoints: PlotPoint[];
  msaPoints: PlotPoint[];
  ciPolygon: PlotPoint[];
  peakGapIndex: number;
  plotBox: LayoutRect;
}

function finiteOrNull(value: number | null | undefined): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function fmtFixed(value: number | null | undefined, digits: number, signed = false): string {
  const num = finiteOrNull(value);
  if (num === null) return '—';
  const prefix = signed && num >= 0 ? '+' : '';
  return `${prefix}${num.toFixed(digits)}`;
}

function fmtMetricWithDelta(
  value: number | null | undefined,
  delta: number | null | undefined,
  digits: number,
  suffix = '',
): string {
  const main = finiteOrNull(value);
  if (main === null) return '—';
  const mainStr = `${main.toFixed(digits)}${suffix}`;
  const d = finiteOrNull(delta);
  if (d === null) return mainStr;
  return `${mainStr} (${d >= 0 ? '+' : ''}${d.toFixed(digits)})`;
}

function truncateText(text: string, maxChars: number): string {
  const clean = text.replace(/\s+/g, ' ').trim();
  if (clean.length <= maxChars) return clean;
  return `${clean.slice(0, Math.max(0, maxChars - 1)).trimEnd()}…`;
}

function formatUtcDate(raw: string): string {
  if (!raw) return '—';
  const datePart = raw.slice(0, 10);
  return /^\d{4}-\d{2}-\d{2}$/.test(datePart) ? datePart : truncateText(raw, 20);
}

function formatProvenanceMeta(
  study: StudySummary,
  source: LoadedStudyData['source'] = 'atlas',
): { badge: string; color: string } {
  const kind = classifyStudyProvenance(study.study_id, source, study.provenance.device);
  if (kind === 'paper-repro') {
    return { badge: 'arXiv:2603.28764 Reproduction', color: SHARE_CARD_PALETTE.ckaNavy };
  }
  if (kind === 'cuda-verified') {
    return { badge: 'CUDA GPU Verified', color: SHARE_CARD_PALETTE.verifiedGreen };
  }
  if (kind === 'local-report') {
    return { badge: 'Local Browser RAM Report', color: SHARE_CARD_PALETTE.verifiedGreen };
  }
  return {
    badge: `Local Reference (${study.provenance.device || 'cpu'})`,
    color: SHARE_CARD_PALETTE.msaVermilion,
  };
}

function findPeakGapLayer(layers: readonly LayerMetricsRecord[]): {
  index: number;
  layer: LayerMetricsRecord | undefined;
} {
  if (layers.length === 0) return { index: 0, layer: undefined };
  let bestIdx = 0;
  let bestGap = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < layers.length; i += 1) {
    const gap = finiteOrNull(layers[i]?.divergence_gap) ?? Number.NEGATIVE_INFINITY;
    if (gap > bestGap) {
      bestGap = gap;
      bestIdx = i;
    }
  }
  return { index: bestIdx, layer: layers[bestIdx] };
}

export function formatStudyShareCardModel(
  study: StudySummary,
  leaderboardRow?: LeaderboardEntry,
  source: LoadedStudyData['source'] = 'atlas',
): StudyShareCardViewModel {
  const prov = formatProvenanceMeta(study, source);
  const summary = study.metrics_summary;
  const peakGap = findPeakGapLayer(study.layers);
  const peakGapVal = finiteOrNull(summary.max_divergence_gap) ?? 0;

  const kpis: ShareCardKpi[] = [
    {
      label: 'PEAK MSA DIST (d_SR)',
      value: fmtFixed(summary.max_msa_distance, 4),
      note: `mean ${fmtFixed(summary.mean_msa_distance, 4)} · intrinsic pullback`,
      dotColor: SHARE_CARD_PALETTE.msaVermilion,
    },
    {
      label: 'MEAN LINEAR CKA',
      value: fmtFixed(summary.mean_cka_linear, 4),
      note: 'extrinsic activation baseline',
      dotColor: SHARE_CARD_PALETTE.ckaNavy,
    },
    {
      label: 'MAX BLIND-SPOT GAP',
      value: fmtFixed(summary.max_divergence_gap, 4, true),
      note: 'max(Linear CKA − MSA Sim)',
      dotColor:
        peakGapVal > 0.2 ? SHARE_CARD_PALETTE.msaVermilion : SHARE_CARD_PALETTE.verifiedGreen,
    },
    {
      label: 'PULLBACK ENGINE',
      value: truncateText(`${study.provenance.engine} / ${study.provenance.ad_backend}`, 28),
      note: `ε=${fmtFixed(study.provenance.damping_eps, 5)} · k=${study.provenance.probe_count} probes · ${study.provenance.dtype.replace(/^torch\./, '')}`,
      dotColor: SHARE_CARD_PALETTE.verifiedGreen,
    },
  ];

  let leaderboardStrip: StudyLeaderboardStrip | null = null;
  if (leaderboardRow) {
    const pplDelta = finiteOrNull(leaderboardRow.ppl_delta);
    const gsmDelta = finiteOrNull(leaderboardRow.gsm8k_delta);
    const heDelta = finiteOrNull(leaderboardRow.humaneval_delta);
    leaderboardStrip = {
      variantLabel: `${leaderboardRow.variant} (${leaderboardRow.family})`,
      metaLabel: `${fmtFixed(leaderboardRow.bits, 1)} b · ${fmtFixed(leaderboardRow.vram_gb, 1)} GB VRAM · ${leaderboardRow.degenerate_layers} degen layers`,
      metrics: [
        {
          label: 'WIKITEXT-2 PPL',
          value: fmtMetricWithDelta(leaderboardRow.wikitext2_ppl, leaderboardRow.ppl_delta, 2),
          tone: pplDelta === null ? 'neutral' : pplDelta > 0.5 ? 'warn' : 'ok',
        },
        {
          label: 'GSM8K ACC',
          value: fmtMetricWithDelta(leaderboardRow.gsm8k_acc, leaderboardRow.gsm8k_delta, 1, '%'),
          tone: gsmDelta === null ? 'neutral' : gsmDelta < -2 ? 'warn' : 'ok',
        },
        {
          label: 'HUMANEVAL PASS@1',
          value: fmtMetricWithDelta(
            leaderboardRow.humaneval_pass1,
            leaderboardRow.humaneval_delta,
            1,
            '%',
          ),
          tone: heDelta === null ? 'neutral' : heDelta < -2 ? 'warn' : 'ok',
        },
      ],
    };
  }

  return {
    versionLabel: 'v0.3.0',
    masthead: 'MANIFOLDDIFF · MODEL GEOMETRY ATLAS',
    title: truncateText(study.title, 74),
    subtitle: truncateText(
      `${study.provenance.model_a_id} → ${study.provenance.model_b_id}  ·  ${summary.layer_count} layers  ·  N=${study.provenance.sample_count} samples`,
      110,
    ),
    provenanceBadge: prov.badge,
    provenanceColor: prov.color,
    description: truncateText(study.description, 155),
    kpis,
    peakGapLayerLabel: peakGap.layer?.layer_name ?? '—',
    peakGapValueLabel: fmtFixed(peakGap.layer?.divergence_gap ?? summary.max_divergence_gap, 4, true),
    layerCountLabel: `${study.layers.length} layers`,
    leaderboardStrip,
    footerLeft: `arXiv:2603.28764  ·  ${ATLAS_URL_LABEL}/?study=${study.study_id}`,
    footerRight: `Generated ${formatUtcDate(study.provenance.created_at_utc)}  ·  Apache-2.0  ·  Pure Canvas2D Plate`,
  };
}

export function buildFallbackCurvePoints(
  layers: readonly LayerMetricsRecord[],
  box: LayoutRect,
): FallbackCurveGeometry {
  const padL = 78;
  const padR = 36;
  const padT = 36;
  const padB = 64;
  const plotBox: LayoutRect = {
    x: box.x + padL,
    y: box.y + padT,
    w: Math.max(box.w - padL - padR, 40),
    h: Math.max(box.h - padT - padB, 40),
  };

  const n = layers.length;
  const clamp01 = (v: number) => Math.min(Math.max(v, 0), 1);
  const xFor = (idx: number) =>
    n <= 1 ? plotBox.x + plotBox.w / 2 : plotBox.x + (idx / (n - 1)) * plotBox.w;
  const yFor = (val: number) => plotBox.y + (1 - clamp01(val)) * plotBox.h;

  const ckaPoints: PlotPoint[] = [];
  const msaPoints: PlotPoint[] = [];
  const ciTop: PlotPoint[] = [];
  const ciBot: PlotPoint[] = [];

  for (let i = 0; i < n; i += 1) {
    const layer = layers[i]!;
    const cka = finiteOrNull(layer.cka_linear) ?? 0;
    const msaSim = finiteOrNull(layer.msa_similarity) ?? 0;
    const ciLow = finiteOrNull(layer.msa_ci_low) ?? 0;
    const ciHigh = finiteOrNull(layer.msa_ci_high) ?? 0;
    const x = xFor(i);

    ckaPoints.push({ x, y: yFor(cka) });
    msaPoints.push({ x, y: yFor(msaSim) });
    ciTop.push({ x, y: yFor(1 - ciLow) });
    ciBot.push({ x, y: yFor(1 - ciHigh) });
  }

  const peakGap = findPeakGapLayer(layers);
  return {
    ckaPoints,
    msaPoints,
    ciPolygon: [...ciTop, ...ciBot.reverse()],
    peakGapIndex: peakGap.index,
    plotBox,
  };
}

function formatCorrPair(pearson: number | null, spearman: number | null): string {
  const r = finiteOrNull(pearson);
  const rho = finiteOrNull(spearman);
  if (r === null && rho === null) return '—';
  const rText = r === null ? '—' : r.toFixed(2);
  const rhoText = rho === null ? '—' : rho.toFixed(2);
  return `r=${rText} · ρ=${rhoText}`;
}

export function formatLeaderboardShareCardModel(
  dataset: LeaderboardDataset,
): LeaderboardShareCardViewModel {
  const visible = dataset.entries.slice(0, MAX_LEADERBOARD_ROWS);
  const hasGsm8k = visible.some((e) => finiteOrNull(e.gsm8k_acc) !== null);
  const overflowCount = Math.max(0, dataset.entries.length - visible.length);

  const rows: LeaderboardRowViewModel[] = visible.map((entry) => ({
    variant: truncateText(entry.variant, 22),
    family: entry.family,
    bits: `${fmtFixed(entry.bits, 1)}b`,
    vram: `${fmtFixed(entry.vram_gb, 1)}G`,
    ppl: fmtMetricWithDelta(entry.wikitext2_ppl, entry.ppl_delta, 2),
    gsm8k: fmtMetricWithDelta(entry.gsm8k_acc, entry.gsm8k_delta, 1, '%'),
    cka: fmtFixed(entry.mean_cka, 3),
    peakDsr: fmtFixed(entry.peak_msa_distance, 3),
    gap: fmtFixed(entry.max_divergence_gap, 3, true),
    meanCkaRaw: finiteOrNull(entry.mean_cka) ?? 0,
    peakDsrRaw: finiteOrNull(entry.peak_msa_distance) ?? 0,
    gsm8kRaw: finiteOrNull(entry.gsm8k_acc),
  }));

  return {
    versionLabel: 'v0.3.0',
    masthead: 'MANIFOLDDIFF · QUANTIZATION GEOMETRY COLLAPSE LEADERBOARD',
    title: 'Quantization Geometry Collapse Leaderboard',
    subtitle: truncateText(
      `Anchor: ${dataset.anchor_model}  ·  ${dataset.gpu}  ·  ${dataset.entries.length} variants benchmarked`,
      115,
    ),
    correlations: [
      {
        label: 'PPL vs. GSM8K CORRELATION',
        value: formatCorrPair(
          dataset.correlations.ppl_vs_gsm8k_pearson,
          dataset.correlations.ppl_vs_gsm8k_spearman,
        ),
        sublabel: 'extrinsic perplexity baseline (quantization variants)',
        highlight: false,
      },
      {
        label: 'PEAK d_SR vs. GSM8K CORRELATION',
        value: formatCorrPair(
          dataset.correlations.d_sr_vs_gsm8k_pearson,
          dataset.correlations.d_sr_vs_gsm8k_spearman,
        ),
        sublabel: 'intrinsic Fisher-Rao pullback (quantization variants)',
        highlight: true,
      },
    ],
    scatterMode: hasGsm8k ? 'gsm8k' : 'cka_vs_msa',
    rows,
    overflowCount,
    footerLeft: `arXiv:2603.28764  ·  ${ATLAS_URL_LABEL}/?tab=leaderboard`,
    footerRight: `Generated ${formatUtcDate(dataset.generated_at_utc)}  ·  Schema v${dataset.schema_version}  ·  Apache-2.0`,
  };
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  rect: LayoutRect,
  radius: number,
): void {
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') {
    ctx.roundRect(rect.x, rect.y, rect.w, rect.h, radius);
  } else {
    ctx.rect(rect.x, rect.y, rect.w, rect.h);
  }
}

function drawLinePath(ctx: CanvasRenderingContext2D, points: readonly PlotPoint[]): void {
  if (points.length === 0) return;
  ctx.beginPath();
  ctx.moveTo(points[0]!.x, points[0]!.y);
  for (let i = 1; i < points.length; i += 1) {
    ctx.lineTo(points[i]!.x, points[i]!.y);
  }
}

function drawEditorialPlateFrame(ctx: CanvasRenderingContext2D, plate: LayoutRect): void {
  ctx.fillStyle = SHARE_CARD_PALETTE.paper;
  ctx.fillRect(0, 0, SHARE_CARD_WIDTH, SHARE_CARD_HEIGHT);

  // Subtle double-hairline editorial plate border
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(24, 24, SHARE_CARD_WIDTH - 48, SHARE_CARD_HEIGHT - 48);

  drawRoundedRect(ctx, plate, 8);
  ctx.fillStyle = SHARE_CARD_PALETTE.plate;
  ctx.fill();
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 2;
  ctx.stroke();
}

function drawFooter(ctx: CanvasRenderingContext2D, left: string, right: string): void {
  ctx.strokeStyle = SHARE_CARD_PALETTE.ruleSoft;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(96, 1230);
  ctx.lineTo(SHARE_CARD_WIDTH - 96, 1230);
  ctx.stroke();

  ctx.font = `500 20px ${MONO_FONT}`;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
  ctx.textAlign = 'left';
  ctx.fillText(left, 96, 1266);

  ctx.textAlign = 'right';
  ctx.fillText(right, SHARE_CARD_WIDTH - 96, 1266);
  ctx.textAlign = 'left';
}

function drawBadge(
  ctx: CanvasRenderingContext2D,
  text: string,
  rightEdgeX: number,
  topY: number,
  accentColor: string,
): void {
  ctx.font = `600 19px ${MONO_FONT}`;
  const metrics = ctx.measureText(text);
  const w = Math.max(metrics.width + 52, 160);
  const h = 44;
  const rect: LayoutRect = { x: rightEdgeX - w, y: topY, w, h };

  drawRoundedRect(ctx, rect, 22);
  ctx.fillStyle = SHARE_CARD_PALETTE.paperInset;
  ctx.fill();
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 1.75;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(rect.x + 22, rect.y + h / 2, 6, 0, Math.PI * 2);
  ctx.fillStyle = accentColor;
  ctx.fill();

  ctx.fillStyle = accentColor;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, rect.x + 36, rect.y + h / 2 + 1);
}

function drawDualCurveChart(
  ctx: CanvasRenderingContext2D,
  layers: readonly LayerMetricsRecord[],
  box: LayoutRect,
  options: { compact: boolean; title: string },
): void {
  const curve = buildFallbackCurvePoints(layers, {
    x: box.x,
    y: box.y + (options.compact ? 46 : 56),
    w: box.w,
    h: box.h - (options.compact ? 58 : 74),
  });
  const { plotBox } = curve;

  // Title + inline legend
  ctx.font = `600 ${options.compact ? 17 : 21}px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.ink;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillText(options.title, box.x + 24, box.y + (options.compact ? 26 : 30));

  const legendY = box.y + (options.compact ? 26 : 30);
  const rightX = box.x + box.w - 24;
  ctx.font = `500 ${options.compact ? 15 : 17}px ${MONO_FONT}`;
  ctx.textAlign = 'right';

  ctx.fillStyle = SHARE_CARD_PALETTE.msaVermilion;
  ctx.fillText('— MSA Sim (1 − d_SR)', rightX, legendY);
  ctx.fillStyle = SHARE_CARD_PALETTE.ckaNavy;
  ctx.fillText('— Linear CKA', rightX - (options.compact ? 205 : 230), legendY);
  ctx.textAlign = 'left';

  // Plot frame & horizontal gridlines
  ctx.fillStyle = SHARE_CARD_PALETTE.plate;
  ctx.fillRect(plotBox.x, plotBox.y, plotBox.w, plotBox.h);

  const ticks = [0, 0.25, 0.5, 0.75, 1];
  ctx.font = `500 ${options.compact ? 14 : 17}px ${MONO_FONT}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const t of ticks) {
    const y = plotBox.y + (1 - t) * plotBox.h;
    ctx.strokeStyle = t === 0 || t === 1 ? SHARE_CARD_PALETTE.rule : SHARE_CARD_PALETTE.ruleSoft;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(plotBox.x, y);
    ctx.lineTo(plotBox.x + plotBox.w, y);
    ctx.stroke();

    ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
    ctx.fillText(t.toFixed(2), plotBox.x - 12, y);
  }

  // Shaded blind-spot gap region between CKA and MSA similarity
  if (curve.ckaPoints.length >= 2 && curve.msaPoints.length === curve.ckaPoints.length) {
    ctx.beginPath();
    ctx.moveTo(curve.ckaPoints[0]!.x, curve.ckaPoints[0]!.y);
    for (let i = 1; i < curve.ckaPoints.length; i += 1) {
      ctx.lineTo(curve.ckaPoints[i]!.x, curve.ckaPoints[i]!.y);
    }
    for (let i = curve.msaPoints.length - 1; i >= 0; i -= 1) {
      ctx.lineTo(curve.msaPoints[i]!.x, curve.msaPoints[i]!.y);
    }
    ctx.closePath();
    ctx.fillStyle = SHARE_CARD_PALETTE.gapFill;
    ctx.fill();
  }

  // 95% CI ribbon around MSA similarity
  if (curve.ciPolygon.length >= 4) {
    ctx.beginPath();
    ctx.moveTo(curve.ciPolygon[0]!.x, curve.ciPolygon[0]!.y);
    for (let i = 1; i < curve.ciPolygon.length; i += 1) {
      ctx.lineTo(curve.ciPolygon[i]!.x, curve.ciPolygon[i]!.y);
    }
    ctx.closePath();
    ctx.fillStyle = SHARE_CARD_PALETTE.msaRibbon;
    ctx.fill();
  }

  // CKA line (Navy)
  ctx.strokeStyle = SHARE_CARD_PALETTE.ckaNavy;
  ctx.lineWidth = options.compact ? 3 : 4;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  drawLinePath(ctx, curve.ckaPoints);
  ctx.stroke();

  // MSA similarity line (Vermilion)
  ctx.strokeStyle = SHARE_CARD_PALETTE.msaVermilion;
  ctx.lineWidth = options.compact ? 3 : 4.5;
  drawLinePath(ctx, curve.msaPoints);
  ctx.stroke();

  // Peak blind-spot gap marker & callout
  const ckaPeak = curve.ckaPoints[curve.peakGapIndex];
  const msaPeak = curve.msaPoints[curve.peakGapIndex];
  const peakLayer = layers[curve.peakGapIndex];
  if (ckaPeak && msaPeak && peakLayer) {
    ctx.save();
    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = SHARE_CARD_PALETTE.msaVermilion;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ckaPeak.x, ckaPeak.y);
    ctx.lineTo(msaPeak.x, msaPeak.y);
    ctx.stroke();
    ctx.restore();

    for (const pt of [
      { point: ckaPeak, color: SHARE_CARD_PALETTE.ckaNavy },
      { point: msaPeak, color: SHARE_CARD_PALETTE.msaVermilion },
    ]) {
      ctx.beginPath();
      ctx.arc(pt.point.x, pt.point.y, options.compact ? 5.5 : 8, 0, Math.PI * 2);
      ctx.fillStyle = pt.color;
      ctx.fill();
      ctx.strokeStyle = SHARE_CARD_PALETTE.plate;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    if (!options.compact) {
      const gapStr = fmtFixed(peakLayer.divergence_gap, 3, true);
      const label = `Peak gap ${gapStr} (${peakLayer.layer_name})`;
      const alignRight = ckaPeak.x > plotBox.x + plotBox.w * 0.58;
      ctx.font = `600 18px ${MONO_FONT}`;
      ctx.textAlign = alignRight ? 'right' : 'left';
      ctx.fillStyle = SHARE_CARD_PALETTE.msaVermilion;
      ctx.fillText(
        label,
        ckaPeak.x + (alignRight ? -16 : 16),
        (ckaPeak.y + msaPeak.y) / 2,
      );
      ctx.textAlign = 'left';
    }
  }

  // Layer axis labels
  ctx.font = `500 ${options.compact ? 14 : 16}px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
  ctx.textBaseline = 'top';
  ctx.textAlign = 'center';
  const step = Math.max(1, Math.ceil(layers.length / (options.compact ? 5 : 8)));
  for (let i = 0; i < layers.length; i += step) {
    const pt = curve.ckaPoints[i];
    if (!pt) continue;
    ctx.fillText(`L${layers[i]!.layer_idx}`, pt.x, plotBox.y + plotBox.h + 12);
  }
  const lastIdx = layers.length - 1;
  if (lastIdx > 0 && lastIdx % step !== 0 && curve.ckaPoints[lastIdx]) {
    ctx.fillText(
      `L${layers[lastIdx]!.layer_idx}`,
      curve.ckaPoints[lastIdx]!.x,
      plotBox.y + plotBox.h + 12,
    );
  }
  ctx.textAlign = 'left';

  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(plotBox.x, plotBox.y, plotBox.w, plotBox.h);
}

function loadImageDataUrl(dataUrl: string | null): Promise<HTMLImageElement | null> {
  if (!dataUrl || !dataUrl.startsWith('data:image/')) {
    return Promise.resolve(null);
  }
  if (typeof Image === 'undefined') {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      resolve(w > 0 && h > 0 ? img : null);
    };
    img.onerror = () => resolve(null);
    img.src = dataUrl;
  });
}

function createPlateCanvas(): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } {
  const canvas = document.createElement('canvas');
  canvas.width = SHARE_CARD_WIDTH;
  canvas.height = SHARE_CARD_HEIGHT;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas2D context unavailable for editorial share card export.');
  }
  return { canvas, ctx };
}

function canvasToPngBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) {
        resolve(blob);
      } else {
        reject(new Error('Failed to encode editorial share card PNG blob.'));
      }
    }, 'image/png');
  });
}

export async function renderStudyShareCard(
  study: StudySummary,
  canvas3dDataUrl: string | null,
  leaderboardRow?: LeaderboardEntry,
  source: LoadedStudyData['source'] = 'atlas',
): Promise<Blob> {
  const model = formatStudyShareCardModel(study, leaderboardRow, source);
  const { canvas, ctx } = createPlateCanvas();
  const snapshot = await loadImageDataUrl(canvas3dDataUrl);

  drawEditorialPlateFrame(ctx, STUDY_CARD_LAYOUT.plate);

  // Header masthead
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
  ctx.font = `600 20px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
  ctx.fillText(model.masthead, 96, 92);

  // Version pill inline right of masthead
  const mastheadW = ctx.measureText(model.masthead).width;
  ctx.fillStyle = SHARE_CARD_PALETTE.msaVermilion;
  ctx.fillText(`·  ${model.versionLabel}`, 96 + mastheadW + 16, 92);

  drawBadge(ctx, model.provenanceBadge, SHARE_CARD_WIDTH - 96, 84, model.provenanceColor);

  // Editorial Serif title
  ctx.font = `700 54px ${SERIF_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.ink;
  ctx.fillText(model.title, 96, 134);

  // Model A -> Model B subtitle + description
  ctx.font = `500 24px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.inkSecondary;
  ctx.fillText(model.subtitle, 96, 208);

  ctx.font = `400 23px ${SERIF_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
  ctx.fillText(model.description, 96, 250);

  // Divider rule
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(96, 304);
  ctx.lineTo(SHARE_CARD_WIDTH - 96, 304);
  ctx.stroke();

  // Main Left Panel: 3D WebGL paper-theme snapshot OR fallback dual-curve chart
  const mainBox = STUDY_CARD_LAYOUT.mainPanel;
  drawRoundedRect(ctx, mainBox, 6);
  ctx.fillStyle = SHARE_CARD_PALETTE.paperInset;
  ctx.fill();
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  if (snapshot) {
    const pad = 20;
    const availW = mainBox.w - pad * 2;
    const availH = mainBox.h - 86;
    const srcW = snapshot.naturalWidth || snapshot.width;
    const srcH = snapshot.naturalHeight || snapshot.height;
    const scale = Math.min(availW / srcW, availH / srcH);
    const drawW = srcW * scale;
    const drawH = srcH * scale;
    const drawX = mainBox.x + (mainBox.w - drawW) / 2;
    const drawY = mainBox.y + pad + (availH - drawH) / 2;

    ctx.save();
    drawRoundedRect(ctx, { x: mainBox.x + pad, y: mainBox.y + pad, w: availW, h: availH }, 4);
    ctx.fillStyle = SHARE_CARD_PALETTE.paper;
    ctx.fill();
    ctx.clip();
    ctx.drawImage(snapshot, drawX, drawY, drawW, drawH);
    ctx.restore();

    ctx.font = `500 18px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
    ctx.textBaseline = 'middle';
    ctx.fillText(
      '3D Riemannian Pullback Surface  ·  X: Layer Depth  ·  Y: Eigen-Mode  ·  Z: Curvature',
      mainBox.x + 28,
      mainBox.y + mainBox.h - 32,
    );
  } else {
    drawDualCurveChart(ctx, study.layers, mainBox, {
      compact: false,
      title: 'Extrinsic Linear CKA vs. Intrinsic Fisher-Rao MSA Similarity',
    });
  }

  // Right Telemetry KPI Grid (2x2 editorial hairlines)
  const telBox = STUDY_CARD_LAYOUT.telemetryColumn;
  drawRoundedRect(ctx, telBox, 6);
  ctx.fillStyle = SHARE_CARD_PALETTE.plate;
  ctx.fill();
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  const cellW = telBox.w / 2;
  const cellH = telBox.h / 2;
  ctx.beginPath();
  ctx.moveTo(telBox.x + cellW, telBox.y);
  ctx.lineTo(telBox.x + cellW, telBox.y + telBox.h);
  ctx.moveTo(telBox.x, telBox.y + cellH);
  ctx.lineTo(telBox.x + telBox.w, telBox.y + cellH);
  ctx.strokeStyle = SHARE_CARD_PALETTE.ruleSoft;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  model.kpis.forEach((kpi, idx) => {
    const col = idx % 2;
    const row = Math.floor(idx / 2);
    const cx = telBox.x + col * cellW + 26;
    const cy = telBox.y + row * cellH + 30;

    ctx.beginPath();
    ctx.arc(cx + 6, cy + 10, 6, 0, Math.PI * 2);
    ctx.fillStyle = kpi.dotColor;
    ctx.fill();

    ctx.font = `600 17px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
    ctx.textBaseline = 'top';
    ctx.fillText(kpi.label, cx + 22, cy);

    ctx.font = `700 ${idx === 3 ? 21 : 48}px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.ink;
    ctx.fillText(kpi.value, cx, cy + (idx === 3 ? 56 : 42));

    ctx.font = `500 15px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
    ctx.fillText(truncateText(kpi.note, 42), cx, cy + 126);
  });

  // Lower Right Panel: compact dual-curve sparkline (with 3D) or peak-gap editorial card (fallback)
  const sparkBox = STUDY_CARD_LAYOUT.sparklineBox;
  drawRoundedRect(ctx, sparkBox, 6);
  ctx.fillStyle = SHARE_CARD_PALETTE.paperInset;
  ctx.fill();
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  if (snapshot) {
    drawDualCurveChart(ctx, study.layers, sparkBox, {
      compact: true,
      title: 'CKA vs. MSA Blind-Spot Profile',
    });
  } else {
    ctx.font = `600 18px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
    ctx.textBaseline = 'top';
    ctx.fillText('PEAK BLIND-SPOT LAYER READOUT', sparkBox.x + 28, sparkBox.y + 30);

    ctx.font = `700 44px ${SERIF_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.ink;
    ctx.fillText(model.peakGapLayerLabel, sparkBox.x + 28, sparkBox.y + 78);

    ctx.font = `700 40px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.msaVermilion;
    ctx.fillText(`Δ ${model.peakGapValueLabel}`, sparkBox.x + 28, sparkBox.y + 148);

    ctx.font = `400 22px ${SERIF_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkSecondary;
    ctx.fillText(
      'CKA tracks extrinsic cosine overlap; Fisher-Rao MSA',
      sparkBox.x + 28,
      sparkBox.y + 228,
    );
    ctx.fillText(
      'exposes local pullback distortion across input directions.',
      sparkBox.x + 28,
      sparkBox.y + 262,
    );
    ctx.font = `500 17px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
    ctx.fillText(
      `Fallback 2D plate (${model.layerCountLabel}) · WebGL unavailable`,
      sparkBox.x + 28,
      sparkBox.y + 304,
    );
  }

  // Optional Downstream Leaderboard Strip
  const stripBox = STUDY_CARD_LAYOUT.leaderboardStrip;
  drawRoundedRect(ctx, stripBox, 6);
  ctx.fillStyle = SHARE_CARD_PALETTE.paperInset;
  ctx.fill();
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  if (model.leaderboardStrip) {
    ctx.textBaseline = 'middle';
    ctx.font = `600 22px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.ink;
    ctx.fillText(model.leaderboardStrip.variantLabel, stripBox.x + 28, stripBox.y + 30);

    ctx.font = `500 17px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
    ctx.fillText(model.leaderboardStrip.metaLabel, stripBox.x + 28, stripBox.y + 60);

    const metricStartX = stripBox.x + 880;
    const metricSpacing = 440;
    model.leaderboardStrip.metrics.forEach((m, idx) => {
      const mx = metricStartX + idx * metricSpacing;
      ctx.font = `600 15px ${MONO_FONT}`;
      ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
      ctx.fillText(m.label, mx, stripBox.y + 26);

      ctx.font = `700 28px ${MONO_FONT}`;
      ctx.fillStyle =
        m.tone === 'warn'
          ? SHARE_CARD_PALETTE.msaVermilion
          : m.tone === 'ok'
            ? SHARE_CARD_PALETTE.verifiedGreen
            : SHARE_CARD_PALETTE.ink;
      ctx.fillText(m.value, mx, stripBox.y + 58);
    });
  } else {
    ctx.textBaseline = 'middle';
    ctx.font = `500 20px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkSecondary;
    ctx.fillText(
      `STUDY ID: ${study.study_id}   ·   DEVICE: ${study.provenance.device}   ·   PYTORCH ${study.provenance.pytorch_version}`,
      stripBox.x + 28,
      stripBox.y + stripBox.h / 2,
    );
    ctx.textAlign = 'right';
    ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
    ctx.fillText(
      `git:${study.provenance.git_sha.slice(0, 7)}  ·  seed:${study.provenance.seed}`,
      stripBox.x + stripBox.w - 28,
      stripBox.y + stripBox.h / 2,
    );
    ctx.textAlign = 'left';
  }

  drawFooter(ctx, model.footerLeft, model.footerRight);
  return canvasToPngBlob(canvas);
}

function drawLeaderboardScatter(
  ctx: CanvasRenderingContext2D,
  model: LeaderboardShareCardViewModel,
  box: LayoutRect,
): void {
  drawRoundedRect(ctx, box, 6);
  ctx.fillStyle = SHARE_CARD_PALETTE.paperInset;
  ctx.fill();
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  const isGsm = model.scatterMode === 'gsm8k';
  ctx.font = `600 20px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.ink;
  ctx.textBaseline = 'top';
  ctx.fillText(
    isGsm ? 'Peak d_SR vs. GSM8K Accuracy (%)' : 'Mean Linear CKA vs. Peak d_SR',
    box.x + 28,
    box.y + 24,
  );

  // Legend
  ctx.font = `500 16px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.msaVermilion;
  ctx.fillText('● Quantization', box.x + 28, box.y + 56);
  ctx.fillStyle = SHARE_CARD_PALETTE.ckaNavy;
  ctx.fillText('● Lineage', box.x + 200, box.y + 56);

  const plot: LayoutRect = {
    x: box.x + 84,
    y: box.y + 102,
    w: box.w - 122,
    h: box.h - 178,
  };
  ctx.fillStyle = SHARE_CARD_PALETTE.plate;
  ctx.fillRect(plot.x, plot.y, plot.w, plot.h);

  const plotted = model.rows.filter((r) => (isGsm ? r.gsm8kRaw !== null : true));
  const yValues = isGsm
    ? plotted.map((r) => r.gsm8kRaw ?? 0)
    : plotted.map((r) => r.peakDsrRaw);
  const yMin = isGsm ? Math.max(0, Math.floor((Math.min(...yValues, 0) - 5) / 10) * 10) : 0;
  const yMax = isGsm ? Math.min(100, Math.ceil((Math.max(...yValues, 100) + 5) / 10) * 10) : 1;
  const ySpan = Math.max(yMax - yMin, 1e-6);

  const xValues = isGsm
    ? plotted.map((r) => r.peakDsrRaw)
    : plotted.map((r) => r.meanCkaRaw);
  const xMin = isGsm ? 0 : Math.min(0.5, Math.min(...xValues, 0.5));
  const xMax = 1;
  const xSpan = Math.max(xMax - xMin, 1e-6);

  ctx.font = `500 15px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
  for (let i = 0; i <= 4; i += 1) {
    const t = i / 4;
    const gy = plot.y + (1 - t) * plot.h;
    ctx.strokeStyle = i === 0 || i === 4 ? SHARE_CARD_PALETTE.rule : SHARE_CARD_PALETTE.ruleSoft;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(plot.x, gy);
    ctx.lineTo(plot.x + plot.w, gy);
    ctx.stroke();

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const labelVal = yMin + t * ySpan;
    ctx.fillText(isGsm ? `${labelVal.toFixed(0)}%` : labelVal.toFixed(2), plot.x - 10, gy);

    const gx = plot.x + t * plot.w;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText((xMin + t * xSpan).toFixed(2), gx, plot.y + plot.h + 10);
  }

  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(plot.x, plot.y, plot.w, plot.h);

  // Axis captions
  ctx.font = `600 16px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.inkSecondary;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText(
    isGsm ? 'Peak Pullback Distance (d_SR) →' : 'Mean Linear CKA →',
    plot.x + plot.w / 2,
    plot.y + plot.h + 38,
  );

  // Data points
  ctx.font = `600 15px ${MONO_FONT}`;
  for (const row of plotted) {
    const xRaw = isGsm ? row.peakDsrRaw : row.meanCkaRaw;
    const yRaw = isGsm ? (row.gsm8kRaw ?? 0) : row.peakDsrRaw;
    const px = plot.x + Math.min(Math.max((xRaw - xMin) / xSpan, 0), 1) * plot.w;
    const py = plot.y + (1 - Math.min(Math.max((yRaw - yMin) / ySpan, 0), 1)) * plot.h;
    const dotColor =
      row.family === 'quantization'
        ? SHARE_CARD_PALETTE.msaVermilion
        : SHARE_CARD_PALETTE.ckaNavy;

    ctx.beginPath();
    ctx.arc(px, py, 11, 0, Math.PI * 2);
    ctx.fillStyle = dotColor;
    ctx.fill();
    ctx.strokeStyle = SHARE_CARD_PALETTE.plate;
    ctx.lineWidth = 2.5;
    ctx.stroke();

    const nearRight = px > plot.x + plot.w * 0.72;
    ctx.textAlign = nearRight ? 'right' : 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = SHARE_CARD_PALETTE.ink;
    ctx.fillText(truncateText(row.variant, 16), px + (nearRight ? -16 : 16), py);
  }
  ctx.textAlign = 'left';
}

export async function renderLeaderboardShareCard(
  dataset: LeaderboardDataset,
): Promise<Blob> {
  const model = formatLeaderboardShareCardModel(dataset);
  const { canvas, ctx } = createPlateCanvas();

  drawEditorialPlateFrame(ctx, LEADERBOARD_CARD_LAYOUT.plate);

  // Header
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
  ctx.font = `600 19px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
  ctx.fillText(model.masthead, 96, 88);

  drawBadge(
    ctx,
    `${model.versionLabel} · ${dataset.entries.length} variants`,
    SHARE_CARD_WIDTH - 96,
    80,
    SHARE_CARD_PALETTE.msaVermilion,
  );

  ctx.font = `700 56px ${SERIF_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.ink;
  ctx.fillText(model.title, 96, 130);

  ctx.font = `500 23px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.inkSecondary;
  ctx.fillText(model.subtitle, 96, 206);

  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(96, 268);
  ctx.lineTo(SHARE_CARD_WIDTH - 96, 268);
  ctx.stroke();

  // Correlation Bar (2 editorial comparison cards)
  const corrBar = LEADERBOARD_CARD_LAYOUT.correlationBar;
  const cardGap = 28;
  const cardW = (corrBar.w - cardGap) / 2;
  model.correlations.forEach((corr, idx) => {
    const rect: LayoutRect = {
      x: corrBar.x + idx * (cardW + cardGap),
      y: corrBar.y,
      w: cardW,
      h: corrBar.h,
    };
    drawRoundedRect(ctx, rect, 6);
    ctx.fillStyle = corr.highlight ? SHARE_CARD_PALETTE.msaTint : SHARE_CARD_PALETTE.ckaTint;
    ctx.fill();
    ctx.strokeStyle = corr.highlight
      ? SHARE_CARD_PALETTE.msaVermilion
      : SHARE_CARD_PALETTE.ckaNavy;
    ctx.lineWidth = 1.75;
    ctx.stroke();

    ctx.textBaseline = 'top';
    ctx.font = `600 17px ${MONO_FONT}`;
    ctx.fillStyle = corr.highlight
      ? SHARE_CARD_PALETTE.msaVermilion
      : SHARE_CARD_PALETTE.ckaNavy;
    ctx.fillText(corr.label, rect.x + 28, rect.y + 18);

    ctx.textAlign = 'right';
    ctx.font = `500 16px ${SERIF_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkSecondary;
    ctx.fillText(
      corr.sublabel,
      rect.x + rect.w - 28,
      rect.y + 18,
      Math.max(240, rect.w - 420),
    );
    ctx.textAlign = 'left';

    ctx.font = `700 40px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.ink;
    ctx.fillText(corr.value, rect.x + 28, rect.y + 48, rect.w - 56);
  });

  // Ranked Editorial Table (Left)
  const tableBox = LEADERBOARD_CARD_LAYOUT.tablePanel;
  drawRoundedRect(ctx, tableBox, 6);
  ctx.fillStyle = SHARE_CARD_PALETTE.plate;
  ctx.fill();
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  const cols = [
    { key: 'variant', label: 'VARIANT', x: tableBox.x + 24, align: 'left' as const },
    { key: 'bits', label: 'BITS', x: tableBox.x + 350, align: 'right' as const },
    { key: 'vram', label: 'VRAM', x: tableBox.x + 448, align: 'right' as const },
    { key: 'ppl', label: 'PPL (Δ)', x: tableBox.x + 640, align: 'right' as const },
    { key: 'gsm8k', label: 'GSM8K (Δ)', x: tableBox.x + 845, align: 'right' as const },
    { key: 'cka', label: 'CKA', x: tableBox.x + 968, align: 'right' as const },
    { key: 'peakDsr', label: 'PEAK d_SR', x: tableBox.x + 1106, align: 'right' as const },
    { key: 'gap', label: 'GAP', x: tableBox.x + 1236, align: 'right' as const },
  ];

  // Table header band
  ctx.fillStyle = SHARE_CARD_PALETTE.paperInset;
  ctx.fillRect(tableBox.x + 1, tableBox.y + 1, tableBox.w - 2, 56);
  ctx.strokeStyle = SHARE_CARD_PALETTE.rule;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(tableBox.x, tableBox.y + 58);
  ctx.lineTo(tableBox.x + tableBox.w, tableBox.y + 58);
  ctx.stroke();

  ctx.font = `600 16px ${MONO_FONT}`;
  ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
  ctx.textBaseline = 'middle';
  for (const col of cols) {
    ctx.textAlign = col.align;
    ctx.fillText(col.label, col.x, tableBox.y + 30);
  }

  const rowH = 62;
  model.rows.forEach((row, idx) => {
    const ry = tableBox.y + 58 + idx * rowH;
    if (idx % 2 === 1) {
      ctx.fillStyle = SHARE_CARD_PALETTE.paperInset;
      ctx.fillRect(tableBox.x + 1, ry, tableBox.w - 2, rowH);
    }

    ctx.strokeStyle = SHARE_CARD_PALETTE.ruleSoft;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(tableBox.x, ry + rowH);
    ctx.lineTo(tableBox.x + tableBox.w, ry + rowH);
    ctx.stroke();

    const midY = ry + rowH / 2;
    ctx.textBaseline = 'middle';
    ctx.font = `600 18px ${MONO_FONT}`;
    ctx.textAlign = 'left';
    ctx.fillStyle =
      row.family === 'quantization'
        ? SHARE_CARD_PALETTE.ink
        : SHARE_CARD_PALETTE.ckaNavy;
    ctx.fillText(row.variant, cols[0]!.x, midY);

    ctx.font = `500 17px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkSecondary;
    ctx.textAlign = 'right';
    ctx.fillText(row.bits, cols[1]!.x, midY);
    ctx.fillText(row.vram, cols[2]!.x, midY);
    ctx.fillText(row.ppl, cols[3]!.x, midY);
    ctx.fillText(row.gsm8k, cols[4]!.x, midY);
    ctx.fillStyle = SHARE_CARD_PALETTE.ckaNavy;
    ctx.fillText(row.cka, cols[5]!.x, midY);
    ctx.fillStyle = SHARE_CARD_PALETTE.msaVermilion;
    ctx.fillText(row.peakDsr, cols[6]!.x, midY);
    ctx.fillStyle = SHARE_CARD_PALETTE.ink;
    ctx.fillText(row.gap, cols[7]!.x, midY);
  });

  if (model.overflowCount > 0) {
    ctx.textAlign = 'left';
    ctx.font = `500 17px ${MONO_FONT}`;
    ctx.fillStyle = SHARE_CARD_PALETTE.inkMuted;
    ctx.fillText(
      `+${model.overflowCount} additional variants in full interactive Atlas leaderboard`,
      tableBox.x + 24,
      tableBox.y + tableBox.h - 32,
    );
  }
  ctx.textAlign = 'left';

  // Scatter plot (Right)
  drawLeaderboardScatter(ctx, model, LEADERBOARD_CARD_LAYOUT.scatterPanel);

  drawFooter(ctx, model.footerLeft, model.footerRight);
  return canvasToPngBlob(canvas);
}

export function downloadPngBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
