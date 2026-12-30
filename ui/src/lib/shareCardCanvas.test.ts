import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  leaderboardDatasetSchema,
  leaderboardEntrySchema,
  studySummarySchema,
  type LeaderboardDataset,
  type LeaderboardEntry,
  type StudySummary,
} from '../types/atlas';
import {
  LEADERBOARD_CARD_LAYOUT,
  SHARE_CARD_HEIGHT,
  SHARE_CARD_PALETTE,
  SHARE_CARD_WIDTH,
  STUDY_CARD_LAYOUT,
  buildFallbackCurvePoints,
  formatLeaderboardShareCardModel,
  formatStudyShareCardModel,
  renderLeaderboardShareCard,
  renderStudyShareCard,
} from './shareCardCanvas';

interface DrawCall {
  op: string;
  args: unknown[];
}

function installCanvasMocks(options?: { imageOutcome?: 'load' | 'error' }) {
  const calls: DrawCall[] = [];
  const drawnTexts: string[] = [];
  const fillStyles: string[] = [];
  const strokeStyles: string[] = [];
  const canvases: Array<{ width: number; height: number }> = [];

  const mockCtx = {
    fillStyle: '' as string,
    strokeStyle: '' as string,
    lineWidth: 1,
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
    lineCap: 'butt',
    lineJoin: 'miter',
    setLineDash: vi.fn((segments: number[]) => {
      calls.push({ op: 'setLineDash', args: [segments] });
    }),
    save: vi.fn(() => calls.push({ op: 'save', args: [] })),
    restore: vi.fn(() => calls.push({ op: 'restore', args: [] })),
    beginPath: vi.fn(() => calls.push({ op: 'beginPath', args: [] })),
    closePath: vi.fn(() => calls.push({ op: 'closePath', args: [] })),
    clip: vi.fn(() => calls.push({ op: 'clip', args: [] })),
    rect: vi.fn((...args: number[]) => calls.push({ op: 'rect', args })),
    roundRect: vi.fn((...args: unknown[]) => calls.push({ op: 'roundRect', args })),
    moveTo: vi.fn((x: number, y: number) => calls.push({ op: 'moveTo', args: [x, y] })),
    lineTo: vi.fn((x: number, y: number) => calls.push({ op: 'lineTo', args: [x, y] })),
    arc: vi.fn((...args: unknown[]) => calls.push({ op: 'arc', args })),
    fill: vi.fn(() => {
      fillStyles.push(mockCtx.fillStyle);
      calls.push({ op: 'fill', args: [mockCtx.fillStyle] });
    }),
    stroke: vi.fn(() => {
      strokeStyles.push(mockCtx.strokeStyle);
      calls.push({ op: 'stroke', args: [mockCtx.strokeStyle] });
    }),
    fillRect: vi.fn((...args: number[]) => {
      fillStyles.push(mockCtx.fillStyle);
      calls.push({ op: 'fillRect', args: [...args, mockCtx.fillStyle] });
    }),
    strokeRect: vi.fn((...args: number[]) => {
      strokeStyles.push(mockCtx.strokeStyle);
      calls.push({ op: 'strokeRect', args: [...args, mockCtx.strokeStyle] });
    }),
    fillText: vi.fn((text: string, x: number, y: number, maxWidth?: number) => {
      drawnTexts.push(String(text));
      calls.push({
        op: 'fillText',
        args: maxWidth === undefined ? [String(text), x, y] : [String(text), x, y, maxWidth],
      });
    }),
    measureText: vi.fn((text: string) => ({ width: String(text).length * 8 })),
    drawImage: vi.fn((...args: unknown[]) => calls.push({ op: 'drawImage', args })),
  };

  const originalDocument = globalThis.document;
  const originalImage = globalThis.Image;

  const mockDocument = {
    createElement: vi.fn((tag: string) => {
      if (tag !== 'canvas') {
        throw new Error(`Unexpected element tag: ${tag}`);
      }
      const record = { width: 0, height: 0 };
      canvases.push(record);
      return {
        get width() {
          return record.width;
        },
        set width(val: number) {
          record.width = val;
        },
        get height() {
          return record.height;
        },
        set height(val: number) {
          record.height = val;
        },
        getContext: vi.fn((kind: string) => (kind === '2d' ? mockCtx : null)),
        toBlob: vi.fn((cb: (blob: Blob | null) => void, mime?: string) => {
          cb(new Blob([new Uint8Array([137, 80, 78, 71])], { type: mime ?? 'image/png' }));
        }),
      };
    }),
  };

  class MockImage {
    naturalWidth = 1280;
    naturalHeight = 720;
    width = 1280;
    height = 720;
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    private _src = '';

    get src() {
      return this._src;
    }

    set src(value: string) {
      this._src = value;
      queueMicrotask(() => {
        if (options?.imageOutcome === 'error') {
          this.onerror?.();
        } else {
          this.onload?.();
        }
      });
    }
  }

  Object.defineProperty(globalThis, 'document', {
    value: mockDocument,
    configurable: true,
    writable: true,
  });
  Object.defineProperty(globalThis, 'Image', {
    value: MockImage,
    configurable: true,
    writable: true,
  });

  const restore = () => {
    Object.defineProperty(globalThis, 'document', {
      value: originalDocument,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'Image', {
      value: originalImage,
      configurable: true,
      writable: true,
    });
  };

  return { calls, drawnTexts, fillStyles, strokeStyles, canvases, mockCtx, restore };
}

function loadRealQwenSummary(): StudySummary {
  const path = resolve(process.cwd(), 'public/data/qwen3b-bf16-vs-nf4/summary.json');
  return studySummarySchema.parse(JSON.parse(readFileSync(path, 'utf-8')));
}

function makeLeaderboardEntry(overrides: Partial<LeaderboardEntry> = {}): LeaderboardEntry {
  return {
    study_id: 'qwen3b-bf16-vs-nf4',
    variant: 'nf4-bnb',
    family: 'quantization',
    bits: 4,
    vram_gb: 2.3,
    wikitext2_ppl: 7.42,
    ppl_delta: 0.31,
    gsm8k_acc: 61.5,
    gsm8k_delta: -6.8,
    humaneval_pass1: 42.1,
    humaneval_delta: -4.9,
    mean_cka: 0.8671,
    mean_msa_distance: 0.8101,
    peak_msa_distance: 0.9676,
    max_divergence_gap: 0.839,
    ad_backend: 'central_fd',
    degenerate_layers: 7,
    notes: 'High CKA masks sharp pullback distortion in late layers.',
    ...overrides,
  };
}

function makeLeaderboardDataset(
  entries: LeaderboardEntry[] = [
    makeLeaderboardEntry(),
    makeLeaderboardEntry({
      study_id: 'qwen7b-bf16-vs-awq',
      variant: 'awq-w4a16',
      bits: 4,
      vram_gb: 5.1,
      wikitext2_ppl: 6.18,
      ppl_delta: 0.14,
      gsm8k_acc: 79.2,
      gsm8k_delta: -2.1,
      humaneval_pass1: 58.5,
      humaneval_delta: -1.8,
      mean_cka: 0.9312,
      mean_msa_distance: 0.512,
      peak_msa_distance: 0.684,
      max_divergence_gap: 0.421,
      degenerate_layers: 1,
    }),
    makeLeaderboardEntry({
      study_id: 'qwen3b-base-vs-instruct',
      variant: 'instruct-ft',
      family: 'lineage',
      bits: 16,
      vram_gb: 6.2,
      wikitext2_ppl: null,
      ppl_delta: null,
      gsm8k_acc: 68.3,
      gsm8k_delta: 12.4,
      humaneval_pass1: 47.0,
      humaneval_delta: 8.2,
      mean_cka: 0.954,
      mean_msa_distance: 0.402,
      peak_msa_distance: 0.598,
      max_divergence_gap: 0.34,
      degenerate_layers: 0,
    }),
  ],
): LeaderboardDataset {
  return {
    schema_version: '1.0.0',
    generated_at_utc: '2026-12-29T18:00:00Z',
    anchor_model: 'Qwen/Qwen2.5-7B-Instruct',
    gpu: 'NVIDIA A100-SXM4-80GB',
    correlations: {
      ppl_vs_gsm8k_pearson: -0.41,
      ppl_vs_gsm8k_spearman: -0.35,
      d_sr_vs_gsm8k_pearson: -0.94,
      d_sr_vs_gsm8k_spearman: -0.89,
    },
    entries,
  };
}

let activeRestore: (() => void) | null = null;
afterEach(() => {
  activeRestore?.();
  activeRestore = null;
});

describe('Leaderboard Zod schemas (shared Task 6 -> Task 7 contract)', () => {
  it('validates complete and nullable LeaderboardEntry / LeaderboardDataset payloads', () => {
    const dataset = makeLeaderboardDataset([
      makeLeaderboardEntry(),
      makeLeaderboardEntry({
        study_id: null,
        variant: 'gguf-q2k',
        bits: 2.7,
        wikitext2_ppl: null,
        ppl_delta: null,
        gsm8k_acc: null,
        gsm8k_delta: null,
        humaneval_pass1: null,
        humaneval_delta: null,
      }),
    ]);

    const parsed = leaderboardDatasetSchema.parse(dataset);
    expect(parsed.entries).toHaveLength(2);
    expect(parsed.entries[1]?.study_id).toBeNull();
    expect(parsed.correlations.d_sr_vs_gsm8k_pearson).toBe(-0.94);
  });

  it('rejects invalid family values, NaN/Infinity, and out-of-range metrics', () => {
    expect(() =>
      leaderboardEntrySchema.parse(
        makeLeaderboardEntry({ family: 'pruning' as 'quantization' }),
      ),
    ).toThrow();
    expect(() =>
      leaderboardEntrySchema.parse(makeLeaderboardEntry({ mean_cka: 1.5 })),
    ).toThrow();
    expect(() =>
      leaderboardEntrySchema.parse(makeLeaderboardEntry({ degenerate_layers: -1 })),
    ).toThrow();
    expect(() =>
      leaderboardDatasetSchema.parse({
        ...makeLeaderboardDataset(),
        correlations: {
          ppl_vs_gsm8k_pearson: Number.NaN,
          ppl_vs_gsm8k_spearman: null,
          d_sr_vs_gsm8k_pearson: null,
          d_sr_vs_gsm8k_spearman: null,
        },
      }),
    ).toThrow();
  });
});

describe('shareCardCanvas constants & layout metrics', () => {
  it('pins 2400x1350 dimensions and warm-paper editorial palette tokens', () => {
    expect(SHARE_CARD_WIDTH).toBe(2400);
    expect(SHARE_CARD_HEIGHT).toBe(1350);
    expect(SHARE_CARD_PALETTE.paper).toBe('#F6F3ED');
    expect(SHARE_CARD_PALETTE.plate).toBe('#FFFFFF');
    expect(SHARE_CARD_PALETTE.ink).toBe('#161614');
    expect(SHARE_CARD_PALETTE.ckaNavy).toBe('#1D4E89');
    expect(SHARE_CARD_PALETTE.msaVermilion).toBe('#B93824');
    expect(SHARE_CARD_PALETTE.verifiedGreen).toBe('#1C6B48');
  });

  it('keeps all study and leaderboard plate regions inside 2400x1350 bounds', () => {
    const studyBoxes = [
      STUDY_CARD_LAYOUT.plate,
      STUDY_CARD_LAYOUT.mainPanel,
      STUDY_CARD_LAYOUT.telemetryColumn,
      STUDY_CARD_LAYOUT.sparklineBox,
      STUDY_CARD_LAYOUT.leaderboardStrip,
    ];
    for (const box of studyBoxes) {
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.y).toBeGreaterThanOrEqual(0);
      expect(box.w).toBeGreaterThan(0);
      expect(box.h).toBeGreaterThan(0);
      expect(box.x + box.w).toBeLessThanOrEqual(SHARE_CARD_WIDTH);
      expect(box.y + box.h).toBeLessThanOrEqual(SHARE_CARD_HEIGHT);
    }
    expect(STUDY_CARD_LAYOUT.mainPanel.x + STUDY_CARD_LAYOUT.mainPanel.w).toBeLessThan(
      STUDY_CARD_LAYOUT.telemetryColumn.x,
    );

    const lbBoxes = [
      LEADERBOARD_CARD_LAYOUT.plate,
      LEADERBOARD_CARD_LAYOUT.correlationBar,
      LEADERBOARD_CARD_LAYOUT.tablePanel,
      LEADERBOARD_CARD_LAYOUT.scatterPanel,
    ];
    for (const box of lbBoxes) {
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.y).toBeGreaterThanOrEqual(0);
      expect(box.w).toBeGreaterThan(0);
      expect(box.h).toBeGreaterThan(0);
      expect(box.x + box.w).toBeLessThanOrEqual(SHARE_CARD_WIDTH);
      expect(box.y + box.h).toBeLessThanOrEqual(SHARE_CARD_HEIGHT);
    }
    expect(
      LEADERBOARD_CARD_LAYOUT.tablePanel.x + LEADERBOARD_CARD_LAYOUT.tablePanel.w,
    ).toBeLessThan(LEADERBOARD_CARD_LAYOUT.scatterPanel.x);
  });
});

describe('formatStudyShareCardModel & fallback curve', () => {
  it('formats study summary without LeaderboardEntry with zero NaN/undefined', () => {
    const study = loadRealQwenSummary();
    const model = formatStudyShareCardModel(study);

    expect(model.versionLabel).toBe('v0.3.0');
    expect(model.provenanceBadge).toBe('CUDA GPU Verified');
    expect(model.kpis).toHaveLength(4);
    expect(model.kpis[0]?.value).toBe('0.9676');
    expect(model.kpis[1]?.value).toBe('0.8671');
    expect(model.kpis[2]?.value).toBe('+0.8390');
    expect(model.leaderboardStrip).toBeNull();
    expect(model.peakGapLayerLabel).toBe('model.layers.30');

    const serialized = JSON.stringify(model);
    expect(serialized).not.toContain('NaN');
    expect(serialized).not.toContain('undefined');
  });

  it('formats optional LeaderboardEntry including nullable downstream metrics', () => {
    const study = loadRealQwenSummary();
    const withFull = formatStudyShareCardModel(study, makeLeaderboardEntry());
    expect(withFull.leaderboardStrip).not.toBeNull();
    expect(withFull.leaderboardStrip?.variantLabel).toContain('nf4-bnb');
    expect(withFull.leaderboardStrip?.metrics.map((m) => m.value)).toEqual([
      '7.42 (+0.31)',
      '61.5% (-6.8)',
      '42.1% (-4.9)',
    ]);

    const withNulls = formatStudyShareCardModel(
      study,
      makeLeaderboardEntry({
        wikitext2_ppl: null,
        ppl_delta: null,
        gsm8k_acc: null,
        gsm8k_delta: null,
        humaneval_pass1: null,
        humaneval_delta: null,
      }),
    );
    expect(withNulls.leaderboardStrip?.metrics.map((m) => m.value)).toEqual([
      '—',
      '—',
      '—',
    ]);
    expect(JSON.stringify(withNulls)).not.toMatch(/NaN|undefined/);
  });

  it('emits local browser RAM provenance badge for locally dropped JSON/Parquet reports', async () => {
    const study = loadRealQwenSummary();
    const jsonModel = formatStudyShareCardModel(study, undefined, 'local-json');
    const parquetModel = formatStudyShareCardModel(study, undefined, 'local-parquet');
    expect(jsonModel.provenanceBadge).toBe('Local Browser RAM Report');
    expect(parquetModel.provenanceBadge).toBe('Local Browser RAM Report');

    const env = installCanvasMocks();
    activeRestore = env.restore;
    const blob = await renderStudyShareCard(study, null, undefined, 'local-json');
    expect(blob.type).toBe('image/png');
    expect(env.drawnTexts).toContain('Local Browser RAM Report');
    expect(env.drawnTexts).not.toContain('CUDA GPU Verified');
  });

  it('computes finite fallback CKA-vs-MSA curve coordinates and CI ribbon', () => {
    const study = loadRealQwenSummary();
    const curve = buildFallbackCurvePoints(study.layers, {
      x: 100,
      y: 200,
      w: 1200,
      h: 700,
    });
    expect(curve.ckaPoints).toHaveLength(study.layers.length);
    expect(curve.msaPoints).toHaveLength(study.layers.length);
    expect(curve.ciPolygon).toHaveLength(study.layers.length * 2);
    for (const pt of [...curve.ckaPoints, ...curve.msaPoints, ...curve.ciPolygon]) {
      expect(Number.isFinite(pt.x)).toBe(true);
      expect(Number.isFinite(pt.y)).toBe(true);
    }
    expect(curve.peakGapIndex).toBe(6);
  });
});

describe('formatLeaderboardShareCardModel', () => {
  it('formats correlations, table rows, and switches scatter mode cleanly on null GSM8K', () => {
    const full = formatLeaderboardShareCardModel(makeLeaderboardDataset());
    expect(full.scatterMode).toBe('gsm8k');
    expect(full.correlations[0]?.value).toBe('r=-0.41 · ρ=-0.35');
    expect(full.correlations[0]?.sublabel).toContain('(quantization variants)');
    expect(full.correlations[1]?.value).toBe('r=-0.94 · ρ=-0.89');
    expect(full.correlations[1]?.sublabel).toContain('(quantization variants)');
    expect(full.rows).toHaveLength(3);
    expect(full.rows[0]?.peakDsrRaw).toBeCloseTo(0.9676, 4);
    expect(full.rows[1]?.peakDsrRaw).toBeCloseTo(0.684, 4);
    expect(full.overflowCount).toBe(0);
    expect(JSON.stringify(full)).not.toMatch(/NaN|undefined/);

    const nullGsm8k = formatLeaderboardShareCardModel(
      makeLeaderboardDataset([
        makeLeaderboardEntry({
          gsm8k_acc: null,
          gsm8k_delta: null,
          wikitext2_ppl: null,
          ppl_delta: null,
        }),
      ]),
    );
    expect(nullGsm8k.scatterMode).toBe('cka_vs_msa');
    expect(nullGsm8k.rows[0]?.ppl).toBe('—');
    expect(nullGsm8k.rows[0]?.gsm8k).toBe('—');
    expect(JSON.stringify(nullGsm8k)).not.toMatch(/NaN|undefined/);
  });

  it('caps rendered table rows and reports overflowCount for large datasets', () => {
    const entries = Array.from({ length: 14 }, (_, idx) =>
      makeLeaderboardEntry({ variant: `variant-${idx}`, study_id: `study-${idx}` }),
    );
    const model = formatLeaderboardShareCardModel(makeLeaderboardDataset(entries));
    expect(model.rows.length).toBeLessThan(entries.length);
    expect(model.overflowCount).toBe(entries.length - model.rows.length);
  });

  it('uses cka_vs_msa scatter fallback when GSM8K exists only past MAX_LEADERBOARD_ROWS', () => {
    const entries = Array.from({ length: 12 }, (_, idx) =>
      makeLeaderboardEntry({
        variant: `variant-${idx}`,
        study_id: `study-${idx}`,
        gsm8k_acc: idx >= 10 ? 74.5 : null,
        gsm8k_delta: idx >= 10 ? -3.1 : null,
      }),
    );
    const model = formatLeaderboardShareCardModel(makeLeaderboardDataset(entries));
    expect(model.rows).toHaveLength(10);
    expect(model.overflowCount).toBe(2);
    expect(model.scatterMode).toBe('cka_vs_msa');
  });
});

describe('Canvas2D PNG plate renderers', () => {
  it('renders study share card fallback curve when canvas3dDataUrl is null', async () => {
    const env = installCanvasMocks();
    activeRestore = env.restore;

    const study = loadRealQwenSummary();
    const blob = await renderStudyShareCard(study, null, makeLeaderboardEntry());

    expect(blob).toBeInstanceOf(Blob);
    expect(blob.type).toBe('image/png');
    expect(env.canvases[0]).toEqual({ width: 2400, height: 1350 });
    expect(env.fillStyles).toContain('#F6F3ED');
    expect(env.fillStyles).toContain('#FFFFFF');
    expect(env.strokeStyles).toContain('#1D4E89');
    expect(env.strokeStyles).toContain('#B93824');
    expect(env.mockCtx.drawImage).not.toHaveBeenCalled();

    const allText = env.drawnTexts.join(' | ');
    expect(allText).toContain('MANIFOLDDIFF');
    expect(allText).toContain('v0.3.0');
    expect(allText).toContain('nf4-bnb');
    expect(allText).toContain('61.5%');
    expect(allText).not.toMatch(/\bNaN\b|\bundefined\b/);
  });

  it('draws WebGL 3D snapshot when canvas3dDataUrl loads cleanly', async () => {
    const env = installCanvasMocks({ imageOutcome: 'load' });
    activeRestore = env.restore;

    const blob = await renderStudyShareCard(
      loadRealQwenSummary(),
      'data:image/png;base64,iVBORw0KGgo=',
    );
    expect(blob.type).toBe('image/png');
    expect(env.mockCtx.drawImage).toHaveBeenCalledTimes(1);
    expect(env.drawnTexts.join(' | ')).not.toMatch(/\bNaN\b|\bundefined\b/);
  });

  it('falls back gracefully to dual curve when canvas3dDataUrl fails to load', async () => {
    const env = installCanvasMocks({ imageOutcome: 'error' });
    activeRestore = env.restore;

    const blob = await renderStudyShareCard(
      loadRealQwenSummary(),
      'data:image/png;base64,broken',
    );
    expect(blob.type).toBe('image/png');
    expect(env.mockCtx.drawImage).not.toHaveBeenCalled();
    expect(env.strokeStyles).toContain('#1D4E89');
    expect(env.strokeStyles).toContain('#B93824');
  });

  it('renders leaderboard editorial PNG plate with zero NaN/undefined', async () => {
    const env = installCanvasMocks();
    activeRestore = env.restore;

    const blob = await renderLeaderboardShareCard(makeLeaderboardDataset());
    expect(blob.type).toBe('image/png');
    expect(env.canvases[0]).toEqual({ width: 2400, height: 1350 });
    expect(env.fillStyles).toContain('#F6F3ED');
    expect(env.fillStyles).toContain('#FFFFFF');
    expect(env.strokeStyles).toContain('#B93824');

    const allText = env.drawnTexts.join(' | ');
    expect(allText).toContain('Quantization Geometry Collapse Leaderboard');
    expect(allText).toContain('Qwen/Qwen2.5-7B-Instruct');
    expect(allText).toContain('awq-w4a16');
    expect(allText).toContain('r=-0.94');
    expect(allText).toContain('Peak d_SR vs. GSM8K Accuracy (%)');
    expect(allText).toContain('Peak Pullback Distance (d_SR) →');
    expect(allText).toContain('(quantization variants)');
    expect(allText).not.toContain('Mean d_SR vs. GSM8K');
    expect(allText).not.toMatch(/\bNaN\b|\bundefined\b/);
  });

  it('plots peak_msa_distance (not mean_msa_distance) on the leaderboard scatter x-axis', async () => {
    const env = installCanvasMocks();
    activeRestore = env.restore;

    const entry = makeLeaderboardEntry({
      variant: 'peak-check',
      mean_msa_distance: 0.1,
      peak_msa_distance: 0.85,
      gsm8k_acc: 50.0,
    });
    await renderLeaderboardShareCard(makeLeaderboardDataset([entry]));

    // Scatter plot area is box.x + 84 to box.x + box.w - 38 (x in [1472, 2266])
    const scatterPlotX = LEADERBOARD_CARD_LAYOUT.scatterPanel.x + 84;
    const scatterPlotW = LEADERBOARD_CARD_LAYOUT.scatterPanel.w - 122;
    const expectedPx = scatterPlotX + 0.85 * scatterPlotW;

    const dotArcs = env.calls.filter(
      (c) => c.op === 'arc' && Number(c.args[2]) === 11,
    );
    expect(dotArcs).toHaveLength(1);
    expect(Number(dotArcs[0]?.args[0])).toBeCloseTo(expectedPx, 1);

    // Correlation sublabels must sit on the header row (above the 40px value row) with a maxWidth clamp
    // so the lengthened "(quantization variants)" text never overlaps the correlation value.
    const sublabelCalls = env.calls.filter(
      (c) =>
        c.op === 'fillText' &&
        typeof c.args[0] === 'string' &&
        c.args[0].includes('(quantization variants)'),
    );
    expect(sublabelCalls).toHaveLength(2);
    for (const call of sublabelCalls) {
      expect(Number(call.args[2])).toBe(LEADERBOARD_CARD_LAYOUT.correlationBar.y + 18);
      expect(Number(call.args[3])).toBeGreaterThan(200);
    }
  });
});
