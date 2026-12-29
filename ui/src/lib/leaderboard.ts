import {
  leaderboardDatasetSchema,
  type LeaderboardDataset,
  type LeaderboardEntry,
} from '../types/atlas';

export const LEADERBOARD_URL = '/data/leaderboard.json' as const;

export type LeaderboardSortKey =
  | 'variant'
  | 'bits'
  | 'vram_gb'
  | 'wikitext2_ppl'
  | 'ppl_delta'
  | 'gsm8k_acc'
  | 'gsm8k_delta'
  | 'humaneval_pass1'
  | 'mean_cka'
  | 'mean_msa_distance'
  | 'peak_msa_distance'
  | 'max_divergence_gap'
  | 'degenerate_layers';

export type SortDirection = 'asc' | 'desc';
export type FamilyFilter = 'all' | 'quantization' | 'lineage';

export type FetchLeaderboardResult =
  | { status: 'ok'; dataset: LeaderboardDataset }
  | { status: 'unavailable'; reason: string };

const ASC_DEFAULT_KEYS = new Set<LeaderboardSortKey>([
  'variant',
  'bits',
  'vram_gb',
  'wikitext2_ppl',
  'ppl_delta',
]);

export function parseLeaderboardPayload(raw: unknown): LeaderboardDataset | null {
  const parsed = leaderboardDatasetSchema.safeParse(raw);
  return parsed.success ? parsed.data : null;
}

export async function fetchLeaderboardDataset(
  fetchImpl: typeof fetch = fetch,
  url: string = LEADERBOARD_URL,
): Promise<FetchLeaderboardResult> {
  let res: Response;
  try {
    res = await fetchImpl(url);
  } catch (err) {
    return {
      status: 'unavailable',
      reason: err instanceof Error ? err.message : 'Network error fetching leaderboard',
    };
  }

  if (!res.ok) {
    return { status: 'unavailable', reason: `HTTP ${res.status}` };
  }

  if (res.status === 204) {
    return { status: 'unavailable', reason: 'No leaderboard dataset published' };
  }

  // Guard against Cloudflare Workers Static Assets SPA 404-as-200 HTML fallback.
  const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
  if (!contentType.includes('application/json')) {
    return {
      status: 'unavailable',
      reason: `Unexpected content-type: ${contentType || 'missing'}`,
    };
  }

  let raw: unknown;
  try {
    raw = await res.json();
  } catch {
    return { status: 'unavailable', reason: 'Invalid JSON payload' };
  }

  const dataset = parseLeaderboardPayload(raw);
  if (!dataset) {
    return { status: 'unavailable', reason: 'Leaderboard schema validation failed' };
  }

  return { status: 'ok', dataset };
}

export function defaultSortDirection(key: LeaderboardSortKey): SortDirection {
  return ASC_DEFAULT_KEYS.has(key) ? 'asc' : 'desc';
}

export function filterAndSortEntries(
  entries: readonly LeaderboardEntry[],
  options: {
    family?: FamilyFilter;
    sortKey: LeaderboardSortKey;
    direction: SortDirection;
  },
): LeaderboardEntry[] {
  const { family = 'all', sortKey, direction } = options;
  const filtered =
    family === 'all' ? [...entries] : entries.filter((entry) => entry.family === family);
  const mult = direction === 'asc' ? 1 : -1;

  filtered.sort((a, b) => {
    if (sortKey === 'variant') {
      const cmp = a.variant.localeCompare(b.variant);
      if (cmp !== 0) return cmp * mult;
    } else {
      const va = a[sortKey];
      const vb = b[sortKey];
      const aNull = va === null || !Number.isFinite(va);
      const bNull = vb === null || !Number.isFinite(vb);
      if (aNull !== bNull) return aNull ? 1 : -1;
      if (!aNull && !bNull && va !== vb) {
        return (va - vb) * mult;
      }
    }

    if (a.peak_msa_distance !== b.peak_msa_distance) {
      return b.peak_msa_distance - a.peak_msa_distance;
    }
    return a.variant.localeCompare(b.variant);
  });

  return filtered;
}

export function findLeaderboardEntryForStudy(
  dataset: LeaderboardDataset | null,
  studyId: string | undefined,
): LeaderboardEntry | undefined {
  if (!dataset || !studyId) return undefined;
  return dataset.entries.find((entry) => entry.study_id !== null && entry.study_id === studyId);
}

export interface ScatterPlotPoint {
  entry: LeaderboardEntry;
  x: number;
  y: number;
  cx: number;
  cy: number;
  colorVar: string;
  shortLabel: string;
}

export interface ScatterPlotModel {
  points: ScatterPlotPoint[];
  xDomain: [number, number];
  yDomain: [number, number];
  xTicks: number[];
  yTicks: number[];
  plotRect: { x: number; y: number; w: number; h: number };
  width: number;
  height: number;
}

function makeTicks(min: number, max: number, steps = 4): number[] {
  const span = max - min;
  const ticks: number[] = [];
  for (let i = 0; i <= steps; i += 1) {
    ticks.push(min + (span * i) / steps);
  }
  return ticks;
}

export function shortVariantLabel(variant: string, maxChars = 16): string {
  const clean = variant.trim();
  if (clean.length <= maxChars) return clean;
  return `${clean.slice(0, Math.max(0, maxChars - 1)).trimEnd()}…`;
}

export function buildLeaderboardScatterModel(
  entries: readonly LeaderboardEntry[],
  xKey: 'wikitext2_ppl' | 'peak_msa_distance',
  yKey: 'gsm8k_acc',
  options?: { width?: number; height?: number },
): ScatterPlotModel {
  const width = options?.width ?? 520;
  const height = options?.height ?? 250;
  const padL = 48;
  const padR = 24;
  const padT = 18;
  const padB = 38;
  const plotRect = {
    x: padL,
    y: padT,
    w: Math.max(width - padL - padR, 40),
    h: Math.max(height - padT - padB, 40),
  };

  const valid = entries.filter((entry) => {
    const xv = entry[xKey];
    const yv = entry[yKey];
    return typeof xv === 'number' && Number.isFinite(xv) && typeof yv === 'number' && Number.isFinite(yv);
  });

  if (valid.length === 0) {
    const xDomain: [number, number] = xKey === 'peak_msa_distance' ? [0, 1] : [0, 20];
    const yDomain: [number, number] = [0, 100];
    return {
      points: [],
      xDomain,
      yDomain,
      xTicks: makeTicks(xDomain[0], xDomain[1]),
      yTicks: makeTicks(yDomain[0], yDomain[1]),
      plotRect,
      width,
      height,
    };
  }

  const xValues = valid.map((e) => e[xKey] as number);
  const yValues = valid.map((e) => e[yKey] as number);

  let xDomain: [number, number];
  if (xKey === 'peak_msa_distance') {
    const maxX = Math.max(1, ...xValues);
    xDomain = [0, maxX];
  } else {
    const rawMin = Math.min(...xValues);
    const rawMax = Math.max(...xValues);
    const span = rawMax - rawMin;
    const pad = span > 0 ? span * 0.12 : Math.max(rawMax * 0.15, 0.5);
    xDomain = [Math.max(0, Math.floor((rawMin - pad) * 10) / 10), Math.ceil((rawMax + pad) * 10) / 10];
  }

  const rawYMin = Math.min(...yValues);
  const rawYMax = Math.max(...yValues);
  const ySpanRaw = rawYMax - rawYMin;
  const yPad = ySpanRaw > 0 ? ySpanRaw * 0.14 : 10;
  const yDomain: [number, number] = [
    Math.max(0, Math.floor((rawYMin - yPad) / 5) * 5),
    Math.min(100, Math.ceil((rawYMax + yPad) / 5) * 5),
  ];

  const xSpan = Math.max(xDomain[1] - xDomain[0], 1e-6);
  const ySpan = Math.max(yDomain[1] - yDomain[0], 1e-6);

  const clamp01 = (v: number) => Math.min(Math.max(v, 0), 1);
  const points: ScatterPlotPoint[] = valid.map((entry) => {
    const x = entry[xKey] as number;
    const y = entry[yKey] as number;
    const cx = plotRect.x + clamp01((x - xDomain[0]) / xSpan) * plotRect.w;
    const cy = plotRect.y + (1 - clamp01((y - yDomain[0]) / ySpan)) * plotRect.h;
    return {
      entry,
      x,
      y,
      cx,
      cy,
      colorVar: entry.family === 'quantization' ? 'var(--signal-msa)' : 'var(--signal-cka)',
      shortLabel: shortVariantLabel(entry.variant),
    };
  });

  return {
    points,
    xDomain,
    yDomain,
    xTicks: makeTicks(xDomain[0], xDomain[1]),
    yTicks: makeTicks(yDomain[0], yDomain[1]),
    plotRect,
    width,
    height,
  };
}

export function formatCorrelationPair(
  pearson: number | null,
  spearman: number | null,
): string {
  const r = typeof pearson === 'number' && Number.isFinite(pearson) ? pearson.toFixed(2) : '—';
  const rho = typeof spearman === 'number' && Number.isFinite(spearman) ? spearman.toFixed(2) : '—';
  return `r=${r} · ρ=${rho}`;
}

export function formatMetricValue(
  value: number | null | undefined,
  digits: number,
  suffix = '',
): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return `${value.toFixed(digits)}${suffix}`;
}

export function formatSignedDelta(
  delta: number | null | undefined,
  digits: number,
  suffix = '',
): string | null {
  if (typeof delta !== 'number' || !Number.isFinite(delta)) return null;
  return `${delta >= 0 ? '+' : ''}${delta.toFixed(digits)}${suffix}`;
}
