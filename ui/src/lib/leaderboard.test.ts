import { describe, expect, it, vi } from 'vitest';
import type { LeaderboardDataset, LeaderboardEntry } from '../types/atlas';
import {
  buildLeaderboardScatterModel,
  defaultSortDirection,
  fetchLeaderboardDataset,
  filterAndSortEntries,
  findLeaderboardEntryForStudy,
  parseLeaderboardPayload,
} from './leaderboard';

function makeEntry(overrides: Partial<LeaderboardEntry> = {}): LeaderboardEntry {
  return {
    study_id: 'qwen7b-bf16-vs-nf4',
    variant: 'nf4-bnb',
    family: 'quantization',
    bits: 4,
    vram_gb: 5.4,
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
    notes: 'High CKA masks sharp pullback distortion.',
    ...overrides,
  };
}

function makeDataset(entries: LeaderboardEntry[] = [makeEntry()]): LeaderboardDataset {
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

describe('leaderboard schema & SPA 404-as-200 guards', () => {
  it('parses a valid LeaderboardDataset payload and rejects invalid payloads', () => {
    const valid = makeDataset();
    expect(parseLeaderboardPayload(valid)).toEqual(valid);

    expect(parseLeaderboardPayload({ ...valid, entries: [{ broken: true }] })).toBeNull();
    expect(
      parseLeaderboardPayload(
        makeDataset([makeEntry({ study_id: '../etc/passwd' })]),
      ),
    ).toBeNull();
    expect(
      parseLeaderboardPayload(
        makeDataset([makeEntry({ gsm8k_acc: 120 })]),
      ),
    ).toBeNull();
    expect(
      parseLeaderboardPayload(
        makeDataset([makeEntry({ wikitext2_ppl: -1.5 })]),
      ),
    ).toBeNull();
  });

  it('rejects Cloudflare SPA 404-as-200 HTML responses cleanly', async () => {
    const htmlFetch = vi.fn<typeof fetch>().mockResolvedValue(
      new Response('<!doctype html><html><body>SPA</body></html>', {
        status: 200,
        headers: { 'content-type': 'text/html; charset=utf-8' },
      }),
    );

    const result = await fetchLeaderboardDataset(htmlFetch);
    expect(result.status).toBe('unavailable');
    if (result.status === 'unavailable') {
      expect(result.reason).toMatch(/content-type/i);
    }
  });

  it('treats 204 No Content as cleanly unavailable (no leaderboard dataset published)', async () => {
    const noContent = vi.fn<typeof fetch>().mockResolvedValue(new Response(null, { status: 204 }));
    const result = await fetchLeaderboardDataset(noContent);
    expect(result).toEqual({
      status: 'unavailable',
      reason: 'No leaderboard dataset published',
    });
  });

  it('rejects HTTP errors, invalid JSON, schema failures, and network errors', async () => {
    const notFound = vi.fn<typeof fetch>().mockResolvedValue(
      new Response('Not found', { status: 404 }),
    );
    expect((await fetchLeaderboardDataset(notFound)).status).toBe('unavailable');

    const badJson = vi.fn<typeof fetch>().mockResolvedValue(
      new Response('{not json', {
        status: 200,
        headers: { 'content-type': 'application/json' },
      }),
    );
    expect((await fetchLeaderboardDataset(badJson)).status).toBe('unavailable');

    const badSchema = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ schema_version: '1.0.0', entries: [] }), {
        status: 200,
        headers: { 'content-type': 'application/json; charset=utf-8' },
      }),
    );
    expect((await fetchLeaderboardDataset(badSchema)).status).toBe('unavailable');

    const offline = vi.fn<typeof fetch>().mockRejectedValue(new TypeError('Failed to fetch'));
    expect((await fetchLeaderboardDataset(offline)).status).toBe('unavailable');
  });

  it('returns parsed dataset when content-type is application/json and schema matches', async () => {
    const dataset = makeDataset();
    const okFetch = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify(dataset), {
        status: 200,
        headers: { 'content-type': 'application/json; charset=utf-8' },
      }),
    );

    const result = await fetchLeaderboardDataset(okFetch);
    expect(result).toEqual({ status: 'ok', dataset });
  });
});

describe('leaderboard filtering, sorting, and lookup', () => {
  const entries = [
    makeEntry({
      study_id: 'qwen7b-bf16-vs-nf4',
      variant: 'nf4-bnb',
      family: 'quantization',
      wikitext2_ppl: 7.42,
      gsm8k_acc: 61.5,
      peak_msa_distance: 0.96,
    }),
    makeEntry({
      study_id: 'qwen7b-bf16-vs-w4a16',
      variant: 'awq-w4a16',
      family: 'quantization',
      wikitext2_ppl: 6.18,
      gsm8k_acc: 79.2,
      peak_msa_distance: 0.68,
    }),
    makeEntry({
      study_id: 'qwen7b-base-vs-instruct',
      variant: 'base-vs-instruct',
      family: 'lineage',
      bits: 16,
      vram_gb: 15.2,
      wikitext2_ppl: null,
      gsm8k_acc: null,
      peak_msa_distance: 0.59,
    }),
  ];

  it('uses sensible default sort directions per metric column', () => {
    expect(defaultSortDirection('peak_msa_distance')).toBe('desc');
    expect(defaultSortDirection('gsm8k_acc')).toBe('desc');
    expect(defaultSortDirection('wikitext2_ppl')).toBe('asc');
    expect(defaultSortDirection('bits')).toBe('asc');
    expect(defaultSortDirection('variant')).toBe('asc');
  });

  it('sorts numerically across peak_msa_distance, gsm8k_acc, and wikitext2_ppl with nulls last', () => {
    const byPeakDesc = filterAndSortEntries(entries, {
      sortKey: 'peak_msa_distance',
      direction: 'desc',
    });
    expect(byPeakDesc.map((e) => e.variant)).toEqual([
      'nf4-bnb',
      'awq-w4a16',
      'base-vs-instruct',
    ]);

    const byGsmDesc = filterAndSortEntries(entries, {
      sortKey: 'gsm8k_acc',
      direction: 'desc',
    });
    expect(byGsmDesc.map((e) => e.variant)).toEqual([
      'awq-w4a16',
      'nf4-bnb',
      'base-vs-instruct',
    ]);

    const byGsmAsc = filterAndSortEntries(entries, {
      sortKey: 'gsm8k_acc',
      direction: 'asc',
    });
    expect(byGsmAsc.map((e) => e.variant)).toEqual([
      'nf4-bnb',
      'awq-w4a16',
      'base-vs-instruct',
    ]);

    const byPplAsc = filterAndSortEntries(entries, {
      sortKey: 'wikitext2_ppl',
      direction: 'asc',
    });
    expect(byPplAsc.map((e) => e.variant)).toEqual([
      'awq-w4a16',
      'nf4-bnb',
      'base-vs-instruct',
    ]);
  });

  it('filters by family without mutating input array', () => {
    const snapshot = entries.map((e) => e.variant);
    const quantOnly = filterAndSortEntries(entries, {
      family: 'quantization',
      sortKey: 'peak_msa_distance',
      direction: 'desc',
    });
    const lineageOnly = filterAndSortEntries(entries, {
      family: 'lineage',
      sortKey: 'peak_msa_distance',
      direction: 'desc',
    });

    expect(quantOnly).toHaveLength(2);
    expect(lineageOnly.map((e) => e.variant)).toEqual(['base-vs-instruct']);
    expect(entries.map((e) => e.variant)).toEqual(snapshot);
  });

  it('finds matching entry by study_id and ignores null study_id', () => {
    const ds = makeDataset([
      ...entries,
      makeEntry({ study_id: null, variant: 'unlinked-row' }),
    ]);
    expect(findLeaderboardEntryForStudy(ds, 'qwen7b-bf16-vs-w4a16')?.variant).toBe('awq-w4a16');
    expect(findLeaderboardEntryForStudy(ds, 'missing-study')).toBeUndefined();
    expect(findLeaderboardEntryForStudy(null, 'qwen7b-bf16-vs-nf4')).toBeUndefined();
    expect(findLeaderboardEntryForStudy(ds, undefined)).toBeUndefined();
  });
});

describe('buildLeaderboardScatterModel', () => {
  it('filters out null metrics and maps finite points inside SVG plot bounds', () => {
    const entries = [
      makeEntry({ variant: 'nf4-bnb', wikitext2_ppl: 7.42, gsm8k_acc: 61.5, peak_msa_distance: 0.96 }),
      makeEntry({ variant: 'awq-w4a16', wikitext2_ppl: 6.18, gsm8k_acc: 79.2, peak_msa_distance: 0.68 }),
      makeEntry({ variant: 'lineage', family: 'lineage', wikitext2_ppl: null, gsm8k_acc: null, peak_msa_distance: 0.4 }),
    ];

    const model = buildLeaderboardScatterModel(entries, 'wikitext2_ppl', 'gsm8k_acc');
    expect(model.points).toHaveLength(2);
    for (const pt of model.points) {
      expect(Number.isFinite(pt.cx)).toBe(true);
      expect(Number.isFinite(pt.cy)).toBe(true);
      expect(pt.cx).toBeGreaterThanOrEqual(model.plotRect.x);
      expect(pt.cx).toBeLessThanOrEqual(model.plotRect.x + model.plotRect.w);
      expect(pt.cy).toBeGreaterThanOrEqual(model.plotRect.y);
      expect(pt.cy).toBeLessThanOrEqual(model.plotRect.y + model.plotRect.h);
    }
    expect(model.points[0]?.colorVar).toBe('var(--signal-msa)');

    const dsrModel = buildLeaderboardScatterModel(entries, 'peak_msa_distance', 'gsm8k_acc');
    expect(dsrModel.points).toHaveLength(2);
    expect(dsrModel.xDomain).toEqual([0, 1]);
  });

  it('handles empty and single-point datasets without NaN coordinates', () => {
    const empty = buildLeaderboardScatterModel([], 'wikitext2_ppl', 'gsm8k_acc');
    expect(empty.points).toHaveLength(0);
    expect(empty.xTicks.every(Number.isFinite)).toBe(true);

    const single = buildLeaderboardScatterModel(
      [makeEntry({ wikitext2_ppl: 6.5, gsm8k_acc: 75 })],
      'wikitext2_ppl',
      'gsm8k_acc',
    );
    expect(single.points).toHaveLength(1);
    expect(Number.isFinite(single.points[0]!.cx)).toBe(true);
    expect(Number.isFinite(single.points[0]!.cy)).toBe(true);
  });
});
