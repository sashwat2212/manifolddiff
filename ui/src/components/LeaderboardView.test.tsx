import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import type { LeaderboardDataset, LeaderboardEntry } from '../types/atlas';
import { LeaderboardView } from './LeaderboardView';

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

function makeDataset(): LeaderboardDataset {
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
    entries: [
      makeEntry(),
      makeEntry({
        study_id: 'qwen7b-bf16-vs-w4a16',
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
      makeEntry({
        study_id: null,
        variant: 'gguf-q2k',
        bits: 2.7,
        vram_gb: 3.1,
        wikitext2_ppl: 12.9,
        ppl_delta: 5.8,
        gsm8k_acc: 28.4,
        gsm8k_delta: -39.9,
        humaneval_pass1: null,
        humaneval_delta: null,
        mean_cka: 0.612,
        mean_msa_distance: 0.911,
        peak_msa_distance: 0.985,
        max_divergence_gap: 0.54,
        degenerate_layers: 14,
      }),
      makeEntry({
        study_id: 'qwen7b-math-vs-r1-distill',
        variant: 'math-vs-r1-distill',
        family: 'lineage',
        bits: 16,
        vram_gb: 15.2,
        wikitext2_ppl: null,
        ppl_delta: null,
        gsm8k_acc: 88.0,
        gsm8k_delta: 12.0,
        humaneval_pass1: 64.0,
        humaneval_delta: 9.0,
        mean_cka: 0.94,
        mean_msa_distance: 0.35,
        peak_msa_distance: 0.51,
        max_divergence_gap: 0.28,
        degenerate_layers: 0,
      }),
    ],
  };
}

describe('LeaderboardView (SSR markup)', () => {
  it('renders correlations, dual scatter SVGs, sortable headers, Inspect 3D action, and Export PNG button', () => {
    const html = renderToStaticMarkup(
      <LeaderboardView
        dataset={makeDataset()}
        loading={false}
        unavailableReason={null}
        availableStudyIds={new Set(['qwen7b-bf16-vs-nf4', 'qwen7b-bf16-vs-w4a16'])}
        onInspectStudy={vi.fn()}
        onBackToExplorer={vi.fn()}
      />,
    );

    expect(html).toContain('Quantization Geometry Collapse Leaderboard');
    expect(html).toContain('Qwen/Qwen2.5-7B-Instruct');
    expect(html).toContain('NVIDIA A100-SXM4-80GB');
    expect(html).toContain('r=-0.41');
    expect(html).toContain('r=-0.94');
    expect(html).toContain('extrinsic perplexity baseline (quantization variants)');
    expect(html).toContain('intrinsic Fisher-Rao pullback (quantization variants)');
    expect(html).toContain('WikiText-2 PPL vs. GSM8K');
    expect(html).toContain('Peak Fisher-Rao d_SR vs. GSM8K');
    expect(html).toContain('Export Leaderboard PNG');
    expect(html).toContain('Inspect 3D →');
    expect(html).toContain('nf4-bnb');
    expect(html).toContain('awq-w4a16');
    expect(html).toContain('gguf-q2k');
    expect(html).toContain('math-vs-r1-distill');
    expect(html).toContain('aria-sort="descending"');
    // Uses CSS design tokens instead of hardcoded warm-paper editorial background
    expect(html).toContain('var(--bg-surface)');
    expect(html).not.toContain('#F6F3ED');
    // Unlinked study_id or study missing from manifest must not claim Inspect 3D
    expect(html).toContain('No 3D mesh');
  });

  it('renders graceful unavailable state when /data/leaderboard.json is absent', () => {
    const html = renderToStaticMarkup(
      <LeaderboardView
        dataset={null}
        loading={false}
        unavailableReason="Unexpected content-type: text/html"
        availableStudyIds={new Set()}
        onInspectStudy={vi.fn()}
        onBackToExplorer={vi.fn()}
      />,
    );

    expect(html).toContain('Leaderboard dataset not published yet');
    expect(html).toContain('Back to 3D Explorer');
    expect(html).toContain('Unexpected content-type: text/html');
  });

  it('renders loading state before leaderboard fetch settles', () => {
    const html = renderToStaticMarkup(
      <LeaderboardView
        dataset={null}
        loading={true}
        unavailableReason={null}
        availableStudyIds={new Set()}
        onInspectStudy={vi.fn()}
        onBackToExplorer={vi.fn()}
      />,
    );

    expect(html).toContain('Loading Quantization Geometry Collapse Leaderboard');
  });
});
