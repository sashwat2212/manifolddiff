import { describe, expect, it } from 'vitest';
import { buildAtlasPermalink, parseAtlasUrlState } from './urlState';

describe('urlState deep-link parser & permalink builder', () => {
  it('parses ?study=&layer=&view= query parameters', () => {
    const parsed = parseAtlasUrlState('?study=qwen3b-bf16-vs-nf4&layer=4&view=cka', '/');
    expect(parsed).toEqual({
      studyId: 'qwen3b-bf16-vs-nf4',
      layerIdx: 4,
      view: 'cka',
    });
  });

  it('supports /atlas/<study>?layer=<idx>&metric=msa deep links (with or without trailing slash)', () => {
    const parsed = parseAtlasUrlState('?layer=2&metric=msa', '/atlas/vision-vit-vs-convnext');
    expect(parsed).toEqual({
      studyId: 'vision-vit-vs-convnext',
      layerIdx: 2,
      view: 'msa',
    });

    const trailing = parseAtlasUrlState('?layer=1&view=cka', '/atlas/vision-vit-vs-convnext/');
    expect(trailing).toEqual({
      studyId: 'vision-vit-vs-convnext',
      layerIdx: 1,
      view: 'cka',
    });
  });

  it('rejects malformed study slugs and out-of-range layer params', () => {
    const parsed = parseAtlasUrlState('?study=../etc/passwd&layer=-5&view=unknown', '/');
    expect(parsed).toEqual({});
  });

  it('builds canonical shareable permalinks', () => {
    const link = buildAtlasPermalink('https://atlas.manifolddiff.dev', '/', {
      studyId: 'qwen3b-bf16-vs-nf4',
      layerIdx: 3,
      view: 'msa',
    });
    expect(link).toBe(
      'https://atlas.manifolddiff.dev/?study=qwen3b-bf16-vs-nf4&layer=3&view=msa',
    );
  });

  it('parses and preserves ?tab=leaderboard across permalink round-trips', () => {
    const parsed = parseAtlasUrlState('?tab=leaderboard&study=qwen7b-bf16-vs-nf4&layer=5&view=cka', '/');
    expect(parsed).toEqual({
      studyId: 'qwen7b-bf16-vs-nf4',
      layerIdx: 5,
      view: 'cka',
      tab: 'leaderboard',
    });

    const invalidTab = parseAtlasUrlState('?tab=settings', '/');
    expect(invalidTab).toEqual({});

    const link = buildAtlasPermalink('https://atlas.manifolddiff.dev', '/', {
      studyId: 'qwen7b-bf16-vs-nf4',
      layerIdx: 5,
      view: 'cka',
      tab: 'leaderboard',
    });
    expect(link).toBe(
      'https://atlas.manifolddiff.dev/?study=qwen7b-bf16-vs-nf4&layer=5&view=cka&tab=leaderboard',
    );

    const explorerLink = buildAtlasPermalink('https://atlas.manifolddiff.dev', '/', {
      studyId: 'qwen7b-bf16-vs-nf4',
      layerIdx: 5,
      view: 'msa',
      tab: 'explorer',
    });
    expect(explorerLink).toBe(
      'https://atlas.manifolddiff.dev/?study=qwen7b-bf16-vs-nf4&layer=5&view=msa',
    );
  });
});
