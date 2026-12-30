import { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowUp,
  ArrowUpDown,
  Camera,
} from 'lucide-react';
import {
  buildLeaderboardScatterModel,
  defaultSortDirection,
  filterAndSortEntries,
  formatCorrelationPair,
  formatMetricValue,
  formatSignedDelta,
  type FamilyFilter,
  type LeaderboardSortKey,
  type SortDirection,
} from '../lib/leaderboard';
import { downloadPngBlob, renderLeaderboardShareCard } from '../lib/shareCardCanvas';
import type { LeaderboardDataset } from '../types/atlas';
import { Badge } from './ui/Badge';
import { Button } from './ui/Button';
import { Panel, PanelHeader } from './ui/Panel';
import { SegmentedControl } from './ui/SegmentedControl';

interface LeaderboardViewProps {
  dataset: LeaderboardDataset | null;
  loading: boolean;
  unavailableReason: string | null;
  availableStudyIds?: ReadonlySet<string>;
  onInspectStudy: (studyId: string) => void;
  onBackToExplorer: () => void;
}

interface ScatterCardProps {
  title: string;
  subtitle: string;
  xLabel: string;
  xKey: 'wikitext2_ppl' | 'peak_msa_distance';
  entries: LeaderboardDataset['entries'];
  availableStudyIds?: ReadonlySet<string>;
  onInspectStudy: (studyId: string) => void;
}

function LeaderboardScatterCard({
  title,
  subtitle,
  xLabel,
  xKey,
  entries,
  availableStudyIds,
  onInspectStudy,
}: ScatterCardProps) {
  const model = useMemo(
    () => buildLeaderboardScatterModel(entries, xKey, 'gsm8k_acc'),
    [entries, xKey],
  );
  const { plotRect, width, height } = model;

  return (
    <Panel>
      <PanelHeader>
        <div className="min-w-0">
          <h2 className="text-xs font-medium text-[var(--text-primary)]">{title}</h2>
          <p className="font-mono text-[10px] text-[var(--text-muted)]">{subtitle}</p>
        </div>
        <div className="flex items-center gap-3 font-mono text-[10px] text-[var(--text-secondary)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[var(--signal-msa)]" />
            Quantization
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-[var(--signal-cka)]" />
            Lineage
          </span>
        </div>
      </PanelHeader>

      <div className="p-3.5">
        <div className="overflow-hidden rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-viewport)]">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="h-[240px] w-full"
            role="img"
            aria-label={`${title} scatter plot`}
          >
            <rect x={0} y={0} width={width} height={height} fill="var(--bg-viewport)" />

            {model.yTicks.map((tick, idx) => {
              const frac =
                model.yDomain[1] === model.yDomain[0]
                  ? 0
                  : (tick - model.yDomain[0]) / (model.yDomain[1] - model.yDomain[0]);
              const y = plotRect.y + (1 - frac) * plotRect.h;
              return (
                <g key={`y-${idx}`}>
                  <line
                    x1={plotRect.x}
                    y1={y}
                    x2={plotRect.x + plotRect.w}
                    y2={y}
                    stroke="var(--border-subtle)"
                    strokeWidth={1}
                    strokeDasharray={idx === 0 || idx === model.yTicks.length - 1 ? undefined : '2 3'}
                  />
                  <text
                    x={plotRect.x - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    fill="var(--text-muted)"
                    fontSize="10"
                    fontFamily="monospace"
                  >
                    {tick.toFixed(0)}%
                  </text>
                </g>
              );
            })}

            {model.xTicks.map((tick, idx) => {
              const frac =
                model.xDomain[1] === model.xDomain[0]
                  ? 0
                  : (tick - model.xDomain[0]) / (model.xDomain[1] - model.xDomain[0]);
              const x = plotRect.x + frac * plotRect.w;
              return (
                <g key={`x-${idx}`}>
                  <line
                    x1={x}
                    y1={plotRect.y}
                    x2={x}
                    y2={plotRect.y + plotRect.h}
                    stroke="var(--border-subtle)"
                    strokeWidth={1}
                    strokeDasharray={idx === 0 || idx === model.xTicks.length - 1 ? undefined : '2 3'}
                  />
                  <text
                    x={x}
                    y={plotRect.y + plotRect.h + 14}
                    textAnchor="middle"
                    fill="var(--text-muted)"
                    fontSize="10"
                    fontFamily="monospace"
                  >
                    {xKey === 'peak_msa_distance' ? tick.toFixed(2) : tick.toFixed(1)}
                  </text>
                </g>
              );
            })}

            <text
              x={plotRect.x + plotRect.w / 2}
              y={height - 6}
              textAnchor="middle"
              fill="var(--text-secondary)"
              fontSize="10"
              fontFamily="monospace"
            >
              {xLabel}
            </text>

            {model.points.length === 0 ? (
              <text
                x={plotRect.x + plotRect.w / 2}
                y={plotRect.y + plotRect.h / 2}
                textAnchor="middle"
                fill="var(--text-muted)"
                fontSize="11"
                fontFamily="monospace"
              >
                Awaiting paired downstream GSM8K evaluations
              </text>
            ) : (
              model.points.map((pt) => {
                const studyId = pt.entry.study_id;
                const canInspect =
                  studyId !== null && (!availableStudyIds || availableStudyIds.has(studyId));
                const nearRight = pt.cx > plotRect.x + plotRect.w * 0.72;
                const tooltip = `${pt.entry.variant} (${pt.entry.family}) · ${xKey === 'peak_msa_distance' ? `peak d_SR=${pt.x.toFixed(4)}` : `PPL=${pt.x.toFixed(2)}`} · GSM8K=${pt.y.toFixed(1)}%`;

                return (
                  <g
                    key={`${xKey}-${pt.entry.variant}`}
                    className={canInspect ? 'cursor-pointer' : undefined}
                    onClick={canInspect ? () => onInspectStudy(studyId) : undefined}
                  >
                    <circle
                      cx={pt.cx}
                      cy={pt.cy}
                      r={5.5}
                      fill={pt.colorVar}
                      stroke="var(--bg-surface)"
                      strokeWidth={1.5}
                    >
                      <title>{tooltip}</title>
                    </circle>
                    <text
                      x={pt.cx + (nearRight ? -9 : 9)}
                      y={pt.cy + 3}
                      textAnchor={nearRight ? 'end' : 'start'}
                      fill="var(--text-primary)"
                      fontSize="10"
                      fontFamily="monospace"
                    >
                      {pt.shortLabel}
                    </text>
                  </g>
                );
              })
            )}
          </svg>
        </div>
      </div>
    </Panel>
  );
}

interface SortHeaderProps {
  label: string;
  columnKey: LeaderboardSortKey;
  activeKey: LeaderboardSortKey;
  direction: SortDirection;
  align?: 'left' | 'right';
  onToggle: (key: LeaderboardSortKey) => void;
}

function SortHeader({
  label,
  columnKey,
  activeKey,
  direction,
  align = 'right',
  onToggle,
}: SortHeaderProps) {
  const isActive = columnKey === activeKey;
  const ariaSort = isActive ? (direction === 'asc' ? 'ascending' : 'descending') : 'none';

  return (
    <th
      scope="col"
      aria-sort={ariaSort}
      className={`px-3 py-2 font-mono text-[10px] font-medium uppercase tracking-wider whitespace-nowrap text-[var(--text-muted)] ${
        align === 'left' ? 'text-left' : 'text-right'
      }`}
    >
      <button
        type="button"
        onClick={() => onToggle(columnKey)}
        className={`inline-flex cursor-pointer items-center gap-1 transition-colors hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent)] ${
          isActive ? 'text-[var(--text-primary)]' : ''
        } ${align === 'right' ? 'flex-row-reverse' : ''}`}
      >
        <span>{label}</span>
        {isActive ? (
          direction === 'asc' ? (
            <ArrowUp className="h-3 w-3 shrink-0 text-[var(--accent)]" aria-hidden="true" />
          ) : (
            <ArrowDown className="h-3 w-3 shrink-0 text-[var(--accent)]" aria-hidden="true" />
          )
        ) : (
          <ArrowUpDown className="h-3 w-3 shrink-0 opacity-45" aria-hidden="true" />
        )}
      </button>
    </th>
  );
}

export function LeaderboardView({
  dataset,
  loading,
  unavailableReason,
  availableStudyIds,
  onInspectStudy,
  onBackToExplorer,
}: LeaderboardViewProps) {
  const [familyFilter, setFamilyFilter] = useState<FamilyFilter>('all');
  const [sortKey, setSortKey] = useState<LeaderboardSortKey>('peak_msa_distance');
  const [direction, setDirection] = useState<SortDirection>('desc');
  const [exportingPng, setExportingPng] = useState<boolean>(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const visibleEntries = useMemo(
    () =>
      dataset
        ? filterAndSortEntries(dataset.entries, {
            family: familyFilter,
            sortKey,
            direction,
          })
        : [],
    [dataset, familyFilter, sortKey, direction],
  );

  const counts = useMemo(() => {
    const entries = dataset?.entries ?? [];
    let quant = 0;
    let lineage = 0;
    let totalDegenerate = 0;
    let maxDegenerate = 0;
    for (const entry of entries) {
      if (entry.family === 'quantization') quant += 1;
      else lineage += 1;
      totalDegenerate += entry.degenerate_layers;
      if (entry.degenerate_layers > maxDegenerate) maxDegenerate = entry.degenerate_layers;
    }
    return { total: entries.length, quant, lineage, totalDegenerate, maxDegenerate };
  }, [dataset]);

  const handleToggleSort = (nextKey: LeaderboardSortKey) => {
    if (nextKey === sortKey) {
      setDirection((prev) => (prev === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(nextKey);
      setDirection(defaultSortDirection(nextKey));
    }
  };

  const handleExportPng = async () => {
    if (!dataset || exportingPng) return;
    setExportingPng(true);
    setExportError(null);
    try {
      const blob = await renderLeaderboardShareCard(dataset);
      downloadPngBlob(blob, 'manifolddiff-leaderboard.png');
    } catch (err) {
      setExportError(err instanceof Error ? err.message : String(err));
    } finally {
      setExportingPng(false);
    }
  };

  if (loading) {
    return (
      <div className="flex min-h-[420px] items-center justify-center rounded-[6px] border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <div className="flex items-center gap-2 font-mono text-xs text-[var(--text-secondary)]">
          <Activity className="h-3.5 w-3.5 animate-pulse text-[var(--accent)]" aria-hidden="true" />
          <span>Loading Quantization Geometry Collapse Leaderboard…</span>
        </div>
      </div>
    );
  }

  if (!dataset) {
    return (
      <Panel className="min-h-[340px] justify-center p-6">
        <div className="mx-auto max-w-xl space-y-3 text-center">
          <div className="inline-flex items-center gap-1.5 rounded-[4px] border border-[var(--signal-warn-border)] bg-[var(--signal-warn-bg)] px-2 py-1 font-mono text-[10px] font-medium text-[var(--signal-warn-text)]">
            <AlertTriangle className="h-3 w-3" aria-hidden="true" />
            <span>Static Leaderboard Pending</span>
          </div>
          <h1 className="text-base font-semibold tracking-tight text-[var(--text-primary)]">
            Leaderboard dataset not published yet
          </h1>
          <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
            This deployment has not published a validated <code>/data/leaderboard.json</code>{' '}
            artifact yet. Existing 3D geometry studies remain fully available in the Explorer.
          </p>
          {unavailableReason && (
            <p className="font-mono text-[10px] text-[var(--text-muted)]">{unavailableReason}</p>
          )}
          <div className="pt-2">
            <Button variant="secondary" size="sm" onClick={onBackToExplorer}>
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Back to 3D Explorer</span>
            </Button>
          </div>
        </div>
      </Panel>
    );
  }

  const filterOptions = [
    { value: 'all' as const, label: `All (${counts.total})` },
    { value: 'quantization' as const, label: `Quantization (${counts.quant})` },
    { value: 'lineage' as const, label: `Lineage (${counts.lineage})` },
  ];

  const dateLabel = /^\d{4}-\d{2}-\d{2}/.test(dataset.generated_at_utc)
    ? dataset.generated_at_utc.slice(0, 10)
    : dataset.generated_at_utc;

  return (
    <div className="flex flex-col gap-4">
      {/* Leaderboard Header Row */}
      <section
        aria-label="Leaderboard header"
        className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-3.5"
      >
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-base font-semibold tracking-tight text-[var(--text-primary)]">
              Quantization Geometry Collapse Leaderboard
            </h1>
            <Badge tone="accent">Perplexity vs. Pullback d_SR</Badge>
            <Badge tone="neutral">{dataset.gpu}</Badge>
          </div>
          <p className="font-mono text-xs text-[var(--text-secondary)]">
            Anchor: {dataset.anchor_model} · {counts.total} variants · Schema v
            {dataset.schema_version} · Updated {dateLabel}
          </p>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          <Button
            variant="secondary"
            size="sm"
            disabled={exportingPng}
            onClick={() => void handleExportPng()}
            title="Export 2400×1350 warm-paper editorial leaderboard PNG"
          >
            <Camera className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{exportingPng ? 'Exporting…' : 'Export Leaderboard PNG'}</span>
          </Button>
        </div>
      </section>

      {exportError && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-[6px] border border-[var(--signal-danger-border)] bg-[var(--signal-danger-bg)] px-3.5 py-2.5 text-xs text-[var(--signal-danger-text)]"
        >
          <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{exportError}</span>
        </div>
      )}

      {/* Hairline 4-Column Correlation & Summary Strip */}
      <section
        aria-label="Leaderboard correlation telemetry"
        className="grid grid-cols-2 overflow-hidden rounded-[6px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] lg:grid-cols-4"
      >
        <div className="border-r border-b border-[var(--border-subtle)] px-4 py-3 lg:border-b-0">
          <div className="flex items-center gap-1.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--signal-cka)]" />
            <span>PPL vs. GSM8K</span>
          </div>
          <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--text-primary)]">
            {formatCorrelationPair(
              dataset.correlations.ppl_vs_gsm8k_pearson,
              dataset.correlations.ppl_vs_gsm8k_spearman,
            )}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-[var(--text-muted)]">
            extrinsic perplexity baseline (quantization variants)
          </div>
        </div>

        <div className="border-b border-[var(--border-subtle)] px-4 py-3 lg:border-r lg:border-b-0">
          <div className="flex items-center gap-1.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--signal-msa)]" />
            <span>Peak d_SR vs. GSM8K</span>
          </div>
          <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--text-primary)]">
            {formatCorrelationPair(
              dataset.correlations.d_sr_vs_gsm8k_pearson,
              dataset.correlations.d_sr_vs_gsm8k_spearman,
            )}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-[var(--text-muted)]">
            intrinsic Fisher-Rao pullback (quantization variants)
          </div>
        </div>

        <div className="border-r border-[var(--border-subtle)] px-4 py-3">
          <div className="flex items-center gap-1.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)]" />
            <span>Variants Benchmarked</span>
          </div>
          <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--text-primary)]">
            {counts.total}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-[var(--text-muted)]">
            {counts.quant} quantization · {counts.lineage} lineage
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="flex items-center gap-1.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{
                backgroundColor:
                  counts.totalDegenerate > 0 ? 'var(--signal-warn)' : 'var(--signal-ok)',
              }}
            />
            <span>Degenerate SPD Layers</span>
          </div>
          <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--text-primary)]">
            {counts.totalDegenerate}
          </div>
          <div className="mt-0.5 font-mono text-[10px] text-[var(--text-muted)]">
            max {counts.maxDegenerate} in a single variant
          </div>
        </div>
      </section>

      {/* Dual SVG Scatter Plots */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <LeaderboardScatterCard
          title="WikiText-2 PPL vs. GSM8K"
          subtitle="Lower perplexity does not guarantee reasoning fidelity"
          xLabel="WikiText-2 Perplexity (lower is better)"
          xKey="wikitext2_ppl"
          entries={visibleEntries}
          availableStudyIds={availableStudyIds}
          onInspectStudy={onInspectStudy}
        />
        <LeaderboardScatterCard
          title="Peak Fisher-Rao d_SR vs. GSM8K"
          subtitle="Intrinsic pullback distance tracks downstream reasoning collapse"
          xLabel="Peak Fisher-Rao d_SR (lower is closer to anchor)"
          xKey="peak_msa_distance"
          entries={visibleEntries}
          availableStudyIds={availableStudyIds}
          onInspectStudy={onInspectStudy}
        />
      </div>

      {/* Sortable Variant Leaderboard Table */}
      <Panel>
        <PanelHeader>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-xs font-medium text-[var(--text-primary)]">
              Benchmark Matrix ({visibleEntries.length})
            </h2>
            <span className="font-mono text-[10px] text-[var(--text-muted)]">
              Click column headers to sort · nulls always sort last
            </span>
          </div>
          <SegmentedControl
            options={filterOptions}
            value={familyFilter}
            onChange={setFamilyFilter}
            ariaLabel="Filter leaderboard variants by family"
          />
        </PanelHeader>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[960px] border-collapse text-left">
            <thead className="border-b border-[var(--border-subtle)] bg-[var(--bg-subtle)]">
              <tr>
                <SortHeader
                  label="Variant"
                  columnKey="variant"
                  activeKey={sortKey}
                  direction={direction}
                  align="left"
                  onToggle={handleToggleSort}
                />
                <th
                  scope="col"
                  className="px-3 py-2 font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]"
                >
                  Family
                </th>
                <SortHeader
                  label="Bits"
                  columnKey="bits"
                  activeKey={sortKey}
                  direction={direction}
                  onToggle={handleToggleSort}
                />
                <SortHeader
                  label="VRAM"
                  columnKey="vram_gb"
                  activeKey={sortKey}
                  direction={direction}
                  onToggle={handleToggleSort}
                />
                <SortHeader
                  label="PPL (Δ)"
                  columnKey="wikitext2_ppl"
                  activeKey={sortKey}
                  direction={direction}
                  onToggle={handleToggleSort}
                />
                <SortHeader
                  label="GSM8K (Δ)"
                  columnKey="gsm8k_acc"
                  activeKey={sortKey}
                  direction={direction}
                  onToggle={handleToggleSort}
                />
                <SortHeader
                  label="HumanEval"
                  columnKey="humaneval_pass1"
                  activeKey={sortKey}
                  direction={direction}
                  onToggle={handleToggleSort}
                />
                <SortHeader
                  label="Mean CKA"
                  columnKey="mean_cka"
                  activeKey={sortKey}
                  direction={direction}
                  onToggle={handleToggleSort}
                />
                <SortHeader
                  label="Peak d_SR"
                  columnKey="peak_msa_distance"
                  activeKey={sortKey}
                  direction={direction}
                  onToggle={handleToggleSort}
                />
                <SortHeader
                  label="Gap"
                  columnKey="max_divergence_gap"
                  activeKey={sortKey}
                  direction={direction}
                  onToggle={handleToggleSort}
                />
                <SortHeader
                  label="Degen"
                  columnKey="degenerate_layers"
                  activeKey={sortKey}
                  direction={direction}
                  onToggle={handleToggleSort}
                />
                <th
                  scope="col"
                  className="px-3 py-2 text-right font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]"
                >
                  3D Mesh
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)] font-mono text-[11px] tabular-nums">
              {visibleEntries.map((entry) => {
                const pplDelta = formatSignedDelta(entry.ppl_delta, 2);
                const gsmDelta = formatSignedDelta(entry.gsm8k_delta, 1, '%');
                const heDelta = formatSignedDelta(entry.humaneval_delta, 1, '%');
                const canInspect =
                  entry.study_id !== null &&
                  (!availableStudyIds || availableStudyIds.has(entry.study_id));

                return (
                  <tr
                    key={`${entry.family}-${entry.variant}-${entry.study_id ?? 'none'}`}
                    className="transition-colors hover:bg-[var(--bg-hover)]"
                  >
                    <td className="max-w-[230px] px-3 py-2.5">
                      <div className="truncate font-semibold text-[var(--text-primary)]">
                        {entry.variant}
                      </div>
                      {entry.notes && (
                        <div
                          className="truncate font-sans text-[10px] text-[var(--text-muted)]"
                          title={entry.notes}
                        >
                          {entry.notes}
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2.5">
                      <Badge tone={entry.family === 'quantization' ? 'accent' : 'neutral'}>
                        {entry.family === 'quantization' ? 'quant' : 'lineage'}
                      </Badge>
                    </td>
                    <td className="px-3 py-2.5 text-right text-[var(--text-secondary)]">
                      {entry.bits.toFixed(1)}b
                    </td>
                    <td className="px-3 py-2.5 text-right text-[var(--text-secondary)]">
                      {entry.vram_gb.toFixed(1)} GB
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      <div className="text-[var(--text-primary)]">
                        {formatMetricValue(entry.wikitext2_ppl, 2)}
                      </div>
                      {pplDelta && (
                        <div
                          className={`text-[10px] ${
                            (entry.ppl_delta ?? 0) > 0.5
                              ? 'text-[var(--signal-warn-text)]'
                              : 'text-[var(--text-muted)]'
                          }`}
                        >
                          {pplDelta}
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      <div className="text-[var(--text-primary)]">
                        {formatMetricValue(entry.gsm8k_acc, 1, '%')}
                      </div>
                      {gsmDelta && (
                        <div
                          className={`text-[10px] ${
                            (entry.gsm8k_delta ?? 0) < -2
                              ? 'text-[var(--signal-danger-text)]'
                              : (entry.gsm8k_delta ?? 0) > 1
                                ? 'text-[var(--signal-ok-text)]'
                                : 'text-[var(--text-muted)]'
                          }`}
                        >
                          {gsmDelta}
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      <div className="text-[var(--text-secondary)]">
                        {formatMetricValue(entry.humaneval_pass1, 1, '%')}
                      </div>
                      {heDelta && (
                        <div className="text-[10px] text-[var(--text-muted)]">{heDelta}</div>
                      )}
                    </td>
                    <td className="px-3 py-2.5 text-right text-[var(--text-secondary)]">
                      {entry.mean_cka.toFixed(4)}
                    </td>
                    <td className="px-3 py-2.5 text-right font-semibold text-[var(--signal-msa)]">
                      {entry.peak_msa_distance.toFixed(4)}
                    </td>
                    <td className="px-3 py-2.5 text-right text-[var(--text-primary)]">
                      {entry.max_divergence_gap >= 0 ? '+' : ''}
                      {entry.max_divergence_gap.toFixed(4)}
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      <span
                        className={
                          entry.degenerate_layers > 0
                            ? 'text-[var(--signal-warn-text)]'
                            : 'text-[var(--signal-ok-text)]'
                        }
                      >
                        {entry.degenerate_layers}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      {canInspect && entry.study_id ? (
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => onInspectStudy(entry.study_id!)}
                        >
                          <span>Inspect 3D →</span>
                        </Button>
                      ) : (
                        <span className="font-mono text-[10px] text-[var(--text-muted)]">
                          No 3D mesh
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
