// src/components/LightRagGraphView.tsx
import type { GraphEdge, GraphNode } from "@/types/rag";
import { X } from "lucide-react";
import { useId, useMemo, useState } from "react";

interface LightRagGraphViewProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  matchedEntities?: string[];
  height?: number;
}

interface LaidOutNode extends GraphNode {
  x: number;
  y: number;
  labelDx: number;
  labelDy: number;
  anchor: "start" | "middle" | "end";
}

/** Deterministic two-ring circular layout — no physics engine dependency
 * needed for subgraphs of this size (typically a few dozen nodes). Matched
 * entities sit on the inner ring, the rest outside, and labels are pushed
 * radially outward so they don't collide with the node centre. */
function layoutNodes(nodes: GraphNode[], matched: Set<string>, width: number, height: number): LaidOutNode[] {
  const cx = width / 2;
  const cy = height / 2;
  const inner = nodes.filter((n) => matched.has(n.id));
  const outer = nodes.filter((n) => !matched.has(n.id));
  const rOuter = Math.min(width, height) / 2 - 52;
  const rInner = Math.max(44, rOuter * 0.52);

  const place = (n: GraphNode, i: number, count: number, radius: number): LaidOutNode => {
    const angle = (2 * Math.PI * i) / Math.max(count, 1) - Math.PI / 2;
    const x = cx + radius * Math.cos(angle);
    const y = cy + radius * Math.sin(angle);
    const cos = Math.cos(angle);
    const anchor = cos > 0.35 ? "start" : cos < -0.35 ? "end" : "middle";
    return {
      ...n,
      x,
      y,
      labelDx: cos * 9,
      labelDy: Math.sin(angle) > 0.4 ? 12 : Math.sin(angle) < -0.4 ? -9 : 3,
      anchor,
    };
  };

  return [
    ...outer.map((n, i) => place(n, i, outer.length, rOuter)),
    ...inner.map((n, i) => place(n, i, inner.length, rInner)),
  ];
}

function truncateLabel(id: string): string {
  return id.length > 20 ? `${id.slice(0, 18)}…` : id;
}

export function LightRagGraphView({ nodes, edges, matchedEntities = [], height = 340 }: LightRagGraphViewProps) {
  const width = 560;
  const [hovered, setHovered] = useState<string | null>(null);
  const [selected, setSelected] = useState<GraphNode | null>(null);
  const markerId = useId().replace(/[^a-zA-Z0-9]/g, "");

  const matchedSet = useMemo(() => new Set(matchedEntities), [matchedEntities]);
  const laidOut = useMemo(() => layoutNodes(nodes, matchedSet, width, height), [nodes, matchedSet, height]);
  const posById = useMemo(() => new Map(laidOut.map((n) => [n.id, n])), [laidOut]);

  const selectedEdges = useMemo(() => {
    if (!selected) return { out: [] as GraphEdge[], inn: [] as GraphEdge[] };
    return {
      out: edges.filter((e) => e.source === selected.id),
      inn: edges.filter((e) => e.target === selected.id),
    };
  }, [selected, edges]);

  if (nodes.length === 0) {
    return <p className="rounded-lg border border-border bg-panel px-3 py-2.5 text-xs text-ink-faint">No subgraph data for this query.</p>;
  }

  const selectNode = (n: GraphNode) => setSelected((s) => (s?.id === n.id ? null : n));

  return (
    <div className="space-y-2">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`Knowledge subgraph with ${nodes.length} entities and ${edges.length} relationships. Tab to a node and press Enter to inspect it.`}
        className="w-full rounded-xl border border-border bg-panel"
      >
        <defs>
          <marker id={`arrow-${markerId}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="rgba(24,24,27,0.3)" />
          </marker>
        </defs>

        {edges.map((e, i) => {
          const s = posById.get(e.source);
          const t = posById.get(e.target);
          if (!s || !t) return null;
          const active = hovered === e.source || hovered === e.target || selected?.id === e.source || selected?.id === e.target;
          return (
            <g key={`${e.source}-${e.target}-${i}`}>
              <line
                x1={s.x}
                y1={s.y}
                x2={t.x}
                y2={t.y}
                stroke={active ? "rgba(13,148,136,0.55)" : "rgba(24,24,27,0.14)"}
                strokeWidth={active ? 1.6 : 1}
                markerEnd={`url(#arrow-${markerId})`}
              />
              {active && e.relation && (
                <text
                  x={(s.x + t.x) / 2}
                  y={(s.y + t.y) / 2 - 4}
                  fill="var(--color-signal)"
                  fontSize="9"
                  textAnchor="middle"
                  className="font-mono"
                >
                  {e.relation}
                </text>
              )}
            </g>
          );
        })}

        {laidOut.map((n) => {
          const isMatched = matchedSet.has(n.id);
          const isHovered = hovered === n.id;
          const isSelected = selected?.id === n.id;
          return (
            <g
              key={n.id}
              transform={`translate(${n.x}, ${n.y})`}
              tabIndex={0}
              role="button"
              aria-label={`${n.id}${n.entity_type ? `, ${String(n.entity_type)}` : ""}${isMatched ? ", matched entity" : ""}`}
              onMouseEnter={() => setHovered(n.id)}
              onMouseLeave={() => setHovered((h) => (h === n.id ? null : h))}
              onFocus={() => setHovered(n.id)}
              onBlur={() => setHovered((h) => (h === n.id ? null : h))}
              onClick={() => selectNode(n)}
              onKeyDown={(ev) => {
                if (ev.key === "Enter" || ev.key === " ") {
                  ev.preventDefault();
                  selectNode(n);
                }
              }}
              className="cursor-pointer outline-none"
            >
              <circle
                r={isMatched ? 6.5 : 4.5}
                fill={isMatched ? "var(--color-signal-dim)" : "#d8d8d2"}
                stroke={isSelected ? "var(--color-signal)" : isHovered ? "var(--color-signal-dim)" : "rgba(24,24,27,0.25)"}
                strokeWidth={isSelected || isHovered ? 2 : 1}
              />
              <text
                x={n.labelDx}
                y={n.labelDy}
                textAnchor={n.anchor}
                fontSize="9"
                fill="var(--color-ink-dim)"
                className="select-none font-mono"
              >
                {truncateLabel(n.id)}
              </text>
            </g>
          );
        })}
      </svg>

      <p className="flex flex-wrap items-center gap-x-3 text-[10.5px] text-ink-faint">
        <span className="flex items-center gap-1"><span aria-hidden className="inline-block h-2 w-2 rounded-full bg-signal-dim" /> matched entity</span>
        <span className="flex items-center gap-1"><span aria-hidden className="inline-block h-2 w-2 rounded-full bg-[#d8d8d2] ring-1 ring-border-strong" /> related entity</span>
        <span>Click a node for detail</span>
      </p>

      {selected && (
        <div className="rounded-xl border border-border bg-panel p-3 text-xs">
          <div className="flex items-start justify-between gap-2">
            <p className="font-semibold break-words text-ink">{selected.id}</p>
            <button onClick={() => setSelected(null)} aria-label="Close entity detail" className="rounded p-0.5 text-ink-faint transition hover:bg-card-hover hover:text-ink">
              <X size={13} aria-hidden />
            </button>
          </div>
          {selected.entity_type ? <p className="mt-0.5 text-ink-faint">type: {String(selected.entity_type)}</p> : null}
          {selected.description ? <p className="mt-1.5 leading-relaxed text-ink-dim">{String(selected.description)}</p> : null}
          {(selectedEdges.out.length > 0 || selectedEdges.inn.length > 0) && (
            <ul className="mt-2 space-y-1 border-t border-border pt-2 font-mono text-[10.5px] text-ink-dim">
              {selectedEdges.out.map((e, i) => (
                <li key={`out-${i}`}>→ {e.relation ?? "related to"} → <span className="text-ink">{e.target}</span></li>
              ))}
              {selectedEdges.inn.map((e, i) => (
                <li key={`in-${i}`}><span className="text-ink">{e.source}</span> → {e.relation ?? "related to"} →</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
