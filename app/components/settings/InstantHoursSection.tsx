"use client";

/** The "Instant reply hours" part of Settings → ⚡ Instant reply. */

import { Plus, X } from "lucide-react";

import { Button } from "@/components/ui/primitives";
import type { InstantHours } from "@/hooks/useWebhookConfig";
import { localTimeAtOffset } from "@/lib/creatorClock";

const TIME_CLS =
  "w-32 bg-bg border border-border rounded-lg px-3 py-2 text-base md:text-sm focus:outline-none focus:border-accent";
const MAX_BLOCKS = 8;

export default function InstantHoursSection({ value, onChange, tzOffsetMinutes }: {
  value: InstantHours;
  onChange: (v: InstantHours) => void;
  /** null = the creator has no clock, so "17:00" means nothing yet. */
  tzOffsetMinutes: number | null;
}) {
  const { enabled, blocks } = value;
  const hasClock = tzOffsetMinutes !== null;
  const setBlocks = (next: [string, string][]) => onChange({ ...value, blocks: next });
  const setTime = (i: number, side: 0 | 1, t: string) =>
    setBlocks(blocks.map((b, j) =>
      j !== i ? b : side === 0 ? [t, b[1]] : [b[0], t]));

  return (
    <div className="pt-3 border-t border-border space-y-2">
      <label className={hasClock || enabled
        ? "flex items-center gap-3 cursor-pointer"
        : "flex items-center gap-3 cursor-not-allowed opacity-60"}>
        <input
          type="checkbox"
          className="h-4 w-4 accent-[var(--accent)]"
          checked={enabled}
          disabled={!hasClock && !enabled}
          onChange={(e) => onChange({ ...value, enabled: e.target.checked })}
        />
        <span className="text-sm">Instant reply hours</span>
      </label>
      <p className="text-xs text-fg-dim leading-relaxed">
        When a fan writes inside these hours, the AI reads, thinks for a moment and
        starts typing right away: about 20 seconds for a 10-word reply. The waits
        above, Human Rhythm breaks and sleep don&apos;t apply. Outside these hours nothing
        changes. Works with the switch at the top on or off.
      </p>
      {hasClock ? (
        <p className="text-xs text-fg-dim">
          Times are on the creator&apos;s clock. It is now{" "}
          <span className="text-fg">{localTimeAtOffset(tzOffsetMinutes / 60)}</span> there.
        </p>
      ) : (
        <p className="text-xs text-amber-400">
          Set this creator&apos;s timezone first (Automations → Brain → Creator clock).
        </p>
      )}

      <div className="space-y-2">
        {blocks.map(([start, end], i) => (
          <div key={i} className="flex items-center gap-2 text-xs text-fg-dim">
            <input type="time" className={TIME_CLS} value={start}
              aria-label={`Block ${i + 1} start`}
              onChange={(e) => setTime(i, 0, e.target.value)} />
            <span>to</span>
            <input type="time" className={TIME_CLS} value={end}
              aria-label={`Block ${i + 1} end`}
              onChange={(e) => setTime(i, 1, e.target.value)} />
            <button type="button" className="p-2 text-fg-dim hover:text-fg"
              aria-label={`Remove block ${i + 1}`}
              onClick={() => setBlocks(blocks.filter((_, j) => j !== i))}>
              <X size={14} />
            </button>
          </div>
        ))}
        {blocks.length < MAX_BLOCKS && (
          <Button type="button" size="sm" variant="ghost"
            onClick={() => setBlocks([...blocks, ["12:00", "13:00"]])}>
            <Plus size={14} /> Add block
          </Button>
        )}
      </div>
      {enabled && blocks.length === 0 && (
        <p className="text-xs text-amber-400">No blocks, so no instant replies.</p>
      )}
    </div>
  );
}
