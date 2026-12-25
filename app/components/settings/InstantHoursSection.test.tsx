import { useState } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import InstantHoursSection from "./InstantHoursSection";
import type { InstantHours } from "@/hooks/useWebhookConfig";

afterEach(cleanup);

function mount(start: InstantHours, tz: number | null) {
  const seen = vi.fn();
  function Host() {
    const [v, setV] = useState(start);
    return (
      <InstantHoursSection value={v} tzOffsetMinutes={tz}
        onChange={(n) => { seen(n); setV(n); }} />
    );
  }
  render(<Host />);
  return seen;
}

const OFF: InstantHours = { enabled: false, blocks: [["10:00", "13:00"], ["22:00", "00:00"]] };
const box = () => screen.getByRole("checkbox", { name: /Instant reply hours/ });

describe("InstantHoursSection", () => {
  it("can't be switched on until the creator has a clock", () => {
    mount(OFF, null);
    expect(box()).toBeDisabled();
    expect(screen.getByText(/Set this creator's timezone first/)).toBeTruthy();
  });

  it("can still be switched off if the clock was removed later", () => {
    const seen = mount({ ...OFF, enabled: true }, null);
    fireEvent.click(box());
    expect(seen).toHaveBeenLastCalledWith({ ...OFF, enabled: false });
  });

  it("treats UTC+0 as a clock", () => {
    const seen = mount(OFF, 0);
    fireEvent.click(box());
    expect(seen).toHaveBeenLastCalledWith({ ...OFF, enabled: true });
  });

  it("changes, adds and removes blocks without touching the others", () => {
    const seen = mount(OFF, -420);
    fireEvent.change(screen.getByLabelText("Block 1 end"), { target: { value: "14:00" } });
    expect(seen.mock.lastCall![0].blocks).toEqual([["10:00", "14:00"], ["22:00", "00:00"]]);
    fireEvent.click(screen.getByRole("button", { name: /Add block/ }));
    expect(seen.mock.lastCall![0].blocks).toHaveLength(3);
    fireEvent.click(screen.getByLabelText("Remove block 1"));
    expect(seen.mock.lastCall![0].blocks).toEqual([["22:00", "00:00"], ["12:00", "13:00"]]);
  });

  it("stops adding at eight blocks", () => {
    mount({ enabled: false, blocks: Array(8).fill(["10:00", "11:00"]) }, 0);
    expect(screen.queryByRole("button", { name: /Add block/ })).toBeNull();
  });
});
