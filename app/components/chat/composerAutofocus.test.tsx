/**
 * Phone autofocus guard — opening a chat on a phone or coarse-pointer touch
 * device must NOT auto-focus the composer textarea (which pops open the
 * virtual keyboard over the thread). Desktop keeps autofocus.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, cleanup } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";

vi.mock("@/hooks/useFanVaultHistory", () => ({
  useFanVaultHistory: () => ({ data: undefined, isLoading: false }),
}));
vi.mock("@/hooks/useSavedReplies", () => ({
  useSavedReplies: () => ({ data: [] }),
}));
vi.mock("@/hooks/useFanLines", () => ({
  useFanLines: () => ({ lines: [], isLoading: false, consume: vi.fn() }),
}));

import { Composer } from "./Composer";

function stubMatchMedia(matcher: (query: string) => boolean) {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    configurable: true,
    value: vi.fn((query: string) => ({
      matches: matcher(query),
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  });
}

function renderComposer() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <Composer accountId="acc1" fanId={123} onSend={vi.fn()} />
    </QueryClientProvider>,
  );
}

describe("Composer phone autofocus guard", () => {
  beforeEach(() => {
    window.localStorage.setItem("chatterly:lockedText-default-changed-seen", "1");
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("does NOT autofocus the textarea on narrow phone viewports", () => {
    stubMatchMedia((q) => q.includes("max-width: 767px"));
    const { container } = renderComposer();
    const ta = container.querySelector("textarea");
    expect(ta).not.toBeNull();
    expect(document.activeElement).not.toBe(ta);
  });

  it("does NOT autofocus the textarea on touch (pointer: coarse) devices", () => {
    stubMatchMedia((q) => q.includes("pointer: coarse"));
    const { container } = renderComposer();
    const ta = container.querySelector("textarea");
    expect(ta).not.toBeNull();
    expect(document.activeElement).not.toBe(ta);
  });

  it("autofocuses the textarea on desktop viewports", () => {
    stubMatchMedia(() => false);
    const { container } = renderComposer();
    const ta = container.querySelector("textarea");
    expect(ta).not.toBeNull();
    expect(document.activeElement).toBe(ta);
  });
});
