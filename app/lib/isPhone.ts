/**
 * True on phone / touch viewports where programmatic `.focus()` or `autoFocus`
 * pops open the virtual keyboard over the thread or picker uninvited.
 * Desktop browsers (>= 768px with a fine pointer) keep existing keyboard-first
 * autofocus behavior.
 */
export function isPhoneViewport(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return (
    window.matchMedia("(max-width: 767px)").matches ||
    window.matchMedia("(pointer: coarse)").matches
  );
}
