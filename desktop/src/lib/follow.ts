/** Keeping a growing list scrolled to its end. */

export const NEAR_END_PX = 80

export interface ScrollPosition {
  scrollTop: number
  scrollHeight: number
  clientHeight: number
}

/** Whether to keep following after a scroll event. Only the user scrolling up stops it: on the way down with a smooth
 * scroll, or right after something was added, the list isn't at its end either. */
export function keepsFollowing(at: ScrollPosition, lastTop: number, following: boolean): boolean {
  if (at.scrollHeight - at.scrollTop - at.clientHeight < NEAR_END_PX) return true
  return following && at.scrollTop >= lastTop
}
