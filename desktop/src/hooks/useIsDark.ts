import { useSyncExternalStore } from 'react'

/** Whether the window is dark now, whatever the setting says ("System" follows the computer). */
export function useIsDark(): boolean {
  return useSyncExternalStore(
    (changed) => {
      const watch = new MutationObserver(changed)
      watch.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
      return () => watch.disconnect()
    },
    () => document.documentElement.classList.contains('dark')
  )
}
