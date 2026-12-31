/** The times the user went back in a chat and can still undo, newest last (#188). Gone once something new is sent. */
import { create } from 'zustand'

export interface Rewound {
  rewoundId: string
  /** How many things Sentient did in the turns that went. They stay done. */
  done: number
  /** The message box before and after the message came back, to put it back when it wasn't edited since. */
  before: string
  after: string
  /** The files that came back with the message. */
  attached: string[]
}

interface RewoundState {
  chats: Record<string, Rewound[]>
  add: (sessionId: string, r: Rewound) => void
  undone: (sessionId: string, rewoundId: string) => void
  forget: (sessionId: string) => void
}

export const useRewound = create<RewoundState>((set, get) => ({
  chats: {},
  add: (sessionId, r) => set({ chats: { ...get().chats, [sessionId]: [...(get().chats[sessionId] ?? []), r] } }),
  undone: (sessionId, rewoundId) =>
    set({ chats: { ...get().chats, [sessionId]: (get().chats[sessionId] ?? []).filter((r) => r.rewoundId !== rewoundId) } }),
  forget: (sessionId) => {
    if (!get().chats[sessionId]) return
    const { [sessionId]: _gone, ...chats } = get().chats
    void _gone
    set({ chats })
  }
}))
