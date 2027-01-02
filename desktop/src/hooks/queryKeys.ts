/**
 * Every React Query key in one place. Invalidate by prefix, e.g.
 * `queryClient.invalidateQueries({ queryKey: qk.tasks.all })`.
 */
import type { MemoryQuery, TimelineFilters } from '@/lib/types'

export const qk = {
  bootstrap: ['bootstrap'] as const,
  stop: ['stop'] as const,
  sensors: ['sensors'] as const,
  config: ['config'] as const,
  backups: ['backups'] as const,
  folders: ['folders'] as const,
  lists: ['lists'] as const,
  list: (id: string) => ['lists', id] as const,
  meetings: ['meetings'] as const,
  meeting: (id: string) => ['meetings', id] as const,
  configSchema: ['config-schema'] as const,
  approvalGrants: ['approval-grants'] as const,

  sessions: ['sessions'] as const,
  /** Kept outside `sessions` so invalidating the list doesn't refetch transcripts mid-stream. */
  messages: (sessionId: string) => ['messages', sessionId] as const,
  /** every chat's transcript (prefix of `messages`) */
  allMessages: ['messages'] as const,
  sessionSearch: (q: string) => ['session-search', q] as const,
  ruleProposals: (sessionId: string) => ['rule-proposals', sessionId] as const,
  connectOffer: (sessionId: string, rowId: string) => ['connect-offer', sessionId, rowId] as const,

  providers: ['models', 'providers'] as const,
  localModels: ['models', 'local'] as const,
  hardware: ['models', 'hardware'] as const,
  modelBusy: ['models', 'busy'] as const,
  catalog: (provider: string) => ['models', 'catalog', provider] as const,
  signIn: (state: string) => ['models', 'sign-in', state] as const,
  chatgpt: ['models', 'chatgpt'] as const,
  modelPresets: ['models', 'presets'] as const,
  claudeCode: (enabled: boolean) => ['models', 'claude-code', enabled] as const,
  /** Every Claude Code status, whichever switch it was asked for (#444: the accepted roles change with "everything"). */
  claudeCodeAll: ['models', 'claude-code'] as const,
  secrets: ['secrets'] as const,
  /** How many times a secret was saved in this window (see `useSecretSaves`). Never fetched. */
  secretSaves: (name: string) => ['secret-saves', name] as const,

  tasks: {
    all: ['tasks'] as const,
    detail: (id: string) => ['tasks', id] as const,
    runEvents: (id: string, runId: string) => ['tasks', id, 'runs', runId, 'events'] as const,
    /** Kept outside the ['tasks'] prefix so task list updates never touch it. */
    away: ['tasks-away'] as const,
    /** Tasks by email (#159), outside the ['tasks'] prefix too. */
    email: ['tasks-email'] as const,
    templates: ['task-templates'] as const,
    file: (id: string) => ['task-file', id] as const
  },

  integrations: {
    all: ['integrations'] as const,
    detail: (id: string) => ['integrations', id] as const,
    privacyFilters: (id: string) => ['integrations', id, 'privacy-filters'] as const,
    entities: (id: string) => ['integrations', id, 'entities'] as const,
    mcp: ['integrations-mcp'] as const,
    mcpApps: ['mcp-app'] as const,
    mcpApp: (tool: string) => ['mcp-app', tool] as const,
    mcpAppResults: (sessionId?: string) => (sessionId ? ['mcp-app-result', sessionId] : ['mcp-app-result']) as readonly string[],
    mcpAppResult: (sessionId: string | undefined, tool: string, callId: string) => ['mcp-app-result', sessionId ?? '', tool, callId] as const,
    feeds: ['integrations', 'feeds'] as const
  },
  hooks: ['hooks'] as const,

  notifications: ['notifications'] as const,
  proactivity: {
    status: ['proactivity', 'status'] as const,
    preferences: ['proactivity', 'preferences'] as const,
    brief: ['proactivity', 'brief'] as const
  },

  memories: {
    all: ['memories'] as const,
    list: (q: MemoryQuery) => ['memories', 'list', q] as const,
    topics: ['memories', 'topics'] as const,
    graph: ['memories', 'graph'] as const,
    summaries: ['memories', 'summaries'] as const,
    workspace: ['memories', 'workspace'] as const,
    personas: ['memories', 'personas'] as const,
    review: ['memories', 'review'] as const,
    scopes: ['memories', 'scopes'] as const,
    forgetPreview: (source: string) => ['memories', 'forget-preview', source] as const,
    dreams: ['memories', 'dreams'] as const
  },
  userModel: ['user-model'] as const,
  memoryImportJob: ['import', 'memory', 'job'] as const,
  memoryImportInfo: (app: string) => ['import', app] as const,

  skills: {
    all: ['skills'] as const,
    detail: (name: string) => ['skills', 'detail', name] as const,
    diff: (name: string) => ['skills', 'diff', name] as const,
    evolutionLog: ['skills', 'evolution-log'] as const
  },
  /** Skills hub (#210). Not under ['skills'], so a skill change doesn't refetch the sources over the network. */
  skillsHub: {
    sources: ['skills-hub', 'sources'] as const,
    browse: (source: string) => ['skills-hub', 'browse', source] as const,
    preview: (source: string, path: string) => ['skills-hub', 'preview', source, path] as const,
    installed: ['skills-hub', 'installed'] as const
  },

  voiceStatus: ['voice', 'status'] as const,
  speechPack: ['voice', 'speech-pack'] as const,
  sandboxStatus: ['sandbox', 'status'] as const,
  terminalStatus: ['terminal', 'status'] as const,
  usage: (days: number) => ['usage', days] as const,
  usageCost: ['usage', 'cost'] as const,
  files: ['files'] as const,
  filePreview: (name: string, version: string) => ['files', 'preview', name, version] as const,
  fileVersions: (name: string) => ['files', 'versions', name] as const,
  fileExists: (name: string) => ['files', 'exists', name] as const,
  tools: ['tools'] as const,

  /** The activity timeline (§21). Invalidated by most domain events (lib/events.ts). */
  timeline: {
    all: ['timeline'] as const,
    past: (f: TimelineFilters) => ['timeline', 'past', f] as const,
    upcoming: (f: TimelineFilters) => ['timeline', 'upcoming', f] as const,
    apps: ['timeline', 'apps'] as const
  }
}
