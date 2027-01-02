import {
  IconAppWindow,
  IconArrowBackUp,
  IconArrowsVertical,
  IconBellRinging,
  IconCamera,
  IconDevices,
  IconKeyboard,
  IconLayoutCards,
  IconListDetails,
  IconPointer,
  IconScreenshot,
  IconShieldSearch,
  IconSpeakerphone,
  IconTerminal2,
  IconUserBolt,
  IconUsersGroup,
  IconWorldWww,
  IconBrain,
  IconBrandGithub,
  IconBrandNotion,
  IconBrandSlack,
  IconCalendar,
  IconClock,
  IconCloud,
  IconFile,
  IconFilePencil,
  IconFileText,
  IconFolder,
  IconHistory,
  IconHome,
  IconListCheck,
  IconMail,
  IconLock,
  IconMapPin,
  IconMusic,
  IconNotebook,
  IconSearch,
  IconSparkles,
  IconTool,
  IconVolume,
  IconWorld,
  type Icon
} from '@tabler/icons-react'
import type { ToolStatus } from '@/lib/chatFold'
import { humanize, truncate } from '@/lib/utils'

interface ToolMeta {
  running: string
  done: string
  icon: Icon
  /** What a try run (#142) says for a call it only noted: "Would write file". */
  would?: string
}

/** Every tool the window names; each has a `would` line for waiting approvals and try runs (tests/approvalRisk.test.ts). */
export const KNOWN: Record<string, ToolMeta> = {
  memory_recall: { running: 'Searching memory', done: 'Searched memory', icon: IconBrain, would: 'Would search memory' },
  memory_search: { running: 'Searching memory', done: 'Searched memory', icon: IconBrain, would: 'Would search memory' },
  memory_save: { running: 'Saving to memory', done: 'Saved to memory', icon: IconBrain, would: 'Would save to memory' },
  memory_remember: { running: 'Saving to memory', done: 'Saved to memory', icon: IconBrain, would: 'Would save to memory' },
  memory_add: { running: 'Saving to memory', done: 'Saved to memory', icon: IconBrain, would: 'Would save to memory' },
  memory_forget: { running: 'Forgetting', done: 'Forgot', icon: IconBrain, would: 'Would forget' },
  memory_search_history: { running: 'Searching past chats', done: 'Searched past chats', icon: IconHistory, would: 'Would search past chats' },
  memory_search_by_source: { running: 'Searching memory', done: 'Searched memory', icon: IconBrain, would: 'Would search memory' },
  history_semantic_search: { running: 'Searching past chats', done: 'Searched past chats', icon: IconHistory, would: 'Would search past chats' },
  history_time_search: { running: 'Looking back in time', done: 'Looked back in time', icon: IconHistory, would: 'Would look back in time' },
  current_datetime: { running: 'Checking the date and time', done: 'Checked the date and time', icon: IconClock, would: 'Would check the date and time' },
  file_list: { running: 'Listing files', done: 'Listed files', icon: IconFolder, would: 'Would list files' },
  file_read: { running: 'Reading file', done: 'Read file', icon: IconFile, would: 'Would read a file' },
  file_write: { running: 'Writing file', done: 'Wrote file', icon: IconFilePencil, would: 'Would write file' },
  document_create: { running: 'Making the file', done: 'Made a file', icon: IconFileText, would: 'Would make a file' },
  folder_search: { running: 'Searching your notes', done: 'Searched your notes', icon: IconNotebook, would: 'Would search your notes' },
  folder_read: { running: 'Reading a note', done: 'Read a note', icon: IconNotebook, would: 'Would read a note' },
  time_now: { running: 'Checking the time', done: 'Checked the time', icon: IconClock, would: 'Would check the time' },
  current_time: { running: 'Checking the time', done: 'Checked the time', icon: IconClock, would: 'Would check the time' },
  skill_view: { running: 'Opening skill', done: 'Opened skill', icon: IconSparkles, would: 'Would open a skill' },
  skill_save: { running: 'Saving a skill', done: 'Saved a skill', icon: IconSparkles, would: 'Would save a skill' },
  skill_list: { running: 'Listing skills', done: 'Listed skills', icon: IconSparkles, would: 'Would list skills' },
  web_search: { running: 'Searching the web', done: 'Searched the web', icon: IconWorld, would: 'Would search the web' },
  // §10-13 code, helpers, browser and devices
  show_card: { running: 'Making a card', done: 'Made a card', icon: IconLayoutCards, would: 'Would make a card' },
  execute_code: { running: 'Running code', done: 'Ran code', icon: IconTerminal2, would: 'Would run code' },
  terminal_run: { running: 'Running a command', done: 'Ran a command', icon: IconTerminal2, would: 'Would run a command' },
  media_control: { running: 'Using the player', done: 'Used the player', icon: IconMusic, would: 'Would use the player' },
  media_now_playing: { running: 'Checking the song or video', done: 'Checked the song or video', icon: IconMusic, would: 'Would check the song or video' },
  computer_volume: { running: 'Changing the volume', done: 'Changed the volume', icon: IconVolume, would: 'Would change the volume' },
  open_app: { running: 'Opening an app', done: 'Opened an app', icon: IconAppWindow, would: 'Would open an app' },
  lock_computer: { running: 'Locking the computer', done: 'Locked the computer', icon: IconLock, would: 'Would lock the computer' },
  delegate_task: { running: 'Asking a helper', done: 'Asked a helper', icon: IconUserBolt, would: 'Would ask a helper' },
  coordinate_goal: { running: 'Splitting it between helpers', done: 'Split it between helpers', icon: IconUsersGroup, would: 'Would split it between helpers' },
  delegate_tasks: { running: 'Asking helpers', done: 'Asked helpers', icon: IconUsersGroup, would: 'Would ask helpers' },
  read_with_reader: { running: 'Reading it with a safe reader', done: 'Read it with a safe reader', icon: IconShieldSearch, would: 'Would read it with a safe reader' },
  browser_open: { running: 'Opening a page', done: 'Opened a page', icon: IconWorldWww, would: 'Would open a page' },
  browser_snapshot: { running: 'Reading the page', done: 'Read the page', icon: IconListDetails, would: 'Would read the page' },
  browser_click: { running: 'Clicking', done: 'Clicked', icon: IconPointer, would: 'Would click' },
  browser_type: { running: 'Typing', done: 'Typed', icon: IconKeyboard, would: 'Would type' },
  browser_select: { running: 'Choosing an option', done: 'Chose an option', icon: IconListDetails, would: 'Would choose an option' },
  browser_press: { running: 'Pressing a key', done: 'Pressed a key', icon: IconKeyboard, would: 'Would press a key' },
  browser_scroll: { running: 'Scrolling', done: 'Scrolled', icon: IconArrowsVertical, would: 'Would scroll' },
  browser_back: { running: 'Going back', done: 'Went back', icon: IconArrowBackUp, would: 'Would go back' },
  browser_tabs: { running: 'Checking tabs', done: 'Checked tabs', icon: IconAppWindow, would: 'Would check tabs' },
  browser_switch_tab: { running: 'Switching tabs', done: 'Switched tabs', icon: IconAppWindow, would: 'Would switch tabs' },
  browser_extract: { running: 'Reading the page', done: 'Read the page', icon: IconListDetails, would: 'Would read the page' },
  browser_screenshot: { running: 'Taking a screenshot', done: 'Took a screenshot', icon: IconScreenshot, would: 'Would take a screenshot' },
  browser_replay: { running: 'Repeating a task you showed', done: 'Repeated a task you showed', icon: IconWorld, would: 'Would repeat a task you showed' },
  browser_ask_user: { running: 'Waiting for you in the browser', done: 'You did a step in the browser', icon: IconWorld, would: 'Would ask you to do a step in the browser' },
  browser_close: { running: 'Closing the browser', done: 'Closed the browser', icon: IconWorld, would: 'Would close the browser' },
  device_list: { running: 'Checking your devices', done: 'Checked your devices', icon: IconDevices, would: 'Would check your devices' },
  device_take_photo: { running: 'Taking a photo', done: 'Took a photo', icon: IconCamera, would: 'Would take a photo' },
  device_capture_screen: { running: 'Looking at the screen', done: 'Looked at the screen', icon: IconScreenshot, would: 'Would look at the screen' },
  device_get_location: { running: 'Finding your location', done: 'Found your location', icon: IconMapPin, would: 'Would find your location' },
  device_notify: { running: 'Sending a notification', done: 'Sent a notification', icon: IconBellRinging, would: 'Would send a notification' },
  device_display: { running: 'Showing it on your device', done: 'Showed it on your device', icon: IconDevices, would: 'Would show it on your device' },
  device_speak: { running: 'Speaking on your device', done: 'Spoke on your device', icon: IconSpeakerphone, would: 'Would speak on your device' }
}

const PREFIX: Array<[RegExp, Icon]> = [
  [/^home_assistant/, IconHome],
  [/^memory/, IconBrain],
  [/^file/, IconFile],
  [/^(time|clock|date)/, IconClock],
  [/^skill/, IconSparkles],
  [/(web|search|browse)/, IconWorld],
  [/^(gmail|mail|email)/, IconMail],
  [/^(gcal|calendar)/, IconCalendar],
  [/^task/, IconListCheck],
  [/^weather/, IconCloud],
  [/^slack/, IconBrandSlack],
  [/^notion/, IconBrandNotion],
  [/^github/, IconBrandGithub],
  [/^(maps|location|places)/, IconMapPin],
  [/find|lookup|query/, IconSearch]
]

/** App prefixes of integration tools, shown as "Calendar: find free time" instead of "Gcalendar find free time". */
const APP_PREFIX: Record<string, string> = {
  gcalendar: 'Calendar',
  gmail: 'Gmail',
  gdrive: 'Drive',
  gdocs: 'Docs',
  gsheets: 'Sheets',
  gslides: 'Slides',
  gpeople: 'Contacts',
  github: 'GitHub',
  notion: 'Notion',
  slack: 'Slack',
  trello: 'Trello'
}

/** The step label for a call a try run only noted (#142): "Would write file", "Would use Gmail: send email". */
export function wouldLabel(name: string): string {
  const meta = toolMeta(name)
  if (meta.would) return meta.would
  return `Would use ${meta.done}`
}

/** What a waiting approval says the call would do, in plain words; null for a known tool without such wording
 * (its past-tense label would read "Would use Checked the date and time"). */
export function askingLabel(name: string): string | null {
  return KNOWN[name] && !KNOWN[name].would ? null : wouldLabel(name)
}

/** Wording for steps waiting for an answer or ending without success. */
export function toolStatusLabel(name: string, status: ToolStatus): string | undefined {
  if (status === 'awaiting_approval') return askingLabel(name) ?? 'Waiting for your answer'
  if (status === 'awaiting_result') return 'Waiting for result'
  if (status === 'error') return 'Step failed'
  if (status === 'cancelled') return 'Step interrupted'
}

export function toolMeta(name: string): ToolMeta {
  const known = KNOWN[name]
  if (known) return known
  const icon = PREFIX.find(([re]) => re.test(name))?.[1] ?? IconTool
  if (name.startsWith('home_assistant_')) {
    const label = `Home: ${humanize(name.slice('home_assistant_'.length)).toLowerCase()}`
    return { running: label, done: label, icon }
  }
  const [prefix, ...rest] = name.split('_')
  const app = APP_PREFIX[prefix]
  const label = app && rest.length ? `${app}: ${humanize(rest.join('_')).toLowerCase()}` : humanize(name)
  return { running: label, done: label, icon }
}

function short(v: unknown): string {
  if (typeof v === 'string') return `"${truncate(v.replace(/\s+/g, ' '), 60)}"`
  if (typeof v === 'number' || typeof v === 'boolean' || v === null) return String(v)
  if (Array.isArray(v)) return `[${v.length}]`
  return '{…}'
}

/** One-line preview of tool arguments. */
export function argsPreview(args: Record<string, unknown> | undefined): string {
  const entries = Object.entries(args ?? {})
  if (!entries.length) return ''
  if (entries.length === 1) return short(entries[0][1])
  return truncate(entries.map(([k, v]) => `${k}: ${short(v)}`).join(', '), 90)
}

export const RISK_META = {
  read: { label: 'Reads', tone: 'neutral' as const, verb: 'look something up' },
  write: { label: 'Changes things', tone: 'warning' as const, verb: 'make a change' },
  send: { label: 'Sends', tone: 'danger' as const, verb: 'send something on your behalf' },
  exec: { label: 'Runs code', tone: 'danger' as const, verb: 'run something on your computer' }
}
