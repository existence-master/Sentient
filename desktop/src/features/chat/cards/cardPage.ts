/** The page a card runs as (#190, docs/API.md §26): the assistant's html after a small script that says how it went. */

/** One line, so that the line numbers in errors are those of the assistant's html. */
const WATCH = `(() => { const send = (m) => parent.postMessage({ sentientCard: m }, '*'); let bad = [], told = false;
const fail = (t) => { bad.push(String(t).slice(0, 300)); if (told) { send({ errors: bad }); bad = [] } };
addEventListener('error', (e) => { if (e.message) fail(e.message + (e.lineno ? ' (line ' + e.lineno + ')' : '')) }, true);
addEventListener('unhandledrejection', (e) => fail((e.reason && e.reason.message) || e.reason));
addEventListener('securitypolicyviolation', (e) => fail('Blocked: ' + (e.blockedURI || e.violatedDirective).slice(0, 120) + '. A card has no internet, so put everything inside it.'));
addEventListener('message', (e) => { if (e.source === parent && e.data && typeof e.data.sentientLook === 'string') document.getElementById('sentient-look').textContent = e.data.sentientLook });
for (const f of ['alert', 'confirm', 'prompt']) window[f] = () => { fail(f + '() does not work in a card. Show the text in the card.'); return null };
addEventListener('submit', (e) => e.preventDefault());
addEventListener('click', (e) => { const a = e.target.closest && e.target.closest('a[href]'); if (!a || a.getAttribute('href').startsWith('#')) return; e.preventDefault(); if (/^https?:/i.test(a.href)) send({ open: a.href }) });
addEventListener('load', () => { const tell = () => send({ height: Math.ceil(document.documentElement.getBoundingClientRect().height) });
new ResizeObserver(tell).observe(document.documentElement); tell();
setTimeout(() => { const b = document.body; if (!b.innerText.trim() && ![...b.querySelectorAll('*')].some((x) => { const r = x.getBoundingClientRect(); return r.width > 0 && r.height > 0 })) fail('The card is empty.'); told = true; send({ ready: true, errors: bad }); bad = [] }, 250) }) })()`.replace(/\n/g, ' ')

export interface CardLook {
  dark: boolean
  fg: string
  muted: string
  accent: string
  border: string
  surface: string
}

export function cardLook(l: CardLook): string {
  return (
    `:root{color-scheme:${l.dark ? 'dark' : 'light'};--fg:${l.fg};--muted:${l.muted};--accent:${l.accent};--border:${l.border};--surface:${l.surface}}` +
    `body{margin:0;padding:14px;color:var(--fg);background:transparent;font:14px/1.5 "Segoe UI",system-ui,sans-serif}` +
    `button{font:inherit;padding:5px 12px;border-radius:8px;border:1px solid var(--border);background:var(--surface);color:inherit;cursor:pointer}` +
    `input,select,textarea{font:inherit;accent-color:var(--accent)}`
  )
}

/** The frame is as high as its page, so "as high as the frame" would grow for ever: as high as needed instead. */
const fitCss = (css: string): string => css.replace(/:\s*100[sdl]?vh(?=\s*(?:[;}!]|$))/g, ':auto').replace(/\b100[sdl]?vh\b/g, '320px')

/** Only in styles: the words and the script of a card stay as the assistant wrote them. */
function fitHeights(html: string): string {
  // a script comes first, so it is passed over whole, with any html it writes
  const parts = /<script\b[\s\S]*?(?:<\/script\s*>|$)|(<style\b[^>]*>)([\s\S]*?)(<\/style\s*>)|(<[a-z][^<>]*?\sstyle\s*=\s*)("[^"]*"|'[^']*')/gi
  return html.replace(parts, (all: string, open?: string, css?: string, close?: string, tag?: string, v?: string) => {
    if (open) return open + fitCss(css ?? '') + close
    return tag && v ? tag + v[0] + fitCss(v.slice(1, -1)) + v[0] : all
  })
}

export function cardPage(html: string, look: string): string {
  html = fitHeights(html)
  return `<!doctype html><meta charset="utf-8"><style id="sentient-look">${look}</style><script>${WATCH}</script>${html}`
}
