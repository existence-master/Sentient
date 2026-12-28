/**
 * electron-builder's afterPack step: the app and the engine inside it must be for the same processor.
 *
 * PyInstaller freezes the engine for the computer it runs on, while Electron can be packed for any. v3.0.0-beta.1's
 * Intel Mac download was an Intel app with an Apple silicon engine, which could never start. Reads the headers of the
 * programs themselves, on every system.
 */
import { closeSync, openSync, readdirSync, readSync, statSync } from 'node:fs'
import { join } from 'node:path'

const PE = { 0x14c: 'ia32', 0x8664: 'x64', 0xaa64: 'arm64' }
const ELF = { 0x03: 'ia32', 0x28: 'armv7l', 0x3e: 'x64', 0xb7: 'arm64' }
const MACH = { 0x01000007: 'x64', 0x0100000c: 'arm64' }
/** electron-builder's Arch enum. */
const ARCH = ['ia32', 'x64', 'armv7l', 'arm64', 'universal']

/** The processors a program runs on, from its first bytes: ['x64'], ['arm64'], or both for a universal Mac program. */
export function programArchs(head) {
  if (head.length < 64) return []
  if (head.toString('latin1', 0, 2) === 'MZ') {
    const pe = head.readUInt32LE(0x3c)
    if (pe + 6 > head.length || head.toString('latin1', pe, pe + 4) !== 'PE\0\0') return []
    return [PE[head.readUInt16LE(pe + 4)]].filter(Boolean)
  }
  if (head.readUInt32BE(0) === 0x7f454c46) return [ELF[head.readUInt16LE(18)]].filter(Boolean)
  if (head.readUInt32LE(0) === 0xfeedfacf) return [MACH[head.readUInt32LE(4)]].filter(Boolean)
  if (head.readUInt32BE(0) === 0xcafebabe) {
    const count = Math.min(head.readUInt32BE(4), 8)
    return Array.from({ length: count }, (_, i) => MACH[head.readUInt32BE(8 + i * 20)]).filter(Boolean)
  }
  return []
}

export function archsOf(path) {
  const fd = openSync(path, 'r')
  try {
    const head = Buffer.alloc(4096)
    return programArchs(head.subarray(0, readSync(fd, head, 0, head.length, 0)))
  } finally {
    closeSync(fd)
  }
}

/** The programs that have to match: the app's own and every one at the top of the engine folder. */
export function programs(appOutDir, platform, productFilename, executableName) {
  const mac = platform === 'darwin'
  const contents = join(appOutDir, `${productFilename}.app`, 'Contents')
  const app = mac
    ? join(contents, 'MacOS', productFilename)
    : join(appOutDir, platform === 'win32' ? `${executableName}.exe` : executableName)
  const engine = join(mac ? join(contents, 'Resources') : join(appOutDir, 'resources'), 'engine')
  const inside = readdirSync(engine)
    .filter((name) => /^sentient-[a-z]+(\.exe)?$/.test(name))
    .map((name) => join(engine, name))
    .filter((path) => statSync(path).isFile())
  if (!inside.some((path) => /sentient-engine(\.exe)?$/.test(path))) throw new Error(`No engine in ${engine}`)
  return [app, ...inside]
}

export default async function checkArch(context) {
  const { packager, appOutDir, electronPlatformName } = context
  const wanted = ARCH[context.arch]
  const executable = packager.executableName ?? packager.appInfo.productFilename
  for (const path of programs(appOutDir, electronPlatformName, packager.appInfo.productFilename, executable)) {
    const found = archsOf(path)
    if (!found.includes(wanted)) {
      throw new Error(
        `${path} is made for ${found.join(' and ') || 'an unknown processor'}, but this package is for ${wanted}. ` +
          'Freeze the engine and pack the app on the same kind of computer.'
      )
    }
  }
  console.log(`[check-arch] the app and its engine are both made for ${wanted}`)
}
