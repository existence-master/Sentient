// Unit tests for scripts/check-arch.mjs: an app and its engine for different processors must fail the build.
import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { test } from 'node:test'
// @ts-expect-error a plain script without types
import checkArch, { programArchs } from '../scripts/check-arch.mjs'

function mach(cpu: number): Buffer {
  const b = Buffer.alloc(64)
  b.writeUInt32LE(0xfeedfacf, 0)
  b.writeUInt32LE(cpu, 4)
  return b
}
const MAC = { x64: mach(0x01000007), arm64: mach(0x0100000c) }

function pe(machine: number): Buffer {
  const b = Buffer.alloc(256)
  b.write('MZ', 0, 'latin1')
  b.writeUInt32LE(128, 0x3c)
  b.write('PE\0\0', 128, 'latin1')
  b.writeUInt16LE(machine, 132)
  return b
}

function elf(machine: number): Buffer {
  const b = Buffer.alloc(64)
  b.writeUInt32BE(0x7f454c46, 0)
  b.writeUInt16LE(machine, 18)
  return b
}

test('reads the processor from Windows, Linux and Mac programs', () => {
  assert.deepEqual(programArchs(pe(0x8664)), ['x64'])
  assert.deepEqual(programArchs(pe(0xaa64)), ['arm64'])
  assert.deepEqual(programArchs(elf(0x3e)), ['x64'])
  assert.deepEqual(programArchs(elf(0xb7)), ['arm64'])
  assert.deepEqual(programArchs(MAC.x64), ['x64'])
  assert.deepEqual(programArchs(MAC.arm64), ['arm64'])
  const fat = Buffer.alloc(64)
  fat.writeUInt32BE(0xcafebabe, 0)
  fat.writeUInt32BE(2, 4)
  fat.writeUInt32BE(0x01000007, 8)
  fat.writeUInt32BE(0x0100000c, 28)
  assert.deepEqual(programArchs(fat), ['x64', 'arm64'])
  assert.deepEqual(programArchs(Buffer.from('#!/bin/sh\n'.padEnd(80))), [])
})

test('an Intel app with an Apple silicon engine fails the build, as beta.1 shipped it', async () => {
  const out = mkdtempSync(join(tmpdir(), 'check-arch-'))
  const put = (path: string, data: Buffer) => {
    const full = join(out, 'Sentient.app', 'Contents', path)
    mkdirSync(dirname(full), { recursive: true })
    writeFileSync(full, data)
  }
  const context = {
    appOutDir: out,
    electronPlatformName: 'darwin',
    arch: 1, // x64
    packager: { appInfo: { productFilename: 'Sentient' } }
  }
  try {
    put('MacOS/Sentient', MAC.x64)
    mkdirSync(join(out, 'Sentient.app', 'Contents', 'Resources', 'engine'), { recursive: true })
    await assert.rejects(checkArch(context), /No engine in/)
    put('Resources/engine/sentient-engine', MAC.x64)
    await checkArch(context)
    put('Resources/engine/sentient-script', MAC.arm64)
    await assert.rejects(checkArch(context), /sentient-script is made for arm64, but this package is for x64/)
  } finally {
    rmSync(out, { recursive: true, force: true })
  }
})
