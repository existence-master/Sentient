// Run with: node --test ".github/scripts/*.test.js"
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const run = require('./newest-packages.js');
const { MARK, MAX_LINES, block, report } = run;

const FAILED = 'FAILED tests/integrations/test_mcp_auth.py::test_sign_in - TypeError';

function reportsDir(t, files) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'newest-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  for (const [name, content] of Object.entries(files)) {
    fs.mkdirSync(path.dirname(path.join(dir, name)), { recursive: true });
    fs.writeFileSync(path.join(dir, name), content);
  }
  return dir;
}

function fake(issues = []) {
  const calls = [];
  const queries = [];
  const rest = {
    issues: {
      listForRepo: 'listForRepo',
      create: async (a) => (calls.push(['create', a]), { data: { number: 7 } }),
      createComment: async (a) => (calls.push(['comment', a]), {}),
    },
  };
  return {
    calls,
    queries,
    args: {
      github: { rest, paginate: async (_, query) => (queries.push(query), issues) },
      context: { repo: { owner: 'o', repo: 'r' }, serverUrl: 'https://github.com', runId: 42 },
      core: { info: () => {} },
    },
  };
}

test('a passing run posts nothing', async () => {
  const f = fake();
  assert.equal(await run({ ...f.args, result: 'success', dryRun: false }), 'passed');
  assert.deepEqual(f.calls, []);
});

test('the first failure opens an issue with the failed tests and the changed versions', async (t) => {
  const dir = reportsDir(t, {
    'newest-ubuntu-latest/failures.txt': `${FAILED}\n`,
    'newest-ubuntu-latest/upgrades.txt': 'Updated mcp v2.3.0 -> v2.4.0\n',
    'newest-windows-latest/failures.txt': '',
    'newest-windows-latest/upgrades.txt': 'Updated mcp v2.3.0 -> v2.4.0\n',
  });
  const f = fake([{ number: 1, body: 'another bot issue' }, { number: 2, body: MARK, pull_request: {} }]);
  assert.equal(await run({ ...f.args, result: 'failure', dryRun: false, dir }), 'opened');
  const [[kind, { body }]] = f.calls;
  assert.equal(kind, 'create');
  assert.ok(body.startsWith(MARK));
  assert.ok(body.includes('Failed on ubuntu-latest') && body.includes(FAILED));
  assert.ok(!body.includes('Failed on windows-latest'));
  assert.equal(body.split('Updated mcp').length, 2, 'the same upgrade is listed once');
  assert.ok(body.includes('https://github.com/o/r/actions/runs/42'));
});

test('a later failure comments on the open issue instead of opening another', async (t) => {
  const f = fake([{ number: 9, body: `${MARK}\n\nold` }]);
  assert.equal(await run({ ...f.args, result: 'failure', dryRun: false, dir: reportsDir(t, {}) }), 'commented');
  assert.equal(f.calls.length, 1);
  assert.equal(f.calls[0][0], 'comment');
  assert.equal(f.calls[0][1].issue_number, 9);
  assert.equal(f.queries[0].state, 'open');
  assert.equal(f.queries[0].creator, 'github-actions[bot]');
});

test('a dry run changes nothing', async (t) => {
  for (const issues of [[], [{ number: 9, body: MARK }]]) {
    const f = fake(issues);
    assert.equal(await run({ ...f.args, result: 'failure', dryRun: true, dir: reportsDir(t, {}) }), 'dry run');
    assert.deepEqual(f.calls, []);
  }
});

test('no failed test named means the install or start failed, also without any artifact', async () => {
  assert.ok(report([], 'url').includes('failed earlier'));
  const f = fake();
  assert.equal(await run({ ...f.args, result: 'failure', dryRun: false, dir: 'no-such-folder' }), 'opened');
});

test('test output cannot leave the code block, and long lists are cut', () => {
  const out = block(['```', '@someone \u001b[31mred', ...Array(MAX_LINES).fill('x')]);
  assert.equal(out.match(/```/g).length, 2);
  assert.ok(!out.includes('\u001b'));
  assert.ok(out.endsWith('... and 2 more\n```'));
});
