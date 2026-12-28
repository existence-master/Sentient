const test = require('node:test');
const assert = require('node:assert/strict');
const { check, sign, explain, missing, LINE } = require('./cla.js');

const MAYA = { login: 'maya', id: 1 };
const RAVI = { login: 'ravi', id: 2 };
const commit = (author, sha = 'a'.repeat(40)) => ({ sha, author, commit: { author: { name: 'Someone' } } });

/** A stand-in for the GitHub client. Writes land in `calls`; `conflicts` makes that many saves fail with a 409. */
function fake({ commits, signed = [], other = { name: 'other', id: 77 }, run = { id: 9, status: 'completed' }, comments = [], conflicts = 0, open = [], total }) {
  const calls = [];
  const state = { signed: [...signed] };
  const note = (name) => async (args) => { calls.push([name, args]); return { data: {} }; };
  const listCommits = Symbol('commits');
  const listComments = Symbol('comments');
  const github = {
    paginate: async (what) => (what === listCommits ? commits : comments),
    rest: {
      pulls: {
        listCommits,
        get: async () => ({ data: { number: 5, commits: total ?? commits.length, head: { sha: 'head' } } }),
        list: async () => ({ data: open }),
      },
      repos: {
        getContent: async () => ({ data: { sha: `v${state.signed.length}`,
          content: Buffer.from(JSON.stringify({ signedContributors: state.signed })).toString('base64') } }),
        createOrUpdateFileContents: async (args) => {
          if (conflicts > 0) { conflicts -= 1; state.signed.push(other); throw Object.assign(new Error('conflict'), { status: 409 }); }
          calls.push(['save', args]);
          state.signed = JSON.parse(Buffer.from(args.content, 'base64').toString()).signedContributors;
        },
      },
      actions: { listWorkflowRuns: async () => ({ data: { workflow_runs: run ? [Array.isArray(run) ? (run.length > 1 ? run.shift() : run[0]) : run] : [] } }),
        reRunWorkflow: note('rerun') },
      reactions: { createForIssueComment: note('react') },
      issues: { listComments, createComment: note('comment'), updateComment: note('edit') },
    },
  };
  return { github, calls, state };
}
function core() {
  const out = { failed: null, info: [], warnings: [] };
  const summary = { addRaw: () => summary, write: async () => {} };
  return { out, summary, setFailed: (m) => { out.failed = m; }, info: (m) => out.info.push(m), warning: (m) => out.warnings.push(m) };
}
const repo = { owner: 'o', repo: 'r' };
const pull = { repo, payload: { pull_request: { number: 5 } } };
const comment = (user, body = LINE) => ({ repo, payload: {
  repository: { id: 3 }, issue: { number: 5 }, comment: { id: 8, body, user, created_at: '2026-12-27T00:00:00Z' } } });

test('passes when every author signed or is on the allowlist, and matches by id, not by name', async () => {
  const c = core();
  await check({ github: fake({ commits: [commit(MAYA), commit({ login: 'dependabot[bot]', id: 4 })], signed: [{ name: 'old-name', id: 1 }] }).github, context: pull, core: c });
  assert.equal(c.out.failed, null);
  assert.deepEqual(missing([commit(MAYA)], [{ name: 'maya', id: 99 }]).unsigned, [MAYA].map(({ login, id }) => ({ id, login })));
});

test('fails and names every author who has not signed, once', async () => {
  const c = core();
  await check({ github: fake({ commits: [commit(MAYA), commit(RAVI), commit(RAVI)], signed: [{ name: 'maya', id: 1 }] }).github, context: pull, core: c });
  assert.match(c.out.failed, /@ravi needs to sign/);
  assert.doesNotMatch(c.out.failed, /@maya|@ravi.*@ravi/);
  assert.ok(c.out.failed.includes(LINE));
});

test('fails for a commit without a GitHub account and for more commits than GitHub lists', async () => {
  const unlinked = core();
  await check({ github: fake({ commits: [commit(null)] }).github, context: pull, core: unlinked });
  assert.match(unlinked.out.failed, /belongs to no GitHub account: `aaaaaaaa`/);
  const long = core();
  await check({ github: fake({ commits: [commit(MAYA)], signed: [MAYA], total: 251 }).github, context: pull, core: long });
  assert.match(long.out.failed, /more than 250 commits/);
});

test('a signature is saved with the old fields kept, and the check starts again', async () => {
  const f = fake({ commits: [commit(RAVI)], signed: [{ name: 'maya', id: 1 }] });
  await sign({ github: f.github, context: comment(RAVI, `${LINE} \r\n`), core: core() });
  assert.deepEqual(f.state.signed, [{ name: 'maya', id: 1 },
    { name: 'ravi', id: 2, comment_id: 8, created_at: '2026-12-27T00:00:00Z', repoId: 3, pullRequestNo: 5 }]);
  assert.deepEqual(f.calls.map(([n]) => n), ['save', 'react', 'rerun']);
});

test('nobody can sign for someone else, twice, or with other words', async () => {
  for (const context of [comment(MAYA), comment(RAVI, `${LINE} for @maya`), comment(RAVI, 'recheck')]) {
    const f = fake({ commits: [commit(RAVI)] });
    await sign({ github: f.github, context, core: core() });
    assert.deepEqual(f.calls.map(([n]) => n), ['rerun']);
  }
  const again = fake({ commits: [commit(RAVI)], signed: [RAVI] });
  await sign({ github: again.github, context: comment(RAVI), core: core() });
  assert.deepEqual(again.calls.map(([n]) => n), ['rerun']);
});

test('two people signing at the same moment both end up in the file', async () => {
  const f = fake({ commits: [commit(RAVI)], conflicts: 1 });
  await sign({ github: f.github, context: comment(RAVI), core: core() });
  assert.deepEqual(f.state.signed.map((s) => s.id), [77, 2]);
});

test('two signing comments from one person save them once', async () => {
  const f = fake({ commits: [commit(RAVI)], conflicts: 1, other: { name: 'ravi', id: 2 } });
  await sign({ github: f.github, context: comment(RAVI), core: core() });
  assert.deepEqual(f.state.signed.map((s) => s.id), [2]);
});

test('waits for a check that is still running, because it may have read the old signatures', async () => {
  const f = fake({ commits: [commit(RAVI)], run: [{ id: 9, status: 'in_progress' }, { id: 9, status: 'queued' }, { id: 9, status: 'completed' }] });
  const waits = [];
  await sign({ github: f.github, context: comment(RAVI), core: core(), wait: async (ms) => waits.push(ms) });
  assert.equal(waits.length, 2);
  assert.deepEqual(f.calls.map(([n]) => n), ['save', 'react', 'rerun']);
});

test('says so when there is no run to start again', async () => {
  const c = core();
  await sign({ github: fake({ commits: [commit(RAVI)], run: null }).github, context: comment(RAVI), core: c });
  assert.equal(c.out.warnings.length, 1);
});

test('explains once on the right pull request, and stays quiet when nothing is missing', async () => {
  const context = { repo, payload: { workflow_run: { head_sha: 'head', head_branch: 'b', head_repository: { owner: { login: 'ravi' } } } } };
  const open = [{ number: 5, head: { sha: 'head' } }];
  const first = fake({ commits: [commit(RAVI)], open });
  await explain({ github: first.github, context, core: core() });
  assert.equal(first.calls[0][0], 'comment');
  const body = first.calls[0][1].body;
  const second = fake({ commits: [commit(RAVI)], open, comments: [{ id: 1, user: { login: 'github-actions[bot]' }, body }] });
  await explain({ github: second.github, context, core: core() });
  assert.deepEqual(second.calls, []);
  const signed = fake({ commits: [commit(RAVI)], signed: [RAVI], open });
  await explain({ github: signed.github, context, core: core() });
  assert.deepEqual(signed.calls, []);
});
