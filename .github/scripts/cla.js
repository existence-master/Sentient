// The CLA check (required to merge) and signing by comment. Since 2 December 2026 GitHub blocks pull_request_target
// on public repositories by default, so nothing here uses it:
//   - check:   on pull_request, with a read-only token, also for forks. Everyone who wrote a commit in the pull
//              request must be in the signatures file. It reads names and ids from the API and never runs the code.
//   - sign:    on a comment that is exactly the signing line. issue_comment runs main's code, so it can write the
//              signature and start the check again. "recheck" only starts the check again.
//   - explain: when the check failed, tells the author once how to sign (workflow_run, also main's code).
// The check loads this file from main, so a pull request can't change what decides about it. It can still change the
// workflow that loads it, so read changes to .github/ before approving.

const LINE = 'I have read the CLA Document and I hereby sign the CLA';
const FILE = { path: '.github/signatures/version1/cla.json', branch: 'cla-signatures' };
const ALLOWED = ['itsskofficial', 'Kabeer2004', 'dependabot[bot]', 'github-actions[bot]'];
const DOCUMENT = 'https://github.com/existence-master/Sentient/blob/main/CLA.md';
const MARKER = '<!-- sentient-cla -->';

async function readSignatures(github, { owner, repo }) {
  const { data } = await github.rest.repos.getContent({ owner, repo, path: FILE.path, ref: FILE.branch });
  return { sha: data.sha, json: JSON.parse(Buffer.from(data.content, 'base64').toString('utf8')) };
}

/** Who still has to sign: `unsigned` accounts, and `unknown` commits whose email belongs to no GitHub account. */
function missing(commits, signed) {
  const ids = new Set(signed.map((s) => s.id));
  const unsigned = new Map();
  const unknown = [];
  for (const c of commits) {
    if (!c.author?.id) unknown.push({ sha: c.sha.slice(0, 8), name: c.commit?.author?.name || 'unknown' });
    else if (!ids.has(c.author.id) && !ALLOWED.includes(c.author.login)) unsigned.set(c.author.id, c.author.login);
  }
  return { unsigned: [...unsigned].map(([id, login]) => ({ id, login })), unknown };
}

async function status(github, repo, number) {
  const commits = await github.paginate(github.rest.pulls.listCommits, { ...repo, pull_number: number, per_page: 100 });
  const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number: number });
  const { json, sha } = await readSignatures(github, repo);
  // GitHub lists at most 250 commits, so a longer pull request can't be checked in full
  return { ...missing(commits, json.signedContributors), partial: pr.commits > commits.length, json, sha, pr };
}

function explanation({ unsigned, unknown, partial }) {
  const lines = [];
  if (unsigned.length) {
    lines.push(
      `Before this can be merged, ${unsigned.map((u) => `@${u.login}`).join(' and ')} ` +
        `needs to sign the [Contributor License Agreement](${DOCUMENT}). Post this line as a comment here, from that account:`,
      '',
      `> ${LINE}`,
      '',
      'It takes one comment, once. The check then runs again by itself.',
    );
  }
  if (unknown.length) {
    lines.push(
      '',
      `These commits use an email address that belongs to no GitHub account: ${unknown.map((u) => `\`${u.sha}\``).join(', ')}. ` +
        '[Add the address to your account](https://github.com/settings/emails), then comment `recheck`.',
    );
  }
  if (partial) lines.push('', 'This pull request has more than 250 commits, so a maintainer has to check it by hand.');
  return lines.join('\n').trim();
}

async function check({ github, context, core }) {
  const result = await status(github, context.repo, context.payload.pull_request.number);
  const text = explanation(result);
  if (!text) return core.info('Everyone who wrote a commit here has signed the CLA.');
  await core.summary.addRaw(text).write();
  core.setFailed(text);
}

/** Starts the newest CLA run for the pull request's head again. False when there is none to restart. */
async function rerun(github, repo, pr, wait) {
  let last;
  for (let tries = 12; ; tries -= 1) {
    const { data } = await github.rest.actions.listWorkflowRuns({
      ...repo, workflow_id: 'cla.yaml', event: 'pull_request', head_sha: pr.head.sha, per_page: 1,
    });
    last = data.workflow_runs[0];
    if (!last) return false;
    if (last.status === 'completed') break;
    if (tries <= 1) return false;
    await wait(10_000); // a run still going may have read the signatures before the new one was saved
  }
  try {
    await github.rest.actions.reRunWorkflow({ ...repo, run_id: last.id });
    return true;
  } catch (err) {
    if (err.status !== 403 && err.status !== 404) throw err; // too old to restart: the next push checks again
    return false;
  }
}

async function sign({ github, context, core, wait = (ms) => new Promise((done) => setTimeout(done, ms)) }) {
  const { comment, issue } = context.payload;
  const repo = context.repo;
  let result = await status(github, repo, issue.number);
  if (comment.body.trim() === LINE && result.unsigned.some((u) => u.id === comment.user.id)) {
    for (let tries = 5; ; tries -= 1) {
      const next = {
        ...result.json,
        signedContributors: [...result.json.signedContributors, {
          name: comment.user.login, id: comment.user.id, comment_id: comment.id, created_at: comment.created_at,
          repoId: context.payload.repository.id, pullRequestNo: issue.number,
        }],
      };
      try {
        await github.rest.repos.createOrUpdateFileContents({
          ...repo, path: FILE.path, branch: FILE.branch, sha: result.sha,
          message: `@${comment.user.login} has signed the CLA in #${issue.number}`,
          content: Buffer.from(`${JSON.stringify(next, null, 2)}\n`).toString('base64'),
        });
        core.info(`Saved the signature of ${comment.user.login}.`);
        break;
      } catch (err) {
        if (err.status !== 409 || tries <= 1) throw err; // someone else signed at the same moment
        result = await status(github, repo, issue.number);
        if (result.json.signedContributors.some((c) => c.id === comment.user.id)) break; // their other comment got there first
      }
    }
    await github.rest.reactions.createForIssueComment({ ...repo, comment_id: comment.id, content: 'heart' });
  }
  if (!(await rerun(github, repo, result.pr, wait))) {
    core.warning('No CLA run to start again for this commit; the next push or "Update branch" checks it.');
  }
}

async function explain({ github, context, core }) {
  const run = context.payload.workflow_run;
  const { data: open } = await github.rest.pulls.list({
    ...context.repo, state: 'open', head: `${run.head_repository.owner.login}:${run.head_branch}`,
  });
  const pr = open.find((p) => p.head.sha === run.head_sha);
  if (!pr) return core.info('No open pull request has this commit as its head any more.');
  const text = explanation(await status(github, context.repo, pr.number)); // looked up again here, not taken from the run
  if (!text) return core.info('Nothing is missing.');
  const comments = await github.paginate(github.rest.issues.listComments, { ...context.repo, issue_number: pr.number, per_page: 100 });
  const mine = comments.find((c) => c.user.login === 'github-actions[bot]' && c.body.includes(MARKER));
  const body = `${MARKER}\nThank you for the contribution! ${text}`;
  if (!mine) await github.rest.issues.createComment({ ...context.repo, issue_number: pr.number, body });
  else if (mine.body !== body) await github.rest.issues.updateComment({ ...context.repo, comment_id: mine.id, body });
}

module.exports = { check, sign, explain, missing, explanation, LINE };
