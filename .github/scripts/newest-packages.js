// The report of the weekly run with the newest Python packages (.github/workflows/newest-packages.yaml).
//
// When the tests fail it opens an issue, or comments on the one it opened before if that is still open, so there is
// never more than one. A passing run posts nothing and leaves an open issue for a person to close.
//
// Each system's job leaves reports/newest-<os>/upgrades.txt ("Updated mcp v2.3.0 -> v2.3.1", from uv) and
// failures.txt ("FAILED tests/...", from pytest). Both are only shown, inside a code block.

const fs = require('node:fs');
const path = require('node:path');

const MARK = '<!-- newest-packages -->';
const BOT = 'github-actions[bot]';
const TITLE = 'Tests fail with the newest Python packages';
const LABELS = ['bug', 'dependencies'];
const MAX_LINES = 80;

/** The lines of a report as a code block; nothing in them can end the block or run past it. */
function block(lines) {
  const shown = lines.slice(0, MAX_LINES).map((l) => l.replace(/[^\x20-\x7e]/g, '').replace(/`/g, "'").slice(0, 300));
  if (lines.length > MAX_LINES) shown.push(`... and ${lines.length - MAX_LINES} more`);
  return ['```text', ...shown, '```'].join('\n');
}

function readLines(file) {
  if (!fs.existsSync(file)) return [];
  return fs.readFileSync(file, 'utf8').split(/\r?\n/).filter((l) => l.trim());
}

/** [{ os, upgrades, failures }] from the downloaded artifacts. */
function readReports(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir).filter((d) => d.startsWith('newest-')).sort().map((d) => ({
    os: d.slice('newest-'.length),
    upgrades: readLines(path.join(dir, d, 'upgrades.txt')),
    failures: readLines(path.join(dir, d, 'failures.txt')),
  }));
}

function report(reports, runUrl) {
  const parts = [`[This run](${runUrl}) used the newest version of every Python package that \`pyproject.toml\` allows, and it failed.`];
  const failing = reports.filter((r) => r.failures.length);
  for (const r of failing) parts.push(`**Failed on ${r.os}**`, block(r.failures));
  if (!failing.length) parts.push('No test is named, so it failed earlier (working out the versions, installing, or starting the tests). The run\'s log says where.');
  const upgrades = [...new Set(reports.flatMap((r) => r.upgrades))].sort();
  if (upgrades.length) parts.push('**Versions that differ from `uv.lock`**', block(upgrades));
  return parts.join('\n\n');
}

function issueBody(text, repoUrl) {
  return [
    MARK,
    text,
    'Pull requests and installers are not affected: they use the versions in `uv.lock`. Either fix our code for the new ' +
      'version, or limit the package in `pyproject.toml` with a comment linking this issue, then close it ' +
      `([how](${repoUrl}/blob/main/docs/DEVELOPING.md#python-packages)). While this issue is open, later failing runs are added here as comments.`,
  ].join('\n\n');
}

async function run({ github, context, core, result, dryRun, dir = 'reports' }) {
  const { owner, repo } = context.repo;
  if (result === 'success') {
    core.info('The tests pass with the newest packages. Nothing to report.');
    return 'passed';
  }
  const repoUrl = `${context.serverUrl}/${owner}/${repo}`;
  const text = report(readReports(dir), `${repoUrl}/actions/runs/${context.runId}`);
  const issues = await github.paginate(github.rest.issues.listForRepo, { owner, repo, state: 'open', creator: BOT, per_page: 100 });
  const open = issues.find((i) => !i.pull_request && (i.body || '').includes(MARK));
  if (dryRun) {
    core.info(`Dry run. Would ${open ? `comment on #${open.number}` : `open "${TITLE}"`}:\n\n${open ? text : issueBody(text, repoUrl)}`);
    return 'dry run';
  }
  if (open) {
    await github.rest.issues.createComment({ owner, repo, issue_number: open.number, body: text });
    core.info(`Commented on #${open.number}.`);
    return 'commented';
  }
  const { data } = await github.rest.issues.create({ owner, repo, title: TITLE, labels: LABELS, body: issueBody(text, repoUrl) });
  core.info(`Opened #${data.number}.`);
  return 'opened';
}

module.exports = run;
Object.assign(module.exports, { MARK, BOT, TITLE, LABELS, MAX_LINES, block, readReports, report, issueBody });
