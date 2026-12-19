// Run with node tests/cloud_setup_test.cjs. No Claude or GitHub session needed.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');
const settings = require('../.claude/settings.json');
const gate = require('../scripts/codex-gate.cjs');

const root = path.resolve(__dirname, '..');
const hook = settings.hooks.Stop[0].hooks[0];
assert.equal(hook.type, 'command');
assert.equal(hook.command, 'bash');
assert.equal(hook.args.length, 1);
const script = hook.args[0].replace('${CLAUDE_PROJECT_DIR}', root);
fs.mkdirSync(path.join(root, 'build'), {recursive: true});
const project = fs.mkdtempSync(path.join(root, 'build', 'cloud fixture '));
function stop(id, active, fail, rc, remote = true) {
  const p = spawnSync(hook.command, [script], {
    cwd: root,
    input: JSON.stringify({session_id: id, stop_hook_active: active}),
    env: {...process.env, CLAUDE_CODE_REMOTE: String(remote), CLAUDE_PROJECT_DIR: project,
          FAIL: String(fail)},
    encoding: 'utf8',
  });
  assert.equal(p.status, rc, p.stderr);
  if (rc === 2) assert.match(p.stderr, /fixture failure/);
  else if (remote && fail) assert.match(JSON.parse(p.stdout).systemMessage, /failed/);
  else assert.equal(p.stdout, '');
}

try {
  fs.mkdirSync(path.join(project, 'scripts'));
  fs.writeFileSync(path.join(project, 'scripts/check.sh'),
    'if [ "$FAIL" = true ]; then echo "fixture failure"; exit 1; fi\n');
  stop('local', false, true, 0, false);
  assert(!fs.existsSync(path.join(project, 'build')));
  stop('A', false, true, 2);
  stop('B', false, true, 2);
  stop('A', true, true, 2);
  stop('B', true, false, 0);
  stop('A', true, true, 0);
  stop('B', false, true, 2);
  stop('B', false, true, 2);
  stop('B', true, true, 2);
  stop('B', true, false, 0);
  stop('../invalid', false, true, 0);
  assert.deepEqual(fs.readdirSync(path.join(project, 'build/claude-checks')), []);
} finally {
  fs.rmSync(project, {recursive: true, force: true});
}

// Review state is bound to the exact commit. An open older thread blocks
// completion even when the current summary is clean.
const sha = 'a'.repeat(40);
const user = {id: 199175422, login: 'chatgpt-codex-connector[bot]', type: 'Bot'};
function comment(open) {
  const state = {code_review: {commit_sha: sha, status: 'completed', has_unresolved_findings: open}};
  return {user, body: '<!-- codex-pull-request-review-summary -->\n' +
                      '<!-- codex-review-state:v1 ' + JSON.stringify(state) + ' -->'};
}
assert.equal(gate.state([comment(false)], sha), 'complete');
assert.equal(gate.state([comment(false)], 'b'.repeat(40)), 'missing');
assert.equal(gate.state([comment(true)], sha), 'findings');
const prior = new Map([[1, {resolved: false, outdated: true}]]);
assert.equal(gate.evaluate({result: 'complete'}, prior, [{id: 1, user}], sha).result, 'findings');
assert.throws(() => gate.validate('DeeStiz/quench', '1', sha.slice(0, 7)));
console.log('Cloud stop hook and review gate passed.');
