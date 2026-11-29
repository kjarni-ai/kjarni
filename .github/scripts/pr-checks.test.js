// Run with `node --test .github/scripts/pr-checks.test.js`.
const test = require('node:test');
const assert = require('node:assert');
const { review, render, unreleased, isTest, isSource } = require('./pr-checks.js');

const pr = (body = '') => ({ body });
const file = (filename, additions = 10, patch = '+let x = 1;') => ({ filename, additions, deletions: 0, patch });
const log = (unreleasedLines, released = ['- Old thing.']) =>
  ['# Changelog', '', '## Unreleased', '', ...unreleasedLines, '', '## 0.8.3', '', ...released].join('\n');

test('a fix with a test and a CHANGELOG line passes', () => {
  const files = [file('crates/kjarni/src/chat/model.rs'), file('crates/kjarni/src/chat/tests.rs'), file('CHANGELOG.md')];
  const r = review(pr('Fixes #12'), files, { base: log([]), head: log(['- Fixed the thing.']) });
  assert.deepStrictEqual(r.problems, []);
  assert.strictEqual(render(r, false), null);
});

test('source without a test or a CHANGELOG line gets both asked for', () => {
  const r = review(pr(), [file('crates/kjarni/src/chat/model.rs')], { base: log([]), head: log([]) });
  assert.strictEqual(r.problems.length, 2);
  assert.match(r.problems[0], /Tests/);
  assert.match(r.problems[1], /under `## Unreleased`/);
});

test('a test added inside the changed file counts', () => {
  const patch = '+#[cfg(test)]\n+mod tests {\n+    #[test]\n+    fn works() {}\n+}';
  const r = review(pr(), [file('crates/kjarni/src/a.rs', 10, patch)], { base: log([]), head: log(['- New.']) });
  assert.deepStrictEqual(r.problems, []);
});

test('an assertion added to an existing test in the file counts', () => {
  const patch = '+        assert_eq!(names.len(), 6);';
  const r = review(pr(), [file('crates/kjarni-cli/src/commands/mcp.rs', 10, patch)], { base: log([]), head: log(['- New.']) });
  assert.deepStrictEqual(r.problems, []);
});

test('a CHANGELOG line under a released version is pointed out', () => {
  const head = log([], ['- Old thing.', '- My new line.']);
  const files = [file('crates/kjarni/src/a.rs'), file('crates/kjarni/src/tests.rs'), file('CHANGELOG.md')];
  const r = review(pr(), files, { base: log([]), head });
  assert.strictEqual(r.problems.length, 1);
  assert.match(r.problems[0], /nothing new is under/);
});

test('a large PR needs a linked issue; lock files do not count', () => {
  const big = [file('crates/kjarni/src/a.rs', 600), file('crates/kjarni/tests/a.rs', 10)];
  const head = log(['- New.']);
  assert.match(review(pr(), big, { base: log([]), head }).problems[0], /610 lines/);
  assert.deepStrictEqual(review(pr('Refs #40'), big, { base: log([]), head }).problems, []);
  assert.deepStrictEqual(review(pr('fixes kjarni-ai/kjarni#40'), big, { base: log([]), head }).problems, []);
  const lock = [file('Cargo.lock', 5000), file('README.md', 3)];
  assert.deepStrictEqual(review(pr(), lock, { base: '', head: '' }).problems, []);
});

test('docs, examples and CI changes need neither tests nor a CHANGELOG line', () => {
  const files = [file('README.md'), file('crates/kjarni/examples/chat.rs'), file('.github/workflows/ci.yml'), file('bench/compare/run.py')];
  assert.deepStrictEqual(review(pr(), files, { base: log([]), head: log([]) }).problems, []);
});

test('kernel changes get the A/B note, not a problem', () => {
  const files = [file('crates/kjarni-transformers/src/gpu/decoder/rope_prefill.wgsl'), file('crates/kjarni-transformers/src/gpu/decoder/tests.rs')];
  const r = review(pr(), files, { base: log([]), head: log(['- Faster.']) });
  assert.deepStrictEqual(r.problems, []);
  assert.match(r.notes[0], /compare speed against `main`/);
  assert.match(render(r, false), /found nothing to fix/);
});

test('a first-time contributor is welcomed, with the problems listed', () => {
  const r = review(pr(), [file('crates/kjarni/src/a.rs')], { base: log([]), head: log([]) });
  const body = render(r, true);
  assert.match(body, /first pull request/);
  assert.match(body, /A few things before review/);
  assert.ok(body.startsWith('<!-- kjarni-pr-checks -->'));
});

test('helpers', () => {
  assert.deepStrictEqual(unreleased(log(['- A.', '- B.'])), ['- A.', '- B.']);
  assert.deepStrictEqual(unreleased('# Changelog\n\n## 0.8.3\n- A.'), []);
  for (const p of ['crates/kjarni/tests/cli.rs', 'crates/a/src/tests.rs', 'bindings/go/lib_test.go', 'bindings/python/tests/test_x.py', 'csharp/Kjarni.Tests/A.cs', 'ts/src/a.test.ts', 'crates/a/src/chat_tests.rs']) {
    assert.ok(isTest(p), p);
  }
  for (const p of ['crates/kjarni/src/chat/model.rs', 'crates/kjarni-ffi/bindings/go/lib.go', 'crates/kjarni-transformers/src/gpu/a.wgsl']) {
    assert.ok(isSource(p), p);
  }
  for (const p of ['crates/kjarni/examples/a.rs', 'README.md', 'crates/kjarni/tests/a.rs', 'crates/kjarni-cli/web/README.md']) {
    assert.ok(!isSource(p), p);
  }
});
