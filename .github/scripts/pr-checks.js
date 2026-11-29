// Checks a pull request against what CONTRIBUTING.md asks of one, and keeps
// a single comment on it up to date. It reads the PR through the API only: the
// PR's code is never checked out or run, since this runs with write access
// (pull_request_target).

const MARKER = '<!-- kjarni-pr-checks -->';
/** Changed lines past which a PR needs a linked issue. */
const LARGE = 500;
const CONTRIBUTING = 'https://github.com/kjarni-ai/kjarni/blob/main/CONTRIBUTING.md';

/** Files whose changes don't count toward size: generated or vendored. */
const isGenerated = (path) =>
  /(^|\/)(Cargo\.lock|package-lock\.json|go\.sum|.*\.min\.js)$/.test(path) || path.includes('/dist/');

const isTest = (path) =>
  /(^|\/)tests?\//.test(path) ||
  /(^|\/)tests?\.rs$/.test(path) ||
  /_tests?\.rs$/.test(path) ||
  /_test\.go$/.test(path) ||
  /(^|\/)test_[^/]*\.py$/.test(path) ||
  /\.Tests\//.test(path) ||
  /\.test\.[jt]s$/.test(path);

/** Library or binding source a user would run: what needs tests and a CHANGELOG line. */
const isSource = (path) =>
  !isTest(path) &&
  !/(^|\/)(examples?|bench|benches|docs)\//.test(path) &&
  /^crates\//.test(path) &&
  /\.(rs|wgsl|go|py|cs|ts|c|h|hpp|cpp)$/.test(path);

const isKernel = (path) => /\.wgsl$/.test(path) || /\/(gpu|gpu_ops|cpu\/kernels|kernels)\//.test(path);

/** Lines a patch adds. */
const added = (patch) =>
  (patch || '').split('\n').filter((l) => l.startsWith('+') && !l.startsWith('+++')).map((l) => l.slice(1));

/** The lines under `## Unreleased` in a CHANGELOG, up to the next heading of that level. */
function unreleased(text) {
  const lines = (text || '').split('\n');
  const start = lines.findIndex((l) => /^##\s+Unreleased\b/i.test(l));
  if (start < 0) return [];
  const rest = lines.slice(start + 1);
  const end = rest.findIndex((l) => /^##\s/.test(l));
  return (end < 0 ? rest : rest.slice(0, end)).map((l) => l.trim()).filter(Boolean);
}

/**
 * What to say about a PR. `pr` is the pull request object, `files` its changed
 * files from the API, and `changelog` the CHANGELOG at the base and at the head.
 * Returns the problems to fix and the notes worth knowing.
 */
function review(pr, files, changelog) {
  const problems = [];
  const notes = [];
  const source = files.filter((f) => isSource(f.filename));

  if (source.length > 0) {
    const tested =
      files.some((f) => isTest(f.filename)) ||
      source.some((f) => added(f.patch).some((l) => /#\[(tokio::)?test\b|#\[cfg\(test\)\]|\bassert(_eq|_ne)?!\(/.test(l)));
    if (!tested) {
      problems.push(
        '**Tests.** This changes library or binding code without adding or changing a test. Every fix needs a test that fails without it; a new feature needs one that shows it working.'
      );
    }

    const before = new Set(unreleased(changelog.base));
    const entries = unreleased(changelog.head).filter((l) => !before.has(l));
    if (entries.length === 0) {
      const touched = files.some((f) => f.filename === 'CHANGELOG.md');
      problems.push(
        touched
          ? '**CHANGELOG.** `CHANGELOG.md` changed, but nothing new is under `## Unreleased`. Released sections stay as they are; please move the line there.'
          : '**CHANGELOG.** Please add a line under `## Unreleased` in `CHANGELOG.md` for anything a user would notice. If nothing is, say so in the description and this can be ignored.'
      );
    }
  }

  const size = files.filter((f) => !isGenerated(f.filename)).reduce((n, f) => n + f.additions + f.deletions, 0);
  const linked = /\b(fix(e[sd])?|close[sd]?|resolve[sd]?|refs?)\s+(kjarni-ai\/kjarni)?#\d+/i.test(pr.body || '');
  if (size > LARGE && !linked) {
    problems.push(
      `**Size.** This changes ${size} lines without a linked issue. A change this large is easier to review after a short discussion: please open an issue (or link one with \`Fixes #123\` or \`Refs #123\`), or split it into smaller PRs.`
    );
  }

  if (files.some((f) => isKernel(f.filename))) {
    notes.push(
      '**Kernels.** For a change to a kernel or a hot path, please compare speed against `main` on the README models (alternate the two builds on an idle machine) and put the numbers here. On the GPU, `KJARNI_GPU_EXACT=1` must still match the CPU.'
    );
  }

  return { problems, notes };
}

/** The comment for a review, or null when there is nothing to say. */
function render({ problems, notes }, firstTime) {
  if (problems.length === 0 && notes.length === 0 && !firstTime) return null;
  const parts = [MARKER];
  if (firstTime) {
    parts.push(`Thanks for your first pull request to Kjarni! [CONTRIBUTING.md](${CONTRIBUTING}) has what a PR needs; these checks run on every push.`);
  }
  if (problems.length > 0) {
    parts.push('A few things before review:', problems.map((p) => `- ${p}`).join('\n'));
  } else if (firstTime || notes.length > 0) {
    parts.push('The automatic checks found nothing to fix.');
  }
  if (notes.length > 0) parts.push(notes.map((n) => `- ${n}`).join('\n'));
  parts.push('<sub>Automatic checks from `.github/scripts/pr-checks.js`; they read the PR, they do not review the code. A maintainer will.</sub>');
  return parts.join('\n\n');
}

async function fileText(github, owner, repo, path, ref) {
  try {
    const { data } = await github.rest.repos.getContent({ owner, repo, path, ref });
    return Buffer.from(data.content, data.encoding).toString('utf8');
  } catch (e) {
    if (e.status === 404) return '';
    throw e;
  }
}

/** The entry point for actions/github-script. */
async function run({ github, context }) {
  const pr = context.payload.pull_request;
  const { owner, repo } = context.repo;
  if (pr.user.type === 'Bot' || ['OWNER', 'MEMBER', 'COLLABORATOR'].includes(pr.author_association)) return;

  const files = await github.paginate(github.rest.pulls.listFiles, { owner, repo, pull_number: pr.number, per_page: 100 });
  const changelog = {
    base: await fileText(github, owner, repo, 'CHANGELOG.md', pr.base.sha),
    head: await fileText(github, pr.head.repo.owner.login, pr.head.repo.name, 'CHANGELOG.md', pr.head.sha),
  };
  const firstTime = ['FIRST_TIME_CONTRIBUTOR', 'FIRST_TIMER', 'NONE'].includes(pr.author_association);
  const body = render(review(pr, files, changelog), firstTime);

  const comments = await github.paginate(github.rest.issues.listComments, { owner, repo, issue_number: pr.number, per_page: 100 });
  const mine = comments.find((c) => c.user.type === 'Bot' && c.body.includes(MARKER));
  if (body === null) {
    if (mine) {
      await github.rest.issues.updateComment({ owner, repo, comment_id: mine.id, body: `${MARKER}\n\nThe automatic checks found nothing to fix.` });
    }
  } else if (mine) {
    if (mine.body !== body) await github.rest.issues.updateComment({ owner, repo, comment_id: mine.id, body });
  } else {
    await github.rest.issues.createComment({ owner, repo, issue_number: pr.number, body });
  }
}

module.exports = { run, review, render, unreleased, isTest, isSource, isKernel };
