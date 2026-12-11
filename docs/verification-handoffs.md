# Verification handoffs

Run important checks through TokenMizer so a new agent session can see what
passed and what still needs attention.

    tokenmizer verify --reuse -- git diff --check
    tokenmizer verify -- ant test.ecj11
    tokenmizer verification-context

The Claude Code plugin loads this context on startup, resume, and compaction.
The hook reads local receipts and does not run the commands it reads. For
other clients, add the output of the last command to the startup context.

A failed command remains in the handoff until that exact command succeeds in
the same directory. Receipts include the exit code and a short, redacted
excerpt of the failure. They are stored locally under
~/.tokenmizer/verification.sqlite3. Checks still stream their normal output.

By default every verification command runs. Use --reuse for repeatable
checks whose inputs can be fingerprinted. A cached pass requires the same
command, workspace contents, child-process environment, and executable bytes.
Use --input PATH for each additional input file outside Git, such as a
toolchain lockfile. Changes during a run prevent its pass from being reused.
Run checks directly when their result depends on inputs the wrapper cannot
verify, such as a live network service or untracked external dependencies.
