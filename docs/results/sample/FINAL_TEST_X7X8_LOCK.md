# Note on FINAL_TEST_X7X8_LOCK.json

The lock records `git_sha: 2958c68…`, the commit that ran the X7/X8 sealed test on 2026-12-08.
Before this branch was pushed, its commits were re-authored to fix a malformed author email
(no code or file changed). That gave the commit a new ID: **`dc2d013`**.

Same code, verifiable: both commits have the identical file tree
`acf4fdae0388842750edf406b5281c86d0f91fd0`.

    git rev-parse dc2d013^{tree}    # -> acf4fdae0388842750edf406b5281c86d0f91fd0
