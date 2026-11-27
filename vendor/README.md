# CLI dependency snapshots

The regular CLI build uses the first-party runtime sources in this directory.
revisions.json records their upstream base commits. The build manifest records
the hash of the actual bundled source and Cargo manifest for each package.

When compatible releases are available, switch all four dependencies to their
released versions together and run the CLI integration suite against the new
lockfile before removing the snapshots.
