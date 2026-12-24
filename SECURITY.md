# Security

agent-lore-core reads and stores your coding-agent conversations, which often contain secrets, private code and other
people's information. Treat its data folder as sensitive.

## Reporting a problem

Please report security problems privately through GitHub's **Report a vulnerability** button on the repository's
Security tab. If that is not available, open an issue that describes the problem in general terms and does not include
details that would let someone exploit it; a maintainer will move the conversation somewhere private.

Never attach transcripts, the database, archives or config files to an issue. If a bug needs sample data, make a small
synthetic example instead (the test fixtures show the formats).

Useful reports include: secrets that survive the scrubber, a path that writes data outside the data folder, anything that
sends data off the machine without being configured to, and unsafe handling of archives (for example paths that escape
the target folder when unpacking).

## What the tool does and does not protect

- Secret patterns (API keys, tokens, private keys, `.env` assignments) are removed before text is stored in the database
  or reaches a judge. Pattern matching cannot catch every secret. The raw copies in the data folder are **not** scrubbed.
- Personal information such as names and email addresses is **not** removed.
- Nothing is sent anywhere unless you configure a remote archive host, a drop-box repository, or a hosted judge.
- Proposed fixes go to a new branch; nothing is applied automatically.

New files are readable only by your user on macOS and Linux. Run `chmod 700` on a data folder made by an older
version, and on Windows keep it somewhere only your account can read.

Encrypt the disk that holds the data folder, and rotate any secret that has ever appeared in a conversation.
