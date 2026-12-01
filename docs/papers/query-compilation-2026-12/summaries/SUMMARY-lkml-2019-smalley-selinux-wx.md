# SUMMARY-lkml-2019-smalley-selinux-wx

Claim: SELinux checks execmem for anonymous executable memory and file:execute for executable file mappings.

Method: Mailing-list post by the SELinux maintainer (Stephen Smalley).

Result: As listed.

Evidence tier: 2

Performance: Not applicable.

Correctness: Describes kernel hooks; policy decides the outcome.

Relevance: The two load modes hit different SELinux permissions: copied needs process:execmem; from-file needs file:execute on the cache file's type (and no execmod, because pages are never modified in a private mapping).
