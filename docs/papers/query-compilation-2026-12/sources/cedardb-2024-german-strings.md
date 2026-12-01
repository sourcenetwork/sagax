https://cedardb.com/blog/german_strings

CedarDB (Umbra authors' company). "Why German Strings are Everywhere". Blog. Read 2026-12-01.

Load-bearing facts:
- One 128-bit struct. Short form (12 bytes or less): 32-bit length then content inline. Long form: 32-bit length, 4-byte prefix, pointer to a buffer exactly the string's size. Bits 32-63 hold the first four characters in both forms, so a prefix check does not branch on the form.
- Two pointer bits encode a storage class: persistent (valid indefinitely), transient (points to externally managed memory, "almost no construction cost"; the string does not know if the memory is still valid), temporary (owned, freed like a C++ string).
- Stated trade-offs: 4 GiB maximum length; appends are expensive; immutability; lifetime discipline is the programmer's job.
- No measurements in the article.

Relevance note: the "transient" class is exactly the plan's view into host page bytes valid until release; the lifetime risk is the one the plan's page-lifetime contract must close.
