# Text normalization

Apply these steps in order to each text:

1. Apply Unicode NFKC. For ja-JP, leave each character in U+FF01–U+FFEF unchanged and apply NFKC separately to each maximal run of other characters.
2. Remove U+200B, U+200C, U+200D, U+2060 and U+FEFF, except retain U+200C and U+200D for hi-IN and fa-IR.
3. For ar-SA remove U+0640, U+064B–U+065F and U+0670.
4. Map U+0660–U+0669, U+06F0–U+06F9, U+0966–U+096F and U+0E50–U+0E59 to ASCII digits 0–9 respectively.
5. Lowercase the complete string using ICU's locale-aware lowercase operation with the input locale. This is lowercase, not case folding.
6. Replace every maximal run of Unicode whitespace (Python `str.isspace`) by one ASCII space and remove leading and trailing ASCII spaces.
