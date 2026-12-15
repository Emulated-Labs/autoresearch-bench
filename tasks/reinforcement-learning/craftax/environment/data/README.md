# The public bank

`public.json` is the public bank: a JSON list of 128 distinct integer seeds from 0 to 2^32 - 1, one
world each. The game makes the whole world from its seed, and a grade plays one episode in each.
`read_bank` in `evaluator/runtime.py` reads a bank, and `python3 -m evaluate --bank <file>` plays
any file in this format.
