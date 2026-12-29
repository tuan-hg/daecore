Fixed `browse` returning empty pages, each with a `cursor` that started over, when it ran out of time before the first item. It now reports `read_incomplete`.
