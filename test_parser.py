import sys
import os

# quick hack to import the module
sys.path.append(os.getcwd())

from llm_csv_template import parse_llm_output

raw_output = """
അവൻ വീട്ടിൽ പോയി. | അവൻ | PRON | Nom|Masc|Anim|Sing
അവൻ വീട്ടിൽ പോയി. | വീട്ടിൽ | NOUN | Loc|Inan|Sing
അവൻ വീട്ടിൽ പോയി. | പോയി | VERB | Fin
"""

expected = [
    ["അവൻ വീട്ടിൽ പോയി.", "അവൻ", "PRON", "Nom|Masc|Anim|Sing"],
    ["അവൻ വീട്ടിൽ പോയി.", "വീട്ടിൽ", "NOUN", "Loc|Inan|Sing"],
    ["അവൻ വീട്ടിൽ പോയി.", "പോയി", "VERB", "Fin"]
]

parsed = parse_llm_output(raw_output)

print("Parsed output:")
for row in parsed:
    print(row)

assert parsed == expected, f"Expected {expected}, but got {parsed}"
print("\nTest Passed!")
