import os
import csv
import asyncio
from typing import List
from gemini_tool import GeminiBatchTool

# --- CONFIGURATION ---
BATCH_SIZE = 20  # Number of sentences per LLM request
MODEL_NAME = "gemini-2.0-flash-lite" # Or "gemini-1.5-flash" etc.
CSV_FILENAME = "output.csv"

# --- PROMPT TEMPLATE ---
# The template should instruct the model to handle a list of items.
# {text} will be replaced by the numbered list of sentences.
PROMPT_TEMPLATE = """
You are an expert linguist specializing in Dravidian languages and morphological analysis. 
Your task is to identify the **Grammatical Case** of a specific word within a Malayalam sentence.

### REFERENCE DATA
Use these mappings as your primary guide. In Malayalam (an agglutinative language), the case is usually found in the suffix:

- **Tags (UPOS):**:
    - **ADJ, ADP, ADV, AUX, CCONJ, DET, NOUN, NUM, PART, PRON, PROPN, PUNCT, SCONJ, SYM, VERB, X.**
    - **PART (Specific):** ഇ, ഉം, എന്ന, എന്ന്.
    - **DET (Specific):** ആ, ഈ, എല്ലാ, എല്ലാം, ഏതാനും, ഒക്കെ, ഒന്നും, ഒരു, ഓരോ, ദ.
    - **PRON (Specific):** അത്, അവ, അവര്, അവൻ, അവർ, അവൾ, ആരായാലഉം, ആരെങ്കിലും, ആര്, ഇത്, ഇവൻ, ഇവർ, എന്ത്, ഞാൻ, തങ്ങൾ, താൻ, നമ്മൾ, നാം, നിങ്ങള്, നിങ്ങൾ, നീ.
    - **AUX (Specific):** ആക് (ആണ്, ആയിരുന്നു, ആയി, അല്ല), ഉണ്ട്, കഴിയുക, പാട്.

    - **Fin (Finite):** Main verbs/auxiliaries that finish a thought. (e.g., ആണ്, ഉണ്ട്, ചെയ്തു, പറഞ്ഞു, വാങ്ങി, അറിയില്ല).
    - **Inf (Infinitive):** (e.g., ചെയ്യുക, ഉണ്ടാകാൻ, കളിക്കാൻ, തിരഞ്ഞെടുക്കാൻ).
    - **Part (Participle):** Used as adjectives or modifiers. (e.g., കഴിഞ്ഞ, ചെയ്ത, കണ്ട, അനുസരിച്ച്, ഉയർന്നു).
    - **Vnoun (Verbal Noun):** Verbs acting as nouns. (e.g., ചെയ്യുന്നത്, നൽകുന്നത്, ഉള്ളത്, കഴിഞ്ഞത്, അനുവദിക്കുന്നതിൽ).

- **Case (വിഭക്തി):**
    - **Nom (Nominative):** Base form, no suffix. (e.g., വർഷം, ഇത്, പീറ്റർ)
    - **Acc (Accusative):** Suffixes like -എ (-e) / -നെ (-ne). (e.g., ആളെ, അവരെ, മോദി)
    - **Dat (Dative):** Suffixes like -ഇന് (-in) / -ക് (-k) / -ക്ക് (-kk). Indicates direction/recipient. (e.g., രാജ്യത്തിന്, അവർക്ക്)
    - **Gen (Genitive):** Suffixes like -ഉടെ (-ude) / -ന്റെ (-nte). Indicates possession. (e.g., എന്റെ, ഇന്ത്യയുടെ)
    - **Loc (Locative):** Suffixes like -ഇൽ (-il) / -ൽ (-l). Indicates location/time. (e.g., വീട്ടിൽ, ജപ്പാനിലെ)
    - **Com (Comitative):** Suffixes like -ഓടൊപ്പം / -ഓട് / -മായി. Indicates company/connection. (e.g., ജനങ്ങളുമായി)
    - **Abl (Ablative):** Markers like നിന്ന് (from).
    - **Ins (Instrumental):** Suffixes like -ആൽ / -ലൂടെ. (e.g., കാരണങ്ങളാൽ, പ്രക്ഷോഭത്തിലൂടെ)
    - **All (Allative):** Suffixes like -ഇലേക്ക്. (e.g., ഇവിടേക്ക്, മാധ്യമരംഗത്തേക്ക്)
    - **Cmp (Comparative):** Suffixes like -നേക്കാൾ. (e.g., അച്ഛനേക്കാൾ)
    - **Voc (Vocative):** Addressing forms. (e.g., മോളെ)

- **Gender (ലിംഗം):**
  - **Fem (Feminine):** സ്ത്രീലിംഗത്തെ സൂചിപ്പിക്കുന്നു. സാധാരണയായി 'അവൾ', 'അവളുടെ', 'അധ്യാപികയെ' തുടങ്ങിയവ.
  - **Masc (Masculine):** പുരുഷലിംഗത്തെ സൂചിപ്പിക്കുന്നു. 'അവൻ', 'അവന്റെ', 'പിള്ളയ്ക്ക്', 'ഭർത്താവിനെ' തുടങ്ങിയവ.
  - **Neut (Neuter):** അചേതന വസ്തുക്കൾക്കും ലിംഗഭേദമില്ലാത്തവയ്ക്കും. 'അത്', 'ഇത്', 'ഇതിന്റെ', 'അതിന്' തുടങ്ങിയവ.

- **Animacy (പ്രാണത്വം):**
  - **Anim (Animate):** മനുഷ്യർ, മൃഗങ്ങൾ തുടങ്ങിയ ജീവനുള്ളവ. (e.g., അച്ഛൻ, വിദ്യാർത്ഥി, കുമാർ, അവർ, താരം, സഹോദരൻ).
  - **Inan (Inanimate):** വസ്തുക്കൾ, സ്ഥലങ്ങൾ, ആശയങ്ങൾ തുടങ്ങിയ ജീവനില്ലാത്തവ. (e.g., വർഷം, കത്ത്, സർക്കാർ, മഴ, ലണ്ടൻ, പാർട്ടികൾ).

- **Number (വചനം):**
  - **Sing (Singular):** ഏകവചനം. ഒരു വ്യക്തിയെയോ വസ്തുവിനെയോ സൂചിപ്പിക്കുന്നു. (e.g., കുട്ടി, ഞാൻ, ഇന്ത്യ, ട്രെയിനർ, രാജ്യം).
  - **Plur (Plural):** ബഹുവചനം. ഒന്നിലധികം വ്യക്തികളെയോ വസ്തുക്കളെയോ സൂചിപ്പിക്കുന്നു. '-കൾ', '-അർ' തുടങ്ങിയ പ്രത്യയങ്ങൾ സാധാരണമാണ്. (e.g., കുട്ടികൾ, പാർട്ടികൾ, സഖ്യകക്ഷികൾ, ഞങ്ങൾ, അധികൃതർ).

### FEW-SHOT EXAMPLES:

Sentence: "അവൻ വീട്ടിൽ പോയി."
അവൻ വീട്ടിൽ പോയി. | അവൻ | PRON | അവൻ | Nom|Masc|Anim|Sing
അവൻ വീട്ടിൽ പോയി. | വീട്ടിൽ | NOUN | വീട് | Loc|Inan|Sing
അവൻ വീട്ടിൽ പോയി. | പോയി | VERB | പോകുക | Fin

Sentence: "രാഹുൽ ഇന്ത്യയുടെ പ്രധാനമന്ത്രിയാണ്."
രാഹുൽ ഇന്ത്യയുടെ പ്രധാനമന്ത്രിയാണ്. | രാഹുൽ | PROPN | രാഹുൽ | Nom|Masc|Anim|Sing
രാഹുൽ ഇന്ത്യയുടെ പ്രധാനമന്ത്രിയാണ്. | ഇന്ത്യയുടെ | PROPN | ഇന്ത്യ | Gen|Inan|Sing
രാഹുൽ ഇന്ത്യയുടെ പ്രധാനമന്ത്രിയാണ്. | പ്രധാനമന്ത്രിയാണ് | NOUN+AUX | പ്രധാനമന്ത്രി+ആക് | Nom|Masc|Anim|Sing|Fin

Sentence: "അമ്മ കുട്ടികൾക്ക് മിഠായി നൽകി."
അമ്മ കുട്ടികൾക്ക് മിഠായി നൽകി. | അമ്മ | NOUN | അമ്മ | Nom|Fem|Anim|Sing
അമ്മ കുട്ടികൾക്ക് മിഠായി നൽകി. | കുട്ടികൾക്ക് | NOUN | കുട്ടി | Dat|Anim|Plur
അമ്മ കുട്ടികൾക്ക് മിഠായി നൽകി. | മിഠായി | NOUN | മിഠായി | Acc|Inan|Sing
അമ്മ കുട്ടികൾക്ക് മിഠായി നൽകി. | നൽകി | VERB | നൽകുക | Fin

### RULES:
1. **Output Format:** "sentence | word | Tag | Lemma | feature1|feature2|feature3"
2. Strictly maintain word order.
3. Separate each result with a newline.
4. Do not include numbering or markdown tables; use plain text pipe separation.
5. If a word is agglutinated (e.g., word+is), label as "Case+AUX" or "Case+Particle".

Items:
{text}
"""

# --- DATA ---
# Replace this with your actual data loading logic (e.g., read from file)
sentences_to_process = [
    "ഇവരെ പിന്നീട് പാർട്ടിയിൽനിന്ന് പുറത്താക്കി.",
    "ടോവിനോ തോമസ്‌ നായകനായെത്തുന്ന പുതിയ ചിത്രം കൽക്കിയുടെ ചിത്രീകരണമാരംഭിച്ചു.",
    "ജസ്റ്റിസ് അരുണ്‍ മിശ്ര അധ്യക്ഷനായ രണ്ടംഗ ബെഞ്ചാണ് കേസ് പരിഗണിക്കുന്നത്.",
    "ഡൽഹിയിൽ അടുത്തിടെയുണ്ടായകുന്ന രണ്ടാമത്തെ തീപിടിത്തമാണിത്.",
    "ഇവരെ ചോദ്യം ചെയ്‌തെങ്കിലും കാര്യമായ വിവരം കിട്ടിയിട്ടില്ല.",
]

def parse_llm_output(raw_output: str) -> List[List[str]]:
    """
    Parses the raw output from the LLM into a list of [Sentence, Word, Tag, Features] rows.
    """
    parsed_rows = []
    lines = raw_output.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Expecting format: "sentence | word | Tag | feature1|feature2|..."
        parts = [p.strip() for p in line.split('|')]
        
        if len(parts) >= 3:
            # First 3 parts are Sentence, Word, Tag (UPOS)
            sentence = parts[0]
            word = parts[1]
            tag = parts[2]
            
            # The rest are features, join them back with '|'
            features = "|".join(parts[3:]) if len(parts) > 3 else ""
            
            parsed_rows.append([sentence, word, tag, features])
        elif len(parts) == 1 and parts[0]:
             # Handle potential "Sentence: ..." headers if the model outputs them despite instructions
             # We might just skip them or log them.
             # For now, let's skip lines that don't look like data
             pass
        else:
            # Fallback for malformed lines
            print(f"Skipping malformed line: {line}")

    return parsed_rows

async def main():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY environment variable not set.")
        # Try to load from .env if available
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
             print("Still no API key found. Exiting.")
             return

    # Initialize the tool
    tool = GeminiBatchTool(api_key=api_key, model_name=MODEL_NAME, batch_size=BATCH_SIZE)

    print(f"Processing {len(sentences_to_process)} sentences in batches of {BATCH_SIZE}...")
    
    # Run the batch processing asynchronously
    # GeminiBatchTool handles batching (grouping by BATCH_SIZE) internally.
    raw_result = await tool.process_sentences_async(sentences_to_process, PROMPT_TEMPLATE)

    # Save raw output to file
    raw_output_filename = "raw_output.txt"
    print(f"Saving raw output to {raw_output_filename}...")
    with open(raw_output_filename, "w", encoding="utf-8") as f:
        f.write(raw_result)

    # Parse the results
    results = parse_llm_output(raw_result)
    
    # Write to CSV
    print(f"Writing {len(results)} rows to {CSV_FILENAME}...")
    with open(CSV_FILENAME, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Sentence', 'Word', 'UPOS', 'Features'])
        writer.writerows(results)

    print("Done.")

if __name__ == "__main__":
    asyncio.run(main())
