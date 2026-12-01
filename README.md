# Data-Based LLM Agent — 2023 Australian Voice Referendum

## What is included
- `agent.py`: a tool-using LLM Agent with an explicit loop and ChromaDB retrieval.
- `Agent_Working_Example.ipynb`: notebook to run the same project.
- `documents/`: four editable text documents on the referendum, with source URLs.
- `chroma_db/`: persistent ChromaDB database location; **real database files are created when you run the code**.
- `requirements.txt`: dependencies.

## Simple setup (Windows)
1. Extract this ZIP. Open the extracted folder in File Explorer.
2. Click the address bar, type `powershell`, press Enter.
3. Enter: `python -m pip install -r requirements.txt`
4. Enter: `python agent.py --demo`
5. This creates the ChromaDB files and prints the input, tool calls, and retrieved evidence.
6. To use the **real LLM agent**, create an OpenAI API key and in PowerShell enter `$env:OPENAI_API_KEY="YOUR_KEY"`, then run `python agent.py --question "Why was the Voice referendum rejected?"`. API calls may incur charges.
7. Zip the folder again after running so it includes the populated `chroma_db/` files.

## Important distinction
`--demo` is an **offline rule-based tool-loop demonstration**, not an LLM. The default mode uses an OpenAI LLM to choose tool calls and answer, and is the mode to demonstrate for the LLM Agent assignment.

## Architecture
User question -> OpenAI LLM decision -> ChromaDB `search_documents` tool -> evidence returned to LLM -> optional further tool calls -> final answer with source filenames.

## Limitations
The hashed local embeddings are lightweight and reproducible but less accurate than semantic embeddings. Source text is a short instructional dataset, not a comprehensive research corpus. Verify exact statistics and source URLs before academic use. The OpenAI mode requires internet access and an API key.

## Academic integrity
Review and understand the code and verify that it runs on your own machine before submission. Document any assistance or AI use according to your course rules.
