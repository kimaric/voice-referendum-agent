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


# Indigenous Governance Atlas

An AI-powered comparative research agent exploring Indigenous constitutional recognition, legislation, political representation and governance worldwide.

## Project Overview

Indigenous Governance Atlas aims to raise public awareness of the legal, historical and political circumstances shaping the rights and representation of Indigenous peoples.

Originally developed as a research agent focusing on Australia's 2023 Indigenous Voice referendum, the project expands its scope to investigate Indigenous constitutional and legislative arrangements internationally.

## Research Objectives

- Inform users about Indigenous peoples and their constitutional and legislative recognition.
- Compare Indigenous rights and political representation across countries.
- Investigate the relationship between formal legal recognition and actual political power.
- Explore historical and contemporary challenges to Indigenous self-determination.
- Provide accessible, evidence-based information supported by relevant sources.

## Initial Country Coverage

- Australia
- Canada
- New Zealand

The project is designed to accommodate additional countries and Indigenous nations as its research database expands.

## Core Features

- Country-specific document retrieval
- Constitutional and legislative research
- International comparative analysis
- AI-assisted research and evidence gathering
- Source referencing and evidence coverage assessment

## Technologies

- Python
- Streamlit
- OpenAI API
- ChromaDB
- Retrieval-Augmented Generation (RAG)
- LLM tool calling

## Research Principles

The project recognises the diversity of Indigenous peoples and seeks to incorporate Indigenous perspectives alongside legal, governmental and academic sources.

It distinguishes formal legal recognition from the practical implementation of Indigenous rights and political authority.

## Disclaimer

This project is an educational research tool. AI-generated findings should be verified against original legal documents and other authoritative sources. It does not provide personalised legal advice.

## Development Status

Under active development.
