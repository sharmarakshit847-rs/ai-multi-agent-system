# Multi-agent research assistant

Enter a topic to get a news report and a separate critique. This standalone Python version adapts my original four-stage research workflow.

**[Open the Python source](research.py)**

## How it works

1. A LangChain search agent uses Tavily News to find recent coverage.
2. A reader agent selects articles. Its extraction tool accepts only URLs returned by the search step.
3. A Mistral model drafts findings, caveats and links from the collected material.
4. A second model call reviews the draft for clarity and gaps in sourcing.

## Run locally

Use Python 3.11 in a fresh virtual environment. From the repository directory, install the dependencies.

```sh
python -m pip install "langchain>=1,<2" "langchain-mistralai>=1,<2" "tavily-python>=0.7,<1"
```

Set three environment variables in your terminal. Keep credentials outside the repository.

| Variable | Value |
| --- | --- |
| MISTRAL_API_KEY | Your Mistral API key |
| MISTRAL_MODEL | A tool-calling chat model ID available to your Mistral account |
| TAVILY_API_KEY | Your Tavily API key |

Run **python research.py** and enter a topic such as *Recent changes in solar power capacity in India*. The terminal prints the draft followed by feedback.

## Limitations

Use public topics only. Queries and article content go to external services and may incur API charges. The reviewer critiques the draft without independently checking the sources. Verify links, dates and claims before relying on a report.
